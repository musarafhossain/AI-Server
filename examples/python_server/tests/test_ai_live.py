"""T09: multiplexed live audio over /v1/ai. A fixture live engine stands in for the Whisper worker; no real
models run. Covers concurrency, owner isolation, sequencing, backpressure, lifecycle and the final handoff."""
import asyncio
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_ai_socket as base
from server.api.app import create_app
from server.jobs.live_mux import FINAL_SOURCE, FORMAT
from test_ai_socket import GateLLM, frame
from test_server import configuration
from test_stages import StageEngine

PCM = b'\x01\x00' * 1600   # 0.1 s of s16le/16 kHz mono: stays well inside the real-time burst allowance


class FakeLiveEngine(StageEngine):
    """Multiplexing engine double: one fake worker process per live session, partial per packet, final at close.
    `flow` (threading.Event) blocks stdin.drain while cleared, simulating a busy engine."""
    supports_multiplex = True

    def __init__(self):
        super().__init__()
        self.flow = threading.Event()
        self.flow.set()
        self.received = {}   # job folder name -> [chunk, ...] in engine order

    @asynccontextmanager
    async def process(self, folder, payload, live=True):
        yield FakeProc(self, folder)


class FakeProc:
    def __init__(self, engine, folder):
        self.engine, self.folder, self.lines = engine, folder, asyncio.Queue()
        self.chunks = engine.received.setdefault(folder.name, [])
        self.stdin, self.stdout = self, self
        self._line({'type': 'ready'})

    def _line(self, event):
        self.lines.put_nowait(json.dumps(event).encode() + b'\n')

    def write(self, chunk):
        self.chunks.append(chunk)
        self._line({'type': 'partial', 'text': f'p{len(self.chunks)}'})

    async def drain(self):
        while not self.engine.flow.is_set():
            await asyncio.sleep(.01)

    def close(self):
        (self.folder / 'recording.json').write_text(json.dumps(
            {'language': 'en', 'segments': [{'start': 0.0, 'end': 1.0, 'text': 'hello live'}]}), encoding='utf-8')
        self._line({'type': 'live', 'text': 'hello live', 'start': 0.0, 'end': 1.0})
        self.lines.put_nowait(b'')

    async def readline(self):
        return await self.lines.get()

    async def wait(self):
        return 0


class LiveTests(base.AISocketTests):
    def make(self, **kw):
        self.temp = tempfile.TemporaryDirectory()
        self.llm = GateLLM()
        self.engine = FakeLiveEngine()
        self.app = create_app(configuration(Path(self.temp.name), **kw), self.engine, self.llm)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.sockets = []
        self.peer, self.hello = self.connect()
        self.n = 0

    # ---- helpers ------------------------------------------------------------------------------------------------
    def rid(self):
        self.n += 1
        return f'r{self.n}'

    def call(self, op, owner='user-a', peer=None, **kw):
        return (peer or self.peer).call(self.rid(), op, owner=owner, **kw)

    def audio(self, sid, seq, pcm=PCM, owner='user-a', peer=None, fmt=FORMAT):
        rid = self.rid()
        peer = peer or self.peer
        peer.ws.send_bytes(frame({'id': rid, 'op': 'live.audio', 'owner': owner, 'session_id': sid, 'seq': seq,
                                  'format': fmt}, pcm))
        return peer.reply(rid)

    def until(self, sid, pred, owner='user-a', peer=None):
        for _ in range(300):
            st = self.call('live.status', owner=owner, peer=peer, session_id=sid)
            if st['type'] == 'ack' and pred(st):
                return st
            time.sleep(.02)
        self.fail(f'live session {sid} never reached the expected state: {st}')

    def ready(self, sid, owner='user-a', peer=None, **kw):
        ack = self.call('live.start', owner=owner, peer=peer, session_id=sid, **kw)
        self.assertEqual(ack['type'], 'ack', ack)
        self.until(sid, lambda s: s['state'] == 'ready', owner, peer)
        return ack

    def code(self, msg):
        self.assertEqual(msg['type'], 'error', msg)
        return msg['error']['code'], msg['error']['status']

    def kinds(self, owner='user-a'):
        return sorted(j['kind'] for j in self.app.state.service.store.list_jobs(owner))

    # ---- concurrency and owner isolation ------------------------------------------------------------------------
    def test_concurrent_sessions_are_isolated_per_owner(self):
        self.assertEqual(self.hello['limits']['live_format'], FORMAT)
        self.assertIs(self.hello['limits']['live_durable'], False)
        a1 = self.ready('s1', 'user-a', meeting_id='m1')
        b1 = self.ready('s1', 'user-b', meeting_id='m9')   # same session_id, other owner: a separate session
        a2 = self.ready('s2', 'user-a')
        self.assertEqual(len({a1['job_id'], b1['job_id'], a2['job_id']}), 3)
        for seq in range(1, 6):   # interleaved on one connection
            for owner, sid in (('user-a', 's1'), ('user-b', 's1'), ('user-a', 's2')):
                ack = self.audio(sid, seq, PCM[:2 * seq * 100], owner=owner)
                self.assertEqual((ack['type'], ack['status'], ack['received']), ('ack', 'buffered', True), ack)
        self.assertEqual(self.code(self.call('live.status', owner='user-b', session_id='s2')),
                         ('session_not_found', 404))
        self.assertEqual(self.code(self.audio('s2', 6, owner='user-b')), ('session_not_found', 404))
        self.assertEqual(self.code(self.call('live.stop', owner='user-b', session_id='s2')),
                         ('session_not_found', 404))
        finals = {}
        for owner, sid in (('user-a', 's1'), ('user-b', 's1'), ('user-a', 's2')):
            finals[owner, sid] = stop = self.call('live.stop', owner=owner, session_id=sid)
            self.assertEqual((stop['type'], stop['state'], stop['final_seq'], stop['processed_seq']),
                             ('ack', 'stopped', 5, 5), stop)
        self.assertEqual(finals['user-b', 's1']['meeting_id'], 'm9')
        for ack in (a1, b1, a2):
            self.assertEqual(self.engine.received[ack['job_id']], [PCM[:2 * s * 100] for s in range(1, 6)])
        self.assertEqual(self.kinds('user-b'), ['live'])

    # ---- sequencing ---------------------------------------------------------------------------------------------
    def test_duplicate_missing_and_invalid_packets(self):
        self.ready('s1')
        self.assertEqual(self.audio('s1', 1)['status'], 'buffered')
        dup = self.audio('s1', 1)
        self.assertEqual((dup['type'], dup['status'], dup['accepted']), ('ack', 'duplicate', False))
        gap = self.audio('s1', 3)
        self.assertEqual(self.code(gap), ('sequence_gap', 409))
        self.assertEqual(gap['error']['expected_seq'], 2)
        self.assertEqual(self.code(self.audio('s1', 2, fmt='f32le/48000/2')), ('invalid_format', 422))
        self.assertEqual(self.code(self.audio('s1', 0)), ('invalid_seq', 422))
        self.assertEqual(self.code(self.audio('s1', 2, pcm=b'\x01\x02\x03')), ('invalid_frame', 422))
        self.assertEqual(self.code(self.audio('s1', 2, pcm=b'\x00' * 65538)), ('invalid_frame', 413))
        self.assertEqual(self.code(self.audio('s1', 2, pcm=b'')), ('invalid_frame', 422))
        self.assertEqual(self.audio('s1', 2)['received_seq'], 2)   # rejected packets never advanced the cursor
        stop = self.call('live.stop', session_id='s1')
        self.assertEqual((stop['final_seq'], stop['bytes']), (2, 2 * len(PCM)))
        self.assertEqual(len(self.engine.received[stop['job_id']]), 2)

    # ---- backpressure -------------------------------------------------------------------------------------------
    def test_bounded_buffer_overload_is_explicit_and_lossless(self):
        self.remake(live_buffer_frames=2)
        st = self.ready('s1')
        self.engine.flow.clear()   # the engine stops draining
        self.audio('s1', 1)
        self.until('s1', lambda s: s['buffered_frames'] == 0)   # seq 1 is with the engine, stuck in drain
        self.assertEqual(self.audio('s1', 2)['buffered_frames'], 1)
        self.assertEqual(self.audio('s1', 3)['buffered_frames'], 2)
        over = self.audio('s1', 4)
        self.assertEqual(self.code(over), ('live_overloaded', 429))
        self.assertEqual((over['error']['received_seq'], over['error']['processed_seq']), (3, 0))
        self.assertIn('retry_after', over['error'])
        # Control traffic still flows while the live buffer is full.
        self.assertEqual(self.call('live.status', session_id='s1')['received_seq'], 3)
        chat = self.call('submit', kind='llm', params=base.CHAT)
        self.assertEqual(self.wait_job(self.peer, 'user-a', chat['job_id'])['type'], 'done')
        self.engine.flow.set()
        self.until('s1', lambda s: s['processed_seq'] == 3)
        self.assertEqual(self.audio('s1', 4)['status'], 'buffered')   # the refused seq is resent, not lost
        stop = self.call('live.stop', session_id='s1')
        self.assertEqual((stop['final_seq'], stop['processed_seq']), (4, 4))
        self.assertEqual(len(self.engine.received[st['job_id']]), 4)

    # ---- stop / flush / final handoff ---------------------------------------------------------------------------
    def test_stop_flushes_events_and_returns_final_handoff(self):
        start = self.ready('s1', meeting_id='m1')
        job = start['job_id']
        self.assertEqual(self.call('subscribe', job_id=job)['type'], 'ack')
        self.engine.flow.clear()
        for seq in range(1, 6):
            self.audio('s1', seq)
        self.engine.flow.set()
        stop = self.call('live.stop', session_id='s1')   # flushes all 5 accepted packets before the end marker
        self.assertEqual((stop['state'], stop['status'], stop['final_seq'], stop['processed_seq']),
                         ('stopped', 'completed', 5, 5))
        self.assertEqual((stop['segments'], stop['durable'], stop['duration_sec']), (1, False, 0.5))
        self.assertEqual(stop['final_transcription']['submitted'], False)
        self.assertEqual(stop['final_transcription']['source'], FINAL_SOURCE)
        events, end = self.peer.events('user-a', job)
        types = [e['type'] for e in events]
        self.assertEqual(types.count('live.partial'), 5)
        self.assertIn('live.final', types)
        self.assertEqual(types[-1], 'done')
        self.assertEqual(end['reason'], 'terminal')
        seqs = [e['seq'] for e in events]
        self.assertEqual(seqs, sorted(set(seqs)))
        time.sleep(.2)
        self.assertEqual(self.kinds(), ['live'])            # Python started no final transcription itself
        self.assertEqual(self.engine.calls, [])
        again = self.call('live.stop', session_id='s1')
        self.assertEqual((again['duplicate'], again['final_seq']), (True, 5))
        self.assertTrue(self.call('live.cancel', session_id='s1')['duplicate'])
        self.assertEqual(self.call('live.status', session_id='s1')['state'], 'stopped')
        self.assertEqual(self.code(self.audio('s1', 6)), ('session_not_found', 404))
        self.assertEqual(self.code(self.call('live.start', session_id='s1')), ('session_closed', 409))
        self.assertEqual(self.app.state.service.sessions, {})   # resources released

    def test_cancel_is_idempotent_and_releases(self):
        start = self.ready('s1')
        self.audio('s1', 1)
        first = self.call('live.cancel', session_id='s1')
        self.assertEqual((first['type'], first['duplicate']), ('ack', False))
        self.until('s1', lambda s: s.get('state') == 'cancelled' and 'final_seq' in s)
        self.assertTrue(self.call('live.cancel', session_id='s1')['duplicate'])
        self.assertTrue(self.call('live.stop', session_id='s1')['duplicate'])
        self.assertEqual(self.app.state.service.store.get(start['job_id'], 'user-a')['status'], 'cancelled')
        self.assertEqual(self.app.state.service.sessions, {})

    # ---- disconnect / reconnect ---------------------------------------------------------------------------------
    def test_disconnect_is_not_cancel_and_resume_from_confirmed_seq(self):
        first, _ = self.connect()
        start = self.ready('s1', peer=first)
        for seq in (1, 2, 3):
            self.audio('s1', seq, peer=first)
        first.ws.close()
        st = self.until('s1', lambda s: not s['attached'])
        self.assertEqual((st['state'], st['received_seq']), ('ready', 3))
        self.assertEqual(self.code(self.audio('s1', 4)), ('session_detached', 409))   # must resume first
        resumed = self.call('live.start', session_id='s1')
        self.assertEqual((resumed['resumed'], resumed['resume_from_seq'], resumed['job_id']),
                         (True, 4, start['job_id']))
        self.assertEqual(self.audio('s1', 3)['status'], 'duplicate')
        self.assertEqual(self.audio('s1', 4)['status'], 'buffered')
        stop = self.call('live.stop', session_id='s1')
        self.assertEqual((stop['state'], stop['final_seq'], stop['processed_seq']), ('stopped', 4, 4))

    def test_reconnect_grace_expiry_abandons_and_cleans_up(self):
        self.remake(live_reconnect_grace_sec=0.2)
        first, _ = self.connect()
        start = self.ready('s1', peer=first)
        self.audio('s1', 1, peer=first)
        first.ws.close()
        st = self.until('s1', lambda s: s['state'] == 'abandoned' and 'final_seq' in s)
        self.assertEqual(st['final_seq'], 1)
        self.assertEqual(self.app.state.service.store.get(start['job_id'], 'user-a')['status'], 'cancelled')
        self.assertEqual(self.app.state.service.sessions, {})
        self.assertEqual(self.code(self.call('live.start', session_id='s1')), ('session_closed', 409))

    def test_restart_reports_lost_state_honestly(self):
        start = self.ready('s1', meeting_id='m1')
        self.audio('s1', 1)
        for ws in self.sockets:
            try:
                ws.__exit__(None, None, None)
            except Exception:
                pass
        self.client.__exit__(None, None, None)
        self.engine = FakeLiveEngine()
        self.app = create_app(configuration(Path(self.temp.name)), self.engine, self.llm)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.sockets = []
        self.peer, _ = self.connect()
        st = self.call('live.status', session_id='s1')
        self.assertEqual((st['state'], st['job_id'], st['durable']), ('lost', start['job_id'], False))
        self.assertEqual(st['recoverable_from'], 'backend_artifact')
        self.assertEqual(st['final_transcription']['submitted'], False)
        self.assertEqual(self.code(self.audio('s1', 2)), ('session_not_found', 404))

    # ---- no interference ----------------------------------------------------------------------------------------
    def test_live_does_not_disturb_durable_jobs_or_artifacts(self):
        self.ready('s1')
        data = b'meeting-recording-' * 50
        art = self.call('artifact.create', size=len(data), sha256=hashlib.sha256(data).hexdigest())['artifact_id']
        self.audio('s1', 1)
        self.peer.ws.send_bytes(frame({'id': 'up', 'owner': 'user-a', 'artifact_id': art, 'offset': 0}, data))
        self.assertEqual(self.audio('s1', 2)['status'], 'buffered')
        self.assertEqual(self.peer.reply('up')['type'], 'ack')
        self.assertEqual(self.call('artifact.commit', artifact_id=art)['status'], 'committed')
        job = self.call('submit', kind='transcription', artifact_id=art, params={'diarize': False})['job_id']
        self.assertEqual(self.audio('s1', 3)['status'], 'buffered')
        self.assertEqual(self.wait_job(self.peer, 'user-a', job)['type'], 'done')
        stop = self.call('live.stop', session_id='s1')
        self.assertEqual((stop['final_seq'], stop['processed_seq']), (3, 3))
        result = self.app.state.service.store.get(job, 'user-a')
        self.assertEqual((result['status'], result['result']['segments'][0]['text']), ('completed', 'Hello there. Hi'))
        self.assertEqual(self.engine.calls, [('transcribe', False)])
        self.assertEqual(self.kinds(), ['live', 'transcription'])


# The inherited T07 tests already run in test_ai_socket; only the T09 scenarios run here.
for _name in [n for n in vars(base.AISocketTests) if n.startswith('test_')]:
    setattr(LiveTests, _name, None)


if __name__ == '__main__':
    unittest.main()
