"""T13B: integration, race, resource and leak verification with fixture engines and a mocked Ollama only.

Scenarios already covered elsewhere (paging, control lane, malformed frames, cursor statuses, restart epochs,
artifact resume/pins, cancel events) are not repeated; these tests combine them or probe the gaps between them.
"""
import asyncio
import contextlib
import hashlib
import json
import random
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_ai_live as live_base
import test_ai_socket as base
from server.adapters.llm.errors import LLMError
from server.api.app import create_app
from server.jobs.blobs import BlobStore
from server.jobs.events import REPLAY_EXPIRED, REPLAY_OK, EventHub
from server.jobs.resources import ModelRegistry, ResourceManager
from test_ai_socket import KEY, frame
from test_blobs import DATA, sha
from test_resources import Settings, Unavailable, job_factory
from test_server import configuration
from test_stage_dispatch import ident
from test_stages import StageEngine

RACE_CODES = {'session_not_found', 'session_closed', 'session_detached', 'live_overloaded', 'session_ended',
              'not_ready'}


class ReliabilityTests(live_base.LiveTests):
    """One server per test: FakeLiveEngine (a StageEngine) + GateLLM; nothing real is loaded."""

    def setUp(self):
        self.releases = []
        super().setUp()

    def tearDown(self):
        for event in self.releases:
            event.set()
        super().tearDown()

    def upload(self, owner='user-a', peer=None):
        peer = peer or self.peer
        data = b'meeting-recording-' * 50
        art = self.call('artifact.create', owner=owner, peer=peer, size=len(data),
                        sha256=hashlib.sha256(data).hexdigest())['artifact_id']
        peer.ws.send_bytes(frame({'id': 'up', 'owner': owner, 'artifact_id': art, 'offset': 0}, data))
        peer.reply('up')
        self.assertEqual(self.call('artifact.commit', owner=owner, peer=peer, artifact_id=art)['status'],
                         'committed')
        return art

    def run_stage(self, kind, identity, owner='user-a', **kw):
        ack = self.call('submit', owner=owner, kind=kind, identity=identity, **kw)
        self.assertEqual(ack['type'], 'ack', ack)
        snap = self.wait_job(self.peer, owner, ack['job_id'])
        self.assertEqual(snap['type'], 'done', snap)
        return ack['job_id']

    def pipeline(self, art, attempt):
        t = self.run_stage('transcription', ident('transcription', attempt), artifact_id=art,
                           params={'diarize': False})
        d = self.run_stage('diarization', ident('diarization', attempt), params={'source_job_id': t})
        m = self.run_stage('merge', ident('merge', attempt), params={'diarization_job_id': d})
        n = self.run_stage('notes', ident('notes', attempt), params={'source_job_id': m})
        return t, d, m, n

    def idle_resources(self):
        for _ in range(100):
            res = self.call('resources')['resources']
            if not res['reservations'] and res['running']['jobs'] == 0 and res['live']['active'] == 0:
                return res
            time.sleep(.02)
        self.fail(f'resources not released: {res}')

    # ---- E2E: one connection, many owners, live -> final ASR -> diarize -> merge -> notes -> retries ----------
    def test_full_meeting_workflow_on_one_connection(self):
        start = self.ready('s1', meeting_id='m1')
        self.assertEqual(self.call('subscribe', job_id=start['job_id'])['type'], 'ack')
        for seq in range(1, 6):
            self.audio('s1', seq)
        stop = self.call('live.stop', session_id='s1')
        self.assertEqual((stop['final_seq'], stop['processed_seq'], stop['final_transcription']['submitted']),
                         (5, 5, False))
        events, _ = self.peer.events('user-a', start['job_id'])
        partials = [e['text'] for e in events if e['type'] == 'live.partial']
        self.assertEqual(partials, [f'p{n}' for n in range(1, 6)])   # each partial once, in order
        time.sleep(.2)
        self.assertEqual(self.kinds(), ['live'])                     # Python never starts the final ASR itself

        # Another owner's AI job is queued on the same connection and held by the mocked Ollama gate.
        self.llm.gate.clear()
        other = self.call('submit', owner='user-b', kind='llm', params=base.CHAT)['job_id']

        art = self.upload()
        # Non-LLM stages keep flowing while the mocked Ollama holds user-b's job.
        t1 = self.run_stage('transcription', ident('transcription', 1), artifact_id=art, params={'diarize': False})
        d1 = self.run_stage('diarization', ident('diarization', 1), params={'source_job_id': t1})
        m1 = self.run_stage('merge', ident('merge', 1), params={'diarization_job_id': d1})
        self.assertEqual(self.call('status', owner='user-b', job_id=other)['snapshot']['status'], 'running')
        self.assertEqual(self.code(self.call('status', owner='user-b', job_id=m1)), ('not_found', 404))
        self.assertEqual(self.code(self.call('result', owner='user-a', job_id=other)), ('not_found', 404))
        self.llm.gate.set()
        self.assertEqual(self.wait_job(self.peer, 'user-b', other)['type'], 'done')
        n1 = self.run_stage('notes', ident('notes', 1), params={'source_job_id': m1})
        self.assertEqual(sum(1 for c in self.engine.calls if c[0] == 'diarize'), 1)
        transcribes = sum(1 for c in self.engine.calls if c == ('transcribe', False))
        self.assertEqual(transcribes, 1)

        # Retry Notes Only: a new notes attempt from the same merge result; no ASR or diarization rerun.
        n2 = self.run_stage('notes', ident('notes', 2), params={'source_job_id': m1})
        self.assertNotEqual(n1, n2)
        self.assertEqual(sum(1 for c in self.engine.calls if c == ('transcribe', False)), 1)

        # Re-sending the same notes identity is idempotent: the same job, no extra LLM run.
        self.assertEqual(self.call('submit', kind='notes', identity=ident('notes', 2),
                                   params={'source_job_id': m1})['job_id'], n2)
        # Retry All: every stage again from the original artifact under a new attempt.
        self.pipeline(art, 3)
        self.assertEqual(sum(1 for c in self.engine.calls if c == ('transcribe', False)), 2)
        time.sleep(.2)
        self.assertEqual(sorted(self.kinds()), sorted(['live'] + ['transcription', 'diarization', 'merge',
                                                                  'notes'] * 2 + ['notes']))

        # Owner isolation across everything that happened on this shared connection.
        self.assertEqual(self.code(self.call('status', owner='user-b', job_id=n1)), ('not_found', 404))
        self.assertEqual(self.code(self.call('result', owner='user-a', job_id=other)), ('not_found', 404))
        self.assertEqual(self.kinds('user-b'), ['llm'])
        self.idle_resources()

    # ---- live races: audio vs stop / cancel from another connection ------------------------------------------
    def _race(self, op):
        peer2, _ = self.connect()
        self.ready('s1', peer=peer2)
        sid_job = self.call('live.status', session_id='s1')['job_id']
        accepted, rejected, done = [], [], threading.Event()
        n = [0]

        def sender():
            seq = 1
            while seq <= 400 and not done.is_set():
                n[0] += 1
                rid = f'a{n[0]}'
                peer2.ws.send_bytes(frame({'id': rid, 'op': 'live.audio', 'owner': 'user-a', 'session_id': 's1',
                                           'seq': seq, 'format': live_base.FORMAT}, live_base.PCM))
                msg = peer2.reply(rid)
                if msg['type'] == 'ack':
                    if msg.get('accepted', True) and not msg.get('duplicate'):
                        accepted.append(seq)
                    seq += 1
                elif msg['error']['code'] in ('live_overloaded', 'rate_exceeded'):
                    time.sleep(.02)   # backpressure / real-time pacing: retry the same seq
                else:
                    rejected.append(msg['error']['code'])
                    return

        thread = threading.Thread(target=sender)
        thread.start()
        time.sleep(.05)
        result = self.call(op, session_id='s1')
        thread.join(10)
        done.set()
        self.assertFalse(thread.is_alive())
        self.assertEqual(result['type'], 'ack', result)
        self.assertTrue(set(rejected) <= RACE_CODES, rejected)
        self.assertEqual(accepted, list(range(1, len(accepted) + 1)))   # no gaps, no duplicates
        final = self.until('s1', lambda s: s['state'] in ('stopped', 'cancelled', 'failed'))
        return final, accepted, sid_job

    def test_audio_racing_stop_flushes_exactly_the_accepted_packets(self):
        final, accepted, _ = self._race('live.stop')
        self.assertEqual(final['state'], 'stopped')
        self.assertEqual(final['final_seq'], final['processed_seq'])
        self.assertEqual(final['final_seq'], len(accepted))
        self.assertEqual(sum(len(v) for v in self.engine.received.values()), len(accepted))
        self.idle_resources()
        self.assertEqual(self.app.state.service.sessions, {})

    def test_audio_racing_cancel_never_processes_beyond_accepted(self):
        final, accepted, job = self._race('live.cancel')
        self.assertEqual(final['state'], 'cancelled')
        self.assertLessEqual(final['processed_seq'], len(accepted))
        self.assertLessEqual(sum(len(v) for v in self.engine.received.values()), len(accepted))
        self.assertEqual(self.app.state.service.store.status(job), 'cancelled')
        self.idle_resources()
        self.assertEqual(self.app.state.service.sessions, {})

    # ---- leak sweep: no credential or filesystem path in any reply -------------------------------------------
    def test_errors_never_leak_paths_or_credentials(self):
        secret_path = self.temp.name
        seen = []
        ws = self.client.websocket_connect('/v1/ai')
        ws.__enter__()
        self.sockets.append(ws)
        ws.send_json({'v': 1, 'id': 'h', 'op': 'hello', 'api_key': KEY + 'x'})
        seen.append(ws.receive_json())

        peer = self.peer
        peer.ws.send_text('{nope')
        seen.append(peer.next(lambda m: m.get('type') == 'error'))
        peer.ws.send_bytes(b'\x00\x00\x00\x02{}')
        seen.append(peer.next(lambda m: m.get('type') == 'error'))
        seen.append(self.call('artifact.commit', artifact_id='a' * 32))
        seen.append(self.call('status', job_id='../../etc/passwd'))

        async def boom(payload):
            raise RuntimeError(f'cannot open {secret_path}/runtime/config.json with key {KEY}')
        self.llm.chat = boom
        job = self.call('submit', kind='llm', params=base.CHAT)['job_id']
        snap = self.wait_job(self.peer, 'user-a', job)
        seen.append(snap)
        self.assertEqual(snap['type'], 'error')
        self.assertEqual(snap['error'], 'Processing failed; consult server logs with job ID')

        async def down(payload):
            raise LLMError('llm_unavailable', 'Ollama is not reachable')
        self.llm.chat = down
        job = self.call('submit', kind='llm', params=base.CHAT)['job_id']
        snap = self.wait_job(self.peer, 'user-a', job)
        seen.append(snap)
        self.assertTrue(snap['error'].startswith('llm_unavailable:'), snap)
        seen.append(self.call('sync'))
        seen.append(self.call('resources'))

        blob = json.dumps(seen)
        self.assertNotIn(KEY, blob)
        self.assertNotIn(secret_path, blob)
        self.assertNotIn(secret_path.replace('\\', '\\\\'), blob)
        self.assertNotIn('config.json', blob)

    # ---- durable recovery: queued AI work survives a restart under the same ids ------------------------------
    def test_queued_and_running_ai_jobs_resume_after_restart(self):
        self.llm.gate.clear()
        ids = [self.call('submit', owner=o, kind='llm', params=base.CHAT)['job_id']
               for o in ('user-a', 'user-b', 'user-a')]
        time.sleep(.1)
        for ws in self.sockets:
            try:
                ws.__exit__(None, None, None)
            except Exception:
                pass
        self.client.__exit__(None, None, None)

        self.llm = base.GateLLM()
        self.engine = live_base.FakeLiveEngine()
        self.app = create_app(configuration(Path(self.temp.name)), self.engine, self.llm)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.sockets = []
        self.peer, _ = self.connect()
        for owner, job in zip(('user-a', 'user-b', 'user-a'), ids):
            self.assertEqual(self.wait_job(self.peer, owner, job)['type'], 'done')
        listed = {j['job_id'] for j in self.call('sync')['jobs']}
        self.assertEqual(listed, {ids[0], ids[2]})
        self.idle_resources()

    # ---- honest cancel: a provider that ignores cancellation keeps its reservation until it really ends ------
    def test_cancel_reports_unconfirmed_until_provider_stops(self):
        release, interrupted = threading.Event(), threading.Event()
        self.releases.append(release)

        async def stubborn(payload):
            while not release.is_set():
                try:
                    await asyncio.sleep(.01)
                except asyncio.CancelledError:
                    interrupted.set()          # a provider stream that does not honour cancellation
            return {'message': {'role': 'assistant', 'content': 'late'}}
        self.llm.chat = stubborn
        job = self.call('submit', kind='llm', params=base.CHAT)['job_id']
        for _ in range(100):
            if self.call('status', job_id=job)['snapshot']['status'] == 'running':
                break
            time.sleep(.02)
        reply = self.call('cancel', job_id=job, wait=0.3)
        self.assertEqual((reply['previous_status'], reply['cancel_requested']), ('running', True), reply)
        self.assertFalse(reply['confirmed'], reply)
        self.assertNotIn(reply['execution'], ('stopped', 'finished', 'not_started'))
        self.assertTrue(interrupted.wait(2))
        res = self.call('resources')['resources']
        self.assertEqual(res['reservations'].get('llm', {}).get('jobs'), 1)
        self.assertEqual(res['running']['jobs'], 1)
        self.assertEqual(res['running']['cancel_pending'], 1)   # memory stays reserved until real termination

        release.set()
        self.idle_resources()
        self.assertEqual(self.call('status', job_id=job)['snapshot']['status'], 'cancelled')
        self.assertNotEqual(self.call('result', job_id=job)['type'], 'result')   # the late answer is discarded
        again = self.call('cancel', job_id=job)
        self.assertTrue(again['confirmed'], again)


for _name in [n for n in vars(live_base.LiveTests) if n.startswith('test_')]:
    setattr(ReliabilityTests, _name, None)
for _name in [n for n in vars(base.AISocketTests) if n.startswith('test_')]:
    if _name not in vars(ReliabilityTests):
        setattr(ReliabilityTests, _name, None)


class TextStreamConsistencyTests(unittest.TestCase):
    """Property-style: any subscriber at any cursor reconstructs the exact text, with no gap or duplicate."""

    def test_random_cursors_rebuild_exact_text(self):
        async def scenario():
            rng = random.Random(1307)
            hub = EventHub(history=512, per_stream=200)
            pieces = [''.join(rng.choice('abcdef ঀআ') for _ in range(rng.randint(1, 9))) for _ in range(300)]
            subs = []
            for i, piece in enumerate(pieces):
                if rng.random() < .1:
                    cursor = rng.randint(0, hub.last_seq('j'))
                    subs.append((cursor, hub.subscribe('j', 'o', after_seq=cursor, epoch=hub.epoch,
                                                       maxsize=1000)))
                hub.publish('j', 'o', 'text_delta', {'text': piece}, first=(i == 0))
            self.assertGreater(len(subs), 10)
            for cursor, sub in subs:
                self.assertEqual(sub.replay_status, REPLAY_OK)
                got = list(sub.replay)
                while (item := sub.get_nowait()) is not None:
                    got.append(item)
                seqs = [e.seq for e in got]
                self.assertEqual(seqs, list(range(cursor + 1, len(pieces) + 1)))
                self.assertEqual(''.join(e.payload['text'] for e in got), ''.join(pieces[cursor:]))

            small = EventHub(history=8)
            for i in range(40):
                small.publish('k', 'o', 'text_delta', {'text': 'x'}, first=(i == 0))
            self.assertEqual(small.subscribe('k', 'o', after_seq=3, epoch=small.epoch).replay_status,
                             REPLAY_EXPIRED)
            slow = small.subscribe('k', 'o', after_seq=40, epoch=small.epoch, maxsize=4)
            for _ in range(10):
                small.publish('k', 'o', 'text_delta', {'text': 'y'})
            self.assertEqual(slow.get_nowait(), ('resync', 'overflow'))   # explicit resync, never a silent gap
        asyncio.run(scenario())


class LiveMemoryBudgetTests(unittest.TestCase):
    """Live sessions reserve memory like any job: they wait for budget and never overcommit it."""

    def manager(self, **kw):
        rm = ResourceManager(Settings(**kw), metrics=Unavailable(), clock=lambda: 0.0)
        rm.models = ModelRegistry(rm.settings)
        return rm

    def test_live_waits_for_memory_and_its_global_limit(self):
        rm = self.manager(resource_memory_budget_mb=2048)
        held = rm.admit(['diarization'], job_factory('diarization'))
        self.assertIsNotNone(held)
        self.assertEqual(rm.admissible(['live']), [])
        self.assertGreaterEqual(rm.rejections.get('memory', 0), 1)
        self.assertTrue(rm.release(held['id']))
        live = rm.admit(['live'], job_factory('live'))
        self.assertIsNotNone(live)
        self.assertLessEqual(rm.committed(), 2048)

        one = self.manager(live_sessions=1)
        self.assertIsNotNone(one.admit(['live'], job_factory('live')))
        self.assertIsNone(one.admit(['live'], job_factory('live')))
        self.assertGreaterEqual(one.rejections.get('live_capacity', 0), 1)


class Interloper:
    """Wraps a store transaction and commits a write from another connection right after a chosen read."""
    def __init__(self, db, prefix, other_write):
        self.db, self.prefix, self.other_write = db, prefix, other_write

    def execute(self, sql, *args):
        result = self.db.execute(sql, *args)
        if self.prefix and sql.startswith(self.prefix):
            self.prefix = None
            self.other_write()
        return result

    def executemany(self, sql, *args):
        return self.db.executemany(sql, *args)


class SharedDatabaseWriterTests(unittest.TestCase):
    """The jobs database is shared by the job store and the artifact store. A read-then-write transaction must not
    fail with 'database is locked' because another connection committed between its read and its write (WAL returns
    SQLITE_BUSY at once there, without waiting); a failed unpin would leave an artifact pinned for ever."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        with contextlib.closing(sqlite3.connect(root / 'jobs.sqlite3')) as db:
            db.execute('PRAGMA journal_mode=WAL')   # as the job store sets it on the shared file
        self.store = BlobStore(root / 'jobs.sqlite3', root / 'blobs', max_bytes=1 << 20, chunk_bytes=4096,
                               quota_bytes=1 << 20, owner_quota_bytes=1 << 20, max_uploads=8, owner_max_uploads=4,
                               min_free_bytes=0, upload_ttl=60, artifact_ttl=60)
        self.blocked = []

    def upload(self):
        artifact = self.store.init_upload('a', len(DATA), sha(DATA))['artifact_id']
        for offset in range(0, len(DATA), 4096):
            self.store.write_chunk('a', artifact, offset, DATA[offset:offset + 4096])
        return artifact

    def other_write(self):
        db = sqlite3.connect(self.store.db_path, timeout=.2, isolation_level=None)
        try:
            db.execute('BEGIN IMMEDIATE')
            db.execute('UPDATE blobs SET updated=updated')
            db.execute('COMMIT')
        except sqlite3.OperationalError:
            self.blocked.append(True)   # the transaction already holds the write lock: correct, the writer waits
        finally:
            db.close()

    def interleave(self, prefix):
        original = self.store.connection

        @contextlib.contextmanager
        def connection(immediate=False):
            with original(immediate) as db:
                yield Interloper(db, prefix, self.other_write)
        self.store.connection = connection

    def test_unpin_survives_a_concurrent_commit(self):
        artifact = self.upload()
        self.store.commit('a', artifact)
        self.store.pin('a', artifact, 'job-1')
        self.interleave('SELECT artifact_id FROM blob_pins')
        self.store.unpin('job-1')
        self.assertEqual(self.store.pinned_jobs(), [])

    def test_abort_survives_a_concurrent_commit(self):
        artifact = self.upload()
        self.interleave('SELECT 1 FROM blob_pins')
        self.assertEqual(self.store.abort('a', artifact)['status'], 'deleted')


if __name__ == '__main__':
    unittest.main()
