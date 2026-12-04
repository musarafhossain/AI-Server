"""T07: the unified multiplexed /v1/ai WebSocket. Fixture engines only; no real models run."""
import asyncio
import hashlib
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from server.api.ai_socket import Closed, Outbox, Overloaded
from server.api.app import create_app
from server.jobs.events import REPLAY_EXPIRED, REPLAY_OK, EventHub, SubscriptionLimit
from test_server import HEADERS, KEY, configuration
from test_stages import StageEngine


class GateLLM:
    """Chat blocks until `gate` is set; `content` controls the result size."""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.content = 'local fixture'

    async def chat(self, payload):
        while not self.gate.is_set():
            await asyncio.sleep(.01)
        return {'message': {'role': 'assistant', 'content': self.content}}

    async def notes(self, payload):
        return {'markdown': '# Notes', 'summary': payload['language']}


CHAT = {'messages': [{'role': 'user', 'content': 'hi'}]}


def frame(header, payload):
    raw = json.dumps(header).encode()
    return struct.pack('>I', len(raw)) + raw + payload


class Peer:
    """Reads messages by correlation id or predicate; keeps the others for later."""

    def __init__(self, ws):
        self.ws, self.kept = ws, []

    def next(self, pred):
        for i, m in enumerate(self.kept):
            if pred(m):
                return self.kept.pop(i)
        while True:
            m = self.ws.receive_json()
            if pred(m):
                return m
            if m.get('type') != 'heartbeat':
                self.kept.append(m)

    def send(self, rid, op, **kw):
        self.ws.send_json({'v': 1, 'id': rid, 'op': op, **kw})

    def reply(self, rid):
        return self.next(lambda m: m.get('id') == rid)

    def call(self, rid, op, **kw):
        self.send(rid, op, **kw)
        return self.reply(rid)

    def events(self, owner, job_id):
        """Collects one subscription's events up to its 'unsubscribed' notice."""
        out = []
        while True:
            m = self.next(lambda m: m.get('job_id') == job_id and m.get('owner') == owner
                          and m.get('type') in ('event', 'unsubscribed'))
            if m['type'] == 'unsubscribed':
                return out, m
            out.append(m['event'])


class AISocketTests(unittest.TestCase):
    def make(self, **kw):
        self.temp = tempfile.TemporaryDirectory()
        self.llm = GateLLM()
        self.app = create_app(configuration(Path(self.temp.name), **kw), StageEngine(), self.llm)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.sockets = []

    def setUp(self):
        self.make()

    def tearDown(self):
        self.llm.gate.set()
        for ws in self.sockets:
            try:
                ws.__exit__(None, None, None)
            except Exception:
                pass
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def remake(self, **kw):
        self.tearDown()
        self.make(**kw)

    def connect(self):
        ws = self.client.websocket_connect('/v1/ai')
        ws.__enter__()
        self.sockets.append(ws)
        ws.send_json({'v': 1, 'id': 'h1', 'op': 'hello', 'api_key': KEY})
        ack = ws.receive_json()
        self.assertEqual(ack['type'], 'ack')
        return Peer(ws), ack

    def wait_job(self, peer, owner, job_id):
        for _ in range(300):
            snap = peer.call('st-' + job_id[:8], 'status', owner=owner, job_id=job_id)['snapshot']
            if snap['type'] in ('done', 'error'):
                return snap
            time.sleep(.02)
        raise AssertionError('job did not finish')

    # ---- authentication -----------------------------------------------------------------------------------
    def test_hello_authenticates_backend_and_never_echoes_key(self):
        _, ack = self.connect()
        self.assertEqual(ack['protocol'], 1)
        self.assertIn('max_inflight', ack['limits'])
        self.assertNotIn(KEY, json.dumps(ack))
        bad = 'b' * 48
        with self.client.websocket_connect('/v1/ai') as ws:
            ws.send_json({'v': 1, 'id': 'h', 'op': 'hello', 'api_key': bad})
            err = ws.receive_json()
            self.assertEqual(err['error']['status'], 401)
            self.assertNotIn(bad, json.dumps(err))
            with self.assertRaises(WebSocketDisconnect) as ctx:
                ws.receive_json()
            self.assertEqual(ctx.exception.code, 1008)
        with self.client.websocket_connect('/v1/ai', headers={'X-API-Key': KEY}) as ws:
            ws.send_json({'v': 1, 'id': 'h', 'op': 'hello'})
            self.assertEqual(ws.receive_json()['type'], 'ack')

    def test_commands_before_hello_and_wrong_version_are_rejected(self):
        for first in ({'v': 1, 'id': 'p', 'op': 'ping'}, {'v': 2, 'id': 'h', 'op': 'hello', 'api_key': KEY}):
            with self.client.websocket_connect('/v1/ai') as ws:
                ws.send_json(first)
                self.assertEqual(ws.receive_json()['type'], 'error')
                with self.assertRaises(WebSocketDisconnect) as ctx:
                    ws.receive_json()
                self.assertEqual(ctx.exception.code, 1008)

    def test_connection_limit_and_disconnect_cleanup(self):
        self.remake(ai_max_connections=1)
        peer, _ = self.connect()
        with self.client.websocket_connect('/v1/ai') as ws:
            ws.send_json({'v': 1, 'id': 'h', 'op': 'hello', 'api_key': KEY})
            self.assertEqual(ws.receive_json()['error']['status'], 429)
            with self.assertRaises(WebSocketDisconnect) as ctx:
                ws.receive_json()
            self.assertEqual(ctx.exception.code, 1013)
        # A durable job survives the socket that submitted and subscribed to it.
        self.llm.gate.clear()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=CHAT)['job_id']
        self.assertEqual(peer.call('sub', 'subscribe', owner='user-a', job_id=job)['type'], 'ack')
        self.sockets.remove(peer.ws)
        peer.ws.__exit__(None, None, None)
        for _ in range(200):
            if self.app.state.ai_connections == 0:
                break
            time.sleep(.01)
        self.assertEqual(self.app.state.ai_connections, 0)
        self.llm.gate.set()
        peer2, _ = self.connect()   # the slot was released
        self.assertEqual(self.wait_job(peer2, 'user-a', job)['type'], 'done')

    # ---- multiplexing, correlation, isolation -------------------------------------------------------------
    def test_many_owners_and_concurrent_commands_on_one_socket(self):
        peer, _ = self.connect()
        owners = ['user-a', 'user-b', 'user-a', 'user-c', 'user-b']
        for i, owner in enumerate(owners):
            peer.send(f'c{i}', 'submit', owner=owner, kind='llm', params=CHAT,
                      identity={'meeting_id': f'm-{owner}', 'workflow_id': 'wf1'})
        acks = {i: peer.reply(f'c{i}') for i in range(len(owners))}
        jobs = {}
        for i, ack in acks.items():
            self.assertEqual((ack['type'], ack['op'], ack['owner']), ('ack', 'submit', owners[i]))
            jobs.setdefault(owners[i], []).append(ack['job_id'])
        a_job = jobs['user-a'][0]
        err = peer.call('x1', 'status', owner='user-b', job_id=a_job)
        self.assertEqual((err['type'], err['error']['status']), ('error', 404))
        err = peer.call('x2', 'subscribe', owner='user-b', job_id=a_job)
        self.assertEqual(err['error']['code'], 'not_found')
        for owner, ids in jobs.items():
            synced = peer.call('y-' + owner, 'sync', owner=owner, meeting_id=f'm-{owner}')
            self.assertEqual(sorted(j['job_id'] for j in synced['jobs']), sorted(ids))
        self.assertEqual(self.wait_job(peer, 'user-a', a_job)['type'], 'done')
        # The HTTP API sees the same durable job.
        self.assertEqual(self.client.get('/v1/jobs/' + a_job, headers=HEADERS).json()['status'], 'completed')

    # ---- artifacts ------------------------------------------------------------------------------------------
    def test_artifact_binary_upload_resume_commit_and_transcribe(self):
        peer, _ = self.connect()
        data = b'audio-bytes-' * 200
        sha = hashlib.sha256(data).hexdigest()
        created = peer.call('a1', 'artifact.create', owner='user-a', size=len(data), sha256=sha)
        art = created['artifact_id']
        self.assertNotIn(self.temp.name, json.dumps(created))
        peer.ws.send_bytes(frame({'id': 'k1', 'owner': 'user-a', 'artifact_id': art, 'offset': 0}, data[:1000]))
        self.assertEqual(peer.reply('k1')['received'], 1000)
        peer.ws.send_bytes(frame({'id': 'k2', 'owner': 'user-a', 'artifact_id': art, 'offset': 0}, data[:1000]))
        self.assertTrue(peer.reply('k2')['duplicate'])
        err = peer.call('a2', 'artifact.status', owner='user-b', artifact_id=art)
        self.assertEqual(err['error']['status'], 404)
        resume = peer.call('a3', 'artifact.status', owner='user-a', artifact_id=art)['received']
        peer.ws.send_bytes(frame({'id': 'k3', 'owner': 'user-a', 'artifact_id': art, 'offset': resume},
                                 data[resume:]))
        self.assertEqual(peer.reply('k3')['received'], len(data))
        self.assertEqual(peer.call('a4', 'artifact.commit', owner='user-a', artifact_id=art)['status'], 'committed')
        sub = peer.call('t1', 'submit', owner='user-a', kind='transcription', artifact_id=art,
                        params={'diarize': False})
        job = sub['job_id']
        ack = peer.call('t2', 'subscribe', owner='user-a', job_id=job)
        self.assertEqual(ack['op'], 'subscribe')
        events, end = peer.events('user-a', job)
        self.assertEqual(events[-1]['type'], 'done')
        self.assertEqual(end['reason'], 'terminal')
        seqs = [e['seq'] for e in events if e.get('seq')]
        self.assertEqual(seqs, sorted(set(seqs)))
        # Abort of a fresh upload; a missing transcription artifact is a structured error.
        other = peer.call('a5', 'artifact.create', owner='user-a', size=4, sha256='0' * 64)['artifact_id']
        self.assertEqual(peer.call('a6', 'artifact.abort', owner='user-a', artifact_id=other)['status'], 'deleted')
        err = peer.call('a7', 'submit', owner='user-a', kind='transcription', params={})
        self.assertEqual(err['error']['status'], 422)

    # ---- reconnect / replay / snapshot ----------------------------------------------------------------------
    def test_replay_with_cursor_and_snapshot_on_stale_epoch(self):
        peer, hello = self.connect()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=CHAT)['job_id']
        self.wait_job(peer, 'user-a', job)
        ack = peer.call('r1', 'subscribe', owner='user-a', job_id=job, after_seq=0, epoch=hello['epoch'])
        self.assertEqual(ack['replay_status'], REPLAY_OK)
        events, _ = peer.events('user-a', job)
        self.assertEqual(events[-1]['type'], 'done')
        self.assertEqual(events[0]['seq'], 1)
        ack = peer.call('r2', 'subscribe', owner='user-a', job_id=job, after_seq=1, epoch='stale-epoch')
        self.assertNotEqual(ack['replay_status'], REPLAY_OK)
        events, _ = peer.events('user-a', job)
        self.assertEqual(events[-1]['type'], 'done')   # snapshot fallback carries the terminal state
        listed = peer.call('r3', 'sync', owner='user-a')['jobs']
        self.assertEqual(listed[0]['seq'], events[-1]['seq'] if events[-1].get('seq') else listed[0]['seq'])

    def test_large_results_are_paged_not_truncated(self):
        self.remake(ai_result_chunk_bytes=1024)
        self.llm.content = 'x' * 5000
        peer, _ = self.connect()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=CHAT)['job_id']
        snap = self.wait_job(peer, 'user-a', job)
        self.assertTrue(snap['result_omitted'])
        text, offset = '', 0
        while True:
            page = peer.call(f'p{offset}', 'result', owner='user-a', job_id=job, offset=offset)
            self.assertLessEqual(len(page['data']), 1024)
            text += page['data']
            offset = page['next_offset']
            if page['done']:
                break
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), page['sha256'])
        self.assertEqual(json.loads(text)['message']['content'], 'x' * 5000)
        err = peer.call('p-b', 'result', owner='user-b', job_id=job)
        self.assertEqual(err['error']['status'], 404)

    # ---- cancellation ---------------------------------------------------------------------------------------
    def test_cancel_running_job(self):
        peer, _ = self.connect()
        self.llm.gate.clear()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=CHAT)['job_id']
        peer.call('sub', 'subscribe', owner='user-a', job_id=job)
        err = peer.call('c0', 'cancel', owner='user-b', job_id=job)
        self.assertEqual(err['error']['status'], 404)
        out = peer.call('c1', 'cancel', owner='user-a', job_id=job, wait=5)
        self.assertEqual(out['type'], 'ack')
        events, end = peer.events('user-a', job)
        self.assertEqual(events[-1]['type'], 'error')
        self.assertEqual(end['reason'], 'terminal')
        self.assertEqual(self.wait_job(peer, 'user-a', job).get('status'), 'cancelled')

    # ---- malformed and oversized input ----------------------------------------------------------------------
    def test_malformed_messages_get_structured_errors_and_socket_survives(self):
        self.remake(ai_max_message_bytes=4096)
        peer, _ = self.connect()
        ws = peer.ws
        cases = ['not json', '[1, 2]', json.dumps({'v': 1, 'op': 'status'}),
                 json.dumps({'v': 9, 'id': 'v9', 'op': 'status'}), 'x' * 5000]
        statuses = []
        for text in cases:
            ws.send_text(text)
            m = peer.next(lambda m: m.get('type') == 'error')
            statuses.append(m['error']['status'])
        self.assertEqual(statuses, [400, 400, 400, 400, 413])
        self.assertEqual(peer.call('u', 'teleport', owner='user-a')['error']['status'], 400)
        err = peer.call('n', 'submit', owner='user-a', kind='llm', params={'messages': []})
        self.assertEqual(err['error']['status'], 422)
        self.assertEqual(peer.call('o', 'status', job_id='abc')['error']['status'], 400)   # no owner
        self.assertEqual(peer.call('j', 'status', owner='user-a', job_id='../etc')['error']['status'], 422)
        ws.send_bytes(b'\x00\x00')
        self.assertEqual(peer.next(lambda m: m.get('type') == 'error')['type'], 'error')
        ws.send_bytes(struct.pack('>I', 999999) + b'{}')
        self.assertEqual(peer.next(lambda m: m.get('type') == 'error')['type'], 'error')
        ws.send_bytes(frame({'id': 'b1', 'owner': 'user-a', 'artifact_id': 'nope', 'offset': 0}, b'x'))
        self.assertEqual(peer.reply('b1')['error']['status'], 404)
        pong = peer.call('ping1', 'ping')
        self.assertEqual(pong['type'], 'pong')
        self.assertNotIn(self.temp.name, json.dumps(peer.kept))


class OutboxTests(unittest.TestCase):
    def test_control_lane_first_bulk_bounded_and_overload(self):
        async def scenario():
            box = Outbox(1000)
            await box.put({'bulk': 'b' * 100}, bulk=True)
            await box.put({'ctl': 1})
            self.assertIn('ctl', await box.take(1))
            self.assertIn('bulk', await box.take(1))
            await box.put({'bulk': 'b' * 400}, bulk=True)
            blocked = asyncio.create_task(box.put({'bulk': 'c' * 400}, bulk=True))   # bulk may use only half
            await asyncio.sleep(.05)
            self.assertFalse(blocked.done())
            await box.put({'ctl': 2})                      # control still gets through
            self.assertIn('ctl', await box.take(1))
            await box.take(1)
            await asyncio.wait_for(blocked, 1)
            self.assertIsNone(await Outbox(1000).take(.01))
            with self.assertRaises(Overloaded):
                for _ in range(100):
                    await box.offer({'pong': 'p' * 100})
            await box.close()
            with self.assertRaises(Closed):
                await box.put({'late': 1})
        asyncio.run(scenario())


class HubBudgetTests(unittest.TestCase):
    def test_global_byte_budget_expires_old_cursors(self):
        hub = EventHub(max_bytes=4096)
        hub.publish('old', 'user-a', 'state', {'status': 'running'})
        hub.publish('old', 'user-a', 'done', {'status': 'completed'})
        for i in range(40):
            hub.publish('new', 'user-b', 'state', {'pad': 'y' * 200, 'i': i})
            self.assertLessEqual(hub.total_bytes, 4096)
        sub = hub.subscribe('old', 'user-a', after_seq=0, epoch=hub.epoch)
        self.assertEqual(sub.replay_status, REPLAY_EXPIRED)   # snapshot fallback, never a partial replay
        sub.close()

    def test_scoped_subscriber_limit_per_owner(self):
        hub = EventHub(per_owner_scoped=1)
        first = hub.subscribe_scope('user-a')
        with self.assertRaises(SubscriptionLimit):
            hub.subscribe_scope('user-a', meeting_id='m1')
        other = hub.subscribe_scope('user-b')   # another owner is not affected
        first.close()
        hub.subscribe_scope('user-a').close()
        other.close()


if __name__ == '__main__':
    unittest.main()
