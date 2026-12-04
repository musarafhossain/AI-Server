"""T05: the in-process EventHub — sequencing, routing, replay, backpressure and the job-events socket.

Fixture adapters only (no real models); every service uses a temporary database.
"""
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.api.app import create_app
from server.jobs import events as ev
from server.jobs.events import EventHub, SubscriptionLimit
from server.jobs.service import InferenceService
from test_cancel import Adapter, until
from test_server import HEADERS, FixtureEngine, FixtureLLM, completed, configuration

IDENTITY = {'meeting_id': 'm1', 'session_id': 's1', 'workflow_id': 'w1', 'stage': 'notes', 'attempt': 2}


def drain(subscription):
    items = []
    while (item := subscription.get_nowait()) is not None:
        items.append(item)
    return items


class HubTests(unittest.TestCase):
    def setUp(self):
        self.hub = EventHub(max_subscribers=50)

    def test_publication_identity_and_monotonic_seq(self):
        first = self.hub.publish('j', 'alice', 'submitted', {'status': 'queued'}, identity=IDENTITY, first=True)
        self.hub.publish('j', 'alice', 'state', {'status': 'running'})
        self.hub.publish('other', 'alice', 'submitted', first=True)
        last = self.hub.publish('j', 'alice', 'progress', {'value': 10})
        self.assertEqual((first.seq, last.seq, self.hub.last_seq('other')), (1, 3, 1))
        wire = last.wire(self.hub.epoch)
        self.assertEqual((wire['type'], wire['job_id'], wire['seq'], wire['value'], wire['epoch']),
                         ('progress', 'j', 3, 10, self.hub.epoch))
        self.assertEqual(wire['identity'], IDENTITY)
        self.assertNotIn('owner', wire)
        self.assertIsInstance(wire['timestamp'], float)
        plain = self.hub.publish('p', 'alice', 'submitted', identity={'meeting_id': None, 'attempt': 0}, first=True)
        self.assertNotIn('identity', plain.wire())   # only fields that apply are included

    def test_multiple_subscribers_and_jobs_are_routed_separately(self):
        self.hub.publish('a', 'alice', 'submitted', first=True)
        self.hub.publish('b', 'alice', 'submitted', first=True)
        s1, s2 = self.hub.subscribe('a', 'alice'), self.hub.subscribe('a', 'alice')
        sb = self.hub.subscribe('b', 'alice')
        self.hub.publish('a', 'alice', 'state', {'status': 'running'})
        self.hub.publish('b', 'alice', 'done', {'status': 'completed'})
        self.assertEqual([e.seq for e in drain(s1)], [2])
        self.assertEqual([e.seq for e in drain(s2)], [2])
        self.assertEqual([(e.job_id, e.type) for e in drain(sb)], [('b', 'done')])

    def test_owner_and_meeting_isolation(self):
        self.hub.publish('a', 'alice', 'submitted', identity={'meeting_id': 'm1'}, first=True)
        with self.assertRaises(PermissionError):
            self.hub.subscribe('a', 'mallory')
        self.assertIsNone(self.hub.publish('a', 'mallory', 'done'))   # another owner never writes into a stream
        alice_m1 = self.hub.subscribe_scope('alice', 'm1')
        alice_all = self.hub.subscribe_scope('alice')
        mallory = self.hub.subscribe_scope('mallory')
        self.hub.publish('a', 'alice', 'state', {'status': 'running'})
        self.hub.publish('b', 'alice', 'submitted', identity={'meeting_id': 'm2'}, first=True)
        self.hub.publish('c', 'mallory', 'submitted', identity={'meeting_id': 'm1'}, first=True)
        self.assertEqual([e.job_id for e in drain(alice_m1)], ['a'])
        self.assertEqual([e.job_id for e in drain(alice_all)], ['a', 'b'])
        self.assertEqual([e.job_id for e in drain(mallory)], ['c'])

    def test_ordered_replay_and_no_replay_live_race(self):
        for value in range(3):
            self.hub.publish('j', 'alice', 'state' if value == 0 else 'stage', {'n': value}, first=value == 0)
        sub = self.hub.subscribe('j', 'alice', after_seq=1, epoch=self.hub.epoch)
        self.assertEqual(sub.replay_status, ev.REPLAY_OK)
        self.assertEqual([e.seq for e in sub.replay], [2, 3])
        self.hub.publish('j', 'alice', 'done', {'status': 'completed'})   # published right after subscribing
        live = drain(sub)
        self.assertEqual([e.seq for e in live], [4])                      # neither lost nor duplicated
        seen = [e.seq for e in sub.replay + live]
        self.assertEqual(seen, sorted(set(seen)))

    def test_cursor_statuses(self):
        self.hub.publish('j', 'alice', 'submitted', first=True)
        self.hub.publish('j', 'alice', 'state')
        epoch = self.hub.epoch
        cases = [(None, epoch, ev.REPLAY_NONE), (2, epoch, ev.REPLAY_OK), (0, epoch, ev.REPLAY_OK),
                 (9, epoch, ev.REPLAY_INVALID), (-1, epoch, ev.REPLAY_INVALID), ('x', epoch, ev.REPLAY_INVALID),
                 (1, 'old-epoch', ev.REPLAY_RESET)]
        for after, given, expected in cases:
            sub = self.hub.subscribe('j', 'alice', after_seq=after, epoch=given)
            self.assertEqual(sub.replay_status, expected, (after, given))
            sub.close()
        self.assertEqual(self.hub.subscribe('j', 'alice', after_seq=2, epoch=epoch).replay, [])

    def test_incomplete_history_is_unavailable_not_falsely_ok(self):
        # The stream was first seen mid-job (e.g. after a restart): seq 1 here is not the job's first event.
        self.hub.publish('j', 'alice', 'state', {'status': 'running'})
        sub = self.hub.subscribe('j', 'alice', after_seq=0)
        self.assertEqual((sub.replay_status, sub.replay), (ev.REPLAY_UNAVAILABLE, []))

    def test_bounded_history_expires_old_cursors(self):
        hub = EventHub(history=4)
        hub.publish('j', 'alice', 'submitted', first=True)
        for n in range(10):
            hub.publish('j', 'alice', 'stage', {'n': n})
        info = hub.stream_info('j')
        self.assertEqual((info['last_seq'], info['retained'], info['horizon']), (11, 4, 7))
        self.assertEqual(hub.subscribe('j', 'alice', after_seq=3, epoch=hub.epoch).replay_status, ev.REPLAY_EXPIRED)
        ok = hub.subscribe('j', 'alice', after_seq=7, epoch=hub.epoch)
        self.assertEqual([e.seq for e in ok.replay], [8, 9, 10, 11])

    def test_progress_coalesces_in_history_and_queue(self):
        self.hub.publish('j', 'alice', 'submitted', first=True)
        sub = self.hub.subscribe('j', 'alice')
        for value in range(50):
            self.hub.publish('j', 'alice', 'progress', {'value': value})
        self.assertEqual([e.payload['value'] for e in drain(sub)], [49])
        self.assertEqual([e.type for e in self.hub.history('j')], ['submitted', 'progress'])

    def test_slow_subscriber_overflows_explicitly_without_blocking(self):
        hub = EventHub(queue_size=3)
        hub.publish('j', 'alice', 'submitted', first=True)
        slow, fast = hub.subscribe('j', 'alice'), hub.subscribe('j', 'alice', maxsize=100)
        for n in range(10):
            self.assertIsNotNone(hub.publish('j', 'alice', 'stage', {'n': n}))   # producer never waits
        self.assertTrue(slow.overflowed)
        self.assertEqual(slow.get_nowait(), ('resync', 'overflow'))
        self.assertFalse(slow.overflowed)                    # cleared once the resync is handed out
        self.assertEqual(len(drain(fast)), 10)
        hub.publish('j', 'alice', 'done', {'status': 'completed'})
        self.assertEqual(hub.history('j')[-1].type, 'done')   # terminal state stays recoverable from history

    def test_oversized_payload_is_compacted_in_history(self):
        self.hub.publish('j', 'alice', 'submitted', first=True)
        sub = self.hub.subscribe('j', 'alice')
        self.hub.publish('j', 'alice', 'done', {'status': 'completed', 'result': 'x' * (ev.MAX_EVENT_BYTES + 1)})
        self.assertIn('result', drain(sub)[0].payload)          # live subscriber gets the full event
        kept = self.hub.history('j')[-1]
        self.assertTrue(kept.compact)
        self.assertNotIn('result', kept.payload)
        self.assertEqual(kept.payload['status'], 'completed')

    def test_terminal_dedupe_and_single_execution_event(self):
        self.hub.publish('j', 'alice', 'submitted', first=True)
        sub = self.hub.subscribe('j', 'alice')
        self.hub.publish('j', 'alice', 'error', {'status': 'cancelled'})
        self.assertIsNone(self.hub.publish('j', 'alice', 'progress', {'value': 90}))   # stale progress
        self.assertIsNone(self.hub.publish('j', 'alice', 'done', {'status': 'completed'}))   # stale result
        self.assertIsNone(self.hub.publish('j', 'alice', 'error', {'status': 'cancelled'}))  # repeated terminal
        self.assertIsNotNone(self.hub.publish('j', 'alice', 'execution', {'execution': 'stopped'}))
        self.assertIsNone(self.hub.publish('j', 'alice', 'execution', {'execution': 'stopped'}))
        self.assertEqual([e.type for e in drain(sub)], ['error', 'execution'])

    def test_subscriber_limits_and_cleanup(self):
        hub = EventHub(max_subscribers=3, per_stream=2)
        hub.publish('j', 'alice', 'submitted', first=True)
        a, b = hub.subscribe('j', 'alice'), hub.subscribe('j', 'alice')
        with self.assertRaises(SubscriptionLimit):
            hub.subscribe('j', 'alice')
        hub.subscribe_scope('alice')
        with self.assertRaises(SubscriptionLimit):
            hub.subscribe('k', 'alice')
        a.close()
        a.close()   # idempotent
        self.assertEqual(hub.subscriber_count(), 2)
        hub.drop_stream('j')
        self.assertTrue(b.closed)
        self.assertIsNone(asyncio.run(b.get(timeout=1)))

    def test_prune_closes_idle_subscribers_and_expired_streams(self):
        self.hub.publish('done', 'alice', 'submitted', first=True)
        self.hub.publish('done', 'alice', 'done', {'status': 'completed'})
        self.hub.publish('live', 'alice', 'submitted', first=True)
        idle = self.hub.subscribe('live', 'alice')
        later = idle.last_read + ev.SUBSCRIBER_IDLE_SEC + ev.STREAM_TTL_SEC + 1
        self.hub.prune(now=later)
        self.assertTrue(idle.closed)
        self.assertIsNone(self.hub.stream_info('done'))      # terminal and expired
        self.assertIsNotNone(self.hub.stream_info('live'))   # non-terminal streams are kept
        self.assertEqual(self.hub.subscriber_count(), 0)

    def test_stream_count_is_bounded(self):
        hub = EventHub(max_streams=3)
        for n in range(6):
            hub.publish(f'j{n}', 'alice', 'submitted', first=True)
            hub.publish(f'j{n}', 'alice', 'done')
        self.assertEqual(len(hub.streams), 3)
        self.assertEqual(list(hub.streams), ['j3', 'j4', 'j5'])

    def test_restart_gives_a_new_epoch(self):
        old = self.hub.epoch
        fresh = EventHub()
        self.assertNotEqual(old, fresh.epoch)
        fresh.publish('j', 'alice', 'state')
        self.assertEqual(fresh.subscribe('j', 'alice', after_seq=1, epoch=old).replay_status, ev.REPLAY_RESET)


class ServiceEventTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.adapter = Adapter()
        self.service = InferenceService(configuration(Path(self.temp.name)), self.adapter, self.adapter)
        await self.service.start()

    async def asyncTearDown(self):
        await self.service.stop()
        self.temp.cleanup()

    def submit(self, name, mode='ok', owner='a', **identity):
        return self.service.submit_job(owner, 'llm', {'name': name, 'mode': mode}, **identity)['job_id']

    def types(self, job_id):
        return [e.type for e in self.service.events.history(job_id)]

    async def test_lifecycle_runs_without_subscribers(self):
        job = self.submit('solo', meeting_id='m1', session_id='s1')
        await until(lambda: self.service.store.get(job, 'a')['status'] == 'completed')
        history = self.service.events.history(job)
        types = [e.type for e in history]
        # T11: indeterminate `progress` events (preparing/processing) precede done for non-progress providers.
        self.assertEqual([t for t in types if t != 'progress'], ['submitted', 'status', 'done'])
        self.assertIn('progress', types)
        self.assertLess(types.index('progress'), types.index('done'))
        seqs = [e.seq for e in history]     # coalesced progress leaves gaps; order stays strictly increasing
        self.assertEqual(seqs, sorted(set(seqs)))
        self.assertEqual(seqs[0], 1)
        self.assertEqual(history[0].identity.get('meeting_id'), 'm1')
        self.assertEqual(history[-1].payload['result'], {'name': 'solo'})

    async def test_cancel_running_job_keeps_logical_and_execution_events_distinct(self):
        job = self.submit('run', 'block')
        await until(lambda: 'run' in self.adapter.started)
        sub = self.service.events.subscribe(job, 'a', after_seq=0, epoch=self.service.events.epoch)
        await self.service.cancel_job('a', job, wait=2)
        events = sub.replay + drain(sub)
        terminal = [e for e in events if e.type in ev.TERMINAL_TYPES]
        self.assertEqual(len(terminal), 1)
        self.assertEqual((terminal[0].payload['status'], terminal[0].payload['reason']), ('cancelled', 'cancelled'))
        execution = [e for e in events if e.type == 'execution']
        self.assertEqual([(e.payload['execution'], e.payload['confirmed']) for e in execution], [('stopped', True)])
        self.assertLess(terminal[0].seq, execution[0].seq)

    async def test_late_progress_after_cancel_is_rejected(self):
        job = self.submit('run', 'shielded')
        await until(lambda: 'run' in self.adapter.started)
        await self.service.cancel_job('a', job, wait=.1)
        before = self.service.events.last_seq(job)
        progress = self.adapter.on_progress.get('run')
        if progress:
            progress({'value': 99})
        self.assertEqual(self.service.events.last_seq(job), before)
        self.adapter.release.set()
        await until(lambda: job not in self.service.running)
        types = self.types(job)
        self.assertEqual(types.count('error'), 1)
        self.assertNotIn('done', types)
        self.assertEqual(types.count('execution'), 1)

    async def test_queued_cancel_and_supersede_events(self):
        blocker = self.submit('blocker', 'block')
        try:
            await until(lambda: 'blocker' in self.adapter.started)
            queued = self.submit('queued')
            await self.service.cancel_job('a', queued)
            self.assertEqual(self.types(queued), ['submitted', 'error', 'execution'])
            self.assertEqual(self.service.events.history(queued)[-1].payload['execution'], 'not_started')
            old = self.submit('old', meeting_id='m', workflow_id='w', stage='notes')
            new = self.submit('new', meeting_id='m', workflow_id='w', stage='notes', attempt=1)
            superseded = self.service.events.history(old)
            self.assertEqual([e.type for e in superseded], ['submitted', 'error', 'execution'])
            self.assertEqual((superseded[1].payload['reason'], superseded[1].payload['superseded_by']),
                             ('superseded', new))
        finally:
            await self.service.cancel_job('a', blocker, wait=2)

    async def test_retention_cleanup_drops_stream(self):
        job = self.submit('solo')
        await until(lambda: self.service.store.get(job, 'a')['status'] == 'completed')
        sub = self.service.events.subscribe(job, 'a')
        self.service.store.delete(job)            # what the retention loop does for an expired row
        self.service.events.drop_stream(job)
        self.assertTrue(sub.closed)
        self.assertIsNone(self.service.events.stream_info(job))


class SocketTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = configuration(Path(self.temp.name))
        self.open_client()

    def open_client(self):
        self.client = TestClient(create_app(self.settings, FixtureEngine(self.settings), FixtureLLM()))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def submit(self):
        return self.client.post('/v1/transcriptions', content=b'audio', headers=HEADERS).json()['job_id']

    def collect(self, job_id, query=''):
        messages = []
        with self.client.websocket_connect(f'/v1/jobs/{job_id}/events{query}', headers=HEADERS) as ws:
            while True:
                message = ws.receive_json()
                messages.append(message)
                if message['type'] in ('done', 'error'):
                    return messages

    def test_events_carry_seq_and_epoch_and_stay_compatible(self):
        job_id = self.submit()
        messages = self.collect(job_id)
        self.assertEqual(messages[-1]['type'], 'done')
        self.assertEqual(messages[-1]['result']['bytes'], 5)   # legacy fields unchanged
        seqs = [m['seq'] for m in messages if m['type'] != 'heartbeat']
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len({m['epoch'] for m in messages if 'epoch' in m}), 1)

    def test_after_seq_replays_only_newer_events(self):
        job_id = self.submit()
        completed(self.client, job_id)
        full = self.collect(job_id, '?after_seq=0&epoch=' + self.client.app.state.service.events.epoch)
        epoch = full[-1]['epoch']
        self.assertEqual(full[0]['seq'], 1)
        self.assertEqual(full[0]['type'], 'submitted')
        last = full[-1]['seq']
        tail = self.collect(job_id, f'?after_seq={last - 1}&epoch={epoch}')
        self.assertEqual([m['seq'] for m in tail], [last])
        again = self.collect(job_id, f'?after_seq={last}&epoch={epoch}')
        self.assertEqual(again[-1]['type'], 'done')   # terminal state is always recoverable
        self.assertEqual(again[-1]['seq'], last)       # ... and duplicate-safe (seq <= the client's cursor)

    def test_bad_cursor_gets_resync_and_snapshot(self):
        job_id = self.submit()
        completed(self.client, job_id)
        for query, reason in [('?after_seq=999', 'invalid'), ('?after_seq=abc', 'invalid'),
                              ('?after_seq=1&epoch=stale', 'reset')]:
            messages = self.collect(job_id, query)
            self.assertEqual((messages[0]['type'], messages[0]['reason']), ('resync', reason), query)
            self.assertEqual(messages[-1]['type'], 'done')
            self.assertEqual(messages[-1]['result']['bytes'], 5)

    def test_restart_resyncs_from_durable_snapshot(self):
        job_id = self.submit()
        completed(self.client, job_id)
        epoch = self.collect(job_id)[-1]['epoch']
        self.client.__exit__(None, None, None)
        self.open_client()
        for query, reason in [(f'?after_seq=1&epoch={epoch}', 'reset'), ('?after_seq=1', 'unavailable')]:
            messages = self.collect(job_id, query)
            self.assertEqual((messages[0]['type'], messages[0]['reason']), ('resync', reason), query)
            self.assertEqual((messages[-1]['type'], messages[-1]['status']), ('done', 'completed'))
        plain = self.collect(job_id)
        self.assertEqual((len(plain), plain[0]['type']), (1, 'done'))   # legacy reconnect unchanged

    def test_owner_isolation_on_socket(self):
        job_id = self.submit()
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(f'/v1/jobs/{job_id}/events?after_seq=0',
                                               headers={**HEADERS, 'X-User-ID': 'other'}):
                pass


if __name__ == '__main__':
    unittest.main()
