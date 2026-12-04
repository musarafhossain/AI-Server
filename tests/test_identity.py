"""T02: job identity, idempotency, attempts, priority and fairness through the service and the HTTP API."""
import asyncio
import concurrent.futures
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server.api import create_app
from server.jobs import (CapacityError, IdempotencyConflictError, InferenceService, JobStore,
                         StaleAttemptError)
from server.jobs import policy
from test_server import HEADERS, FixtureEngine, configuration, completed

NOTES = {'transcript': 'hello there', 'language': 'en'}
CHAT = {'messages': [{'role': 'user', 'content': 'hi'}]}


class CountingLLM:
    """Counts calls; notes block until released so jobs can be held running or queued."""
    def __init__(self):
        self.calls = 0
        self.release = None

    async def chat(self, payload):
        self.calls += 1
        return {'message': {'role': 'assistant', 'content': 'ok'}}

    async def notes(self, payload):
        self.calls += 1
        if self.release is None:
            self.release = asyncio.Event()
        await self.release.wait()
        return {'markdown': '# Notes', 'summary': payload['language']}


class StoreHashTests(unittest.TestCase):
    """The small store change: a stored request fingerprint and a stale check on an idempotent match."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = JobStore(Path(self.temp.name) / 'q.db', queue_limit=100, per_user_limit=100)

    def tearDown(self):
        self.temp.cleanup()

    def test_same_hash_is_duplicate_different_hash_conflicts(self):
        first = self.store.submit_job('a', 'llm', {}, idempotency_key='k', request_hash='h1')
        again = self.store.submit_job('a', 'llm', {}, idempotency_key='k', request_hash='h1')
        self.assertTrue(again['duplicate'])
        self.assertEqual(again['job_id'], first['job_id'])
        with self.assertRaises(IdempotencyConflictError) as caught:
            self.store.submit_job('a', 'llm', {}, idempotency_key='k', request_hash='h2')
        self.assertEqual(caught.exception.job_id, first['job_id'])
        self.assertEqual(self.store.counts(), {'queued': 1})

    def test_conflict_is_scoped_to_owner(self):
        self.store.submit_job('a', 'llm', {}, idempotency_key='k', request_hash='h1')
        other = self.store.submit_job('b', 'llm', {}, idempotency_key='k', request_hash='h2')
        self.assertFalse(other['duplicate'])

    def test_request_hash_is_persisted(self):
        job = self.store.submit_job('a', 'llm', {}, idempotency_key='k', request_hash='h1')
        self.assertEqual(self.store.get(job['job_id'])['request_hash'], 'h1')

    def test_retry_of_superseded_attempt_key_is_stale(self):
        """Idempotency must not let an old attempt's retry through once a newer attempt exists."""
        scope = dict(meeting_id='m', stage='final')
        self.store.submit_job('a', 'transcription', {}, attempt=1, idempotency_key='k1', **scope)
        self.store.submit_job('a', 'transcription', {}, attempt=2, idempotency_key='k2', **scope)
        with self.assertRaises(StaleAttemptError) as caught:
            self.store.submit_job('a', 'transcription', {}, attempt=1, idempotency_key='k1', **scope)
        self.assertEqual(caught.exception.current_attempt, 2)


class PolicyTests(unittest.TestCase):
    def test_default_order(self):
        p = policy.DEFAULT_PRIORITIES
        self.assertLess(p['live'], p['transcription'])
        self.assertLess(p['transcription'], p['diarization'])
        self.assertLess(p['diarization'], p['llm'])
        self.assertLess(p['diarization'], p['notes'])

    def test_overrides_and_unknown_kind(self):
        self.assertEqual(policy.priority_for('notes', {'notes': 5}), 5)
        self.assertEqual(policy.priority_for('live', {'notes': 5}), policy.DEFAULT_PRIORITIES['live'])
        self.assertEqual(policy.priority_for('mystery'), policy.FALLBACK_PRIORITY)

    def test_request_hash_covers_payload_identity_and_input(self):
        base = policy.request_hash('llm', {'a': 1}, {'meeting_id': 'm'})
        self.assertEqual(base, policy.request_hash('llm', {'a': 1}, {'meeting_id': 'm', 'attempt': None}))
        self.assertNotEqual(base, policy.request_hash('llm', {'a': 2}, {'meeting_id': 'm'}))
        self.assertNotEqual(base, policy.request_hash('llm', {'a': 1}, {'meeting_id': 'n'}))
        self.assertNotEqual(base, policy.request_hash('notes', {'a': 1}, {'meeting_id': 'm'}))
        self.assertNotEqual(base, policy.request_hash('llm', {'a': 1}, {'meeting_id': 'm'}, 'digest'))


class ServiceTests(unittest.TestCase):
    """InferenceService.submit_job without workers: nothing is claimed, so the queue can be inspected."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = configuration(Path(self.temp.name), queue_limit=3, per_user_limit=2)
        self.service = InferenceService(self.settings, None, None)

    def tearDown(self):
        self.temp.cleanup()

    def test_legacy_submit_gets_policy_priority_and_owner_fair_key(self):
        job_id = self.service.submit('alice', 'notes', NOTES)
        job = self.service.store.get(job_id)
        self.assertEqual(job['priority'], policy.DEFAULT_PRIORITIES['notes'])
        self.assertEqual(job['fair_key'], 'alice')
        self.assertIsNone(job['meeting_id'])
        self.assertEqual(job['attempt'], 0)

    def test_metadata_persisted(self):
        result = self.service.submit_job('alice', 'transcription', {'diarize': True}, meeting_id='m1',
                                         session_id='s1', workflow_id='w1', stage='final', attempt=3,
                                         idempotency_key='key-1', input_digest='abc')
        job = self.service.store.get(result['job_id'])
        for field, value in (('owner', 'alice'), ('meeting_id', 'm1'), ('session_id', 's1'),
                             ('workflow_id', 'w1'), ('stage', 'final'), ('attempt', 3),
                             ('idempotency_key', 'key-1'), ('fair_key', 'alice'),
                             ('priority', policy.DEFAULT_PRIORITIES['transcription'])):
            self.assertEqual(job[field], value, field)
        self.assertTrue(job['request_hash'])

    def test_configured_priority_override(self):
        settings = configuration(Path(self.temp.name) / 'o', job_priorities={'notes': 1})
        service = InferenceService(settings, None, None)
        job_id = service.submit('alice', 'notes', NOTES)
        self.assertEqual(service.store.get(job_id)['priority'], 1)

    def test_claim_order_follows_policy(self):
        notes = self.service.submit('alice', 'notes', NOTES)
        chat = self.service.submit('bob', 'llm', CHAT)
        self.assertEqual(self.service.store.claim(('llm', 'notes'))['id'], chat)
        self.assertEqual(self.service.store.claim(('llm', 'notes'))['id'], notes)

    def test_duplicate_and_conflict(self):
        first = self.service.submit_job('alice', 'notes', NOTES, idempotency_key='k')
        again = self.service.submit_job('alice', 'notes', dict(NOTES), idempotency_key='k')
        self.assertEqual((again['job_id'], again['duplicate']), (first['job_id'], True))
        with self.assertRaises(IdempotencyConflictError):
            self.service.submit_job('alice', 'notes', {**NOTES, 'language': 'bn'}, idempotency_key='k')
        with self.assertRaises(IdempotencyConflictError):
            self.service.submit_job('alice', 'notes', NOTES, idempotency_key='k', meeting_id='other')
        with self.assertRaises(IdempotencyConflictError):
            self.service.submit_job('alice', 'transcription', {}, idempotency_key='k', input_digest='x')
        self.assertEqual(self.service.store.counts(), {'queued': 1})

    def test_concurrent_duplicates_create_one_job(self):
        def send(_):
            return self.service.submit_job('alice', 'notes', NOTES, idempotency_key='race')
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(send, range(8)))
        self.assertEqual(len({r['job_id'] for r in results}), 1)
        self.assertEqual(sum(not r['duplicate'] for r in results), 1)
        self.assertEqual(self.service.store.counts(), {'queued': 1})

    def test_attempts_same_stale_and_supersede(self):
        scope = dict(meeting_id='m', stage='final')
        one = self.service.submit_job('alice', 'transcription', {}, attempt=1, **scope)
        same = self.service.submit_job('alice', 'transcription', {}, attempt=1, **scope)
        self.assertEqual((same['job_id'], same['duplicate']), (one['job_id'], True))
        two = self.service.submit_job('alice', 'transcription', {}, attempt=2, **scope)
        self.assertEqual(two['superseded'], [one['job_id']])
        old = self.service.store.get(one['job_id'])
        self.assertEqual((old['status'], old['error']), ('cancelled', 'Superseded by a newer attempt'))
        with self.assertRaises(StaleAttemptError):
            self.service.submit_job('alice', 'transcription', {}, attempt=1, **scope)

    def test_supersede_publishes_cancelled_snapshot(self):
        scope = dict(meeting_id='m', stage='final')
        one = self.service.submit_job('alice', 'transcription', {}, attempt=1, **scope)
        subscription = self.service.events.subscribe(one['job_id'], 'alice')
        two = self.service.submit_job('alice', 'transcription', {}, attempt=2, **scope)
        event = subscription.get_nowait()
        self.assertEqual((event.type, event.payload['status']), ('error', 'cancelled'))
        self.assertEqual((event.payload['reason'], event.payload['superseded_by']), ('superseded', two['job_id']))

    def test_attempt_isolation_by_owner_meeting_and_stage(self):
        self.service = InferenceService(configuration(Path(self.temp.name) / 'i'), None, None)
        self.service.submit_job('alice', 'transcription', {}, meeting_id='m', stage='final', attempt=5)
        for owner, meeting, stage in (('bob', 'm', 'final'), ('alice', 'n', 'final'), ('alice', 'm', 'notes')):
            result = self.service.submit_job(owner, 'transcription', {}, meeting_id=meeting, stage=stage, attempt=1)
            self.assertFalse(result['duplicate'])
            self.assertEqual(result['superseded'], [])

    def test_admission_limits_and_rollback(self):
        self.service.submit('alice', 'notes', NOTES)
        self.service.submit('alice', 'notes', NOTES)
        with self.assertRaises(CapacityError):
            self.service.submit_job('alice', 'notes', NOTES, idempotency_key='late')
        # The rejected request left nothing behind, so the same key is free once capacity returns.
        self.assertEqual(self.service.store.counts(), {'queued': 2})
        self.service.submit('bob', 'notes', NOTES)
        with self.assertRaises(CapacityError):
            self.service.submit('carol', 'notes', NOTES)  # global queue_limit=3
        self.assertEqual(self.service.store.counts(), {'queued': 3})

    def test_duplicate_admitted_when_queue_full(self):
        first = self.service.submit_job('alice', 'notes', NOTES, idempotency_key='k')
        self.service.submit('alice', 'notes', NOTES)
        again = self.service.submit_job('alice', 'notes', NOTES, idempotency_key='k')
        self.assertEqual(again['job_id'], first['job_id'])


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = configuration(Path(self.temp.name), max_upload_bytes=1024, per_user_limit=3)
        self.llm = CountingLLM()
        self.client = TestClient(create_app(self.settings, FixtureEngine(self.settings), self.llm))
        self.client.__enter__()
        self.service = self.client.app.state.service

    def tearDown(self):
        if self.llm.release is not None:
            self.client.portal.call(self.llm.release.set)
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def post(self, path, query='', headers=None, **kwargs):
        return self.client.post(path + query, headers={**HEADERS, **(headers or {})}, **kwargs)

    def folders(self):
        return sorted(p.name for p in (self.settings.data_dir / 'jobs').iterdir()) \
            if (self.settings.data_dir / 'jobs').exists() else []

    def test_legacy_requests_unchanged(self):
        response = self.post('/v1/transcriptions', content=b'audio')
        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertEqual((body['status'], body['duplicate'], body['superseded']), ('queued', False, []))
        self.assertEqual(completed(self.client, body['job_id'])['status'], 'completed')
        self.assertEqual(self.post('/v1/llm/chat', json=CHAT).status_code, 202)

    def test_transcription_identity_persisted_and_owner_from_auth(self):
        query = '?meeting_id=m1&session_id=s1&workflow_id=w1&stage=final&attempt=2&idempotency_key=up-1'
        body = self.post('/v1/transcriptions', query, content=b'audio').json()
        job = self.service.store.get(body['job_id'])
        self.assertEqual((job['owner'], job['meeting_id'], job['stage'], job['attempt'], job['fair_key']),
                         ('user-a', 'm1', 'final', 2, 'user-a'))
        self.assertEqual(job['priority'], policy.DEFAULT_PRIORITIES['transcription'])

    def test_duplicate_upload_returns_existing_job_and_drops_new_audio(self):
        first = self.post('/v1/transcriptions', '?idempotency_key=up-1', content=b'audio').json()
        completed(self.client, first['job_id'])
        again = self.post('/v1/transcriptions', headers={'Idempotency-Key': 'up-1'}, content=b'audio').json()
        self.assertEqual((again['job_id'], again['duplicate'], again['status']),
                         (first['job_id'], True, 'completed'))
        self.assertEqual(self.folders(), [first['job_id']])
        self.assertEqual(self.service.store.counts(), {'completed': 1})

    def test_reused_key_with_other_audio_conflicts(self):
        first = self.post('/v1/transcriptions', '?idempotency_key=up-1', content=b'audio').json()
        response = self.post('/v1/transcriptions', '?idempotency_key=up-1', content=b'other audio')
        self.assertEqual(response.status_code, 409)
        detail = response.json()['detail']
        self.assertEqual((detail['error'], detail['job_id']), ('idempotency_conflict', first['job_id']))
        self.assertEqual(self.folders(), [first['job_id']])

    def test_notes_duplicate_does_not_execute_twice(self):
        first = self.post('/v1/llm/notes', '?idempotency_key=n-1', json=NOTES).json()
        for _ in range(3):
            again = self.post('/v1/llm/notes', '?idempotency_key=n-1', json=NOTES).json()
            self.assertEqual(again['job_id'], first['job_id'])
        self.assertEqual(self.post('/v1/llm/notes', '?idempotency_key=n-1',
                                   json={**NOTES, 'language': 'bn'}).status_code, 409)
        for _ in range(100):
            if self.llm.calls:
                break
            time.sleep(.02)
        self.client.portal.call(self.llm.release.set)
        self.assertEqual(completed(self.client, first['job_id'])['status'], 'completed')
        self.assertEqual(self.llm.calls, 1)

    def test_stale_attempt_returns_409(self):
        scope = '?meeting_id=m1&stage=notes&attempt='
        first = self.post('/v1/llm/notes', scope + '1', json=NOTES).json()
        second = self.post('/v1/llm/notes', scope + '2', json=NOTES).json()
        self.assertEqual(second['superseded'], [first['job_id']])
        self.assertEqual(self.service.store.get(first['job_id'])['status'], 'cancelled')
        response = self.post('/v1/llm/notes', scope + '1', json=NOTES)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()['detail'], {'error': 'stale_attempt', 'current_attempt': 2,
                                                     'message': 'A newer attempt (2) exists for this meeting stage'})
        upload = self.post('/v1/transcriptions', '?meeting_id=m1&stage=final&attempt=3', content=b'audio')
        self.post('/v1/transcriptions', '?meeting_id=m1&stage=final&attempt=4', content=b'audio')
        stale = self.post('/v1/transcriptions', '?meeting_id=m1&stage=final&attempt=3', content=b'audio')
        self.assertEqual(stale.status_code, 409)
        self.assertNotIn(stale.json()['detail'].get('job_id'), self.folders())
        self.assertIn(upload.json()['job_id'], self.folders())

    def test_attempt_isolated_per_authenticated_owner(self):
        scope = '?meeting_id=m1&stage=notes&attempt='
        self.post('/v1/llm/notes', scope + '5', json=NOTES)
        other = self.post('/v1/llm/notes', scope + '1', headers={'X-User-ID': 'user-b'}, json=NOTES)
        self.assertEqual(other.status_code, 202)
        self.assertEqual(self.service.store.get(other.json()['job_id'])['fair_key'], 'user-b')

    def test_identity_validation(self):
        for query in ('?attempt=-1', '?attempt=1', '?attempt=1&meeting_id=m', '?attempt=x',
                      '?attempt=1000001&meeting_id=m&stage=s', '?meeting_id=bad%20id', '?stage=' + 'x' * 129,
                      '?idempotency_key=a/b'):
            self.assertEqual(self.post('/v1/llm/chat', query, json=CHAT).status_code, 422, query)
        mismatch = self.post('/v1/llm/chat', '?idempotency_key=a', headers={'Idempotency-Key': 'b'}, json=CHAT)
        self.assertEqual(mismatch.status_code, 422)
        self.assertEqual(self.post('/v1/transcriptions', '?attempt=1', content=b'audio').status_code, 422)
        self.assertEqual(self.folders(), [])
        self.assertEqual(self.service.store.counts(), {})

    def test_no_client_priority(self):
        body = self.post('/v1/llm/chat', '?priority=0&fair_key=everyone', json=CHAT).json()
        job = self.service.store.get(body['job_id'])
        self.assertEqual((job['priority'], job['fair_key']), (policy.DEFAULT_PRIORITIES['llm'], 'user-a'))

    def test_capacity_rejection_cleans_upload_and_keeps_key_free(self):
        notes = {self.post('/v1/llm/notes', json=NOTES).json()['job_id'] for _ in range(3)}
        rejected = self.post('/v1/transcriptions', '?idempotency_key=up-9', content=b'audio')
        self.assertEqual(rejected.status_code, 429)
        # Workers make folders for claimed jobs; only the rejected upload's folder must be gone.
        self.assertLessEqual(set(self.folders()), notes)
        self.assertEqual(len(self.service.store.list_jobs('user-a')), 3)


if __name__ == '__main__':
    unittest.main()
