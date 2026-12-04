"""T01: focused unit tests for the SQLite JobStore (identity, attempts, scheduling, listing, cancel).

Each test gets its own temporary database; nothing touches runtime/ or real models.
"""
import tempfile
import unittest
from pathlib import Path

from server.jobs import CapacityError, JobStore
from server.jobs.store import StaleAttemptError


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.store = self.make_store()

    def make_store(self, **kwargs):
        return JobStore(Path(self._temp.name) / 'jobs.db', **kwargs)

    def total(self):
        return sum(self.store.counts().values())


class IdempotencyTests(StoreTestCase):
    def test_same_key_returns_existing_job_without_duplicate(self):
        first = self.store.submit_job('alice', 'transcribe', {'n': 1}, idempotency_key='k1')
        second = self.store.submit_job('alice', 'transcribe', {'n': 2}, idempotency_key='k1')
        self.assertFalse(first['duplicate'])
        self.assertTrue(second['duplicate'])
        self.assertEqual(second['job_id'], first['job_id'])
        self.assertEqual(second['status'], 'queued')
        self.assertEqual(self.total(), 1)
        # The original payload is kept; the second request's payload is ignored.
        self.assertEqual(self.store.get(first['job_id'])['payload'], {'n': 1})

    def test_same_key_returns_finished_job_with_its_status(self):
        first = self.store.submit_job('alice', 'transcribe', {}, idempotency_key='k1')
        self.store.claim()
        self.assertTrue(self.store.finish(first['job_id'], 'completed', result={'ok': True}))
        again = self.store.submit_job('alice', 'transcribe', {}, idempotency_key='k1')
        self.assertEqual((again['job_id'], again['status'], again['duplicate']),
                         (first['job_id'], 'completed', True))
        self.assertEqual(self.total(), 1)

    def test_key_is_scoped_per_owner(self):
        a = self.store.submit_job('alice', 'transcribe', {}, idempotency_key='shared')
        b = self.store.submit_job('bob', 'transcribe', {}, idempotency_key='shared')
        self.assertFalse(b['duplicate'])
        self.assertNotEqual(a['job_id'], b['job_id'])
        self.assertEqual(self.total(), 2)

    def test_duplicate_is_returned_even_when_queue_is_full(self):
        store = self.make_store(queue_limit=1, per_user_limit=1)
        first = store.submit_job('alice', 'transcribe', {}, idempotency_key='k1')
        with self.assertRaises(CapacityError):
            store.submit_job('alice', 'transcribe', {}, idempotency_key='k2')
        again = store.submit_job('alice', 'transcribe', {}, idempotency_key='k1')
        self.assertEqual(again['job_id'], first['job_id'])
        self.assertTrue(again['duplicate'])

    def test_no_key_creates_independent_jobs(self):
        self.store.submit_job('alice', 'transcribe', {})
        self.store.submit_job('alice', 'transcribe', {})
        self.assertEqual(self.total(), 2)


class AttemptTests(StoreTestCase):
    def submit(self, attempt, owner='alice', meeting='m1', stage='notes', **kwargs):
        return self.store.submit_job(owner, 'llm', {'attempt': attempt}, meeting_id=meeting, stage=stage,
                                     attempt=attempt, **kwargs)

    def test_older_attempt_rejected_after_newer_exists(self):
        self.submit(2)
        with self.assertRaises(StaleAttemptError) as caught:
            self.submit(1)
        self.assertEqual(caught.exception.current_attempt, 2)
        self.assertEqual(self.total(), 1)

    def test_older_attempt_rejected_even_when_newer_is_finished(self):
        newer = self.submit(3)
        self.store.claim()
        self.store.finish(newer['job_id'], 'failed', error='boom')
        with self.assertRaises(StaleAttemptError):
            self.submit(2)

    def test_same_attempt_duplicate_returns_active_job(self):
        first = self.submit(1)
        second = self.submit(1)
        self.assertTrue(second['duplicate'])
        self.assertEqual(second['job_id'], first['job_id'])
        self.store.claim()
        third = self.submit(1)
        self.assertEqual((third['job_id'], third['status']), (first['job_id'], 'running'))
        self.assertEqual(self.total(), 1)

    def test_same_attempt_duplicate_returns_completed_job(self):
        first = self.submit(1)
        self.store.claim()
        self.store.finish(first['job_id'], 'completed', result={'notes': 'x'})
        again = self.submit(1)
        self.assertEqual((again['job_id'], again['status'], again['duplicate']),
                         (first['job_id'], 'completed', True))
        self.assertEqual(self.total(), 1)

    def test_same_attempt_after_failure_creates_a_new_job(self):
        # Documented behaviour: only queued/running/completed count as duplicates, so a failed or
        # cancelled attempt can be re-submitted under the same attempt number.
        first = self.submit(1)
        self.store.claim()
        self.store.finish(first['job_id'], 'failed', error='boom')
        again = self.submit(1)
        self.assertFalse(again['duplicate'])
        self.assertNotEqual(again['job_id'], first['job_id'])

    def test_newer_attempt_supersedes_older_active_attempts_only(self):
        queued_old = self.submit(0)
        running_old = self.submit(1)          # supersedes attempt 0
        self.assertEqual(running_old['superseded'], [queued_old['job_id']])
        self.store.claim()                    # attempt 1 now running
        other_stage = self.submit(0, stage='transcribe')
        other_meeting = self.submit(0, meeting='m2')
        other_owner = self.submit(0, owner='bob')
        unscoped = self.store.submit_job('alice', 'llm', {})

        newest = self.submit(2)
        self.assertFalse(newest['duplicate'])
        self.assertEqual(newest['superseded'], [running_old['job_id']])

        old = self.store.get(running_old['job_id'])
        self.assertEqual((old['status'], old['error']), ('cancelled', 'Superseded by a newer attempt'))
        self.assertEqual(self.store.get(queued_old['job_id'])['status'], 'cancelled')
        for job in (other_stage, other_meeting, other_owner, unscoped):
            self.assertEqual(self.store.get(job['job_id'])['status'], 'queued')
        self.assertEqual(self.store.get(newest['job_id'])['status'], 'queued')

    def test_superseded_completed_job_is_not_cancelled(self):
        done = self.submit(1)
        self.store.claim()
        self.store.finish(done['job_id'], 'completed', result={'v': 1})
        newer = self.submit(2)
        self.assertEqual(newer['superseded'], [])
        self.assertEqual(self.store.get(done['job_id'])['status'], 'completed')

    def test_supersede_rolls_back_when_admission_fails(self):
        old = self.submit(0)
        self.store.submit_job('bob', 'llm', {})
        self.store.submit_job('bob', 'llm', {})
        # Reopen the same database with a lower limit, so even after cancelling attempt 0 the queue is full.
        tight = self.make_store(queue_limit=2)
        with self.assertRaises(CapacityError):
            tight.submit_job('alice', 'llm', {}, meeting_id='m1', stage='notes', attempt=1)
        # The transaction rolled back: attempt 0 is still queued and no attempt 1 exists.
        self.assertEqual(self.store.get(old['job_id'])['status'], 'queued')
        self.assertEqual(self.total(), 3)

    def test_stale_completion_cannot_overwrite_newer_result(self):
        old = self.submit(1)
        claimed = self.store.claim()
        self.assertEqual(claimed['id'], old['job_id'])
        new = self.submit(2)                 # old (running) is superseded
        self.store.claim()
        self.assertTrue(self.store.finish(new['job_id'], 'completed', result={'notes': 'new'}))

        self.assertFalse(self.store.finish(old['job_id'], 'completed', result={'notes': 'old'}))
        self.assertFalse(self.store.finish(new['job_id'], 'completed', result={'notes': 'late'}))
        stale = self.store.get(old['job_id'])
        self.assertEqual((stale['status'], stale['result']), ('cancelled', None))
        self.assertEqual(self.store.get(new['job_id'])['result'], {'notes': 'new'})

    def test_idempotency_key_wins_over_attempt_checks(self):
        first = self.submit(2, idempotency_key='retry-1')
        again = self.submit(1, idempotency_key='retry-1')   # would be stale without the key
        self.assertTrue(again['duplicate'])
        self.assertEqual(again['job_id'], first['job_id'])


class SchedulingTests(StoreTestCase):
    def claim_ids(self, n):
        return [self.store.claim()['id'] for _ in range(n)]

    def test_lower_priority_number_is_claimed_first(self):
        low = self.store.submit_job('u', 'transcribe', {}, priority=90)['job_id']
        default = self.store.submit_job('u', 'transcribe', {})['job_id']
        urgent = self.store.submit_job('u', 'transcribe', {}, priority=10)['job_id']
        self.assertEqual(self.claim_ids(3), [urgent, default, low])
        self.assertIsNone(self.store.claim())

    def test_priority_beats_fairness(self):
        busy = self.store.submit_job('a', 'transcribe', {}, fair_key='a')['job_id']
        self.store.claim()
        a_urgent = self.store.submit_job('a', 'transcribe', {}, priority=10, fair_key='a')['job_id']
        self.store.submit_job('b', 'transcribe', {}, fair_key='b')
        self.assertNotEqual(busy, a_urgent)
        self.assertEqual(self.store.claim()['id'], a_urgent)

    def test_fair_key_with_fewest_running_jobs_goes_first(self):
        a1 = self.store.submit_job('a', 'transcribe', {}, fair_key='a')['job_id']
        a2 = self.store.submit_job('a', 'transcribe', {}, fair_key='a')['job_id']
        a3 = self.store.submit_job('a', 'transcribe', {}, fair_key='a')['job_id']
        b1 = self.store.submit_job('b', 'transcribe', {}, fair_key='b')['job_id']
        b2 = self.store.submit_job('b', 'transcribe', {}, fair_key='b')['job_id']
        # Jobs stay running, so each claim prefers the key with fewer running jobs.
        self.assertEqual(self.claim_ids(5), [a1, b1, a2, b2, a3])

    def test_fifo_when_priority_and_fairness_are_equal(self):
        ids = [self.store.submit_job(f'user{i % 3}', 'transcribe', {})['job_id'] for i in range(6)]
        self.assertEqual(self.claim_ids(6), ids)

    def test_fifo_with_equal_fair_load(self):
        a1 = self.store.submit_job('a', 'transcribe', {}, fair_key='a')['job_id']
        b1 = self.store.submit_job('b', 'transcribe', {}, fair_key='b')['job_id']
        a2 = self.store.submit_job('a', 'transcribe', {}, fair_key='a')['job_id']
        self.assertEqual(self.store.claim()['id'], a1)
        self.store.finish(a1, 'completed')
        # Nothing running for either key again, so the order falls back to seq.
        self.assertEqual(self.claim_ids(2), [b1, a2])

    def test_claim_respects_kind_filter(self):
        t = self.store.submit_job('u', 'transcribe', {}, priority=10)['job_id']
        llm = self.store.submit_job('u', 'llm', {}, priority=90)['job_id']
        self.assertEqual(self.store.claim(kinds=['llm'])['id'], llm)
        self.assertIsNone(self.store.claim(kinds=['llm']))
        self.assertEqual(self.store.claim()['id'], t)

    def test_null_fair_key_is_never_penalised(self):
        # Current behaviour: NULL never equals NULL in SQL, so unkeyed jobs always count 0 running jobs
        # and outrank a keyed job whose key already has work running.
        self.store.submit_job('a', 'transcribe', {}, fair_key='a')
        self.store.claim()
        keyed = self.store.submit_job('a', 'transcribe', {}, fair_key='a')['job_id']
        unkeyed = self.store.submit_job('legacy', 'transcribe', {})['job_id']
        self.assertEqual(self.claim_ids(2), [unkeyed, keyed])


class ListJobsTests(StoreTestCase):
    def setUp(self):
        super().setUp()
        s = self.store
        self.m1_wf1 = s.submit_job('alice', 'llm', {}, meeting_id='m1', workflow_id='wf1')['job_id']
        self.m1_wf2 = s.submit_job('alice', 'llm', {}, meeting_id='m1', workflow_id='wf2')['job_id']
        self.m2_wf1 = s.submit_job('alice', 'llm', {}, meeting_id='m2', workflow_id='wf1')['job_id']
        self.bob = s.submit_job('bob', 'llm', {}, meeting_id='m1', workflow_id='wf1')['job_id']
        s.cancel(self.m1_wf2, 'alice')

    def ids(self, **kwargs):
        return [job['id'] for job in self.store.list_jobs('alice', **kwargs)]

    def test_lists_owner_jobs_newest_first(self):
        self.assertEqual(self.ids(), [self.m2_wf1, self.m1_wf2, self.m1_wf1])

    def test_meeting_filter(self):
        self.assertEqual(self.ids(meeting_id='m1'), [self.m1_wf2, self.m1_wf1])

    def test_workflow_filter(self):
        self.assertEqual(self.ids(workflow_id='wf1'), [self.m2_wf1, self.m1_wf1])

    def test_combined_filters(self):
        self.assertEqual(self.ids(meeting_id='m1', workflow_id='wf1'), [self.m1_wf1])

    def test_active_only(self):
        self.assertEqual(self.ids(active_only=True), [self.m2_wf1, self.m1_wf1])
        self.store.claim()
        self.assertIn(self.m1_wf1, self.ids(active_only=True))   # running still counts as active

    def test_limit(self):
        self.assertEqual(self.ids(limit=2), [self.m2_wf1, self.m1_wf2])
        self.assertEqual(self.ids(limit=0), [])

    def test_unknown_filter_values_return_nothing(self):
        self.assertEqual(self.ids(meeting_id='nope'), [])
        self.assertEqual(self.store.list_jobs('nobody'), [])

    def test_rows_are_decoded(self):
        job = self.store.list_jobs('alice', limit=1)[0]
        self.assertEqual(job['payload'], {})
        self.assertEqual((job['meeting_id'], job['workflow_id']), ('m2', 'wf1'))


class CancelTests(StoreTestCase):
    def test_cancel_queued_job(self):
        job = self.store.submit('alice', 'transcribe', {})
        self.assertEqual(self.store.cancel(job, 'alice'), 'queued')
        row = self.store.get(job)
        self.assertEqual((row['status'], row['error']), ('cancelled', 'Cancelled by client'))
        self.assertIsNone(self.store.claim())

    def test_cancel_running_job_with_reason(self):
        job = self.store.submit('alice', 'transcribe', {})
        self.store.claim()
        self.assertEqual(self.store.cancel(job, 'alice', reason='user stop'), 'running')
        row = self.store.get(job)
        self.assertEqual((row['status'], row['error']), ('cancelled', 'user stop'))
        self.assertFalse(self.store.finish(job, 'completed', result={'late': True}))
        self.assertIsNone(self.store.get(job)['result'])

    def test_cancel_completed_job_is_a_no_op(self):
        job = self.store.submit('alice', 'transcribe', {})
        self.store.claim()
        self.store.finish(job, 'completed', result={'ok': 1})
        self.assertEqual(self.store.cancel(job, 'alice'), 'completed')
        row = self.store.get(job)
        self.assertEqual((row['status'], row['result'], row['error']), ('completed', {'ok': 1}, None))

    def test_cancel_failed_job_is_a_no_op(self):
        job = self.store.submit('alice', 'transcribe', {})
        self.store.claim()
        self.store.finish(job, 'failed', error='boom')
        self.assertEqual(self.store.cancel(job, 'alice'), 'failed')
        self.assertEqual(self.store.get(job)['error'], 'boom')

    def test_cancel_twice(self):
        job = self.store.submit('alice', 'transcribe', {})
        self.assertEqual(self.store.cancel(job, 'alice', reason='first'), 'queued')
        self.assertEqual(self.store.cancel(job, 'alice', reason='second'), 'cancelled')
        self.assertEqual(self.store.get(job)['error'], 'first')

    def test_cancel_unknown_job(self):
        self.assertIsNone(self.store.cancel('missing', 'alice'))

    def test_cancel_frees_capacity(self):
        store = self.make_store(queue_limit=5, per_user_limit=1)
        job = store.submit('alice', 'transcribe', {})
        with self.assertRaises(CapacityError):
            store.submit('alice', 'transcribe', {})
        store.cancel(job, 'alice')
        store.submit('alice', 'transcribe', {})


class OwnerIsolationTests(StoreTestCase):
    def test_get_with_owner_hides_other_users_jobs(self):
        job = self.store.submit('alice', 'transcribe', {})
        self.assertIsNotNone(self.store.get(job, owner='alice'))
        self.assertIsNone(self.store.get(job, owner='bob'))

    def test_cancel_by_other_owner_is_refused_and_changes_nothing(self):
        job = self.store.submit('alice', 'transcribe', {})
        self.assertIsNone(self.store.cancel(job, 'bob'))
        self.assertEqual(self.store.status(job), 'queued')

    def test_list_jobs_only_returns_own_jobs(self):
        a = self.store.submit_job('alice', 'llm', {}, meeting_id='m1')['job_id']
        b = self.store.submit_job('bob', 'llm', {}, meeting_id='m1')['job_id']
        self.assertEqual([j['id'] for j in self.store.list_jobs('alice', meeting_id='m1')], [a])
        self.assertEqual([j['id'] for j in self.store.list_jobs('bob', meeting_id='m1')], [b])

    def test_attempt_scope_is_per_owner(self):
        self.store.submit_job('alice', 'llm', {}, meeting_id='m1', stage='notes', attempt=5)
        bob = self.store.submit_job('bob', 'llm', {}, meeting_id='m1', stage='notes', attempt=1)
        self.assertFalse(bob['duplicate'])
        self.assertEqual(bob['superseded'], [])

    def test_per_user_limit_is_per_owner(self):
        store = self.make_store(queue_limit=10, per_user_limit=1)
        store.submit('alice', 'transcribe', {})
        with self.assertRaises(CapacityError):
            store.submit('alice', 'transcribe', {})
        store.submit('bob', 'transcribe', {})


if __name__ == '__main__':
    unittest.main()
