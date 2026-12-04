"""T03: cancelling queued and running jobs, supersede, and the running-job registry.

Fixture adapters only (no real models); every service uses a temporary database.
"""
import asyncio
import sys
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.adapters.processes import CancellationUnconfirmed
from server.adapters.whisper.engine import WhisperEngine
from server.api.app import create_app
from server.jobs.service import InferenceService
from server.jobs.store import StaleAttemptError
from test_server import HEADERS, configuration


class Adapter:
    """Engine + LLM fixture driven by payload['mode']. Records what actually ran and how it ended."""
    supports_progress = True

    def __init__(self):
        self.started, self.stopped, self.finished = [], [], []
        self.cancel_seen = []
        self.release = asyncio.Event()
        self.on_progress = {}
        self.stop_calls = 0

    async def stop(self):  # unloading the shared engine/model: must only happen at service shutdown
        self.stop_calls += 1

    async def run(self, payload, on_progress=None):
        name, mode = payload.get('name', '?'), payload.get('mode', 'ok')
        self.started.append(name)
        self.on_progress[name] = on_progress
        try:
            if mode == 'block':          # cooperative work: stops at its next await
                await asyncio.sleep(3600)
            elif mode == 'gate':         # finishes once released
                await self.release.wait()
            elif mode == 'shielded':     # work that cannot be interrupted (e.g. native code mid-call)
                while not self.release.is_set():
                    try:
                        await self.release.wait()
                    except asyncio.CancelledError:
                        self.cancel_seen.append(name)
            elif mode == 'unconfirmed':  # engine that cannot confirm the stop (e.g. remote generation)
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    raise CancellationUnconfirmed('remote did not confirm') from None
        except asyncio.CancelledError:
            self.stopped.append(name)
            raise
        self.finished.append(name)
        return {'name': name}

    async def transcribe(self, folder, payload, on_progress=None):
        return await self.run(payload, on_progress)

    async def chat(self, payload):
        return await self.run(payload)

    async def notes(self, payload):
        return await self.run(payload)


async def until(condition, seconds=5):
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(.01)


class CancelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.adapter = Adapter()
        self.service = InferenceService(configuration(Path(self.temp.name)), self.adapter, self.adapter)
        self.events = []
        original = self.service.publish
        self.service.publish = lambda job_id, owner, event, identity=None: (self.events.append((job_id, event)), original(job_id, owner, event, identity=identity))
        await self.service.start()

    async def asyncTearDown(self):
        await self.service.stop()
        self.temp.cleanup()

    def submit(self, name, mode='ok', kind='llm', owner='a', **identity):
        return self.service.submit_job(owner, kind, {'name': name, 'mode': mode}, **identity)['job_id']

    def status(self, job_id, owner='a'):
        return self.service.store.get(job_id, owner)['status']

    def terminal_events(self, job_id):
        return [e for j, e in self.events if j == job_id and e.get('status') in ('completed', 'failed', 'cancelled')]

    async def test_queued_cancel_never_executes_and_is_idempotent(self):
        blocker = self.submit('blocker', 'block')
        await until(lambda: 'blocker' in self.adapter.started)
        queued = self.submit('queued')
        outcome = await self.service.cancel_job('a', queued)
        self.assertEqual((outcome['previous_status'], outcome['status'], outcome['execution'], outcome['confirmed']),
                         ('queued', 'cancelled', 'not_started', True))
        again = await self.service.cancel_job('a', queued)
        self.assertFalse(again['cancel_requested'])
        self.assertEqual(again['status'], 'cancelled')
        await self.service.cancel_job('a', blocker, wait=2)
        follow = self.submit('follow')
        await until(lambda: self.status(follow) == 'completed')
        self.assertNotIn('queued', self.adapter.started)
        self.assertEqual(len(self.terminal_events(queued)), 1)

    async def test_running_cancel_stops_work_and_frees_slot(self):
        job = self.submit('run', 'block')
        await until(lambda: 'run' in self.adapter.started)
        waiting = self.submit('next')
        outcome = await self.service.cancel_job('a', job, wait=2)
        self.assertEqual((outcome['previous_status'], outcome['execution'], outcome['confirmed']),
                         ('running', 'stopped', True))
        self.assertIn('run', self.adapter.stopped)
        self.assertNotIn(job, self.service.running)  # registry entry removed once execution ended
        await until(lambda: self.status(waiting) == 'completed')
        record = self.service.store.get(job, 'a')
        self.assertEqual((record['status'], record['result']), ('cancelled', None))
        self.assertEqual(len(self.terminal_events(job)), 1)
        self.assertFalse((await self.service.cancel_job('a', job))['cancel_requested'])

    async def test_uninterruptible_work_keeps_slot_until_it_really_ends(self):
        job = self.submit('native', 'shielded')
        await until(lambda: 'native' in self.adapter.started)
        waiting = self.submit('next')
        outcome = await self.service.cancel_job('a', job, wait=.2)
        self.assertEqual((outcome['status'], outcome['execution'], outcome['confirmed']),
                         ('cancelled', 'stopping', False))
        await asyncio.sleep(.3)
        self.assertNotIn('next', self.adapter.started)  # no premature release of the slot
        self.assertEqual(self.status(waiting), 'queued')
        self.assertIn(job, self.service.running)
        self.adapter.release.set()
        await until(lambda: self.status(waiting) == 'completed')
        record = self.service.store.get(job, 'a')
        self.assertEqual((record['status'], record['result']), ('cancelled', None))  # late result rejected
        self.assertNotIn(job, self.service.running)

    async def test_unconfirmed_engine_stop_is_reported_honestly(self):
        job = self.submit('remote', 'unconfirmed')
        await until(lambda: 'remote' in self.adapter.started)
        entry = self.service.running[job]
        outcome = await self.service.cancel_job('a', job, wait=2)
        self.assertEqual(outcome['status'], 'cancelled')
        self.assertEqual(outcome['execution'], 'unconfirmed')
        self.assertFalse(outcome['confirmed'])
        self.assertEqual(entry.execution, 'unconfirmed')
        self.assertNotIn(job, self.service.running)

    async def test_completed_unknown_and_foreign_jobs(self):
        job = self.submit('quick')
        await until(lambda: self.status(job) == 'completed')
        outcome = await self.service.cancel_job('a', job)
        self.assertEqual((outcome['cancel_requested'], outcome['status'], outcome['execution']),
                         (False, 'completed', 'finished'))
        self.assertEqual(self.service.store.get(job, 'a')['result'], {'name': 'quick'})
        self.assertIsNone(await self.service.cancel_job('a', 'missing'))
        running = self.submit('mine', 'block')
        await until(lambda: 'mine' in self.adapter.started)
        self.assertIsNone(await self.service.cancel_job('b', running))  # owner isolation
        self.assertEqual(self.status(running), 'running')
        self.assertNotIn('mine', self.adapter.stopped)

    async def test_cancel_one_job_leaves_unrelated_work_and_engine_alone(self):
        llm = self.submit('llm-job', 'block')
        whisper = self.submit('whisper-job', 'gate', kind='transcription')
        await until(lambda: {'llm-job', 'whisper-job'} <= set(self.adapter.started))
        await self.service.cancel_job('a', llm, wait=2)
        self.assertEqual(self.status(whisper), 'running')
        self.assertNotIn('whisper-job', self.adapter.stopped)
        self.adapter.release.set()
        await until(lambda: self.status(whisper) == 'completed')
        self.assertEqual(self.service.engine.stop_calls, 0)  # shared worker / model never stopped

    async def test_cancel_vs_completion_race_is_consistent(self):
        job = self.submit('race', 'gate')
        await until(lambda: 'race' in self.adapter.started)
        self.adapter.release.set()  # the handler can now finish, but has not run yet
        outcome = await self.service.cancel_job('a', job, wait=2)
        await until(lambda: job not in self.service.running)
        record = self.service.store.get(job, 'a')
        self.assertEqual(outcome['previous_status'], 'running')
        self.assertEqual((record['status'], record['result']), ('cancelled', None))
        self.assertEqual(len(self.terminal_events(job)), 1)
        # completion that reached the database first wins and is preserved
        later = self.submit('later')
        await until(lambda: self.status(later) == 'completed')
        self.assertFalse((await self.service.cancel_job('a', later))['cancel_requested'])
        self.assertEqual(self.service.store.get(later, 'a')['result'], {'name': 'later'})

    async def test_late_progress_is_dropped(self):
        job = self.submit('prog', 'block', kind='transcription')
        await until(lambda: 'prog' in self.adapter.started)
        report = self.adapter.on_progress['prog']
        report({'stage': 'transcribing', 'value': 40})
        self.assertIn(job, self.service.progress)
        await self.service.cancel_job('a', job, wait=2)
        count = len(self.events)
        report({'stage': 'transcribing', 'value': 90})
        self.assertNotIn(job, self.service.progress)
        self.assertEqual(len(self.events), count)
        self.service.report_progress('never-claimed', {'value': 50})
        self.assertNotIn('never-claimed', self.service.progress)

    async def test_supersede_running_job_stops_it_without_oversubscribing(self):
        scope = dict(meeting_id='m', stage='final')
        old = self.submit('old', 'shielded', kind='transcription', attempt=1, **scope)
        await until(lambda: 'old' in self.adapter.started)
        new = self.submit('new', kind='transcription', attempt=2, **scope)
        self.assertEqual(self.status(old), 'cancelled')
        self.assertEqual(self.service.running[old].cancel_reason, 'Superseded by a newer attempt')
        await asyncio.sleep(.2)
        self.assertNotIn('new', self.adapter.started)  # old still holds the single Whisper slot
        self.adapter.release.set()
        await until(lambda: self.status(new) == 'completed')
        self.assertEqual(self.service.store.get(old, 'a')['result'], None)
        self.assertEqual(self.service.store.get(old, 'a')['error'], 'Superseded by a newer attempt')

    async def test_supersede_queued_job_never_runs(self):
        blocker = self.submit('blocker', 'block', kind='transcription')
        await until(lambda: 'blocker' in self.adapter.started)
        old = self.submit('old', kind='transcription', attempt=1, meeting_id='m', stage='final')
        new = self.submit('new', kind='transcription', attempt=2, meeting_id='m', stage='final')
        self.assertEqual(self.status(old), 'cancelled')
        await self.service.cancel_job('a', blocker, wait=2)
        await until(lambda: self.status(new) == 'completed')
        self.assertNotIn('old', self.adapter.started)

    async def test_rejected_admission_leaves_running_job_untouched(self):
        scope = dict(meeting_id='m', stage='final')
        current = self.submit('current', 'block', kind='transcription', attempt=2, **scope)
        await until(lambda: 'current' in self.adapter.started)
        with self.assertRaises(StaleAttemptError):
            self.submit('stale', kind='transcription', attempt=1, **scope)
        self.assertEqual(self.status(current), 'running')
        self.assertIsNone(self.service.running[current].cancel_reason)
        self.assertNotIn('current', self.adapter.stopped)

    async def test_cancel_between_claim_and_start_skips_handler(self):
        # Cancelling a just-claimed job whose handler task does not exist yet must still stop it.
        job_id = self.service.store.submit('a', 'llm', {'name': 'early', 'mode': 'block'})
        original = self.service._execute

        async def cancel_first(job, entry):
            await self.service.cancel_job('a', job['id'])
            await original(job, entry)
        self.service._execute = cancel_first
        self.service._wakeup.set()
        await until(lambda: self.status(job_id) == 'cancelled' and job_id not in self.service.running)
        await asyncio.sleep(.1)
        self.assertEqual(self.service.store.get(job_id, 'a')['result'], None)
        self.assertNotIn('early', self.adapter.started)


class ShutdownTests(unittest.IsolatedAsyncioTestCase):
    async def test_shutdown_stops_handlers_and_requeues(self):
        with tempfile.TemporaryDirectory() as temp:
            adapter = Adapter()
            service = InferenceService(configuration(Path(temp)), adapter, adapter)
            job = service.store.submit('a', 'llm', {'name': 'long', 'mode': 'block'})
            await service.start()
            await until(lambda: 'long' in adapter.started)
            await service.stop()
            self.assertIn('long', adapter.stopped)
            self.assertEqual(service.running, {})
            self.assertEqual(service.store.get(job, 'a')['status'], 'running')  # recover() requeues it
            service.store.recover()
            self.assertEqual(service.store.get(job, 'a')['status'], 'queued')


class WorkerStopConfirmationTests(unittest.IsolatedAsyncioTestCase):
    """The persistent Whisper worker confirms a cancel by closing its end after our half-close."""

    async def check(self, close_on_eof):
        async def handle(reader, writer):
            await reader.read()  # until our half-close
            if close_on_eof:
                writer.close()
            else:
                await asyncio.sleep(5)  # simulates native decoding that has not reached a safe point

        server = await asyncio.start_server(handle, '127.0.0.1', 0)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection('127.0.0.1', port)
        try:
            return await WhisperEngine._confirm_worker_stop(reader, writer, grace=.3)
        finally:
            writer.close()
            server.close()

    async def test_confirmed_when_worker_closes(self):
        self.assertTrue(await self.check(True))

    async def test_unconfirmed_when_worker_keeps_running(self):
        self.assertFalse(await self.check(False))


class HttpCancelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.adapter = Adapter()
        llm = self.adapter

        class LLM:
            async def chat(self, payload):
                mode = 'block' if payload['messages'][0]['content'] == 'block' else 'ok'
                return await llm.run({'name': payload['messages'][0]['content'], 'mode': mode})

        self.client = TestClient(create_app(configuration(Path(self.temp.name)), self.adapter, LLM()))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def post(self, content):
        return self.client.post('/v1/llm/chat', headers=HEADERS,
                                json={'messages': [{'role': 'user', 'content': content}]}).json()['job_id']

    def test_delete_endpoint(self):
        job = self.post('block')
        deadline = time.time() + 5
        while self.client.get('/v1/jobs/' + job, headers=HEADERS).json()['status'] != 'running':
            self.assertLess(time.time(), deadline)
            time.sleep(.02)
        other = {**HEADERS, 'X-User-ID': 'user-b'}
        self.assertEqual(self.client.delete('/v1/jobs/' + job, headers=other).status_code, 404)
        self.assertEqual(self.client.delete('/v1/jobs/' + job).status_code, 401)
        response = self.client.delete('/v1/jobs/' + job + '?wait=2', headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body['previous_status'], body['status'], body['cancel_requested'], body['confirmed']),
                         ('running', 'cancelled', True, True))
        again = self.client.delete('/v1/jobs/' + job, headers=HEADERS).json()
        self.assertEqual((again['cancel_requested'], again['status']), (False, 'cancelled'))
        self.assertEqual(self.client.delete('/v1/jobs/unknown', headers=HEADERS).status_code, 404)
        self.assertEqual(self.client.get('/v1/jobs/' + job, headers=HEADERS).json()['status'], 'cancelled')


if __name__ == '__main__':
    unittest.main()
