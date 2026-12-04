"""T12: resource-aware admission, model lifecycle and graceful draining.

Mocked host metrics and fixture engines only: no real models, no benchmarks.
"""
import asyncio
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.api.app import create_app
from server.jobs import resources as res
from server.jobs.resources import ModelRegistry, Overloaded, ResourceManager
from server.jobs.service import InferenceService
from test_cancel import Adapter, until
from test_server import HEADERS, configuration


class FakeMetrics:
    def __init__(self, **sample):
        self.value = {'available': True, 'total_mb': 16384, 'available_mb': 8192, 'memory_pressure': .5,
                      'cpu': .2, **sample}

    def sample(self):
        return dict(self.value)


class Unavailable:
    def sample(self):
        return {'available': False}


class Settings:
    """Minimal settings object for unit-level ResourceManager tests."""
    def __init__(self, **kw):
        self.resource_admission = True
        self.resource_memory_budget_mb = 4096
        self.resource_fallback_budget_mb = 8192
        self.resource_reserve_mb = 0
        self.resource_job_costs_mb = {'live': 384, 'transcription': 1536, 'diarization': 2048, 'merge': 128,
                                      'llm': 1024, 'notes': 1024}
        self.resource_model_costs_mb = {}
        self.resource_max_live_sessions = None
        self.live_sessions = 2
        self.resource_max_queued = 1000
        self.resource_pressure_high, self.resource_pressure_low, self.resource_cpu_high = .9, .8, .95
        self.resource_starvation_sec = 120
        self.resource_metrics_interval_sec = 0.1
        self.model_idle_evict_sec = 0
        self.__dict__.update(kw)


def job_factory(kind='transcription'):
    counter = iter(range(10 ** 6))

    def claim(kinds):
        k = kind if kind in kinds else kinds[0]
        return {'id': f'j{next(counter)}', 'kind': k, 'owner': 'o'}
    return claim


class AdmissionTests(unittest.TestCase):
    def manager(self, metrics=None, **kw):
        rm = ResourceManager(Settings(**kw), metrics=metrics or Unavailable(), clock=lambda: self.now)
        rm.models = ModelRegistry(rm.settings)
        return rm

    def setUp(self):
        self.now = 0.0

    def test_concurrent_admissions_never_overcommit(self):
        rm = self.manager()   # 4096 MB, transcription 1536 -> two fit
        claim, admitted = job_factory(), []
        barrier = threading.Barrier(16)

        def worker():
            barrier.wait()
            job = rm.admit(['transcription'], claim)
            if job:
                admitted.append(job['id'])
        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(admitted), 2)
        self.assertLessEqual(rm.committed(), 4096)
        self.assertGreaterEqual(rm.rejections.get('memory', 0), 14)

    def test_release_is_idempotent_and_frees_budget(self):
        rm = self.manager()
        claim = job_factory()
        a, b = rm.admit(['transcription'], claim), rm.admit(['transcription'], claim)
        self.assertIsNone(rm.admit(['transcription'], claim))
        self.assertTrue(rm.release(a['id']))
        self.assertFalse(rm.release(a['id']))
        self.assertIsNotNone(rm.admit(['transcription'], claim))
        self.assertTrue(rm.release(b['id']))

    def test_single_job_larger_than_budget_still_runs_alone(self):
        rm = self.manager(resource_memory_budget_mb=1024)   # diarization 2048 > budget
        claim = job_factory('diarization')
        self.assertIsNotNone(rm.admit(['diarization'], claim))   # no deadlock when idle
        self.assertIsNone(rm.admit(['diarization'], claim))

    def test_unified_memory_one_budget_includes_resident_models(self):
        rm = self.manager(resource_model_costs_mb={'whisper': 2048})
        rm.models.mark('whisper', 'loaded')
        claim = job_factory()
        self.assertIsNotNone(rm.admit(['transcription'], claim))   # 2048 + 1536 <= 4096
        self.assertIsNone(rm.admit(['transcription'], claim))      # + 1536 would exceed
        self.assertEqual(rm.snapshot()['memory']['committed_mb'], 3584)
        with mock.patch.object(res.sys, 'platform', 'darwin'), \
                mock.patch.object(res.platform, 'machine', return_value='arm64'):
            self.assertTrue(res.unified_memory())
        with mock.patch.object(res.sys, 'platform', 'linux'):
            self.assertFalse(res.unified_memory())

    def test_budget_sources_and_reserve(self):
        rm = self.manager(metrics=Unavailable(), resource_memory_budget_mb=None, resource_reserve_mb=3072)
        rm.sample(force=True)
        self.assertEqual(rm.budget(), (8192 - 3072, 'fallback'))
        rm = self.manager(metrics=FakeMetrics(total_mb=16384), resource_memory_budget_mb=None,
                          resource_reserve_mb=3072)
        rm.sample(force=True)
        self.assertEqual(rm.budget(), (16384 - 3072, 'detected'))
        rm = self.manager(resource_memory_budget_mb=12000, resource_reserve_mb=2000)
        self.assertEqual(rm.budget(), (10000, 'configured'))

    def test_memory_pressure_hysteresis_protects_live(self):
        metrics = FakeMetrics(memory_pressure=.95)
        rm = self.manager(metrics=metrics, resource_memory_budget_mb=16384)
        self.assertEqual(rm.admissible(['live', 'transcription', 'llm']), ['live'])
        self.assertEqual(rm.snapshot()['admission'], 'pressure')
        metrics.value['memory_pressure'] = .85   # between low and high: stay closed
        self.now += 1
        self.assertEqual(rm.admissible(['live', 'llm']), ['live'])
        metrics.value['memory_pressure'] = .75   # below low: reopen
        self.now += 1
        self.assertEqual(rm.admissible(['live', 'llm']), ['live', 'llm'])
        metrics.value['cpu'] = .99               # CPU saturation also closes non-live admission
        self.now += 1
        self.assertEqual(rm.admissible(['llm', 'live']), ['live'])

    def test_unavailable_metrics_fall_back_to_static_budget(self):
        rm = self.manager(metrics=Unavailable())
        self.assertEqual(rm.admissible(['llm']), ['llm'])
        self.assertFalse(rm.snapshot()['host']['metrics_available'])

    def test_live_limit_is_global(self):
        rm = self.manager(resource_memory_budget_mb=16384)
        claim = job_factory('live')
        self.assertIsNotNone(rm.admit(['live'], claim))
        self.assertIsNotNone(rm.admit(['live'], claim))
        self.assertIsNone(rm.admit(['live'], claim))   # live_sessions = 2
        self.assertEqual(rm.snapshot()['live'], {'active': 2, 'limit': 2})
        with self.assertRaises(Overloaded) as ctx:
            rm.check_submit('live', {}, 2)
        self.assertEqual(ctx.exception.code, 'live_capacity')

    def test_starvation_guard_blocks_lower_priority_bypass(self):
        rm = self.manager()
        claim = job_factory()
        rm.admit(['transcription'], claim)                  # 1536 used; diarization (2048) still fits once
        rm.admit(['transcription'], claim)                  # 3072 used; diarization no longer fits
        wall = time.time()
        rm.wall = lambda: wall
        queued = {'diarization': (wall - 300, 30), 'merge': (wall - 1, 35)}
        allowed = rm.admissible(['merge', 'live'], queued)
        self.assertNotIn('merge', allowed)                    # would bypass the starving diarization job
        self.assertIn('live', allowed)                        # live latency stays protected
        self.assertIn('starvation_guard', rm.rejections)
        fresh = {'diarization': (wall - 1, 30), 'merge': (wall - 1, 35)}
        self.assertIn('merge', rm.admissible(['merge'], fresh))   # not yet starving: no block

    def test_check_submit_draining_and_queue_full(self):
        rm = self.manager(resource_max_queued=3)
        with self.assertRaises(Overloaded) as ctx:
            rm.check_submit('llm', {'queued': 3}, 0)
        self.assertEqual(ctx.exception.body()['reason'], 'queue_full')
        rm.draining = True
        with self.assertRaises(Overloaded) as ctx:
            rm.check_submit('llm', {}, 0)
        self.assertEqual((ctx.exception.code, ctx.exception.status), ('draining', 503))
        self.assertEqual(rm.admissible(['live', 'llm']), [])


class ModelLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_acquire_loads_once_and_reuses(self):
        now = [0.0]
        reg = ModelRegistry(Settings(resource_model_costs_mb={'m': 900}), clock=lambda: now[0])
        loads = []

        async def loader():
            loads.append(1)
            await asyncio.sleep(.02)
        await asyncio.gather(*(reg.acquire('m', loader) for _ in range(5)))
        self.assertEqual(len(loads), 1)
        self.assertEqual(reg.models['m'].refs, 5)
        await reg.acquire('m', loader)
        self.assertEqual(len(loads), 1)            # already loaded: reused
        self.assertEqual(reg.resident_mb(), 900)

    async def test_failed_load_does_not_leak_refs(self):
        reg = ModelRegistry(Settings())

        async def broken():
            raise RuntimeError('load failed')
        with self.assertRaises(RuntimeError):
            await reg.acquire('m', broken)
        self.assertEqual((reg.models['m'].refs, reg.models['m'].state), (0, 'unloaded'))

    async def test_eviction_never_touches_active_and_requires_confirmation(self):
        now = [0.0]
        reg = ModelRegistry(Settings(model_idle_evict_sec=10, resource_model_costs_mb={'a': 100, 'b': 200}),
                            clock=lambda: now[0])
        calls = []

        async def confirmed():
            calls.append('a')
            return True

        async def unconfirmed():
            calls.append('b')
            return False
        reg.mark('a', 'loaded', confirmed)
        reg.mark('b', 'loaded', unconfirmed)
        reg.hold('a')
        now[0] = 60
        self.assertEqual(await reg.evict_idle(), [])          # a is active; b unload not confirmed
        self.assertEqual(calls, ['b'])
        self.assertEqual(reg.models['b'].state, 'unload_unconfirmed')
        self.assertEqual(reg.resident_mb(), 300)             # unconfirmed memory stays charged
        reg.release('a')
        now[0] = 65
        self.assertEqual(await reg.evict_idle(), [])          # released only 5 s ago
        now[0] = 80
        self.assertEqual(await reg.evict_idle(), ['a'])
        self.assertEqual(reg.resident_mb(), 200)
        reg.reloaded('a')
        self.assertEqual((reg.models['a'].state, reg.models['a'].loads), ('loaded', 2))

    async def test_provider_managed_models_are_never_evicted(self):
        now = [0.0]
        reg = ModelRegistry(Settings(model_idle_evict_sec=1), clock=lambda: now[0])
        reg.mark('llm', 'provider_managed')
        now[0] = 100
        self.assertEqual(await reg.evict_idle(), [])
        self.assertEqual(reg.models['llm'].state, 'provider_managed')


class FailingAdapter(Adapter):
    async def run(self, payload, on_progress=None):
        if payload.get('mode') == 'fail':
            raise RuntimeError('fixture failure')
        return await super().run(payload, on_progress)


class ServiceAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.services = []

    async def asyncTearDown(self):
        for service in self.services:
            await service.stop()
        self.temp.cleanup()

    async def start(self, **kw):
        adapter = FailingAdapter()
        service = InferenceService(configuration(Path(self.temp.name), **kw), adapter, adapter)
        service.resources.metrics = Unavailable()
        self.services.append(service)
        await service.start()
        return service, adapter

    def submit(self, service, name, mode='ok', owner='a', kind='llm'):
        return service.submit_job(owner, kind, {'name': name, 'mode': mode})['job_id']

    async def test_budget_serialises_jobs_beyond_worker_slots(self):
        # Two LLM slots, but the memory budget fits one 1024 MB job at a time: the second waits queued.
        service, adapter = await self.start(llm_slots=2, resource_memory_budget_mb=1500, resource_reserve_mb=0)
        a = self.submit(service, 'a', 'gate')
        b = self.submit(service, 'b', 'gate')
        await until(lambda: 'a' in adapter.started)
        await asyncio.sleep(.2)
        self.assertEqual(adapter.started, ['a'])
        self.assertEqual(service.store.get(b, 'a')['status'], 'queued')
        self.assertIn('memory', service.resources.rejections)
        adapter.release.set()
        await until(lambda: service.store.get(b, 'a')['status'] == 'completed')
        self.assertEqual(service.store.get(a, 'a')['status'], 'completed')
        await until(lambda: not service.resources.reservations)

    async def test_owner_fairness_preserved_under_admission(self):
        # Budget fits two LLM jobs. While owner a holds one slot, the free slot goes to owner b even though
        # a's second job was queued first (the fair key with fewer running jobs wins).
        service, adapter = await self.start(llm_slots=2, resource_memory_budget_mb=2100, resource_reserve_mb=0)
        self.submit(service, 'a1', 'gate')
        await until(lambda: 'a1' in adapter.started)
        self.submit(service, 'a2', owner='a')
        self.submit(service, 'b1', owner='b')
        await until(lambda: {'a2', 'b1'} <= set(adapter.finished))
        self.assertLess(adapter.started.index('b1'), adapter.started.index('a2'))
        adapter.release.set()
        await until(lambda: len(adapter.finished) == 3)

    async def test_legacy_and_unified_apis_share_queue_limit(self):
        service, adapter = await self.start(resource_max_queued=2, llm_slots=1)
        self.submit(service, 'run', 'gate')
        await until(lambda: 'run' in adapter.started)
        self.submit(service, 'q1')
        self.submit(service, 'q2')
        with self.assertRaises(Overloaded) as ctx:                  # the path /v1/ai and live_mux use
            self.submit(service, 'q3')
        self.assertEqual(ctx.exception.code, 'queue_full')
        adapter.release.set()
        await until(lambda: len(adapter.finished) == 3)

    async def test_graceful_drain_refuses_new_work_and_waits(self):
        service, adapter = await self.start()
        job = self.submit(service, 'running', 'gate')
        queued_kind = self.submit(service, 'later', kind='notes')
        await until(lambda: 'running' in adapter.started)
        drain = asyncio.ensure_future(service.drain(timeout=5))
        await asyncio.sleep(.05)
        with self.assertRaises(Overloaded) as ctx:
            self.submit(service, 'new')
        self.assertEqual(ctx.exception.status, 503)
        self.assertFalse(drain.done())
        adapter.release.set()
        self.assertEqual(await drain, [])
        self.assertEqual(service.store.get(job, 'a')['status'], 'completed')
        self.assertEqual(service.resource_status()['admission'], 'draining')
        self.assertIn(service.store.get(queued_kind, 'a')['status'], ('queued', 'completed'))

    async def test_drain_timeout_reports_still_running(self):
        service, adapter = await self.start()
        self.submit(service, 'blocked', 'block')
        await until(lambda: 'blocked' in adapter.started)
        self.assertEqual(len(await service.drain(timeout=0.05)), 1)

    async def test_status_exposes_resources_and_models(self):
        service, _ = await self.start()
        status = service.resource_status()
        for key in ('admission', 'memory', 'host', 'accelerator', 'reservations', 'live', 'queue', 'models'):
            self.assertIn(key, status)
        self.assertEqual(status['memory']['budget_source'], 'fallback')


class HttpOverloadTests(unittest.TestCase):
    def test_structured_overload_and_health(self):
        with tempfile.TemporaryDirectory() as temp:
            adapter = Adapter()
            app = create_app(configuration(Path(temp), resource_max_queued=1, llm_slots=1), adapter, adapter)
            with TestClient(app) as client:
                service = app.state.service
                service.resources.draining = True
                response = client.post('/v1/llm/chat', headers=HEADERS,
                                       json={'messages': [{'role': 'user', 'content': 'hi'}]})
                self.assertEqual(response.status_code, 503)
                detail = response.json()['detail']
                self.assertEqual((detail['error'], detail['reason']), ('overloaded', 'draining'))
                self.assertEqual(response.headers['retry-after'], '30')
                service.resources.draining = False
                self.assertEqual(client.get('/healthz').json()['status'], 'ok')
                self.assertIn('resources', client.get('/v1/status', headers=HEADERS).json())
                service.draining = True
                self.assertEqual(client.get('/healthz').json(), {'status': 'draining', 'accepting': False})
                service.draining = False


if __name__ == '__main__':
    unittest.main()
