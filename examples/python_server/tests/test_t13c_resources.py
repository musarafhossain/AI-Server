"""T13C resource safety: separate RAM/VRAM pools, VRAM telemetry, copy quotas and unconfirmed-cancel holds.
All mocked: these tests do not prove behaviour on real hardware (see tools/benchmark.py for physical runs)."""
import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.adapters.processes import CancellationUnconfirmed
from server.jobs import resources as res
from server.jobs import service as svc
from server.jobs.blobs import BlobQuotaError, BlobStore
from server.jobs.resources import ModelRegistry, ResourceManager, VramProbe
from server.jobs.service import InferenceService
from test_resources import Settings, Unavailable
from test_server import FixtureLLM, configuration


def manager(unified=False, vram=None, **kw):
    settings = Settings(**kw)
    for key, value in kw.items():
        setattr(settings, key, value)
    with mock.patch.object(res, 'unified_memory', return_value=unified):
        return ResourceManager(settings, metrics=Unavailable(), vram=vram)


class PoolModeTests(unittest.TestCase):
    COSTS = {'transcription': 1000, 'diarization': 1000, 'live': 100}
    VRAM = {'transcription': 3000, 'diarization': 3000}

    def test_cpu_device_never_charges_vram(self):
        m = manager(device='cpu', resource_job_vram_costs_mb=self.VRAM, resource_job_costs_mb=self.COSTS)
        self.assertEqual(m.pool_mode(), 'cpu')
        self.assertEqual(m.charges('transcription'), (1000, 0))
        self.assertEqual(m.vram_budget(), (None, 'not_applicable'))

    def test_unified_memory_is_one_pool_without_double_counting(self):
        m = manager(unified=True, device='auto', resource_job_vram_costs_mb=self.VRAM,
                    resource_job_costs_mb=self.COSTS, resource_vram_budget_mb=99999)
        self.assertEqual(m.pool_mode(), 'unified')
        self.assertEqual(m.charges('transcription'), (4000, 0))   # RAM + accelerator share, counted once
        self.assertEqual(m.vram_budget(), (None, 'not_applicable'))   # a configured VRAM budget is ignored
        models = ModelRegistry(Settings(**{}))
        models.settings.resource_model_vram_costs_mb = {'whisper': 500}
        models.mark('whisper', 'loaded')
        m.models = models
        self.assertEqual(m.committed(), 500)
        self.assertEqual(m.committed_vram(), 0)

    def test_dedicated_vram_budget_blocks_a_second_job(self):
        m = manager(device='cuda', resource_job_vram_costs_mb=self.VRAM, resource_job_costs_mb=self.COSTS,
                    resource_memory_budget_mb=64000, resource_vram_budget_mb=8000, resource_vram_reserve_mb=1000)
        self.assertEqual(m.pool_mode(), 'dedicated')
        self.assertEqual(m.vram_budget(), (7000, 'configured'))
        self.assertEqual(m.charges('transcription'), (1000, 3000))
        budget, _ = m.budget()
        self.assertTrue(m._fits('transcription', budget, m.committed()))   # empty set always fits
        m._reserve('j1', 'transcription', 'a')
        self.assertTrue(m._fits('transcription', budget, m.committed()))   # 6000 <= 7000
        m._reserve('j2', 'transcription', 'a')
        self.assertEqual(m.committed_vram(), 6000)
        self.assertFalse(m._fits('diarization', budget, m.committed()))   # VRAM full, RAM plentiful
        self.assertTrue(m._fits('live', budget, m.committed()))            # a RAM-only job still fits
        m.release('j1')
        self.assertTrue(m._fits('diarization', budget, m.committed()))

    def test_dedicated_resident_model_vram_counts_against_vram(self):
        m = manager(device='cuda', resource_vram_budget_mb=4000, resource_vram_reserve_mb=0,
                    resource_job_vram_costs_mb=self.VRAM, resource_job_costs_mb=self.COSTS)
        models = ModelRegistry(Settings())
        models.settings.resource_model_vram_costs_mb = {'whisper': 1500}
        models.settings.resource_model_costs_mb = {'whisper': 200}
        models.mark('whisper', 'loaded')
        m.models = models
        self.assertEqual(m.committed_vram(), 1500)
        self.assertEqual(m.committed(), 200)   # RAM side sees only the RAM cost
        m._reserve('j1', 'live', 'a')
        self.assertFalse(m._fits('transcription', m.budget()[0], m.committed()))   # 1500 + 3000 > 4000

    def test_unknown_pool_without_telemetry_charges_host_ram(self):
        m = manager(device='auto', resource_job_vram_costs_mb=self.VRAM, resource_job_costs_mb=self.COSTS)
        self.assertEqual(m.pool_mode(), 'unknown')
        self.assertEqual(m.vram_budget(), (None, 'unavailable'))
        self.assertEqual(m.charges('transcription'), (4000, 0))   # conservative: nothing assumed free

    def test_probed_vram_enables_dedicated_mode(self):
        m = manager(device='auto', resource_vram_reserve_mb=512)
        m.vram_sample = VramProbe.parse('16384, 2000')
        self.assertEqual(m.pool_mode(), 'dedicated')
        self.assertEqual(m.vram_budget(), (16384 - 512, 'nvidia-smi'))

    def test_snapshot_reports_pool(self):
        snap = manager(device='cpu').snapshot()
        self.assertIsInstance(snap, dict)


class VramProbeTests(unittest.TestCase):
    def test_parse(self):
        s = VramProbe.parse('8192, 1024\n')
        self.assertEqual((s['available'], s['total_mb'], s['used_mb'], s['free_mb']), (True, 8192, 1024, 7168))
        self.assertEqual(s['pressure'], 0.125)
        for bad in ('', 'garbage', 'N/A, N/A', '0, 0'):
            self.assertEqual(VramProbe.parse(bad), {'available': False, 'source': 'unparsed'})

    def test_missing_tool_is_unavailable_not_zero(self):
        probe = VramProbe(which=lambda name: None, runner=lambda t: self.fail('must not run'))
        self.assertEqual(probe.sample(background=False), {'available': False, 'source': 'no_tool'})

    def test_failed_probe_is_unavailable(self):
        def broken(tool):
            raise OSError('driver missing')
        probe = VramProbe(which=lambda name: '/usr/bin/nvidia-smi', runner=broken)
        self.assertEqual(probe.refresh()['source'], 'probe_failed')

    def test_sample_caches_until_interval(self):
        now, calls = [0.0], []

        def runner(tool):
            calls.append(tool)
            return '4096, 1000'
        probe = VramProbe(interval=10, clock=lambda: now[0], runner=runner, which=lambda n: 'nvidia-smi')
        self.assertEqual(probe.cache['source'], 'pending')
        self.assertTrue(probe.sample(background=False)['available'])
        probe.sample(background=False)
        self.assertEqual(len(calls), 1)
        now[0] = 11
        probe.sample(background=False)
        self.assertEqual(len(calls), 2)

    def test_cpu_device_and_unified_never_start_a_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            for device, unified in (('cpu', False), ('auto', True)):
                settings = configuration(Path(temp), resource_vram_probe=True, device=device)
                with mock.patch.object(res, 'unified_memory', return_value=unified):
                    self.assertIsNone(ResourceManager(settings, metrics=Unavailable()).vram)


class CopyQuotaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = BlobStore(self.root / 'jobs.sqlite3', self.root / 'blobs', max_bytes=1 << 20, chunk_bytes=4096,
                               quota_bytes=1 << 20, owner_quota_bytes=1 << 19, max_uploads=8, owner_max_uploads=4,
                               min_free_bytes=0, upload_ttl=60, artifact_ttl=60)

    def tearDown(self):
        self.temp.cleanup()

    def test_reserve_release_and_usage(self):
        path = self.root / 'j1' / 'audio'
        self.store.reserve_copy('a', 'j1', path, 4096)
        usage = self.store.usage('a')
        self.assertEqual((usage['copy_bytes'], usage['copies']), (4096, 1))
        self.assertEqual(self.store.release_copy('j1', path), 1)
        self.assertEqual(self.store.usage('a')['copy_bytes'], 0)

    def test_over_quota_copy_is_rejected(self):
        self.store.reserve_copy('a', 'j1', self.root / 'x', (1 << 19) - 10)
        with self.assertRaises(BlobQuotaError) as raised:
            self.store.reserve_copy('a', 'j2', self.root / 'y', 100)
        self.assertEqual(raised.exception.code, 'quota_exceeded')
        self.assertEqual(self.store.usage('a')['copies'], 1)   # the refused reservation left nothing behind

    def test_release_copies_and_prune(self):
        kept = self.root / 'kept'
        kept.write_bytes(b'x')
        self.store.reserve_copy('a', 'j1', kept, 10)
        self.store.reserve_copy('a', 'j1', self.root / 'gone', 10)
        self.store.reserve_copy('a', 'j2', self.root / 'other', 10)
        self.assertEqual(self.store.release_copies('j2'), 1)
        self.store.prune_copies()
        self.assertEqual(self.store.usage('a')['copies'], 1)


class LinkOrCopyQuotaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'blob'
        self.source.write_bytes(b'a' * 4096)
        self.target = self.root / 'job' / 'audio'
        self.reserved, self.released = [], []

    def tearDown(self):
        self.temp.cleanup()

    def call(self, reserve=None):
        return svc._link_or_copy(self.source, self.target, reserve or self.reserved.append,
                                 lambda: self.released.append(True))

    def test_hardlink_releases_any_earlier_charge(self):
        self.assertEqual(self.call(), 'link')
        self.assertEqual((self.reserved, self.released), ([], [True]))

    def test_copy_is_reserved_before_writing(self):
        with mock.patch.object(svc.os, 'link', side_effect=OSError('no')), self.assertLogs(svc.log, 'WARNING'):
            self.assertEqual(self.call(), 'copy')
        self.assertEqual(self.reserved, [4096])
        self.assertEqual(self.released, [])

    def test_quota_refusal_makes_no_copy(self):
        def refuse(size):
            raise BlobQuotaError('quota_exceeded', 'over quota')
        with mock.patch.object(svc.os, 'link', side_effect=OSError('no')), \
                mock.patch.object(svc.shutil, 'copyfile') as copy:
            with self.assertRaises(svc.StageInputError) as raised:
                self.call(refuse)
        self.assertEqual(raised.exception.code, 'quota_exceeded')
        copy.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_failed_copy_releases_its_reservation(self):
        with mock.patch.object(svc.os, 'link', side_effect=OSError('no')), \
                mock.patch.object(svc.shutil, 'copyfile', side_effect=OSError(28, 'full')), \
                self.assertLogs(svc.log, 'WARNING'):
            with self.assertRaises(OSError):
                self.call()
        self.assertEqual((self.reserved, self.released), ([4096], [True]))
        self.assertFalse(self.target.exists())


class UnconfirmedHoldTests(unittest.IsolatedAsyncioTestCase):
    async def test_reservation_held_until_engine_proves_it_stopped(self):
        class Stubborn:
            def __init__(self):
                self.stopped, self.started = asyncio.Event(), asyncio.Event()

            async def transcribe(self, folder, payload):
                self.started.set()
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    raise CancellationUnconfirmed('worker still busy', wait_stopped=self.stopped.wait) from None

        engine = Stubborn()
        with tempfile.TemporaryDirectory() as temp:
            service = InferenceService(configuration(Path(temp)), engine, FixtureLLM())
            await service.start()
            try:
                job = service.store.submit('a', 'transcription', {})
                async with asyncio.timeout(5):
                    await engine.started.wait()
                reply = await service.cancel_job('a', job, wait=0.3)
                self.assertFalse(reply['confirmed'], reply)
                await asyncio.sleep(.1)
                self.assertIn(job, service.resources.reservations)   # memory stays reserved
                self.assertIn(job, service.running)
                self.assertEqual(service.store.get(job, 'a')['status'], 'cancelled')
                engine.stopped.set()
                async with asyncio.timeout(5):
                    while job in service.resources.reservations or job in service.running:
                        await asyncio.sleep(.02)
                again = await service.cancel_job('a', job)
                self.assertTrue(again['confirmed'], again)
            finally:
                engine.stopped.set()
                await service.stop()


if __name__ == '__main__':
    unittest.main()
