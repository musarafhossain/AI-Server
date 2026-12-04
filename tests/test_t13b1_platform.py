"""T13B.1 cross-platform compatibility (mocked). These tests patch the platform, the metrics provider and the
filesystem; they do NOT prove physical support on any OS, which T13C verifies on real hardware."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.jobs import resources as res
from server.jobs import service as svc
from server.jobs.resources import ResourceManager
from test_server import configuration

PLATFORMS = {   # (sys.platform, platform.machine()) -> unified memory expected
    ('darwin', 'arm64'): True, ('darwin', 'x86_64'): False, ('linux', 'x86_64'): False,
    ('linux', 'aarch64'): False, ('win32', 'AMD64'): False, ('win32', 'ARM64'): False,
}


class NoMetrics:
    def sample(self):
        return {'available': False}


class PlatformDetectionTests(unittest.TestCase):
    def test_unified_memory_only_on_apple_silicon(self):
        for (plat, machine), expected in PLATFORMS.items():
            with self.subTest(plat=plat, machine=machine), mock.patch.object(res.sys, 'platform', plat), \
                    mock.patch.object(res.platform, 'machine', return_value=machine):
                self.assertEqual(res.unified_memory(), expected)

    def test_accelerator_classification(self):
        cases = [('auto', True, 'apple_unified'), ('mps', True, 'apple_unified'), ('cpu', True, 'cpu'),
                 ('auto', False, 'dedicated_or_cpu'), ('cuda', False, 'dedicated_or_cpu'), ('cpu', False, 'cpu'),
                 (None, False, 'dedicated_or_cpu')]
        for device, unified, kind in cases:
            with self.subTest(device=device, unified=unified):
                info = res.accelerator_info(SimpleNamespace(device=device), unified)
                self.assertEqual(info['kind'], kind)
                self.assertEqual(info['shares_memory_budget'], kind == 'apple_unified')
                if kind == 'dedicated_or_cpu':
                    self.assertFalse(info['vram_budgeted'])   # VRAM is never assumed; costs charge host RAM

    def test_no_telemetry_uses_conservative_fallback_on_every_platform(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = configuration(Path(temp), resource_memory_budget_mb=None)
            for (plat, machine), unified in PLATFORMS.items():
                with self.subTest(plat=plat), mock.patch.object(res.sys, 'platform', plat), \
                        mock.patch.object(res.platform, 'machine', return_value=machine):
                    manager = ResourceManager(settings, metrics=NoMetrics())
                    mb, source = manager.budget()
                    self.assertEqual(source, 'fallback')
                    self.assertEqual(mb, settings.resource_fallback_budget_mb - settings.resource_reserve_mb)
                    snap = manager.snapshot()
                    self.assertEqual(snap['memory']['unified'], unified)
                    self.assertIn('kind', snap['accelerator'])

    def test_torch_is_not_imported_by_resource_accounting(self):
        with mock.patch.dict(sys.modules, {'torch': None, 'ctranslate2': None, 'mlx': None, 'mlx.core': None}):
            res.accelerator_info(SimpleNamespace(device='auto'), False)   # must not try to import them


class LinkOrCopyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'blob'
        self.source.write_bytes(b'a' * 4096)
        self.target = self.root / 'job' / 'audio'

    def tearDown(self):
        self.temp.cleanup()

    def test_hardlink_when_supported(self):
        self.assertEqual(svc._link_or_copy(self.source, self.target), 'link')
        self.assertTrue(os.path.samefile(self.source, self.target))

    def test_copy_fallback_when_hardlink_fails(self):
        with mock.patch.object(svc.os, 'link', side_effect=OSError(18, 'cross-device link')), \
                self.assertLogs(svc.log, 'WARNING') as logs:
            self.assertEqual(svc._link_or_copy(self.source, self.target), 'copy')
        self.assertEqual(self.target.read_bytes(), self.source.read_bytes())
        self.assertFalse(os.path.samefile(self.source, self.target))
        self.assertIn('4096 bytes', logs.output[0])

    def test_copy_refused_when_disk_cannot_hold_it(self):
        full = SimpleNamespace(total=10 ** 9, used=10 ** 9, free=1024)
        with mock.patch.object(svc.os, 'link', side_effect=OSError('not supported')), \
                mock.patch.object(svc.shutil, 'disk_usage', return_value=full), \
                mock.patch.object(svc.shutil, 'copyfile') as copy:
            with self.assertRaises(svc.StageInputError) as raised:
                svc._link_or_copy(self.source, self.target)
        self.assertEqual(raised.exception.code, 'insufficient_storage')
        copy.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_partial_copy_is_removed_on_failure(self):
        def broken(src, dst):
            Path(dst).write_bytes(b'partial')
            raise OSError(28, 'No space left on device')
        with mock.patch.object(svc.os, 'link', side_effect=OSError('not supported')), \
                mock.patch.object(svc.shutil, 'copyfile', side_effect=broken), self.assertLogs(svc.log, 'WARNING'):
            with self.assertRaises(OSError):
                svc._link_or_copy(self.source, self.target)
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
