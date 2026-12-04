"""Smoke test for the fixture-only stress harness: a short, bounded, increasing-concurrency run must finish with no
failures, no hung workers, and every reservation, job and live session released afterwards."""
import unittest

import stress_harness


class StressHarnessSmokeTests(unittest.TestCase):
    def test_bounded_mixed_load_cleans_up(self):
        report = stress_harness.run(levels=(1, 3), duration=0.6, timeout=10)
        self.assertIn('NOT AI capacity', report['label'])
        self.assertEqual([r['concurrency'] for r in report['levels']], [1, 3])
        for level in report['levels']:
            self.assertEqual(level['failures'], 0, level['errors'])
            self.assertEqual(level['hung_workers'], 0)
            self.assertTrue(level['cleanup_ok'], level)
            self.assertGreater(level['completed_ops'], 0)
            self.assertLessEqual(level['max_live_sessions'], 3)


if __name__ == '__main__':
    unittest.main()
