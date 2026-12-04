"""T13C benchmark harness: pure functions, dry run, hardware mode and workloads against a scripted fake client.

No server, model, network or download is used. Real benchmarks run only via tools/benchmark.py --enable-real."""
import argparse
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('wx_benchmark', ROOT / 'tools' / 'benchmark.py')
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

SECRET = 'k' * 40


def wav(path, seconds=1.0, rate=16000, channels=1):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b'\x00\x00' * int(rate * seconds) * channels)
    return path


def args(**kw):
    base = dict(language=None, diarize=False, timeout=5.0, poll_interval=0.0, live_seconds=0.3,
                llm_prompt='hi', repetitions=1)
    base.update(kw)
    return argparse.Namespace(**base)


class FakeClient:
    """Scripted server: jobs go queued -> running -> done; errors can be injected per op."""

    def __init__(self, fail=None, job_type='done'):
        self.fail, self.job_type, self.calls, self.polls = fail or {}, job_type, [], {}

    def call(self, op, **kw):
        self.calls.append((op, kw))
        if op in self.fail:
            return {'type': 'error', 'error': self.fail[op]}
        if op == 'artifact.create':
            return {'type': 'ack', 'artifact_id': 'a1'}
        if op == 'submit':
            return {'type': 'ack', 'job_id': f"j{len(self.calls)}", 'status': 'queued'}
        if op == 'status':
            n = self.polls[kw['job_id']] = self.polls.get(kw['job_id'], 0) + 1
            return {'type': 'ack', 'snapshot': {'type': ['queued', 'running', self.job_type][min(n - 1, 2)]}}
        if op == 'live.status':
            return {'type': 'ack', 'state': 'ready', 'received_seq': 3, 'processed_seq': 1}
        return {'type': 'ack'}

    def send_frame(self, header, payload):
        self.calls.append(('frame', header))
        return {'type': 'ack'}


class PureFunctions(unittest.TestCase):
    def test_percentiles_nearest_rank_with_n(self):
        self.assertEqual(bench.percentiles([]), {'n': 0, 'p50': None, 'p95': None, 'p99': None})
        p = bench.percentiles(list(range(1, 101)))
        self.assertEqual((p['n'], p['p50'], p['p95'], p['p99']), (100, 50, 95, 99))
        self.assertEqual(bench.percentiles([7, None])['p99'], 7)

    def test_label_requires_known_kind_and_marks_unavailable(self):
        self.assertEqual(bench.label(None, reason='x'), {'value': None, 'label': 'unavailable', 'reason': 'x'})
        self.assertEqual(bench.label(3, 'estimated', unit='ms')['label'], 'estimated')
        with self.assertRaises(ValueError):
            bench.label(3, 'guessed')

    def test_memory_pressure_takes_highest_source(self):
        snap = {'memory': {'budget_mb': 1000, 'committed_mb': 500, 'budget_source': 'auto'},
                'host': {'metrics_available': True, 'total_mb': 1000, 'available_mb': 100},
                'vram': {'pool_mode': 'dedicated', 'budget_mb': 100, 'committed_mb': 50}}
        self.assertEqual(bench.memory_pressure(snap), (0.9, 'host available memory'))
        self.assertEqual(bench.memory_pressure({'memory': {}}), (None, 'no budget or host telemetry'))
        unified = {'memory': {'budget_mb': 100, 'committed_mb': 10}, 'vram': {'pool_mode': 'unified',
                                                                              'budget_mb': 100, 'committed_mb': 95}}
        self.assertEqual(bench.memory_pressure(unified)[0], 0.1)   # unified VRAM is not counted twice

    def test_ramp_decision_thresholds(self):
        ok = {'attempts': 10, 'errors': 0, 'rejections': 0, 'e2e_ms': {'p95': 100}, 'peak_memory_pressure': 0.5}
        self.assertEqual(bench.ramp_decision(ok, {}), (False, []))
        stop, why = bench.ramp_decision({**ok, 'errors': 2}, {'max_error_rate': 0.1})
        self.assertTrue(stop) and self.assertIn('error rate', why[0])
        self.assertTrue(bench.ramp_decision({**ok, 'peak_memory_pressure': 0.95}, {})[0])
        self.assertTrue(bench.ramp_decision(ok, {'max_p95_e2e_ms': 50})[0])
        self.assertTrue(bench.ramp_decision({**ok, 'peak_live_backlog_frames': 99}, {})[0])
        self.assertTrue(bench.ramp_decision({**ok, 'rejections': 9}, {})[0])
        self.assertTrue(bench.ramp_decision({**ok, 'server_unhealthy': True}, {})[0])
        unknown = {**ok, 'peak_memory_pressure': None}
        self.assertFalse(bench.ramp_decision(unknown, {})[0])
        self.assertTrue(bench.ramp_decision({**unknown, 'require_telemetry': True}, {})[0])

    def test_recommend_is_advisory_and_uses_highest_passing_level(self):
        levels = [{'concurrency': 1, 'stopped': False, 'attempts': 2, 'peak_memory_pressure': 0.3},
                  {'concurrency': 2, 'stopped': False, 'attempts': 4, 'peak_memory_pressure': 0.5},
                  {'concurrency': 4, 'stopped': True, 'stop_reasons': ['memory'], 'attempts': 8}]
        rec = bench.recommend(levels, 'live')
        self.assertFalse(rec['applied'])
        self.assertEqual(rec['recommendations'][0], {'setting': 'live_sessions', 'value': 2,
                                                     'why': rec['recommendations'][0]['why']})
        self.assertEqual(rec['recommendations'][-1]['value'], 4)
        self.assertIsNone(bench.recommend(levels[2:], 'batch')['recommendations'][0]['value'])
        self.assertEqual(bench.recommend([], 'batch')['recommendations'], [])

    def test_redact_removes_secret_everywhere(self):
        out = bench.redact({'a': f'x{SECRET}y', 'api_key': SECRET, 'l': [SECRET, 1]}, SECRET)
        self.assertNotIn(SECRET, json.dumps(out))
        self.assertNotIn('api_key', out)

    def test_frame_layout_matches_protocol(self):
        raw = bench.frame({'id': 'r1'}, b'abc')
        n = struct.unpack('>I', raw[:4])[0]
        self.assertEqual(json.loads(raw[4:4 + n]), {'id': 'r1'})
        self.assertEqual(raw[4 + n:], b'abc')

    def test_levels_parse_and_out_must_be_folder(self):
        self.assertEqual(bench.parse_levels('4,1,2,2'), [1, 2, 4])
        with self.assertRaises(argparse.ArgumentTypeError):
            bench.parse_levels('0')
        with self.assertRaises(SystemExit):
            bench.check_out_dir('runtime/config.json')

    def test_expectations_flag_mismatch_without_switching(self):
        snap = {'models': {'whisper': {}}, 'accelerator': {'kind': 'dedicated_or_cpu'}}
        warn = bench.expectations(argparse.Namespace(models='whisper,pyannote', device='mps'), snap)
        self.assertEqual(len(warn), 2)
        self.assertEqual(bench.expectations(argparse.Namespace(models='whisper', device=None), snap), [])


class Fixture(unittest.TestCase):
    def test_live_requires_16k_mono(self):
        with tempfile.TemporaryDirectory() as d:
            good = bench.load_fixture(wav(Path(d) / 'g.wav', 0.5))
            self.assertEqual((good['duration_sec'], len(good['pcm'])), (0.5, 16000))
            bad = bench.load_fixture(wav(Path(d) / 'b.wav', 0.5, rate=44100, channels=2))
            self.assertIsNone(bad['pcm'])
            self.assertIn('16 kHz', bad['live_reason'])
            other = Path(d) / 'x.mp3'
            other.write_bytes(b'ID3....')
            self.assertIsNone(bench.load_fixture(other)['duration_sec'])


class Workloads(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fixture = bench.load_fixture(wav(Path(self.tmp.name) / 'f.wav', 0.5))

    def tearDown(self):
        self.tmp.cleanup()

    def test_batch_uploads_submits_and_records(self):
        rec, client = bench.Recorder(), FakeClient()
        self.assertTrue(bench.run_batch(client, self.fixture, args(diarize=True), rec))
        ops = [c[0] for c in client.calls]
        self.assertEqual(ops[:3], ['artifact.create', 'frame', 'artifact.commit'])
        self.assertIn('submit', ops)
        submits = [kw for op, kw in client.calls if op == 'submit']
        self.assertEqual([s['kind'] for s in submits], ['transcription', 'diarization'])
        self.assertEqual(rec.counts['completions'], 1)
        self.assertEqual(len(rec.series['rtf']), 1)
        self.assertEqual(len(rec.series['diarize_ms']), 1)

    def test_backpressure_counts_as_rejection_not_error(self):
        rec = bench.Recorder()
        client = FakeClient(fail={'submit': {'status': 429, 'code': 'queue_full', 'retry_after': 5}})
        self.assertFalse(bench.run_batch(client, self.fixture, args(), rec))
        self.assertEqual((rec.counts['rejections'], rec.counts['errors']), (1, 0))
        self.assertEqual(rec.counts['rejection:queue_full'], 1)

    def test_failed_job_counts_error(self):
        rec = bench.Recorder()
        self.assertFalse(bench.run_batch(FakeClient(job_type='error'), self.fixture, args(), rec))
        self.assertEqual(rec.counts['errors'], 1)

    def test_live_paces_frames_and_measures_backlog(self):
        rec, client = bench.Recorder(), FakeClient()
        with mock.patch.object(bench.time, 'sleep'):
            self.assertTrue(bench.run_live(client, self.fixture, args(), rec, 0))
        frames = [h for op, h in client.calls if op == 'frame']
        self.assertEqual([f['seq'] for f in frames], [1, 2, 3])
        self.assertTrue(all(f['format'] == bench.LIVE_FORMAT and f['op'] == 'live.audio' for f in frames))
        self.assertEqual(client.calls[-1][0], 'live.stop')
        self.assertEqual(len(rec.series['live_ack_ms']), 3)

    def test_live_failed_start_is_cancelled(self):
        class Failing(FakeClient):
            def call(self, op, **kw):
                if op == 'live.status':
                    self.calls.append((op, kw))
                    return {'type': 'ack', 'state': 'failed'}
                return super().call(op, **kw)
        rec, client = bench.Recorder(), Failing()
        self.assertFalse(bench.run_live(client, self.fixture, args(), rec, 0))
        self.assertEqual(client.calls[-1][0], 'live.cancel')
        self.assertEqual(rec.counts['error:live_failed'], 1)

    def test_sampler_tracks_peaks(self):
        s = bench.Sampler(lambda owner: None, 1)
        s.observe({'memory': {'budget_mb': 100, 'committed_mb': 40}, 'queue': {'queued': 3}})
        s.observe({'memory': {'budget_mb': 100, 'committed_mb': 20}, 'queue': {'queued': 1}})
        summary = s.summary()
        self.assertEqual(summary['peak_memory_pressure']['value'], 0.4)
        self.assertEqual(summary['peak_queued_jobs']['value'], 3)
        self.assertEqual(summary['peak_vram_committed_mb']['label'], 'unavailable')

    def test_ollama_release_never_claimed_without_evidence(self):
        with mock.patch.object(bench.urllib.request, 'urlopen', side_effect=OSError('down')):
            out = bench.ollama_probe(args(ollama_url='http://127.0.0.1:1', llm_model='m'))
        self.assertEqual(out['memory_released']['label'], 'unavailable')
        self.assertEqual(out['ttft_ms']['label'], 'unavailable')


class Cli(unittest.TestCase):
    def run_main(self, *argv, env=None):
        buf = io.StringIO()
        with mock.patch.dict(os.environ, env or {}, clear=False), redirect_stdout(buf):
            self.assertEqual(bench.main(list(argv)), 0)
        return buf.getvalue()

    def test_dry_run_contacts_nothing_and_never_writes_config_or_key(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(bench, 'Client', side_effect=AssertionError('contacted server')), \
                mock.patch.object(bench, 'health', side_effect=AssertionError('contacted server')):
            out = Path(d) / 'run'
            os.environ.pop('WX_BENCHMARK_REAL', None)
            self.run_main('--mode', 'stress', '--levels', '1,2,4', '--out', str(out), env={'WX_API_KEY': SECRET})
            self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(bench.REPORT_FILES))
            report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
            self.assertTrue(report['dry_run'])
            self.assertEqual(report['plan']['levels'], [1, 2, 4])
            for name in bench.REPORT_FILES:
                self.assertNotIn(SECRET, (out / name).read_text(encoding='utf-8'))

    def test_hardware_mode_reports_host_with_labels(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_main('--mode', 'hardware', '--out', d)
            report = json.loads((Path(d) / 'report.json').read_text(encoding='utf-8'))
            host = report['host']
            self.assertEqual(host['cpu_count'], os.cpu_count())
            self.assertIn(host['memory_total_mb']['label'], ('measured', 'unavailable'))
            self.assertIn('pending', report['physical_validation'])

    def test_real_mode_without_key_or_fixture_fails_clearly(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {'WX_API_KEY': ''}), self.assertRaises(SystemExit):
                bench.main(['--mode', 'batch', '--enable-real', '--out', d])
            with mock.patch.dict(os.environ, {'WX_API_KEY': SECRET}), self.assertRaises(SystemExit) as cm:
                bench.main(['--mode', 'batch', '--enable-real', '--out', d])
            self.assertIn('fixture', str(cm.exception))
            self.assertNotIn(SECRET, str(cm.exception))


if __name__ == '__main__':
    unittest.main()
