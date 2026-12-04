"""T13C portable benchmark harness for the Python server (Windows, macOS, Linux).

It drives a RUNNING server through its public WebSocket protocol (/v1/ai) and, optionally, Ollama's HTTP API. It
never starts engines itself, never downloads models, never selects a model on the server's behalf and never writes
the server's config: it writes report.json, report.txt and recommendations.json into its own output folder.

Nothing but `--mode hardware` touches a server or a model unless --enable-real (or WX_BENCHMARK_REAL=1) is given;
without it the harness writes the plan it would run (dry run). Every metric carries a label: measured (observed
directly), estimated (derived, e.g. from polling at a known interval) or unavailable (with the reason).

Examples (see IMPLEMENTATION_PROGRESS.md, T13C):
  python tools/benchmark.py --mode hardware
  python tools/benchmark.py --mode batch --fixture audio.wav --levels 1,2 --enable-real
"""
import argparse
import hashlib
import json
import os
import platform
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODES = ('hardware', 'model', 'live', 'batch', 'mixed', 'stress', 'recovery')
REPORT_FILES = ('report.json', 'report.txt', 'recommendations.json')
LIVE_FORMAT = 's16le/16000/1'
LIVE_RATE, FRAME_SEC = 16000, 0.1
BACKPRESSURE = (429, 503, 507)
DEFAULT_THRESHOLDS = {'max_error_rate': 0.05, 'max_p95_e2e_ms': None, 'max_memory_pressure': 0.90,
                      'max_live_backlog_frames': 20, 'max_rtf': None, 'max_rejection_rate': 0.5}


# ---------------------------------------------------------------- pure helpers (unit tested, no I/O) -------------
def label(value, kind='measured', reason=None, unit=None):
    """Wraps a metric so the report always says how it was obtained. None means unavailable."""
    if value is None:
        return {'value': None, 'label': 'unavailable', 'reason': reason or 'not reported'}
    if kind not in ('measured', 'estimated'):
        raise ValueError(f'unknown label {kind!r}')
    out = {'value': value, 'label': kind}
    if unit:
        out['unit'] = unit
    if reason:
        out['note'] = reason
    return out


def percentiles(values):
    """Nearest-rank p50/p95/p99 in the values' own unit, with the sample count; None for empty samples."""
    data = sorted(v for v in values if v is not None)
    n = len(data)
    if not n:
        return {'n': 0, 'p50': None, 'p95': None, 'p99': None}
    def rank(q):
        return round(data[min(n - 1, max(0, -(-int(q * 100) * n // 100) - 1))], 3)
    return {'n': n, 'p50': rank(.50), 'p95': rank(.95), 'p99': rank(.99)}


def memory_pressure(snapshot):
    """Highest observed pressure in [0, 1] from a server resources snapshot, with its source; None if unknown."""
    if not snapshot:
        return None, 'no snapshot'
    candidates = []
    mem = snapshot.get('memory') or {}
    if mem.get('budget_mb'):
        candidates.append((mem.get('committed_mb', 0) / mem['budget_mb'], f"committed/budget ({mem.get('budget_source')})"))
    host = snapshot.get('host') or {}
    if host.get('metrics_available') and host.get('total_mb') and host.get('available_mb') is not None:
        candidates.append((1 - host['available_mb'] / host['total_mb'], 'host available memory'))
    vram = snapshot.get('vram') or {}
    if vram.get('pool_mode') == 'dedicated' and vram.get('budget_mb'):
        candidates.append(((vram.get('committed_mb') or 0) / vram['budget_mb'], 'vram committed/budget'))
    if not candidates:
        return None, 'no budget or host telemetry'
    value, source = max(candidates)
    return round(value, 4), source


def ramp_decision(level, thresholds):
    """Returns (stop, reasons) for one finished level. Missing metrics never pass silently: they are reported."""
    t = {**DEFAULT_THRESHOLDS, **{k: v for k, v in (thresholds or {}).items() if v is not None}}
    reasons = []
    attempts = max(1, level.get('attempts', 0))
    errors = level.get('errors', 0)
    if errors / attempts > t['max_error_rate']:
        reasons.append(f"error rate {errors / attempts:.2%} > {t['max_error_rate']:.2%}")
    rejected = level.get('rejections', 0)
    if t.get('max_rejection_rate') is not None and rejected / attempts > t['max_rejection_rate']:
        reasons.append(f"rejection rate {rejected / attempts:.2%} > {t['max_rejection_rate']:.2%}")
    p95 = (level.get('e2e_ms') or {}).get('p95')
    if t.get('max_p95_e2e_ms') is not None and p95 is not None and p95 > t['max_p95_e2e_ms']:
        reasons.append(f"p95 end-to-end {p95} ms > {t['max_p95_e2e_ms']} ms")
    pressure = level.get('peak_memory_pressure')
    if pressure is None:
        if level.get('require_telemetry'):
            reasons.append('memory pressure unavailable and --require-telemetry is set')
    elif pressure > t['max_memory_pressure']:
        reasons.append(f"memory pressure {pressure:.2%} > {t['max_memory_pressure']:.2%}")
    backlog = level.get('peak_live_backlog_frames')
    if backlog is not None and t.get('max_live_backlog_frames') is not None and backlog > t['max_live_backlog_frames']:
        reasons.append(f"live backlog {backlog} frames > {t['max_live_backlog_frames']}")
    rtf = (level.get('rtf') or {}).get('p95')
    if t.get('max_rtf') is not None and rtf is not None and rtf > t['max_rtf']:
        reasons.append(f"p95 RTF {rtf} > {t['max_rtf']}")
    if level.get('server_unhealthy'):
        reasons.append('server stopped answering /healthz')
    return bool(reasons), reasons


def recommend(levels, mode):
    """Advisory settings derived from the highest level that passed. Never applied automatically."""
    passed = [lv for lv in levels if not lv.get('stopped')]
    out = {'applied': False, 'note': 'Advisory only. Review, then edit runtime/config.json yourself; '
                                     'the harness never writes it.', 'mode': mode, 'evidence_levels': len(levels)}
    if not levels:
        out['recommendations'] = []
        out['summary'] = 'No level ran; nothing to recommend.'
        return out
    if not passed:
        out['recommendations'] = [{'setting': 'concurrency', 'value': None,
                                   'why': 'The first level already crossed a threshold: '
                                          + '; '.join(levels[0].get('stop_reasons', []))}]
        out['summary'] = 'Even the lowest level failed the thresholds; keep current limits and investigate.'
        return out
    best = max(passed, key=lambda lv: lv['concurrency'])
    recs = []
    key = {'live': 'live_sessions', 'batch': 'slots', 'model': 'slots'}.get(mode)
    if key:
        recs.append({'setting': key, 'value': best['concurrency'],
                     'why': f"highest tested level that stayed inside every threshold (n={best.get('attempts', 0)})"})
    else:
        recs.append({'setting': 'mixed_concurrency', 'value': best['concurrency'],
                     'why': 'highest mixed level inside every threshold; split it between slots and live_sessions'})
    if best.get('peak_memory_pressure') is None:
        recs.append({'setting': 'resource_memory_budget_mb', 'value': None,
                     'why': 'no memory telemetry: set an explicit budget (install psutil or configure it)'})
    stopped = [lv for lv in levels if lv.get('stopped')]
    if stopped:
        recs.append({'setting': 'limit', 'value': stopped[0]['concurrency'],
                     'why': 'first failing level: ' + '; '.join(stopped[0].get('stop_reasons', []))})
    out['recommendations'] = recs
    out['summary'] = f"Safe tested {mode} concurrency: {best['concurrency']}."
    return out


def redact(obj, secret):
    """Removes the API key from any string in a report structure (defence in depth; the key is never added)."""
    if not secret:
        return obj
    if isinstance(obj, str):
        return obj.replace(secret, '[redacted]')
    if isinstance(obj, dict):
        return {k: redact(v, secret) for k, v in obj.items() if k != 'api_key'}
    if isinstance(obj, (list, tuple)):
        return [redact(v, secret) for v in obj]
    return obj


def frame(header, payload):
    raw = json.dumps(header).encode()
    return struct.pack('>I', len(raw)) + raw + payload


# ---------------------------------------------------------------- host / hardware -------------------------------
def host_info(device=None):
    info = {'platform': sys.platform, 'system': platform.system(), 'release': platform.release(),
            'machine': platform.machine(), 'python': platform.python_version(), 'cpu_count': os.cpu_count()}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info['memory_total_mb'] = label(vm.total // 2 ** 20, unit='MB')
        info['memory_available_mb'] = label(vm.available // 2 ** 20, unit='MB')
        info['psutil'] = True
    except ImportError:
        info['memory_total_mb'] = label(None, reason='psutil not installed (optional: pip install psutil)')
        info['memory_available_mb'] = label(None, reason='psutil not installed')
        info['psutil'] = False
    try:
        from server.jobs import resources as res
        unified = res.unified_memory()
        info['unified_memory'] = unified
        info['accelerator'] = res.accelerator_info(argparse.Namespace(device=device or 'auto'), unified)
        if not unified:
            sample = res.VramProbe(interval=0).sample(background=False) or {}
            info['vram'] = sample if sample.get('available') else {
                **sample, 'note': 'no reliable VRAM telemetry; the server will budget conservatively'}
        else:
            info['vram'] = {'available': False, 'reason': 'unified memory: one shared budget, never counted twice'}
    except Exception as exc:  # noqa: BLE001 - hardware mode must work even if server imports fail
        info['accelerator'] = {'error': type(exc).__name__}
    return info


# ---------------------------------------------------------------- protocol client -------------------------------
class Client:
    """One WebSocket connection; replies are matched by id, pushed events are dropped (bounded memory)."""

    def __init__(self, endpoint, api_key, owner, timeout):
        from websockets.sync.client import connect
        url = endpoint.rstrip('/')
        url = url.replace('https://', 'wss://').replace('http://', 'ws://')
        self.ws = connect(url + '/v1/ai', open_timeout=timeout, max_size=None)
        self.owner, self.timeout, self.n = owner, timeout, 0
        self.ws.send(json.dumps({'v': 1, 'id': 'h', 'op': 'hello', 'api_key': api_key}))
        self.hello = self._reply('h')
        if self.hello.get('type') != 'ack':
            self.close()
            raise RuntimeError(f"hello rejected: {(self.hello.get('error') or {}).get('code', 'unknown')}")

    def _reply(self, rid):
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            raw = self.ws.recv(timeout=max(.01, end - time.monotonic()))
            msg = json.loads(raw)
            if msg.get('id') == rid:
                return msg
        raise TimeoutError(rid)

    def call(self, op, **kw):
        self.n += 1
        rid = f'r{self.n}'
        self.ws.send(json.dumps({'v': 1, 'id': rid, 'op': op, 'owner': self.owner, **kw}))
        return self._reply(rid)

    def send_frame(self, header, payload):
        self.n += 1
        rid = f'r{self.n}'
        self.ws.send(frame({'id': rid, 'owner': self.owner, **header}, payload))
        return self._reply(rid)

    def close(self):
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass


def classify(msg):
    err = msg.get('error') or {}
    return ('rejection' if err.get('status') in BACKPRESSURE else 'error'), err.get('code', 'unknown')


def health(endpoint, timeout):
    url = endpoint.rstrip('/').replace('ws://', 'http://').replace('wss://', 'https://') + '/healthz'
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- fixture ----------------------------------------
def load_fixture(path):
    """Reads a WAV fixture: raw bytes for uploads, and its PCM for live only if it is s16le/16 kHz/mono."""
    data = Path(path).read_bytes()
    out = {'path': str(path), 'bytes': data, 'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data),
           'duration_sec': None, 'pcm': None, 'live_reason': None}
    try:
        with wave.open(str(path), 'rb') as w:
            out['duration_sec'] = w.getnframes() / w.getframerate()
            if (w.getsampwidth(), w.getframerate(), w.getnchannels()) == (2, LIVE_RATE, 1):
                out['pcm'] = w.readframes(w.getnframes())
            else:
                out['live_reason'] = 'live mode needs a 16-bit 16 kHz mono WAV fixture'
    except (wave.Error, EOFError):
        out['live_reason'] = 'fixture is not a WAV file; duration (and RTF) unavailable'
    return out


# ---------------------------------------------------------------- samplers ---------------------------------------
class Sampler(threading.Thread):
    """Polls the server's `resources` op (and local psutil) and keeps peaks; failures are counted, not hidden."""

    def __init__(self, make_client, interval):
        super().__init__(daemon=True)
        self.make_client, self.interval = make_client, interval
        self.stop_event = threading.Event()
        self.samples, self.failures, self.peak_pressure, self.pressure_source = 0, 0, None, None
        self.peak_committed_mb = self.peak_vram_committed_mb = self.peak_host_used_mb = None
        self.peak_queued, self.last = 0, None

    def run(self):
        try:
            client = self.make_client('bench-sampler')
        except Exception:  # noqa: BLE001
            self.failures += 1
            return
        try:
            while not self.stop_event.is_set():
                try:
                    msg = client.call('resources')
                    snap = msg.get('resources') if msg.get('type') == 'ack' else None
                except Exception:  # noqa: BLE001
                    snap = None
                if snap is None:
                    self.failures += 1
                else:
                    self.observe(snap)
                self.stop_event.wait(self.interval)
        finally:
            client.close()

    def observe(self, snap):
        self.samples += 1
        self.last = snap
        pressure, source = memory_pressure(snap)
        if pressure is not None and (self.peak_pressure is None or pressure > self.peak_pressure):
            self.peak_pressure, self.pressure_source = pressure, source
        mem, vram, host = snap.get('memory') or {}, snap.get('vram') or {}, snap.get('host') or {}
        self.peak_committed_mb = max(self.peak_committed_mb or 0, mem.get('committed_mb') or 0)
        if vram.get('committed_mb') is not None:
            self.peak_vram_committed_mb = max(self.peak_vram_committed_mb or 0, vram['committed_mb'])
        if host.get('metrics_available') and host.get('total_mb') and host.get('available_mb') is not None:
            self.peak_host_used_mb = max(self.peak_host_used_mb or 0, host['total_mb'] - host['available_mb'])
        self.peak_queued = max(self.peak_queued, (snap.get('queue') or {}).get('queued', 0))

    def stop(self):
        self.stop_event.set()
        self.join(timeout=self.interval + 5)

    def summary(self):
        no = 'no resources sample' if not self.samples else None
        return {'samples': self.samples, 'sample_failures': self.failures,
                'peak_memory_pressure': label(self.peak_pressure, 'measured', self.pressure_source or no),
                'peak_committed_mb': label(self.peak_committed_mb if self.samples else None, 'measured', no, 'MB'),
                'peak_vram_committed_mb': label(self.peak_vram_committed_mb, 'measured',
                                                None if self.peak_vram_committed_mb is not None else
                                                'not a dedicated-VRAM pool', 'MB'),
                'peak_host_used_mb': label(self.peak_host_used_mb, 'measured',
                                           None if self.peak_host_used_mb is not None else
                                           'server host telemetry unavailable', 'MB'),
                'peak_queued_jobs': label(self.peak_queued if self.samples else None, 'measured', no)}


# ---------------------------------------------------------------- workloads --------------------------------------
class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = Counter()
        self.series = {k: [] for k in ('e2e_ms', 'queue_wait_ms', 'rtf', 'diarize_ms', 'live_ack_ms', 'live_lag_ms')}
        self.peak_backlog = None

    def add(self, key, value):
        with self.lock:
            self.series[key].append(value)

    def count(self, key, n=1):
        with self.lock:
            self.counts[key] += n

    def fail(self, msg):
        kind, code = classify(msg)
        self.count('rejections' if kind == 'rejection' else 'errors')
        self.count(f'{kind}:{code}')
        return False

    def backlog(self, frames):
        with self.lock:
            self.peak_backlog = frames if self.peak_backlog is None else max(self.peak_backlog, frames)


def wait_job(client, job_id, args, rec):
    """Polls status: returns (snapshot, queue_wait_sec, run_sec); waits are estimated at poll resolution."""
    start = time.monotonic()
    started = None
    end = start + args.timeout
    while time.monotonic() < end:
        msg = client.call('status', job_id=job_id)
        if msg.get('type') == 'error':
            rec.fail(msg)
            return None, None, None
        snap = msg['snapshot']
        if started is None and snap.get('type') != 'queued':
            started = time.monotonic()
        if snap.get('type') in ('done', 'error'):
            now = time.monotonic()
            return snap, (started or now) - start, now - (started or now)
        time.sleep(args.poll_interval)
    rec.count('errors')
    rec.count('error:timeout')
    client.call('cancel', job_id=job_id)
    return None, None, None


def upload(client, fixture, rec, chunk=1 << 20):
    ack = client.call('artifact.create', size=fixture['size'], sha256=fixture['sha256'])
    if ack.get('type') != 'ack':
        return rec.fail(ack)
    aid, data = ack['artifact_id'], fixture['bytes']
    for offset in range(0, len(data), chunk):
        put = client.send_frame({'artifact_id': aid, 'offset': offset}, data[offset:offset + chunk])
        if put.get('type') != 'ack':
            client.call('artifact.abort', artifact_id=aid)
            return rec.fail(put)
    done = client.call('artifact.commit', artifact_id=aid)
    return aid if done.get('type') == 'ack' else rec.fail(done)


def run_batch(client, fixture, args, rec):
    rec.count('attempts')
    t0 = time.monotonic()
    aid = upload(client, fixture, rec)
    if not aid:
        return False
    params = {'language': args.language, 'diarize': False}
    ack = client.call('submit', kind='transcription', artifact_id=aid, params=params)
    if ack.get('type') != 'ack':
        return rec.fail(ack)
    snap, wait, run = wait_job(client, ack['job_id'], args, rec)
    if snap is None:
        return False
    if snap['type'] == 'error':
        rec.count('errors')
        rec.count('error:job_error')
        return False
    rec.add('queue_wait_ms', round(wait * 1000, 1))
    if fixture['duration_sec']:
        rec.add('rtf', round(run / fixture['duration_sec'], 4))
    if args.diarize:
        d0 = time.monotonic()
        dack = client.call('submit', kind='diarization', params={'source_job_id': ack['job_id']})
        if dack.get('type') != 'ack':
            return rec.fail(dack)
        dsnap, _, drun = wait_job(client, dack['job_id'], args, rec)
        if dsnap is None or dsnap['type'] == 'error':
            if dsnap is not None:
                rec.count('errors')
            return False
        rec.add('diarize_ms', round((time.monotonic() - d0) * 1000, 1))
    rec.add('e2e_ms', round((time.monotonic() - t0) * 1000, 1))
    rec.count('completions')
    return True


def run_live(client, fixture, args, rec, index):
    rec.count('attempts')
    sid = f'bench-{index}-{int(time.monotonic() * 1000) % 10 ** 9}'
    ack = client.call('live.start', session_id=sid, options={'language': args.language, 'diarize': False})
    if ack.get('type') != 'ack':
        return rec.fail(ack)
    ready_by = time.monotonic() + args.timeout
    while True:   # engines load in their own worker: audio is only sent once the session reports ready
        st = client.call('live.status', session_id=sid)
        state = st.get('state') if st.get('type') == 'ack' else 'failed'
        if state == 'ready':
            break
        if state in ('failed', 'stopped', 'cancelled') or time.monotonic() > ready_by:
            client.call('live.cancel', session_id=sid)
            rec.count('errors')
            rec.count(f'error:live_{state or "timeout"}')
            return False
        time.sleep(args.poll_interval)
    pcm, step = fixture['pcm'], int(LIVE_RATE * FRAME_SEC) * 2
    t0, seq = time.monotonic(), 0
    try:
        for offset in range(0, min(len(pcm), int(args.live_seconds * LIVE_RATE) * 2), step):
            seq += 1
            due = t0 + (seq - 1) * FRAME_SEC
            time.sleep(max(0.0, due - time.monotonic()))   # real-time pacing
            sent = time.monotonic()
            msg = client.send_frame({'op': 'live.audio', 'session_id': sid, 'seq': seq, 'format': LIVE_FORMAT},
                                    pcm[offset:offset + step])
            if msg.get('type') != 'ack':
                rec.fail(msg)
                return False
            rec.add('live_ack_ms', round((time.monotonic() - sent) * 1000, 1))
            if seq % max(1, int(1 / FRAME_SEC)) == 0:
                st = client.call('live.status', session_id=sid)
                if st.get('type') == 'ack' and st.get('processed_seq') is not None:
                    backlog = (st.get('received_seq') or 0) - (st.get('processed_seq') or 0)
                    rec.backlog(backlog)
                    rec.add('live_lag_ms', round(backlog * FRAME_SEC * 1000, 1))
        stop = client.call('live.stop', session_id=sid)
        if stop.get('type') != 'ack':
            return rec.fail(stop)
        rec.add('e2e_ms', round((time.monotonic() - t0) * 1000, 1))
        rec.count('completions')
        return True
    except Exception:
        client.call('live.cancel', session_id=sid)
        raise


def run_llm(client, args, rec):
    rec.count('attempts')
    t0 = time.monotonic()
    ack = client.call('submit', kind='llm', params={'messages': [{'role': 'user', 'content': args.llm_prompt}]})
    if ack.get('type') != 'ack':
        return rec.fail(ack)
    snap, wait, _ = wait_job(client, ack['job_id'], args, rec)
    if snap is None or snap['type'] == 'error':
        if snap is not None:
            rec.count('errors')
        return False
    rec.add('queue_wait_ms', round(wait * 1000, 1))
    rec.add('e2e_ms', round((time.monotonic() - t0) * 1000, 1))
    rec.count('completions')
    return True


def ollama_probe(args):
    """TTFT and tokens/s straight from Ollama's streaming API; memory release only with /api/ps evidence."""
    base = args.ollama_url.rstrip('/')
    out = {'model': args.llm_model}
    def ps():
        try:
            with urllib.request.urlopen(base + '/api/ps', timeout=args.timeout) as r:
                return [m.get('name') for m in json.loads(r.read()).get('models', [])]
        except (OSError, ValueError):
            return None
    out['resident_before'] = ps()
    body = json.dumps({'model': args.llm_model, 'prompt': args.llm_prompt, 'stream': True}).encode()
    req = urllib.request.Request(base + '/api/generate', body, {'Content-Type': 'application/json'})
    t0 = time.monotonic()
    first = final = None
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            for line in r:
                if not line.strip():
                    continue
                msg = json.loads(line)
                if msg.get('error'):
                    raise RuntimeError(msg['error'])
                if first is None and msg.get('response'):
                    first = time.monotonic()
                if msg.get('done'):
                    final = msg
                    break
    except (OSError, ValueError, RuntimeError) as exc:
        out['error'] = f'{type(exc).__name__}: {exc}'[:200]
    out['ttft_ms'] = label(round((first - t0) * 1000, 1) if first else None, 'measured',
                           None if first else 'no token streamed', 'ms')
    ev, ed = (final or {}).get('eval_count'), (final or {}).get('eval_duration')
    out['tokens_per_sec'] = label(round(ev / (ed / 1e9), 2) if ev and ed else None, 'measured',
                                  None if ev and ed else 'Ollama did not report eval_count/eval_duration', 'tok/s')
    out['load_ms'] = label(round(final['load_duration'] / 1e6, 1) if final and final.get('load_duration') else None,
                           'measured', None if final and final.get('load_duration') else 'not reported', 'ms')
    after = ps()
    out['resident_after'] = after
    out['memory_released'] = ({'value': None, 'label': 'unavailable', 'reason': '/api/ps unreachable'}
                              if after is None else
                              label(args.llm_model not in after, 'measured', 'from Ollama /api/ps listing'))
    return out


# ---------------------------------------------------------------- levels -----------------------------------------
def level_result(concurrency, rec, sampler, require_telemetry, healthy, thresholds):
    s = rec.series
    result = {'concurrency': concurrency, 'attempts': rec.counts['attempts'], 'errors': rec.counts['errors'],
              'rejections': rec.counts['rejections'], 'completions': rec.counts['completions'],
              'error_codes': {k: v for k, v in rec.counts.items() if ':' in k},
              'e2e_ms': percentiles(s['e2e_ms']), 'queue_wait_ms': percentiles(s['queue_wait_ms']),
              'rtf': percentiles(s['rtf']), 'diarize_ms': percentiles(s['diarize_ms']),
              'live_ack_ms': percentiles(s['live_ack_ms']), 'live_lag_ms': percentiles(s['live_lag_ms']),
              'peak_live_backlog_frames': rec.peak_backlog, 'peak_memory_pressure': sampler.peak_pressure,
              'require_telemetry': require_telemetry, 'server_unhealthy': not healthy,
              'resources': sampler.summary(),
              'labels': {'e2e_ms': 'measured (client clock)', 'queue_wait_ms': 'estimated (poll interval)',
                         'rtf': 'estimated (run time / audio duration, poll interval)',
                         'live_ack_ms': 'measured', 'live_lag_ms': 'estimated (backlog x frame length)'}}
    result['stopped'], result['stop_reasons'] = ramp_decision(result, thresholds)
    return result


def run_level(args, key, fixture, concurrency, kinds):
    rec = Recorder()
    make = lambda owner: Client(args.endpoint, key, owner, args.timeout)  # noqa: E731
    sampler = Sampler(make, args.sample_interval)
    sampler.start()

    def worker(i):
        client = make(f'bench-{i}')
        try:
            for _ in range(args.repetitions):
                kind = kinds[i % len(kinds)]
                try:
                    if kind == 'batch':
                        run_batch(client, fixture, args, rec)
                    elif kind == 'live':
                        run_live(client, fixture, args, rec, i)
                    else:
                        run_llm(client, args, rec)
                except (TimeoutError, OSError) as exc:
                    rec.count('errors')
                    rec.count(f'error:{type(exc).__name__}')
        finally:
            client.close()

    try:
        with ThreadPoolExecutor(concurrency) as pool:
            for fut in [pool.submit(worker, i) for i in range(concurrency)]:
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001 - a failed connection counts, never crashes the ramp
                    rec.count('errors')
                    rec.count(f'error:{type(exc).__name__}')
    finally:
        sampler.stop()
    healthy = health(args.endpoint, args.timeout) is not None
    return level_result(concurrency, rec, sampler, args.require_telemetry, healthy, thresholds(args))


def thresholds(args):
    return {'max_error_rate': args.max_error_rate, 'max_p95_e2e_ms': args.max_p95_ms,
            'max_memory_pressure': args.max_memory_pressure, 'max_live_backlog_frames': args.max_live_backlog,
            'max_rtf': args.max_rtf, 'max_rejection_rate': args.max_rejection_rate}


def resources_now(args, key):
    client = Client(args.endpoint, key, 'bench-probe', args.timeout)
    try:
        msg = client.call('resources')
        return msg.get('resources') if msg.get('type') == 'ack' else None
    finally:
        client.close()


def model_mode(args, key, fixture):
    """Cold vs warm: a load counts as cold only if the server's own model load counter went up (evidence)."""
    runs = []
    for i in range(args.warmup + args.repetitions):
        before = (resources_now(args, key) or {}).get('models') or {}
        rec = Recorder()
        client = Client(args.endpoint, key, 'bench-model', args.timeout)
        try:
            ok = run_batch(client, fixture, args, rec)
        finally:
            client.close()
        after = (resources_now(args, key) or {}).get('models') or {}
        loaded = sorted(n for n, m in after.items() if m.get('loads', 0) > (before.get(n) or {}).get('loads', 0))
        runs.append({'run': i + 1, 'warmup': i < args.warmup, 'ok': ok,
                     'e2e_ms': label(rec.series['e2e_ms'][0] if rec.series['e2e_ms'] else None, 'measured',
                                     None if ok else 'run failed', 'ms'),
                     'kind': 'cold' if loaded else 'warm', 'models_loaded': loaded,
                     'kind_label': 'measured (server model load counter)'})
    measured = [r for r in runs if not r['warmup'] and r['ok']]
    return {'runs': runs,
            'cold_ms': percentiles([r['e2e_ms']['value'] for r in measured if r['kind'] == 'cold']),
            'warm_ms': percentiles([r['e2e_ms']['value'] for r in measured if r['kind'] == 'warm']),
            'resident_models': {n: {k: m.get(k) for k in ('state', 'loads', 'cost_mb')} for n, m in
                                ((resources_now(args, key) or {}).get('models') or {}).items()}}


def recovery_mode(args, key, fixture):
    """Cancel a running transcription and check that reservations return to baseline (counts only)."""
    base = resources_now(args, key) or {}
    client = Client(args.endpoint, key, 'bench-recovery', args.timeout)
    out = {'baseline_committed_mb': (base.get('memory') or {}).get('committed_mb')}
    rec = Recorder()
    try:
        aid = upload(client, fixture, rec)
        ack = client.call('submit', kind='transcription', artifact_id=aid,
                          params={'language': args.language, 'diarize': False}) if aid else {}
        if ack.get('type') != 'ack':
            out['error'] = 'could not start a job to cancel'
            return out
        time.sleep(args.recovery_delay)
        cancel = client.call('cancel', job_id=ack['job_id'])
        out['cancel_reply'] = {k: cancel.get(k) for k in ('type', 'status', 'previous_status', 'confirmed')}
        t0 = time.monotonic()
        settled = None
        while time.monotonic() - t0 < args.timeout:
            snap = resources_now(args, key) or {}
            running = snap.get('running') or {}
            if running.get('cancel_pending', 0) == 0 and (snap.get('memory') or {}).get('committed_mb') == \
                    out['baseline_committed_mb']:
                settled = time.monotonic() - t0
                break
            time.sleep(args.poll_interval)
        out['release_sec'] = label(round(settled, 3) if settled is not None else None, 'estimated',
                                   None if settled is not None else 'reservations did not return to baseline '
                                   'within the timeout (may be held until termination is confirmed)', 's')
        out['healthy_after'] = health(args.endpoint, args.timeout) is not None
    finally:
        client.close()
    out['counts'] = dict(rec.counts)
    return out


# ---------------------------------------------------------------- reports ----------------------------------------
def text_report(report):
    lines = [f"T13C benchmark report - mode {report['mode']} - {report['created']}",
             f"host: {report['host']['system']} {report['host']['machine']} cpus={report['host']['cpu_count']} "
             f"unified={report['host'].get('unified_memory')}"]
    for w in report.get('warnings', []):
        lines.append(f'WARNING: {w}')
    if report.get('dry_run'):
        lines.append('DRY RUN: nothing was sent to a server. Re-run with --enable-real to execute this plan:')
        lines.append(json.dumps(report['plan'], indent=2))
    for lv in report.get('levels', []):
        e2e, q = lv['e2e_ms'], lv['queue_wait_ms']
        lines.append(f"level {lv['concurrency']}: n={lv['attempts']} ok={lv['completions']} err={lv['errors']} "
                     f"rejected={lv['rejections']} e2e p50/p95/p99={e2e['p50']}/{e2e['p95']}/{e2e['p99']} ms "
                     f"(n={e2e['n']}) queue p95={q['p95']} ms pressure={lv['peak_memory_pressure']} "
                     f"{'STOP: ' + '; '.join(lv['stop_reasons']) if lv['stopped'] else 'pass'}")
    for name in ('model', 'recovery', 'ollama'):
        if report.get(name):
            lines.append(f'{name}: ' + json.dumps(report[name], default=str)[:2000])
    rec = report.get('recommendations')
    if rec:
        lines.append('recommendations (advisory, not applied): ' + rec.get('summary', ''))
        for r in rec.get('recommendations', []):
            lines.append(f"  - {r['setting']} = {r['value']}: {r['why']}")
    return '\n'.join(lines) + '\n'


def write_reports(out_dir, report, secret):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = redact(report, secret)
    written = []
    for name, body in (('report.json', json.dumps(report, indent=2, default=str)),
                       ('report.txt', text_report(report)),
                       ('recommendations.json', json.dumps(report.get('recommendations') or {}, indent=2))):
        path = out_dir / name
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(body, encoding='utf-8')
        os.replace(tmp, path)
        written.append(str(path))
    return written


# ---------------------------------------------------------------- CLI --------------------------------------------
def parse_levels(text):
    levels = sorted({int(x) for x in str(text).split(',') if x.strip()})
    if not levels or levels[0] < 1:
        raise argparse.ArgumentTypeError('levels must be positive integers, e.g. 1,2,4')
    return levels


def build_parser():
    p = argparse.ArgumentParser(description='Portable real-model benchmark harness (T13C).')
    p.add_argument('--mode', choices=MODES, default='hardware')
    p.add_argument('--endpoint', default=os.environ.get('WX_BENCHMARK_ENDPOINT', 'http://127.0.0.1:8000'))
    p.add_argument('--api-key-env', default='WX_API_KEY', help='environment variable holding the API key')
    p.add_argument('--api-key-file', help='file whose first line is the API key (never printed)')
    p.add_argument('--fixture', help='audio file you supply (WAV recommended; 16 kHz mono s16le for live)')
    p.add_argument('--language', default=None, help='language code, or omit for auto')
    p.add_argument('--models', default=None, help='comma list of model names you expect the server to use '
                                                  '(checked and reported; the harness never switches models)')
    p.add_argument('--device', default=None, help='device you expect (auto/cpu/cuda/mps; checked, not applied)')
    p.add_argument('--levels', type=parse_levels, default=[1, 2])
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--repetitions', type=int, default=1)
    p.add_argument('--timeout', type=float, default=600.0)
    p.add_argument('--poll-interval', type=float, default=0.5)
    p.add_argument('--sample-interval', type=float, default=1.0)
    p.add_argument('--live-seconds', type=float, default=30.0)
    p.add_argument('--diarize', action='store_true', help='also time a diarization job per batch run')
    p.add_argument('--llm', action='store_true', help='include server LLM jobs in mixed/stress modes')
    p.add_argument('--llm-prompt', default='Reply with one short sentence.')
    p.add_argument('--llm-model', default=None, help='Ollama model for the direct TTFT probe (explicit, never guessed)')
    p.add_argument('--ollama-url', default=None, help='Ollama base URL for the TTFT/tokens-per-second probe')
    p.add_argument('--recovery-delay', type=float, default=2.0)
    p.add_argument('--max-error-rate', type=float, default=DEFAULT_THRESHOLDS['max_error_rate'])
    p.add_argument('--max-rejection-rate', type=float, default=DEFAULT_THRESHOLDS['max_rejection_rate'])
    p.add_argument('--max-p95-ms', type=float, default=None)
    p.add_argument('--max-memory-pressure', type=float, default=DEFAULT_THRESHOLDS['max_memory_pressure'])
    p.add_argument('--max-live-backlog', type=int, default=DEFAULT_THRESHOLDS['max_live_backlog_frames'])
    p.add_argument('--max-rtf', type=float, default=None)
    p.add_argument('--require-telemetry', action='store_true', help='stop the ramp when memory pressure is unknown')
    p.add_argument('--out', default=None, help='output folder (default runtime/benchmarks/<timestamp>)')
    p.add_argument('--enable-real', action='store_true', help='actually contact the server/models')
    return p


def read_key(args):
    if args.api_key_file:
        return Path(args.api_key_file).read_text(encoding='utf-8').splitlines()[0].strip()
    return os.environ.get(args.api_key_env) or ''


def check_out_dir(out):
    path = Path(out).resolve()
    if path.name == 'config.json' or path.suffix:
        raise SystemExit('--out must be a folder; the harness never writes config files')
    return path


def plan(args):
    kinds = {'live': ['live'], 'batch': ['batch'], 'mixed': ['batch', 'live'] + (['llm'] if args.llm else []),
             'stress': ['batch', 'live'] + (['llm'] if args.llm else [])}.get(args.mode, [args.mode])
    return {'mode': args.mode, 'endpoint': args.endpoint, 'workloads': kinds, 'levels': args.levels,
            'warmup': args.warmup, 'repetitions': args.repetitions, 'fixture': args.fixture,
            'language': args.language, 'expected_models': args.models, 'expected_device': args.device,
            'diarize': args.diarize, 'ollama_probe': bool(args.ollama_url and args.llm_model),
            'thresholds': thresholds(args), 'timeout_sec': args.timeout}


def expectations(args, snap):
    warnings = []
    if not snap:
        return ['could not read server resources; model/device expectations unchecked']
    if args.models:
        have = set((snap.get('models') or {}).keys())
        missing = [m for m in args.models.split(',') if m.strip() and m.strip() not in have]
        if missing and have:
            warnings.append(f'expected models not registered on the server: {missing} (server has {sorted(have)}); '
                            'results describe the server models, not the expected ones')
    if args.device:
        kind = (snap.get('accelerator') or {}).get('kind')
        if kind and args.device in ('mps',) and kind != 'apple_unified':
            warnings.append(f'expected device {args.device} but server accelerator is {kind}')
        if kind and args.device == 'cpu' and kind != 'cpu':
            warnings.append(f'expected cpu but server accelerator is {kind}')
    return warnings


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = check_out_dir(args.out or ROOT / 'runtime' / 'benchmarks' /
                            datetime.now().strftime('%Y%m%d-%H%M%S'))
    key = read_key(args)
    real = args.enable_real or os.environ.get('WX_BENCHMARK_REAL') == '1'
    report = {'tool': 'T13C benchmark', 'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'mode': args.mode, 'host': host_info(args.device), 'warnings': [], 'levels': [],
              'physical_validation': 'pending unless this report came from the target machine'}
    if args.mode != 'hardware' and not real:
        report['dry_run'], report['plan'] = True, plan(args)
    elif args.mode != 'hardware':
        if not key:
            raise SystemExit(f'no API key: set {args.api_key_env} or pass --api-key-file')
        if not args.fixture:
            raise SystemExit('--fixture is required for this mode (supply your own audio file)')
        fixture = load_fixture(args.fixture)
        report['fixture'] = {k: fixture[k] for k in ('path', 'size', 'sha256', 'duration_sec', 'live_reason')}
        if args.mode in ('live', 'mixed', 'stress') and fixture['pcm'] is None:
            raise SystemExit(fixture['live_reason'])
        if health(args.endpoint, args.timeout) is None:
            raise SystemExit(f'server at {args.endpoint} did not answer /healthz')
        snap = resources_now(args, key)
        report['server_resources_before'] = snap
        report['warnings'] += expectations(args, snap)
        if args.mode == 'model':
            report['model'] = model_mode(args, key, fixture)
        elif args.mode == 'recovery':
            report['recovery'] = recovery_mode(args, key, fixture)
        else:
            kinds = plan(args)['workloads']
            for n in args.levels:
                result = run_level(args, key, fixture, n, kinds)
                report['levels'].append(result)
                print(f"level {n}: ok={result['completions']} err={result['errors']} "
                      f"{'STOP' if result['stopped'] else 'pass'}", flush=True)
                if result['stopped']:
                    break
            report['recommendations'] = recommend(report['levels'], args.mode)
        if args.ollama_url and args.llm_model:
            report['ollama'] = ollama_probe(args)
        report['server_resources_after'] = resources_now(args, key)
    written = write_reports(out_dir, report, key)
    print('\n'.join(written))
    return 0


if __name__ == '__main__':
    sys.exit(main())
