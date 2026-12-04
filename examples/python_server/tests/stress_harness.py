"""Fixture-only stress harness for the /v1/ai socket (T13B).

It measures the Python server's own orchestration under a mixed workload: live sessions, LLM jobs, artifact uploads
and a deliberately slow subscriber. The engines are fixtures (FakeLiveEngine, a delayed mocked Ollama); no model is
loaded and no hardware is exercised. Its numbers are NOT AI or model capacity; T13C measures that.

    python tests/stress_harness.py --levels 1,4,8 --duration 3 [--llm-ms 20] [--json out.json]
"""
import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient

from server.api.app import create_app
from test_ai_live import FORMAT, PCM, FakeLiveEngine
from test_ai_socket import CHAT, KEY, GateLLM, Peer, frame
from test_server import configuration

LABEL = 'fixture only - orchestration overhead with fake engines and a mocked Ollama; NOT AI capacity'
OPS = ('live', 'llm', 'upload')


class DelayedLLM(GateLLM):
    def __init__(self, delay):
        super().__init__()
        self.delay = delay

    async def chat(self, payload):
        await asyncio.sleep(self.delay)
        return await super().chat(payload)


class Worker:
    def __init__(self, client, owner, deadline, timeout):
        ws = client.websocket_connect('/v1/ai')
        ws.__enter__()
        self.ws = ws
        ws.send_json({'v': 1, 'id': 'h', 'op': 'hello', 'api_key': KEY})
        if ws.receive_json().get('type') != 'ack':
            raise RuntimeError('hello rejected')
        self.peer, self.owner, self.deadline, self.timeout = Peer(ws), owner, deadline, timeout
        self.n = 0
        self.latency = defaultdict(list)
        self.errors = Counter()

    def call(self, op, **kw):
        self.n += 1
        rid = f'r{self.n}'
        msg = self.peer.call(rid, op, owner=self.owner, **kw)
        self.peer.kept.clear()   # this worker does not consume pushed events; keep memory bounded
        return msg

    def fail(self, msg):
        err = msg.get('error') or {}
        kind = 'backpressure' if err.get('status') in (429, 503) else 'failure'
        self.errors[f"{kind}:{err.get('code', 'unknown')}"] += 1
        return False

    def poll(self, op, done, **kw):
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            msg = self.call(op, **kw)
            if msg['type'] == 'error':
                return self.fail(msg)
            if done(msg):
                return msg
            time.sleep(.01)
        self.errors['failure:timeout'] += 1
        return False

    def op_llm(self):
        ack = self.call('submit', kind='llm', params=CHAT)
        if ack['type'] != 'ack':
            return self.fail(ack)
        snap = self.poll('status', lambda m: m['snapshot']['type'] in ('done', 'error'), job_id=ack['job_id'])
        if snap and snap['snapshot']['type'] == 'error':
            self.errors['failure:job_error'] += 1
            return False
        return bool(snap)

    def op_upload(self):
        data = b'stress-artifact-' * 64
        ack = self.call('artifact.create', size=len(data), sha256=hashlib.sha256(data).hexdigest())
        if ack['type'] != 'ack':
            return self.fail(ack)
        self.n += 1
        rid = f'r{self.n}'
        self.peer.ws.send_bytes(frame({'id': rid, 'owner': self.owner, 'artifact_id': ack['artifact_id'],
                                       'offset': 0}, data))
        put = self.peer.reply(rid)
        if put['type'] != 'ack':
            return self.fail(put)
        done = self.call('artifact.commit', artifact_id=ack['artifact_id'])
        return done['type'] == 'ack' or self.fail(done)

    def op_live(self):
        sid = f's{self.n}'
        ack = self.call('live.start', session_id=sid)
        if ack['type'] != 'ack':
            return self.fail(ack)
        if not self.poll('live.status', lambda m: m['state'] in ('ready', 'failed'), session_id=sid):
            self.call('live.cancel', session_id=sid)
            return False
        seq = 1
        end = time.monotonic() + self.timeout
        while seq <= 3 and time.monotonic() < end:
            self.n += 1
            rid = f'r{self.n}'
            self.peer.ws.send_bytes(frame({'id': rid, 'op': 'live.audio', 'owner': self.owner, 'session_id': sid,
                                           'seq': seq, 'format': FORMAT}, PCM))
            msg = self.peer.reply(rid)
            if msg['type'] == 'ack':
                seq += 1
            elif msg['error']['code'] in ('rate_exceeded', 'live_overloaded'):
                time.sleep(msg['error'].get('retry_after') or .02)
            else:
                self.fail(msg)
                break
        stop = self.call('live.stop', session_id=sid)
        return stop['type'] == 'ack' or self.fail(stop)

    def run(self, index):
        k = index
        while time.monotonic() < self.deadline:
            op = OPS[k % len(OPS)]
            k += 1
            started = time.perf_counter()
            try:
                ok = getattr(self, 'op_' + op)()
            except Exception as error:   # a harness or socket fault is recorded, never hidden
                self.errors[f'failure:exception:{type(error).__name__}'] += 1
                ok = False
            if ok:
                self.latency[op].append(time.perf_counter() - started)

    def close(self):
        if self.ws is None:
            return
        ws, self.ws = self.ws, None
        try:
            ws.__exit__(None, None, None)
        except Exception:
            pass


def sample(service, stop, samples):
    while not stop.is_set():
        try:
            res = service.resource_status()
            samples.append({'queued': res['queue']['queued'], 'running': res['running']['jobs'],
                            'reserved_mb': sum(v.get('reserved_mb', 0) for v in res['reservations'].values()),
                            'committed_mb': res['memory']['committed_mb'], 'live': res['live']['active']})
        except Exception:
            pass
        stop.wait(.05)


def idle(service, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        res = service.resource_status()
        if not res['reservations'] and res['running']['jobs'] == 0 and res['queue']['queued'] == 0 \
                and res['live']['active'] == 0 and not service.sessions:
            return True
        time.sleep(.05)
    return False


def pct(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))] * 1000, 1)


def run_level(client, service, level, duration, timeout):
    deadline = time.monotonic() + duration
    workers = []
    try:   # every socket is closed even if a level aborts; an open one would block TestClient shutdown forever
        for i in range(level):
            workers.append(Worker(client, f'stress-{level}-{i}', deadline, timeout))
        slow = Worker(client, f'stress-{level}-slow', deadline, timeout)
        workers.append(slow)
        return _drive(service, workers, level, duration, timeout)
    finally:
        for w in workers:
            w.close()


def _drive(service, sockets, level, duration, timeout):
    *workers, slow = sockets
    for _ in range(3):   # a subscriber that never reads its socket while others work
        job = slow.call('submit', kind='llm', params=CHAT)
        if job['type'] == 'ack':
            slow.peer.send('sub', 'subscribe', owner=slow.owner, job_id=job['job_id'])
    samples, stop = [], threading.Event()
    sampler = threading.Thread(target=sample, args=(service, stop, samples), daemon=True)
    tracemalloc.reset_peak()
    sampler.start()
    started = time.monotonic()
    threads = [threading.Thread(target=w.run, args=(i,), daemon=True) for i, w in enumerate(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(duration + timeout * 4)
    hung = sum(t.is_alive() for t in threads)
    elapsed = time.monotonic() - started
    for w in sockets:
        w.close()
    clean = idle(service, timeout)
    stop.set()
    sampler.join(1)
    errors, latency = Counter(), defaultdict(list)
    for w in workers:
        errors.update(w.errors)
        for op, values in w.latency.items():
            latency[op].extend(values)
    completed = sum(len(v) for v in latency.values())
    return {
        'concurrency': level, 'seconds': round(elapsed, 2), 'completed_ops': completed,
        'ops_per_sec': round(completed / elapsed, 1) if elapsed else None,
        'latency_ms': {op: {'n': len(v), 'p50': pct(v, .5), 'p95': pct(v, .95),
                            'mean': round(statistics.fmean(v) * 1000, 1)} for op, v in sorted(latency.items())},
        'errors': dict(sorted(errors.items())),
        'failures': sum(n for key, n in errors.items() if key.startswith('failure:')),
        'max_queue_depth': max((s['queued'] for s in samples), default=0),
        'max_running': max((s['running'] for s in samples), default=0),
        'max_reserved_mb': max((s['reserved_mb'] for s in samples), default=0),
        'max_live_sessions': max((s['live'] for s in samples), default=0),
        'python_heap_peak_mb': round(tracemalloc.get_traced_memory()[1] / 2 ** 20, 1),
        'hung_workers': hung, 'cleanup_ok': clean,
    }


def run(levels=(1, 4, 8), duration=3.0, timeout=20.0, llm_ms=20, **settings):
    tracemalloc.start()
    temp = tempfile.TemporaryDirectory()
    report = {'label': LABEL, 'levels': []}
    # One trusted socket per worker plus the slow subscriber; the server's default cap (8) is a deliberate limit.
    settings.setdefault('ai_max_connections', max(levels) + 1)
    try:
        app = create_app(configuration(Path(temp.name), **settings), FakeLiveEngine(), DelayedLLM(llm_ms / 1000))
        with TestClient(app) as client:
            service = app.state.service
            for level in levels:
                report['levels'].append(run_level(client, service, level, duration, timeout))
    finally:
        tracemalloc.stop()
        temp.cleanup()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--levels', default='1,4,8', help='comma-separated concurrent connections per step')
    parser.add_argument('--duration', type=float, default=3.0, help='seconds of load per level')
    parser.add_argument('--timeout', type=float, default=20.0, help='per-operation and cleanup bound, seconds')
    parser.add_argument('--llm-ms', type=int, default=20, help='mocked Ollama latency per chat call')
    parser.add_argument('--json', help='also write the report to this file')
    args = parser.parse_args(argv)
    levels = [int(x) for x in args.levels.split(',') if x.strip()]
    if not levels or min(levels) < 1 or max(levels) > 64 or args.duration <= 0 or args.duration > 120:
        parser.error('levels must be 1..64 and duration 0..120 s (bounded runs only)')
    report = run(levels, args.duration, args.timeout, args.llm_ms)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding='utf-8')
    return 0 if all(r['cleanup_ok'] and not r['hung_workers'] for r in report['levels']) else 1


if __name__ == '__main__':
    sys.exit(main())
