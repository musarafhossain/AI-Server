"""Time real file uploads against the running local server; keep credentials private."""
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
config = json.loads((ROOT / 'examples/python_server/runtime/config.json').read_text())
headers = {'X-API-Key': config['api_key'], 'X-User-ID': 'audio-benchmark'}
base = 'http://127.0.0.1:8765'


def request(path, data=None):
    req = urllib.request.Request(base + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


results = []
for path in [OUT / 'jfk.flac', OUT / 'vosk_test.wav', ROOT / 'test_audio/nl_radio_interview.wav']:
    data = path.read_bytes()
    before = request('/v1/status')
    start = time.perf_counter()
    accepted = request('/v1/transcriptions', data)
    upload_seconds = time.perf_counter() - start
    print(f'Submitted {path.name}: {accepted["job_id"]}', flush=True)
    running_at = None
    next_progress = 0
    while True:
        job = request(accepted['status_url'])
        elapsed = time.perf_counter() - start
        if job['status'] == 'running' and running_at is None:
            running_at = job['updated']
        if elapsed >= next_progress:
            print(f'{path.name}: {job["status"]}, elapsed {elapsed:.1f}s', flush=True)
            next_progress = elapsed + 30
        if job['status'] in ('completed', 'failed', 'cancelled'):
            break
        if elapsed > 7500:
            raise TimeoutError(f'Job still pending: {accepted["job_id"]}')
        time.sleep(0.25)
    result = job.get('result') or {}
    duration = result.get('duration')
    record = {
        'file': path.name, 'job_id': accepted['job_id'], 'status': job['status'],
        'audio_seconds': duration, 'end_to_end_seconds': round(elapsed, 3),
        'upload_seconds': round(upload_seconds, 3),
        'queue_seconds': round(running_at - job['created'], 3) if running_at else None,
        'processing_seconds': round(job['updated'] - running_at, 3) if running_at else None,
        'realtime_factor': round(elapsed / duration, 3) if duration else None,
        'model': result.get('model'), 'device': result.get('device'),
        'language': result.get('language'), 'diarize': True,
        'speakers': result.get('speakers'), 'error': job.get('error'),
        'server_status_before': before,
    }
    (OUT / (path.stem + '_result.json')).write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding='utf-8')
    results.append(record)
    (OUT / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(record), flush=True)
