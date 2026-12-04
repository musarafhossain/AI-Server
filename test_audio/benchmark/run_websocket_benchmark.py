"""Benchmark real uploads through completion using WebSocket events, without job polling."""
import json
from pathlib import Path
import time
import urllib.request

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
config = json.loads((ROOT / 'examples/python_server/runtime/config.json').read_text())
headers = {'X-API-Key': config['api_key'], 'X-User-ID': 'websocket-benchmark'}
base = 'http://127.0.0.1:8765'


def request(path, data=None):
    with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers=headers), timeout=60) as response:
        return json.load(response)


before = request('/v1/status')
print('Initial server status:', before, flush=True)
records = []
for path in [OUT / 'jfk.flac', OUT / 'vosk_test.wav', ROOT / 'test_audio/nl_radio_interview.wav']:
    audio = path.read_bytes()
    started = time.perf_counter()
    accepted = request('/v1/transcriptions?diarize=true', audio)
    uploaded = time.perf_counter() - started
    events = []
    with connect('ws://127.0.0.1:8765' + accepted['events_url'], additional_headers=headers, max_size=None) as socket:
        while True:
            event = json.loads(socket.recv(timeout=120))
            elapsed = time.perf_counter() - started
            events.append({'elapsed_seconds': round(elapsed, 3), **event})
            print(path.name, round(elapsed, 2), event['type'], event.get('stage', ''), event.get('value', ''), flush=True)
            if event['type'] in ('done', 'error'):
                break
    result = event.get('result') or {}
    duration = result.get('duration')
    progress = [e for e in events if e['type'] == 'progress']
    record = {
        'file': path.name, 'job_id': accepted['job_id'], 'status': event['status'],
        'audio_seconds': duration, 'end_to_end_seconds': round(elapsed, 3),
        'upload_seconds': round(uploaded, 3), 'model': result.get('model'),
        'device': result.get('device'), 'language': result.get('language'),
        'speakers': result.get('speakers'), 'diarize': True,
        'progress_events': len(progress), 'stages': list(dict.fromkeys(e['stage'] for e in progress)),
        'realtime_factor': round(elapsed / duration, 3) if duration else None,
        'error': event.get('error'),
    }
    (OUT / (path.stem + '_websocket_events.json')).write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding='utf-8')
    records.append(record)
    (OUT / 'websocket_results.json').write_text(json.dumps({'initial_server_status': before,
        'timing': 'Sequential upload to final WebSocket result; server startup excluded; no job GET polling.',
        'results': records}, indent=2), encoding='utf-8')
    print(json.dumps(record), flush=True)
    if event['type'] != 'done' or not result.get('segments') or not progress:
        raise RuntimeError('Expected a completed transcript and progress events; inspect saved results')
