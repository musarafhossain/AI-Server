"""Small CLI fixture: exercises the real subprocess/stdin/JSON-lines integration."""
import json
import sys
import time
from pathlib import Path

args = sys.argv[1:]
folder = Path(args[args.index('--output_dir') + 1])
live = '--stream' in args
if live:
    print(json.dumps({'type': 'ready'}), flush=True)
    audio = sys.stdin.buffer.read()
    print(json.dumps({'type': 'live', 'text': 'fixture', 'start': 0, 'end': 1}), flush=True)
else:
    audio = Path(args[-1]).read_bytes()
    print('PROGRESS 25', flush=True)
    time.sleep(.05)
    print('PROGRESS 80', flush=True)
time.sleep(.03)
if audio == b'FAIL':
    sys.exit(5)
if audio == b'GPU_FAIL' and args[args.index('--device') + 1] != 'cpu':
    sys.exit(5)
result = {'segments': [{'text': 'fixture'}], 'bytes': len(audio)}
path = folder / ('recording.json' if live else 'audio.json')
path.write_text(json.dumps(result))
if live:
    print(json.dumps({'type': 'done', 'files': [str(path)]}), flush=True)
