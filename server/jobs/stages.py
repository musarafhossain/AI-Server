"""Stage helpers for running transcription, diarization and merge as separate jobs (T04).

Merge does not have an algorithm of its own. It calls the engine's ``wx_outputs.to_segments``, the
same function the CLI and the worker use inside ``build_result``.
"""
import importlib
import os
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve()
SRC_DIR = next((p / 'src' for p in _HERE.parents if (p / 'src' / 'whisperx_cli.py').is_file()), None)
_outputs = None


def engine_outputs():
    """Imports the engine's wx_outputs module once, then puts back the global state its import changes."""
    global _outputs
    if _outputs is None:
        if SRC_DIR is None:
            raise RuntimeError('Transcription engine sources (src/wx_outputs.py) not found')
        if str(SRC_DIR) not in sys.path:
            sys.path.insert(0, str(SRC_DIR))
        saved_env = {k: os.environ.get(k) for k in ('HF_HUB_OFFLINE', 'PYTORCH_ENABLE_MPS_FALLBACK')}
        saved_filters = list(warnings.filters)
        try:
            _outputs = importlib.import_module('wx_outputs')
        finally:
            warnings.filters[:] = saved_filters
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    return _outputs


def words_of(result):
    return [w for segment in (result or {}).get('segments') or [] for w in segment.get('words') or []]


def merge(transcript, diarized):
    """Builds the final speaker-attributed transcript from two completed stage results.

    The diarized words already carry the speaker labels from the engine's own speaker assignment, so
    this only regroups them. It runs no model and transcribes nothing.
    """
    words = words_of(diarized)
    if not words:
        raise ValueError('Diarization result has no words to merge')
    segments = engine_outputs().to_segments(words)
    return {
        'language': transcript.get('language') or diarized.get('language'),
        'model': transcript.get('model') or diarized.get('model'),
        'device': diarized.get('device') or transcript.get('device'),
        'duration': diarized.get('duration', transcript.get('duration')),
        'speakers': sorted({w['speaker'] for w in words if 'speaker' in w}),
        'segments': segments,
    }


def _clock(seconds):
    seconds = int(seconds or 0)
    return f'{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}'


def transcript_text(merged, max_chars=1000000):
    """Speaker-aware plain text of a merge result, the input notes are generated from."""
    lines = []
    for seg in merged.get('segments') or []:
        text = (seg.get('text') or '').strip()
        if text:
            lines.append(f"[{_clock(seg.get('start'))}] {seg.get('speaker') or 'UNKNOWN'}: {text}")
    out = '\n'.join(lines)
    if not out:
        raise ValueError('Merged transcript has no text')
    if len(out) > max_chars:
        raise ValueError('Merged transcript is too long for notes')
    return out
