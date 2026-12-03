"""Persistent WhisperX worker process that preloads models on startup and serves jobs over loopback TCP."""
import argparse
import gc
import json
import os
from pathlib import Path
import queue
import socket
import sys
import threading
import traceback

SRC_DIR = next(
    (p / 'src' for p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[3]) if (p / 'src' / 'whisperx_cli.py').is_file()),
    Path(__file__).resolve().parents[3] / 'src',
)
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import whisperx_cli as wx  # noqa: E402
import streaming  # noqa: E402


def resolve_device_and_vram(requested_device: str) -> tuple[str, str, bool]:
    """Return (device, compute_type, low_vram)."""
    device = requested_device
    if wx.IS_MACOS:
        if device == 'auto':
            device = 'mps'
        return device, 'int8', False

    wx.cuda_dll_path()
    import ctranslate2
    import torch

    if device == 'auto':
        device = 'cuda' if ctranslate2.get_cuda_device_count() > 0 else 'cpu'

    low_vram = False
    if device == 'cuda' and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        low_vram = vram_gb < 6.0
    return device, 'int8', low_vram


class ModelCache:
    """Keeps Whisper models resident in memory across jobs, respecting low-VRAM GPUs."""

    def __init__(self, model_dir: Path, device: str, compute_type: str, low_vram: bool):
        self.model_dir = model_dir
        self.device = device
        self.compute_type = compute_type
        self.low_vram = low_vram
        self._models: dict[str, object] = {}
        self._align_models: dict[str, object] = {}
        self._speaker_model = None
        self._lock = threading.Lock()

    def get(self, name: str):
        with self._lock:
            if name in self._models:
                return self._models[name]
            if self.low_vram and self._models:
                self._models.clear()
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            path = wx.model_path(name, self.model_dir)
            model = wx.load_whisper(path, self.device, self.compute_type)
            self._models[name] = model
            return model

    def loaded_names(self) -> list[str]:
        with self._lock:
            names = list(self._models.keys())
            names.extend(f'align-{lang}' for lang in self._align_models)
            if self._speaker_model is not None:
                names.append('pyannote')
            return names

    def get_align(self, language: str, device: str):
        with self._lock:
            if language not in self._align_models:
                loaded = wx.load_align_model(language, self.model_dir, device)
                if loaded is not None:
                    self._align_models[language] = loaded
            return self._align_models.get(language)

    def get_speaker(self):
        with self._lock:
            if self._speaker_model is None:
                self._speaker_model = wx.load_speaker_model(self.model_dir)
            return self._speaker_model


def _torch_device(device: str, low_vram: bool) -> str:
    if low_vram:
        return 'cpu'
    import torch
    if device == 'mps':
        return 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'cuda' and torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def _run_final_pipeline(
    cache: ModelCache,
    model_name: str,
    audio: np.ndarray,
    model_dir: Path,
    device: str,
    low_vram: bool,
    payload: dict,
    log_fn,
    emit_fn=None,
) -> dict:
    """Run transcribe -> align -> diarize while keeping the cached Whisper model loaded."""
    model = cache.get(model_name)
    language_opt = payload.get('language')
    diarize = payload.get('diarize', True)
    num_speakers = payload.get('num_speakers')

    if emit_fn:
        emit_fn({'type': 'progress', 'stage': 'final', 'value': 0})

    segments, info_ = wx.transcribe(model, audio, language_opt, 5, True)
    language = language_opt or info_.language
    log_fn(f'Language: {language}')

    if not diarize:
        words = [w for s in segments for w in s['words']]
    else:
        tdev = _torch_device(device, low_vram)
        log_fn(f'Aligning words on {tdev}')
        if emit_fn:
            emit_fn({'type': 'progress', 'stage': 'align', 'value': 62})
        words = wx.align_words(segments, audio, language, model_dir, tdev, preloaded=cache.get_align(language, tdev))
        if emit_fn:
            emit_fn({'type': 'progress', 'stage': 'align', 'value': 80})
        if words:
            log_fn(f'Finding speakers on {tdev}')
            wx.label_speakers(audio, words, model_dir, tdev, num_speakers, 'silhouette', preloaded=cache.get_speaker())

    out_segments = wx.to_segments(words)
    return {
        'language': language,
        'model': model_name,
        'device': device,
        'duration': round(len(audio) / wx.SR, 3),
        'speakers': sorted({s['speaker'] for s in out_segments if 'speaker' in s}),
        'segments': out_segments,
    }


def _handle_transcribe(cache: ModelCache, model_dir: Path, device: str, low_vram: bool, folder: Path, payload: dict, conn: socket.socket):
    log_path = folder / 'engine.log'
    with log_path.open('ab') as log_f:
        def log_fn(msg: str):
            log_f.write((msg + '\n').encode('utf-8', errors='replace'))
            log_f.flush()

        model_name = payload.get('_model') or payload.get('model') or 'whisper-large-v3'
        audio = wx.decode_audio(str(folder / 'audio'))
        result = _run_final_pipeline(cache, model_name, audio, model_dir, device, low_vram, payload, log_fn,
                                     wx._progress_context.callback)
        (folder / 'audio.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        conn.sendall((json.dumps({'type': 'done', 'code': 0}) + '\n').encode('utf-8'))


def _handle_live(cache: ModelCache, model_dir: Path, device: str, low_vram: bool, folder: Path, payload: dict, conn: socket.socket, initial_bytes: bytes):
    log_path = folder / 'engine.log'
    with log_path.open('ab') as log_f:
        def log_fn(msg: str):
            log_f.write((msg + '\n').encode('utf-8', errors='replace'))
            log_f.flush()

        send_lock = threading.Lock()

        def emit_fn(event: dict):
            data = (json.dumps(event, ensure_ascii=False) + '\n').encode('utf-8')
            with send_lock:
                conn.sendall(data)

        live_name = payload.get('_live_model') or 'whisper-large-v3-turbo'
        final_name = payload.get('_model') or 'whisper-large-v3'
        live_model = cache.get(live_name)

        emit_fn({'type': 'ready', 'live_model': live_name, 'model': final_name, 'device': device})

        block_bytes = int(wx.SR * 0.25) * 2
        blocks: queue.Queue = queue.Queue()

        def reader():
            buf = bytearray(initial_bytes)
            try:
                while len(buf) >= block_bytes:
                    chunk = bytes(buf[:block_bytes])
                    del buf[:block_bytes]
                    blocks.put(np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0)
                while True:
                    data = conn.recv(65536)
                    if not data:
                        break
                    buf.extend(data)
                    while len(buf) >= block_bytes:
                        chunk = bytes(buf[:block_bytes])
                        del buf[:block_bytes]
                        blocks.put(np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0)
                if len(buf) >= 2:
                    usable = len(buf) - (len(buf) % 2)
                    blocks.put(np.frombuffer(bytes(buf[:usable]), dtype=np.int16).astype(np.float32) / 32768.0)
            except OSError:
                pass
            finally:
                blocks.put(None)

        threading.Thread(target=reader, daemon=True).start()

        history = streaming.AudioHistory()
        segmenter = streaming.Segmenter(pause_sec=0.4, max_utt_sec=5.0)
        session_language = payload.get('language')
        last_partial_at = 0.0
        last_partial_text = ''

        def _decode_live_clip(clip: np.ndarray, beam_size: int = 1):
            nonlocal session_language
            segments, info_ = live_model.transcribe(
                clip, language=session_language, beam_size=beam_size,
                word_timestamps=False, temperature=0.0,
                condition_on_previous_text=False, vad_filter=False,
            )
            if session_language is None and getattr(info_, 'language', None):
                session_language = info_.language
            clip_sec = len(clip) / wx.SR
            valid = []
            for s in segments:
                if s.end > clip_sec + 1.0:
                    continue
                if s.text.strip() and not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0):
                    valid.append(s)
            return valid

        def transcribe_utterance(start: float, end: float):
            nonlocal last_partial_text
            start_p = max(0.0, start - streaming.PAD_SEC)
            end_p = end + streaming.PAD_SEC
            clip = history.get(start_p, end_p)
            if len(clip) < wx.SR * 0.3:
                return
            for s in _decode_live_clip(clip, beam_size=1):
                emit_fn({
                    'type': 'live',
                    'start': round(start_p + s.start, 2),
                    'end': round(start_p + s.end, 2),
                    'text': s.text.strip(),
                })
            last_partial_text = ''

        def emit_partial():
            nonlocal last_partial_at, last_partial_text
            if segmenter.utt_start is None:
                return
            utt_start_sec = segmenter.utt_start * streaming.FRAME_SEC
            now_sec = history.n / wx.SR
            if now_sec - utt_start_sec < 0.75 or now_sec - last_partial_at < 0.75:
                return
            clip_start = max(0.0, max(utt_start_sec - streaming.PAD_SEC, now_sec - 12.0))
            clip = history.get(clip_start, now_sec)
            if len(clip) < wx.SR * 0.5:
                return
            text = ' '.join(s.text.strip() for s in _decode_live_clip(clip, beam_size=1)).strip()
            last_partial_at = now_sec
            if text and text != last_partial_text:
                last_partial_text = text
                emit_fn({'type': 'partial', 'text': text})

        pending: list[tuple[float, float]] = []

        def transcribe_pending():
            while pending:
                start, end = pending.pop(0)
                while pending and pending[0][1] - start <= wx.LIVE_CLIP_SEC:
                    end = pending.pop(0)[1]
                transcribe_utterance(start, end)

        finished = False
        while not finished:
            block = blocks.get()
            while True:
                if block is None:
                    finished = True
                    break
                history.append(block)
                pending.extend(segmenter.feed(block))
                try:
                    block = blocks.get_nowait()
                except queue.Empty:
                    break
            if pending:
                transcribe_pending()
            elif not finished:
                emit_partial()

        pending.extend(segmenter.flush())
        transcribe_pending()

        audio = history.get()
        if len(audio) < wx.SR * 0.3:
            raise RuntimeError('no audio was received')

        # Ensure live_model reference is not pinned if low_vram needs to swap to final_name
        del live_model
        result = _run_final_pipeline(cache, final_name, audio, model_dir, device, low_vram, payload, log_fn, emit_fn)
        (folder / 'recording.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        emit_fn({
            'type': 'done',
            'code': 0,
            'speakers': result['speakers'],
            'duration': result['duration'],
            'language': result['language'],
        })


def handle_connection(cache: ModelCache, model_dir: Path, device: str, low_vram: bool, conn: socket.socket):
    folder = None
    try:
        wx._progress_context.callback = lambda event: conn.sendall((json.dumps(event) + '\n').encode('utf-8'))
        buf = bytearray()
        while b'\n' not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return
            buf.extend(chunk)
        newline_idx = buf.index(b'\n')
        header = json.loads(buf[:newline_idx].decode('utf-8'))
        rest = bytes(buf[newline_idx + 1:])
        folder = Path(header['folder'])
        payload = header.get('payload') or {}
        cmd = header['cmd']
        if cmd == 'transcribe':
            _handle_transcribe(cache, model_dir, device, low_vram, folder, payload, conn)
        elif cmd == 'live':
            _handle_live(cache, model_dir, device, low_vram, folder, payload, conn, rest)
        else:
            raise ValueError(f'Unknown command: {cmd}')
    except (Exception, SystemExit) as exc:
        err = traceback.format_exc()
        if folder is not None:
            try:
                with (folder / 'engine.log').open('ab') as log_f:
                    log_f.write(err.encode('utf-8', errors='replace'))
            except OSError:
                pass
        try:
            conn.sendall((json.dumps({'type': 'error', 'message': str(exc), 'code': 1}) + '\n').encode('utf-8'))
        except OSError:
            pass
    finally:
        wx._progress_context.__dict__.pop('callback', None)
        try:
            conn.close()
        except OSError:
            pass


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8', errors='replace')

    # Initialize native BLAS on the main thread. On Windows its first import
    # from a connection thread can hang while loading the alignment dependencies.
    if sys.platform == 'win32':
        import scipy.linalg  # noqa: F401

    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--engine-dir', type=Path, default=None)
    parser.add_argument('--final-model', required=True)
    parser.add_argument('--live-model', required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    if args.engine_dir is not None:
        engine_dir = args.engine_dir
        wx.program_dir = lambda: engine_dir

    device, compute_type, low_vram = resolve_device_and_vram(args.device)
    cache = ModelCache(args.model_dir, device, compute_type, low_vram)

    # Preload final model on startup; preload live model too when not constrained by < 6 GB VRAM.
    warmup_targets = [cache.get(args.final_model)]
    if not low_vram and args.live_model != args.final_model:
        warmup_targets.append(cache.get(args.live_model))
    for warmup_model in warmup_targets:
        try:
            warmup_model.transcribe(
                np.zeros(wx.SR // 2, dtype=np.float32),
                language='en',
                word_timestamps=False,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,
            )
        except Exception:
            pass

    # Preload speaker diarization and installed alignment models.
    try:
        cache.get_speaker()
    except Exception:
        pass
    tdev = _torch_device(device, low_vram)
    for align_dir in sorted(args.model_dir.glob('align-*')):
        if align_dir.is_dir():
            lang = align_dir.name.removeprefix('align-')
            try:
                cache.get_align(lang, tdev)
            except Exception:
                pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(('127.0.0.1', 0))
    srv.listen(8)
    port = srv.getsockname()[1]

    print(json.dumps({
        'type': 'worker_ready',
        'port': port,
        'device': device,
        'low_vram': low_vram,
        'preloaded': cache.loaded_names(),
    }), flush=True)

    # Exit cleanly if parent closes stdin.
    def watch_stdin():
        try:
            sys.stdin.read()
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=watch_stdin, daemon=True).start()

    # Run all jobs on the main thread (the same thread that preloaded the models)
    # because MLX GPU streams are thread-local.
    job_queue: queue.Queue[socket.socket] = queue.Queue()

    def accept_loop():
        while True:
            conn, _ = srv.accept()
            job_queue.put(conn)

    threading.Thread(target=accept_loop, daemon=True).start()

    while True:
        conn = job_queue.get()
        handle_connection(cache, args.model_dir, device, low_vram, conn)


if __name__ == '__main__':
    main()
