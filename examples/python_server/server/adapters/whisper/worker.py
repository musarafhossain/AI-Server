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
import time
import traceback
from collections import deque
from dataclasses import dataclass

# This file runs as a standalone script, so it cannot import from `server`.
# Find the nearest ancestor that holds src/whisperx_cli.py (python_server or the repo root).
_HERE = Path(__file__).resolve()
SRC_DIR = next(
    (p / 'src' for p in _HERE.parents if (p / 'src' / 'whisperx_cli.py').is_file()),
    _HERE.parents[5] / 'src',
)
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import whisperx_cli as wx  # noqa: E402
import streaming  # noqa: E402
import wx_speakers  # noqa: E402

LOW_VRAM_GB = 6.0             # below this, keep only one Whisper model on the GPU
UTT_PAUSE_SEC = 0.4           # silence that ends a live utterance
UTT_MAX_SEC = 5.0             # longest live utterance before a forced cut
PARTIAL_MIN_SEC = 0.75        # speech needed before the first partial
PARTIAL_INTERVAL_SEC = 0.75   # gap between partials, per live session
PARTIAL_WINDOW_SEC = 12.0     # most recent audio decoded for a partial
PARTIAL_MIN_CLIP_SEC = 0.5
HOOK_ROUND_SEC = 0.5          # least time between live rounds inside a final pipeline
PCM_BLOCK_SEC = 0.25          # live audio is handed to the scheduler in blocks this long
IDLE_WAIT_SEC = 0.1
RECV_BYTES = 65536


def warn(message: str):
    """Log a non-fatal failure on stderr (engine.log) with its traceback; stdout carries protocol JSON."""
    print(f'WARNING: {message}', file=sys.stderr)
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()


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
        low_vram = vram_gb < LOW_VRAM_GB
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
                    warn('could not empty the CUDA cache')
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

    def report(pct, stage):
        if emit_fn:
            emit_fn({'type': 'progress', 'stage': stage, 'value': pct})

    report(0, 'final')
    segments, info_ = wx.transcribe(model, audio, language_opt, 5, True)
    language = language_opt or info_.language
    log_fn(f'Language: {language}')

    words = wx.speaker_words(segments, audio, language, model_dir, device, diarize=payload.get('diarize', True),
                             low_vram=low_vram, num_speakers=payload.get('num_speakers'),
                             get_align=lambda tdev: cache.get_align(language, tdev), get_speaker=cache.get_speaker,
                             log=log_fn, report=report)
    return wx.build_result(language, model_name, device, audio, words)


# ---------------------------------------------------------------------------
# Time-sliced scheduler
#
# Every model call runs on the main thread (MLX GPU streams are thread-local), so concurrency is
# cooperative: each live session is a task that does one small step at a time (one utterance decode
# or one partial), served round-robin, and the long final pipelines (file transcriptions and the
# end-of-session pass) run one at a time with live rounds slipped in at their progress hooks.
# Connection threads only do socket I/O.
# ---------------------------------------------------------------------------

def _pcm_block(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


class Conn:
    """A worker connection that never raises on send: a broken pipe marks it dead instead."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.lock = threading.Lock()
        self.dead = False

    def emit(self, event: dict):
        if self.dead:
            return
        data = (json.dumps(event, ensure_ascii=False) + '\n').encode('utf-8')
        try:
            with self.lock:
                self.sock.sendall(data)
        except OSError:
            self.dead = True

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _log_fn(folder: Path):
    def log_fn(msg: str):
        try:
            with (folder / 'engine.log').open('ab') as log_f:
                log_f.write((msg + '\n').encode('utf-8', errors='replace'))
        except OSError:
            pass
    return log_fn


def _fail(conn: Conn, folder: Path | None, exc: BaseException):
    if folder is not None:
        _log_fn(folder)(traceback.format_exc())
    conn.emit({'type': 'error', 'message': str(exc), 'code': 1})
    conn.dead = True
    conn.close()


@dataclass(frozen=True)
class Ctx:
    cache: ModelCache
    model_dir: Path
    device: str
    low_vram: bool


class TranscribeJob:
    def __init__(self, conn: Conn, folder: Path, payload: dict):
        self.conn, self.folder, self.payload = conn, folder, payload

    def finish(self, ctx: Ctx, hook):
        model_name = self.payload.get('_model') or self.payload.get('model') or 'whisper-large-v3'
        audio = wx.decode_audio(str(self.folder / 'audio'))
        result = _run_final_pipeline(ctx.cache, model_name, audio, ctx.model_dir, ctx.device, ctx.low_vram,
                                     self.payload, _log_fn(self.folder), hook)
        (self.folder / 'audio.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        self.conn.emit({'type': 'done', 'code': 0})


class DiarizeJob(TranscribeJob):
    """Speaker labels for an existing transcript (folder/transcript.json, audio.json format) without
    transcribing again: word alignment, then speaker embeddings and clustering. Writes diarized.json."""

    def finish(self, ctx: Ctx, hook):
        transcript = json.loads((self.folder / 'transcript.json').read_text(encoding='utf-8'))
        audio = wx.decode_audio(str(self.folder / 'audio'))
        language = self.payload.get('language') or transcript.get('language') or 'en'
        segments = [s for s in transcript.get('segments', []) if s.get('words')]

        def report(pct, stage):
            hook({'type': 'progress', 'stage': stage, 'value': pct})

        report(0, 'diarize')
        words = wx.speaker_words(segments, audio, language, ctx.model_dir, ctx.device, diarize=True,
                                 low_vram=ctx.low_vram, num_speakers=self.payload.get('num_speakers'),
                                 get_align=lambda tdev: ctx.cache.get_align(language, tdev),
                                 get_speaker=ctx.cache.get_speaker, log=_log_fn(self.folder), report=report)
        result = wx.build_result(language, transcript.get('model'), ctx.device, audio, words)
        (self.folder / 'diarized.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        self.conn.emit({'type': 'done', 'code': 0})


class LiveTask:
    """One live session, advanced a step at a time by the scheduler."""

    def __init__(self, conn: Conn, folder: Path, payload: dict):
        self.conn, self.folder, self.payload = conn, folder, payload
        self.blocks: queue.Queue = queue.Queue()  # filled by the connection thread; None = end of audio
        self.live_name = payload.get('_live_model') or 'whisper-large-v3-turbo'
        self.final_name = payload.get('_model') or 'whisper-large-v3'
        self.history = streaming.AudioHistory()
        self.segmenter = streaming.Segmenter(pause_sec=UTT_PAUSE_SEC, max_utt_sec=UTT_MAX_SEC)
        self.language = payload.get('language')
        self.pending: deque[tuple[float, float]] = deque()
        self.last_partial_at = 0.0
        self.last_partial_text = ''
        self.eof = False
        self.flushed = False
        self.live_segments: list[dict] = []  # kept only for _live_only sessions (multiplexed /v1/ai live)

    def start(self, ctx: Ctx):
        ctx.cache.get(self.live_name)
        self.conn.emit({'type': 'ready', 'live_model': self.live_name, 'model': self.final_name, 'device': ctx.device})

    def drain(self):
        while not self.eof:
            try:
                block = self.blocks.get_nowait()
            except queue.Empty:
                return
            if block is None:
                self.eof = True
                return
            self.history.append(block)
            self.pending.extend(self.segmenter.feed(block))

    def _decode(self, ctx: Ctx, clip: np.ndarray):
        segments, info_ = streaming.decode_clip(ctx.cache.get(self.live_name), clip, self.language)
        if self.language is None and getattr(info_, 'language', None):
            self.language = info_.language
        return segments

    def _utterance(self, ctx: Ctx, start: float, end: float):
        start, end = streaming.padded(start, end)
        clip = self.history.get(start, end)
        if len(clip) < wx.SR * streaming.MIN_CLIP_SEC:
            return
        for s in self._decode(ctx, clip):
            event = {'type': 'live', 'start': round(start + s.start, 2),
                     'end': round(start + s.end, 2), 'text': s.text.strip()}
            if self.payload.get('_live_only'):
                self.live_segments.append({k: event[k] for k in ('start', 'end', 'text')})
            self.conn.emit(event)
        self.last_partial_text = ''

    def _partial(self, ctx: Ctx, interval: float) -> bool:
        if self.segmenter.utt_start is None:
            return False
        utt_start = self.segmenter.utt_start * streaming.FRAME_SEC
        now = self.history.n / wx.SR
        if now - utt_start < PARTIAL_MIN_SEC or now - self.last_partial_at < interval:
            return False
        clip = self.history.get(max(0.0, utt_start - streaming.PAD_SEC, now - PARTIAL_WINDOW_SEC), now)
        if len(clip) < wx.SR * PARTIAL_MIN_CLIP_SEC:
            return False
        text = ' '.join(s.text.strip() for s in self._decode(ctx, clip)).strip()
        self.last_partial_at = now
        if text and text != self.last_partial_text:
            self.last_partial_text = text
            self.conn.emit({'type': 'partial', 'text': text})
        return True

    def step(self, ctx: Ctx, partial_interval: float) -> str:
        """Do at most one decode. Returns 'work', 'idle' or 'final' (audio done, ready for the final pass)."""
        self.drain()
        if self.eof and not self.flushed:
            self.flushed = True
            self.pending.extend(self.segmenter.flush())
        if self.pending:
            self._utterance(ctx, *streaming.take_pending(self.pending))
            return 'work'
        if self.eof:
            return 'final'
        return 'work' if self._partial(ctx, partial_interval) else 'idle'

    def finish(self, ctx: Ctx, hook):
        audio = self.history.get()
        if len(audio) < wx.SR * streaming.MIN_CLIP_SEC:
            raise RuntimeError('no audio was received')
        if self.payload.get('_live_only'):
            # The backend submits final transcription itself from the original audio artifact; never run it here.
            result = {'live_only': True, 'segments': self.live_segments, 'duration': round(len(audio) / wx.SR, 2),
                      'language': self.language, 'speakers': []}
            (self.folder / 'recording.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
            self.conn.emit({'type': 'done', 'code': 0, 'speakers': [], 'duration': result['duration'],
                            'language': result['language']})
            return
        result = _run_final_pipeline(ctx.cache, self.final_name, audio, ctx.model_dir, ctx.device, ctx.low_vram,
                                     self.payload, _log_fn(self.folder), hook)
        (self.folder / 'recording.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        self.conn.emit({'type': 'done', 'code': 0, 'speakers': result['speakers'],
                        'duration': result['duration'], 'language': result['language']})


class Scheduler:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.incoming: queue.Queue = queue.Queue()
        self.wake = threading.Event()
        self.live: list[LiveTask] = []
        self.finals: deque = deque()
        self.busy = False      # a final pipeline is running (low_vram: admit nothing meanwhile)
        self.in_hook = False   # no nested live rounds inside a nested live round
        self.last_round = 0.0

    def submit(self, item):
        self.incoming.put(item)
        self.wake.set()

    def admit(self):
        # Low-VRAM GPUs hold one Whisper model at a time, so work stays strictly sequential there.
        while not (self.ctx.low_vram and (self.live or self.finals or self.busy)):
            try:
                item = self.incoming.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, LiveTask):
                try:
                    item.start(self.ctx)
                    self.live.append(item)
                except Exception as exc:
                    _fail(item.conn, item.folder, exc)
            else:
                self.finals.append(item)

    def live_round(self) -> bool:
        self.last_round = time.monotonic()
        did_work = False
        interval = PARTIAL_INTERVAL_SEC * max(1, len(self.live))
        for task in list(self.live):
            if task.conn.dead:
                self.live.remove(task)
                task.conn.close()
                continue
            try:
                state = task.step(self.ctx, interval)
            except Exception as exc:
                self.live.remove(task)
                _fail(task.conn, task.folder, exc)
                continue
            if state == 'final':
                self.live.remove(task)
                self.finals.append(task)
            did_work = did_work or state != 'idle'
        return did_work

    def run_final(self, job):
        conn = job.conn

        def hook(event):
            conn.emit(event)
            if conn.dead:
                raise ConnectionError('client went away')
            if (not self.ctx.low_vram and not self.in_hook
                    and time.monotonic() - self.last_round >= HOOK_ROUND_SEC):
                self.in_hook = True
                try:
                    self.admit()
                    self.live_round()
                finally:
                    self.in_hook = False

        self.busy = True
        wx._progress_context.callback = hook
        try:
            if conn.dead:
                conn.close()  # cancelled while queued: closing confirms to the client that it never ran
                return
            job.finish(self.ctx, hook)
            conn.close()
        except (Exception, SystemExit) as exc:
            _fail(conn, job.folder, exc)
        finally:
            wx._progress_context.__dict__.pop('callback', None)
            self.busy = False

    def loop(self):
        while True:
            self.wake.clear()
            self.admit()
            did_work = self.live_round() if self.live else False
            if self.finals:
                self.run_final(self.finals.popleft())
                did_work = True
            if not did_work:
                self.wake.wait(IDLE_WAIT_SEC)


def serve_connection(sock: socket.socket, scheduler: Scheduler):
    """Connection thread: parse the header, hand the work to the scheduler, then only read the socket."""
    conn = Conn(sock)
    folder = None
    try:
        buf = bytearray()
        while b'\n' not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                conn.close()
                return
            buf.extend(chunk)
        idx = buf.index(b'\n')
        header = json.loads(buf[:idx].decode('utf-8'))
        rest = bytearray(buf[idx + 1:])
        folder = Path(header['folder'])
        payload = header.get('payload') or {}
        cmd = header['cmd']
        if cmd not in ('transcribe', 'diarize', 'live'):
            raise ValueError(f'Unknown command: {cmd}')
    except (Exception, SystemExit) as exc:
        _fail(conn, folder, exc)
        return

    if cmd in ('transcribe', 'diarize'):
        scheduler.submit((TranscribeJob if cmd == 'transcribe' else DiarizeJob)(conn, folder, payload))
        # Nothing more is expected; a closed socket means the job was cancelled.
        try:
            while sock.recv(4096):
                pass
        except OSError:
            pass
        conn.dead = True
        return

    task = LiveTask(conn, folder, payload)
    scheduler.submit(task)
    block_bytes = int(wx.SR * PCM_BLOCK_SEC) * 2
    try:
        while True:
            while len(rest) >= block_bytes:
                task.blocks.put(_pcm_block(bytes(rest[:block_bytes])))
                del rest[:block_bytes]
                scheduler.wake.set()
            data = sock.recv(RECV_BYTES)
            if not data:
                break
            rest.extend(data)
        usable = len(rest) - len(rest) % 2
        if usable:
            task.blocks.put(_pcm_block(bytes(rest[:usable])))
    except OSError:
        pass
    finally:
        task.blocks.put(None)
        scheduler.wake.set()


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
        wx_speakers.program_dir = lambda: engine_dir  # pyannote_folder() looks it up there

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
            warn('model warmup failed')

    # Preload speaker diarization and installed alignment models.
    try:
        cache.get_speaker()
    except Exception:
        warn('speaker model preload failed; diarization will retry on first use')
    tdev = wx.torch_device(device, low_vram)
    for align_dir in sorted(args.model_dir.glob('align-*')):
        if align_dir.is_dir():
            lang = align_dir.name.removeprefix('align-')
            try:
                cache.get_align(lang, tdev)
            except Exception:
                warn(f'alignment model preload failed for {lang}')

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(('127.0.0.1', 0))
    srv.listen(64)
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

    # All model calls run on this (main) thread, the one that preloaded the models, because MLX GPU
    # streams are thread-local. Connection threads only move bytes; the scheduler time-slices the work.
    scheduler = Scheduler(Ctx(cache, args.model_dir, device, low_vram))

    def accept_loop():
        while True:
            sock, _ = srv.accept()
            threading.Thread(target=serve_connection, args=(sock, scheduler), daemon=True).start()

    threading.Thread(target=accept_loop, daemon=True).start()
    scheduler.loop()


if __name__ == '__main__':
    main()
