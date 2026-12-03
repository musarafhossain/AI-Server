"""whisperx.exe: speech to text with a speaker per word, in one run (like the WhisperX command line), for files and live.

Steps (file mode, and at the end of live mode):
  1. Transcribe: faster-whisper (Whisper on CTranslate2) with voice activity detection; on macOS with Apple Silicon
     mlx-whisper (Whisper on the Apple GPU) when the model folder holds an MLX model (scripts/prepare_models.py)
  2. Word timing: aligned to the audio with wav2vec2 (models/align-<language>); without that model Whisper's own
     word timing is used and a warning is printed
  3. Speakers: words cut into units at punctuation and pauses, one WeSpeaker voice embedding per unit (pyannote),
     units clustered; the silhouette method picks the number of speakers unless --num_speakers is given

Live mode (--stream: raw PCM on stdin, sent by an app; --mic: the microphone):
  * the live model transcribes every utterance as soon as it ends (an utterance ends after a 0.5 s pause)
  * stdout carries one JSON object per line:
      {"type": "ready"}                                            models loaded, send audio now
      {"type": "live", "start": 12.4, "end": 15.1, "text": "..."}  live text, no speakers
      {"type": "progress", "stage": "final"|"align"|"speakers", "value": 0-100}
      {"type": "done", "files": [...], "speakers": [...], "duration": 95.2}
  * closing stdin (--stream) or Ctrl+C (--mic) ends the recording; then the whole recording is transcribed again
    with --model (more accurate, full context) and the speakers are added, as in file mode

Models are loaded only from --model_dir; nothing is ever downloaded (no Hugging Face token needed).

Usage:
  whisperx.exe meeting.wav --model_dir models
  whisperx.exe meeting.wav --model_dir models --model whisper-large-v3-turbo --language nl --num_speakers 3
  whisperx.exe meeting.wav --model_dir models --output_dir out --output_format all     # json, srt, vtt, txt
  whisperx.exe meeting.wav --model_dir models --no_diarize                             # text only
  ffmpeg -i in.wav -f s16le -ac 1 -ar 16000 - | whisperx.exe --stream --model_dir models --live_model whisper-small
  whisperx.exe --mic --model_dir models --live_model whisper-large-v3-turbo --save_audio recording.wav
  whisperx.exe --list_models --model_dir models

Output <output_dir>/<name>.json (name = audio file name, or --name in live mode):
  {"language": "nl", "model": "whisper-large-v3", "duration": 90.0, "speakers": ["SPEAKER_00", "SPEAKER_01"],
   "segments": [{"speaker": "SPEAKER_00", "start": 0.3, "end": 5.8, "text": "...",
                 "words": [{"word": "Welkom", "start": 0.3, "end": 0.6, "speaker": "SPEAKER_00"}, ...]}, ...]}
File mode prints progress as "PROGRESS <0-100>". Errors on stderr: "ERROR: ...". Exit codes: see EXIT_* below.
"""
import argparse
import gc
import importlib.util
import json
import multiprocessing
import os
import queue
import sys
import threading
import time
import warnings
import wave
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # never download: every model comes from --model_dir
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # macOS: operations MPS lacks run on the CPU
IS_MACOS = sys.platform == "darwin"
warnings.filterwarnings("ignore")  # pyannote warns about torchcodec; audio is passed in memory, so it is unused

EXIT_OK, EXIT_ARGS, EXIT_MISSING_MODEL, EXIT_AUDIO, EXIT_RUNTIME = 0, 2, 3, 4, 5
SR = 16000
LIVE_CLIP_SEC = 28.0  # live: queued utterances are joined into one clip up to this length (Whisper window: 30 s)
LIVE = False  # live mode: everything on stdout is JSON lines


def _package_root():
    """Folder that holds the bundled packages: _internal/ when frozen, else site-packages (where torch is)."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    spec = importlib.util.find_spec("torch")
    return Path(spec.origin).parent.parent if spec and spec.origin else None


def cuda_dll_path():
    """CTranslate2 loads cuBLAS (CUDA 12) through the normal library search, and end users have no CUDA Toolkit.
    Windows: PyTorch ships cuBLAS in torch/lib, so that folder goes on PATH before CTranslate2 is imported.
    Linux: cuBLAS comes from the nvidia-cublas-cu12 wheel (nvidia/cublas/lib). LD_LIBRARY_PATH is only read at
    process start, so the libraries are loaded here with RTLD_GLOBAL and CTranslate2 then finds them loaded."""
    root = _package_root()
    if root is None:
        return
    if os.name == "nt":
        lib = root / "torch" / "lib"
        if lib.is_dir():
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
        return
    if sys.platform.startswith("linux"):
        import ctypes
        lib = root / "nvidia" / "cublas" / "lib"
        for name in ("libcublasLt.so.12", "libcublas.so.12"):  # Lt first: libcublas depends on it
            path = lib / name
            if path.is_file():
                try:
                    ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass  # unusable here: CTranslate2 then falls back to the CPU


def fail(code, message):
    print(f"ERROR: {message}", file=sys.stderr, flush=True)
    if LIVE:
        # the stdin reader thread blocks a normal interpreter shutdown (Fatal Python error, access violation)
        sys.stdout.flush()
        os._exit(code)
    sys.exit(code)


def emit(event):
    print(json.dumps(event, ensure_ascii=False), flush=True)


def info(message):
    if LIVE:
        print(message, file=sys.stderr, flush=True)  # stdout is reserved for JSON lines
    else:
        print(message, flush=True)


_last_progress = None
_progress_context = threading.local()


def progress(pct, stage="final"):
    callback = getattr(_progress_context, 'callback', None)
    if callback is not None:
        callback({'type': 'progress', 'stage': stage, 'value': int(pct)})
        return
    global _last_progress
    if (stage, int(pct)) == _last_progress:  # one line per change, not per segment
        return
    _last_progress = (stage, int(pct))
    if LIVE:
        emit({"type": "progress", "stage": stage, "value": int(pct)})
    else:
        print(f"PROGRESS {int(pct)}", flush=True)


def is_mlx_model(folder):
    """An MLX Whisper model (mlx-whisper, macOS): config.json + weights.safetensors or weights.npz."""
    folder = Path(folder)
    return (folder / "config.json").is_file() and any(
        (folder / name).is_file() for name in ("weights.safetensors", "weights.npz"))


def is_whisper_model(folder):
    """A CTranslate2 Whisper model (faster-whisper: model.bin + config.json) or an MLX one."""
    folder = Path(folder)
    return ((folder / "model.bin").is_file() and (folder / "config.json").is_file()) or is_mlx_model(folder)


PROBE_MLX = "--probe-mlx"  # hidden option: load mlx + mlx-whisper and run one tiny operation, then exit
_mlx_status = None  # cached (ok, detail) of the probe


def probe_mlx():
    """Run by `whisperx --probe-mlx` (in a child process). Each step is printed first, so the last line on stderr
    shows where a crash happened; faulthandler also prints the Python stack on a fatal signal (SIGTRAP included)."""
    import faulthandler
    import signal

    faulthandler.enable()
    if hasattr(signal, "SIGTRAP"):
        faulthandler.register(signal.SIGTRAP, all_threads=True, chain=True)

    def step(text):
        print(f"probe-mlx: {text}", file=sys.stderr, flush=True)

    step(f"python {sys.version.split()[0]}, frozen={getattr(sys, 'frozen', False)}, root={_package_root()}")
    step("import mlx.core")
    import mlx.core as mx

    step(f"mlx {getattr(mx, '__version__', '?')} loaded from {Path(mx.__file__).parent}")
    step(f"metal available: {mx.metal.is_available()}")
    step("run a tiny operation on the default device")
    mx.eval(mx.array([1.0, 2.0]) + 1)
    step(f"default device: {mx.default_device()}")
    step("import mlx_whisper")
    import mlx_whisper  # noqa: F401

    step("OK")
    print("OK", flush=True)
    return EXIT_OK


def mlx_available():
    """(ok, detail): mlx-whisper can run here (macOS on Apple Silicon with mlx-whisper). Checked in a child process:
    a broken mlx can kill the process that imports it (SIGTRAP), and that cannot be caught here."""
    global _mlx_status
    if _mlx_status is not None:
        return _mlx_status
    if not IS_MACOS:
        _mlx_status = (False, "not macOS")
        return _mlx_status
    if importlib.util.find_spec("mlx_whisper") is None:
        _mlx_status = (False, "the mlx-whisper package is not installed")
        return _mlx_status
    import signal
    import subprocess

    cmd = [sys.executable, PROBE_MLX] if getattr(sys, "frozen", False) else [sys.executable, __file__, PROBE_MLX]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        _mlx_status = (False, "loading mlx took over 120 s")
        return _mlx_status
    if r.returncode == 0 and r.stdout.strip().endswith("OK"):
        _mlx_status = (True, "")
    else:
        if r.returncode < 0:
            try:
                why = f"crashed with {signal.Signals(-r.returncode).name}"
            except ValueError:
                why = f"crashed with signal {-r.returncode}"
        else:
            why = f"failed with exit code {r.returncode}"
        tail = "\n".join((r.stderr or "").strip().splitlines()[-25:])
        _mlx_status = (False, f"loading mlx {why}" + (f":\n{tail}" if tail else ""))
    return _mlx_status


def whisper_models(model_dir):
    """Folders under model_dir that hold a Whisper model (CTranslate2 or MLX)."""
    root = Path(model_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if is_whisper_model(p))


def model_path(name, model_dir):
    path = Path(name) if Path(name).is_absolute() else Path(model_dir) / name
    if not is_whisper_model(path):
        fail(EXIT_MISSING_MODEL, f"missing model: {name} (looked in {path}; "
                                 f"available: {', '.join(whisper_models(model_dir)) or 'none'})")
    return path


def decode_audio(path):
    """Any audio/video file -> 16 kHz mono float32 (PyAV). Not faster_whisper.decode_audio: with PyAV >= 14 that
    fails ("open() got an unexpected keyword argument 'metadata_errors'")."""
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks = []
    with av.open(path, mode="r") as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def save_wav(path, audio):
    import numpy as np

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


class MlxWhisper:
    """mlx-whisper (Whisper on the Apple GPU) behind the faster-whisper calls used here: transcribe() returns
    (segments, info) with the same attributes. mlx-whisper has no beam search (beam_size is ignored: greedy
    decoding) and no voice activity detection: with vad_filter the non-speech is silenced, so the times stay those
    of the whole audio."""

    # mlx-whisper uses one global ModelHolder even when callers own several models.
    # Serialize access so live/final requests cannot replace each other's model.
    _inference_lock = threading.Lock()

    def __init__(self, path, device):
        import mlx.core as mx
        from mlx_whisper.load_models import load_model

        if device == "cpu":
            mx.set_default_device(mx.cpu)
        self.path = str(path)
        self.model = load_model(self.path, dtype=mx.float16)
        # Materialize lazy arrays before reporting startup readiness.
        mx.eval(self.model.parameters())

    def transcribe(self, audio, language=None, beam_size=None, word_timestamps=True, vad_filter=False,
                   condition_on_previous_text=False, initial_prompt=None, temperature=None):
        from types import SimpleNamespace

        import mlx_whisper
        import numpy as np

        audio = np.asarray(audio, dtype=np.float32)
        # With VAD the speech is joined (as faster-whisper does) and the times are moved back afterwards. Silencing
        # the non-speech instead lost most of a meeting on macOS: a 30 s window that starts with a long silence is
        # judged "no speech" by Whisper and skipped whole, with the speech later in it
        time_map = None
        if vad_filter:
            from faster_whisper.vad import SpeechTimestampsMap, VadOptions, get_speech_timestamps

            chunks = get_speech_timestamps(audio, VadOptions())
            if not chunks:
                return [], SimpleNamespace(language=language, language_probability=None)
            audio = np.concatenate([audio[c["start"]:c["end"]] for c in chunks]).astype(np.float32)
            time_map = SpeechTimestampsMap(chunks, SR)
        options = {} if temperature is None else {"temperature": temperature}
        # verbose=None: no text and no progress bar (stdout carries only PROGRESS lines / JSON)
        from importlib import import_module

        holder = import_module('mlx_whisper.transcribe').ModelHolder
        with self._inference_lock:
            previous = holder.model, holder.model_path
            holder.model, holder.model_path = self.model, self.path
            try:
                result = mlx_whisper.transcribe(audio, path_or_hf_repo=self.path, language=language, verbose=None,
                                                word_timestamps=word_timestamps, initial_prompt=initial_prompt,
                                                condition_on_previous_text=condition_on_previous_text, **options)
            finally:
                holder.model, holder.model_path = previous
        segments = [SimpleNamespace(
            start=s["start"], end=s["end"], text=s["text"], no_speech_prob=s.get("no_speech_prob", 0.0),
            avg_logprob=s.get("avg_logprob", 0.0),
            words=[SimpleNamespace(word=w["word"], start=w["start"], end=w["end"], probability=w.get("probability", 1.0))
                   for w in s.get("words", [])]) for s in result["segments"]]
        if time_map is not None:
            for s in segments:
                for w in s.words:
                    index = time_map.get_chunk_index(w.start)  # a word stays inside one speech region
                    w.start = time_map.get_original_time(w.start, index)
                    w.end = time_map.get_original_time(w.end, index, is_end=True)
                if s.words:
                    s.start, s.end = s.words[0].start, s.words[-1].end
                else:
                    s.start = time_map.get_original_time(s.start)
                    s.end = time_map.get_original_time(s.end, is_end=True)
        return segments, SimpleNamespace(language=result.get("language") or language, language_probability=None)


def load_whisper(path, device, compute_type):
    """MLX model folder -> mlx-whisper (Apple GPU), else faster-whisper (CTranslate2 has no Apple GPU: CPU there)."""
    if is_mlx_model(path):
        ok, detail = mlx_available()
        if not ok:
            if not IS_MACOS:
                fail(EXIT_MISSING_MODEL, f"{Path(path).name} is an MLX model, which runs only on macOS with Apple "
                                         "Silicon (mlx-whisper); use a CTranslate2 model here")
            fail(EXIT_RUNTIME, f"{Path(path).name} is an MLX model, but mlx cannot run here ({detail})\n"
                               "Use a CTranslate2 model instead (scripts/prepare_models.py --no_mlx), "
                               f"or send the output of: {Path(sys.executable).name} {PROBE_MLX}")
        return MlxWhisper(path, device)
    from faster_whisper import WhisperModel

    if device == "mps":
        info(f"WARNING: {Path(path).name} is a CTranslate2 model: Whisper runs on the CPU "
             "(an MLX model would use the Apple GPU, see scripts/prepare_models.py)")
        device, compute_type = "cpu", ("int8" if compute_type == "float16" else compute_type)
    return WhisperModel(str(path), device=device, compute_type=compute_type)


RECOVER_VAD_THRESHOLD = 0.25  # second look: speech the default VAD (0.5) dropped
RECOVER_MIN_SEC = 1.0  # shorter missed regions are not transcribed again
VAD_PAD_SEC = 0.4  # faster-whisper pads each VAD region by this much (speech_pad_ms)


def _segment_dict(s, offset=0.0):
    return {"start": offset + s.start, "end": offset + s.end, "text": s.text.strip(),
            "words": [{"word": w.word.strip(), "start": offset + w.start, "end": offset + w.end,
                       "probability": round(w.probability, 3)} for w in (s.words or []) if w.word.strip()]}


def missed_speech(audio):
    """Regions (seconds) where a lower VAD threshold hears speech that the default one does not cover.

    silero's default (0.5) dropped 11 s of clear speech over intro music in a test podcast. Lowering the threshold
    for the whole recording kept that, but then one long region made Whisper skip another sentence, so the default
    pass stays as it is and only these missed regions are transcribed on their own.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    strict = [(r["start"] / SR - VAD_PAD_SEC, r["end"] / SR + VAD_PAD_SEC)
              for r in get_speech_timestamps(audio, VadOptions())]
    loose = [(r["start"] / SR, r["end"] / SR)
             for r in get_speech_timestamps(audio, VadOptions(threshold=RECOVER_VAD_THRESHOLD))]
    gaps = []
    for start, end in loose:
        cursor = start
        for s_start, s_end in strict:
            if s_end <= cursor or s_start >= end:
                continue
            if s_start > cursor:
                gaps.append((cursor, s_start))
            cursor = max(cursor, s_end)
        if cursor < end:
            gaps.append((cursor, end))
    return [(a, b) for a, b in gaps if b - a >= RECOVER_MIN_SEC]


RECOVER_EDGE_SEC = 1.0  # first-pass words this close to a missed region are transcribed again with it
RECOVER_MAX_WIDEN_SEC = 8.0  # how far a piece may grow to start and end at a pause
RECOVER_PAUSE_SEC = 0.3  # a pause between words this long is a place to cut


def recovery_windows(gaps):
    """The missed regions widened by RECOVER_EDGE_SEC on both sides, overlapping ones merged. Only these short
    pieces are transcribed again: a long piece without VAD comes back without punctuation and with short replies of
    another speaker left out, and the speakers are found per sentence."""
    windows = []
    for a, b in gaps:
        start, end = max(0.0, a - RECOVER_EDGE_SEC), b + RECOVER_EDGE_SEC
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(end, windows[-1][1]))
        else:
            windows.append((start, end))
    return windows


def snap_windows(segments, windows):
    """Moves each window edge out to the nearest natural break of the first pass (a sentence end or a pause), at
    most RECOVER_MAX_WIDEN_SEC: a piece cut in the middle of a sentence loses its first and last words."""
    words = [w for seg in segments for w in seg["words"]]
    breaks = [0.0]  # times between words where the speech pauses or a sentence ends
    for a, b in zip(words, words[1:]):
        if b["start"] - a["end"] >= RECOVER_PAUSE_SEC or a["word"].rstrip().endswith((".", "?", "!")):
            breaks.append((a["end"] + b["start"]) / 2)
    snapped = []
    for start, end in windows:
        left = [t for t in breaks if start - RECOVER_MAX_WIDEN_SEC <= t <= start]
        right = [t for t in breaks if end <= t <= end + RECOVER_MAX_WIDEN_SEC]
        start = max(left) if left else start
        end = min(right) if right else end
        if snapped and start <= snapped[-1][1]:
            snapped[-1] = (snapped[-1][0], max(end, snapped[-1][1]))
        else:
            snapped.append((start, end))
    return snapped


def cut_windows(segments, windows):
    """The first pass without its words inside the windows (the VAD joins the speech on both sides of a dropped
    region, so the word times next to it are unreliable). A segment is split around a window; a window grows to
    cover any word it cuts. Returns (remaining segments, windows)."""
    windows = [list(w) for w in windows]
    inside = lambda w: next((win for win in windows if w["start"] < win[1] and w["end"] > win[0]), None)
    changed = True
    while changed:  # a word that sticks out widens its window, which can reach the next word
        changed = False
        for seg in segments:
            for w in seg["words"]:
                win = inside(w)
                if win and (w["start"] < win[0] or w["end"] > win[1]):
                    win[0], win[1] = min(win[0], w["start"]), max(win[1], w["end"])
                    changed = True
    kept = []
    for seg in segments:
        if not seg["words"]:
            if not any(seg["start"] < b and seg["end"] > a for a, b in windows):
                kept.append(seg)
            continue
        part = []
        for w in seg["words"] + [None]:
            if w is not None and not inside(w):
                part.append(w)
                continue
            if part:
                kept.append({"start": part[0]["start"], "end": part[-1]["end"],
                             "text": " ".join(x["word"] for x in part), "words": part})
                part = []
    return kept, [tuple(w) for w in windows]


UNCOVERED_MIN_SEC = 10.0  # long gaps left empty by VAD with non-silent audio are retried without VAD
UNCOVERED_MIN_RMS = 0.003


def _has_audio_energy(chunk):
    import numpy as np

    if len(chunk) == 0:
        return False
    return float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) >= UNCOVERED_MIN_RMS


def uncovered_audio_gaps(segments, audio):
    """Long regions (>= UNCOVERED_MIN_SEC) with audio energy that neither VAD nor missed_speech transcribed."""
    duration = len(audio) / SR
    ordered = sorted(segments, key=lambda s: s["start"])
    gaps = []
    cursor = 0.0
    for seg in ordered:
        if seg["start"] - cursor >= UNCOVERED_MIN_SEC:
            if _has_audio_energy(audio[int(cursor * SR):int(seg["start"] * SR)]):
                gaps.append((cursor, seg["start"]))
        cursor = max(cursor, seg["end"])
    if duration - cursor >= UNCOVERED_MIN_SEC:
        if _has_audio_energy(audio[int(cursor * SR):]):
            gaps.append((cursor, duration))
    return gaps


def transcribe(model, audio, language, beam_size, vad, on_language=None):
    """on_language(language) is called as soon as the language is known, before the (long) decoding starts."""
    duration = len(audio) / SR
    # Sequential, not faster-whisper's BatchedInferencePipeline: on the test meetings that dropped whole
    # sentences (10 % WER on one meeting), sequential + VAD was complete (1.6 % mean WER)
    segments, info_ = model.transcribe(audio, language=language, beam_size=beam_size, word_timestamps=True,
                                       vad_filter=vad, condition_on_previous_text=False)
    if on_language:
        on_language(info_.language)  # segments is a generator: nothing is decoded yet
    out = []
    for s in segments:
        out.append(_segment_dict(s))
        progress(5 + 55 * min(1.0, s.end / duration))
    gaps = missed_speech(audio) if vad else []
    if gaps:
        out, windows = cut_windows(out, snap_windows(out, recovery_windows(gaps)))
        found = []
        for start, end in windows:
            # the text just before this piece as the prompt: without it Whisper often leaves out the punctuation
            before = " ".join(seg["text"] for seg in out if seg["end"] <= start)
            extra, _ = model.transcribe(audio[int(start * SR):int(end * SR)],
                                        language=language or info_.language, beam_size=beam_size,
                                        word_timestamps=True, vad_filter=False, condition_on_previous_text=False,
                                        initial_prompt=before[-200:].strip() or None)
            piece = [_segment_dict(s, start) for s in extra]
            info(f"Missed speech: {start:.1f}-{end:.1f} s transcribed again "
                 f"({sum(len(p['text'].split()) for p in piece)} words)")
            found += piece
        out = sorted(out + found, key=lambda seg: seg["start"])
    if vad:
        extra_gaps = uncovered_audio_gaps(out, audio)
        if extra_gaps:
            recovered = []
            for start, end in extra_gaps:
                before = " ".join(seg["text"] for seg in out if seg["end"] <= start)
                extra, _ = model.transcribe(audio[int(start * SR):int(end * SR)],
                                            language=language or getattr(info_, "language", None),
                                            beam_size=beam_size, word_timestamps=True, vad_filter=False,
                                            condition_on_previous_text=False,
                                            initial_prompt=before[-200:].strip() or None)
                piece = [
                    _segment_dict(s, start)
                    for s in extra
                    if not (
                        getattr(s, "no_speech_prob", 0.0) > 0.6
                        and getattr(s, "avg_logprob", 0.0) < -1.0
                    )
                ]
                info(f"Uncovered audio: {start:.1f}-{end:.1f} s transcribed without VAD "
                     f"({sum(len(p['text'].split()) for p in piece)} words)")
                recovered += piece
            out = sorted(out + recovered, key=lambda seg: seg["start"])
    # segments without a letter or digit ("***" on a noise) are not text
    return [seg for seg in out if any(ch.isalnum() for ch in seg["text"])], info_


def load_align_model(language, model_dir, device):
    """(model, metadata) of models/align-<language>, or None when that folder is missing."""
    import torch
    import whisperx

    folder = Path(model_dir) / f"align-{language}"
    if (folder / "config.json").is_file():  # Hugging Face wav2vec2 model (e.g. Dutch)
        return whisperx.load_align_model(language_code=language, device=device, model_name=str(folder))
    if (folder / "checkpoints").is_dir():  # torchaudio bundle (English, French, German, Spanish, Italian)
        torch.hub.set_dir(str(folder))
        return whisperx.load_align_model(language_code=language, device=device)
    return None


def load_speaker_model(model_dir):
    """pyannote pipeline (on the CPU); only its WeSpeaker embedding model is used."""
    from pyannote.audio import Pipeline

    return Pipeline.from_pretrained(str(pyannote_folder(model_dir)))


class Preloader:
    """Loads the alignment and speaker models on the CPU in a background thread while Whisper transcribes (CTranslate2
    and MLX release the GIL), so they are ready when the transcription ends. They move to the GPU only after Whisper has
    been unloaded, so a 4 GB card never holds them together."""

    def __init__(self, model_dir, diarize):
        self.model_dir, self.diarize, self.thread, self.loaded = model_dir, diarize, None, {}

    def start(self, language):
        if self.diarize and self.thread is None:
            self.thread = threading.Thread(target=self._load, args=(language,), daemon=True)
            self.thread.start()

    def _load(self, language):
        for key, load in (("align", lambda: load_align_model(language, self.model_dir, "cpu")),
                          ("speaker", lambda: load_speaker_model(self.model_dir))):
            try:
                self.loaded[key] = load()
            except BaseException as e:  # reported (and loading retried) in the main thread
                self.loaded[key + "_error"] = e

    def get(self, key):
        """The preloaded model, or None when it was not preloaded (the caller then loads it itself). Handed over,
        not kept: the GPU memory must be freed once the caller is done with it."""
        if self.thread is not None:
            self.thread.join()
        return self.loaded.pop(key, None)


def align_words(segments, audio, language, model_dir, device, preloaded=None):
    """Word timing from the audio (wav2vec2). Falls back to Whisper's own word timing when no model is there.
    Speaker units need it: Whisper's own timing glues words together exactly where it leaves out punctuation.
    preloaded: (model, metadata) loaded on the CPU by Preloader."""
    import torch
    import whisperx

    whisper_words = [w for s in segments for w in s["words"]]
    folder = Path(model_dir) / f"align-{language}"
    try:
        loaded = preloaded or load_align_model(language, model_dir, device)
        if loaded is None:
            print(f"WARNING: no word-alignment model for '{language}' ({folder}); using Whisper's word timing, "
                  "so speaker changes without punctuation may be missed", file=sys.stderr, flush=True)
            return whisper_words
        model, metadata = loaded
        model = model.to(device)
        result = whisperx.align([{k: s[k] for k in ("text", "start", "end")} for s in segments],
                                model, metadata, audio, device)
        del model, loaded, preloaded
    except Exception as e:
        cause = f"; cause: {type(e.__cause__).__name__}: {e.__cause__}" if e.__cause__ else ""  # transformers wraps it
        print(f"WARNING: word alignment failed ({type(e).__name__}: {e}{cause}); using Whisper's word timing",
              file=sys.stderr, flush=True)
        return whisper_words
    finally:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()
    words, last = [], 0.0
    for seg in result["segments"]:
        for w in seg.get("words", []):
            start = w.get("start", last)  # numbers/symbols can lack alignment timestamps
            words.append({"word": w["word"], "start": start, "end": w.get("end", start)})
            last = words[-1]["end"]
    return words


def program_dir():
    """Folder of whisperx.exe (or of this script when it runs from source)."""
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


def pyannote_folder(model_dir):
    """The speaker model: <model_dir>/pyannote when present (e.g. a newer copy), else the copy shipped next to
    whisperx.exe (<exe folder>/pyannote, put there by scripts/build.py). From source, also the built program's copy."""
    candidates = [Path(model_dir) / "pyannote", program_dir() / "pyannote"]
    if not getattr(sys, "frozen", False):
        build = program_dir().parent / "dist" / ("whisperx" if os.name == "nt" else "whisperx-bin")
        candidates.append(build / "pyannote")
    for folder in candidates:
        if (folder / "config.yaml").is_file():
            return folder
    fail(EXIT_MISSING_MODEL, "missing model: pyannote (looked in " + ", ".join(str(c) for c in candidates) + ")")


def label_speakers(audio, words, model_dir, device, num_speakers, method, preloaded=None):
    """Speaker units -> WeSpeaker embeddings -> clustering. Sets "speaker" on every word.
    preloaded: the pyannote pipeline loaded on the CPU by Preloader."""
    import numpy as np
    import torch

    from sentence_clustering import WESPEAKER_THRESHOLD, cluster_sentences, split_units, widen

    embedding = (preloaded or load_speaker_model(model_dir)).to(torch.device(device))._embedding
    units = split_units(words)
    total = len(audio) / SR
    vectors = []
    for i, u in enumerate(units):
        a, b = widen(u[0]["start"], u[-1]["end"], total)
        e = np.asarray(embedding(torch.from_numpy(audio[int(a * SR):int(b * SR)])[None, None])[0], dtype=np.float64)
        vectors.append(e / np.linalg.norm(e))
        progress(80 + 18 * (i + 1) / len(units), "speakers")
    labels = cluster_sentences(np.stack(vectors), [u[-1]["end"] - u[0]["start"] for u in units],
                               WESPEAKER_THRESHOLD, num_speakers, method=method)
    for u, lab in zip(units, labels):
        for w in u:
            w["speaker"] = f"SPEAKER_{lab:02d}"


def to_segments(words):
    """Consecutive words of the same speaker -> one segment (one segment per sentence without diarization)."""
    out = []
    for w in words:
        word = {k: (round(w[k], 3) if k in ("start", "end") else w[k])
                for k in ("word", "start", "end", "speaker", "probability") if k in w}
        new = not out or (w.get("speaker") != out[-1].get("speaker")) or (
            "speaker" not in w and out[-1]["text"].rstrip().endswith((".", "?", "!")))
        if new:
            out.append({**({"speaker": w["speaker"]} if "speaker" in w else {}), "start": word["start"],
                        "end": word["end"], "text": w["word"], "words": [word]})
        else:
            out[-1]["end"], out[-1]["text"] = word["end"], out[-1]["text"] + " " + w["word"]
            out[-1]["words"].append(word)
    return out


def timestamp(sec, sep):
    h, rest = divmod(sec, 3600)
    m, s = divmod(rest, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int(round((s - int(s)) * 1000)):03d}"


def write_outputs(result, out_dir, name, formats):
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    line = lambda s: (f"[{s['speaker']}]: " if "speaker" in s else "") + s["text"]  # noqa: E731
    if "json" in formats:
        (out_dir / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(out_dir / f"{name}.json")
    if "txt" in formats:
        (out_dir / f"{name}.txt").write_text("\n".join(line(s) for s in result["segments"]) + "\n", encoding="utf-8")
        written.append(out_dir / f"{name}.txt")
    if "srt" in formats:
        blocks = [f"{i}\n{timestamp(s['start'], ',')} --> {timestamp(s['end'], ',')}\n{line(s)}\n"
                  for i, s in enumerate(result["segments"], 1)]
        (out_dir / f"{name}.srt").write_text("\n".join(blocks), encoding="utf-8")
        written.append(out_dir / f"{name}.srt")
    if "vtt" in formats:
        blocks = [f"{timestamp(s['start'], '.')} --> {timestamp(s['end'], '.')}\n{line(s)}\n" for s in result["segments"]]
        (out_dir / f"{name}.vtt").write_text("WEBVTT\n\n" + "\n".join(blocks), encoding="utf-8")
        written.append(out_dir / f"{name}.vtt")
    return written


def final_pipeline(audio, models, args, device, final_model_name):
    """Whole recording: transcribe, align, speakers. Returns the result dict.
    models: a list holding the Whisper model, so it can be released here (the caller keeps no reference)."""
    import torch  # noqa: F401  (imported after CTranslate2 so the cuBLAS search above stays first)

    model = models.pop()
    preloader = Preloader(args.model_dir, not args.no_diarize)
    segments, info_ = transcribe(model, audio, args.language, args.beam_size, not args.no_vad, preloader.start)
    language = args.language or info_.language
    if args.language:
        detected = ""
    elif info_.language_probability is None:  # mlx-whisper does not report it
        detected = " (detected)"
    else:
        detected = f" (detected, {info_.language_probability:.0%})"
    info(f"Language: {language}{detected}")
    del model  # free the GPU before the alignment and speaker models are loaded
    gc.collect()
    if args.no_diarize:
        words = [w for s in segments for w in s["words"]]
    else:
        if device == "mps":  # Apple GPU: alignment and speakers on PyTorch MPS
            torch_device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            torch_device = device if device == "cpu" or torch.cuda.is_available() else "cpu"
        info("Aligning words")
        progress(62, "align")
        words = align_words(segments, audio, language, args.model_dir, torch_device, preloader.get("align"))
        progress(80, "align")
        if words:
            info("Finding speakers")
            label_speakers(audio, words, args.model_dir, torch_device, args.num_speakers, args.speaker_method,
                           preloader.get("speaker"))
    out_segments = to_segments(words)
    return {"language": language, "model": final_model_name, "device": device,
            "duration": round(len(audio) / SR, 3),
            "speakers": sorted({s["speaker"] for s in out_segments if "speaker" in s}), "segments": out_segments}


def live(args, device, compute_type):
    """--stream / --mic: live text while recording, then the final pipeline on the whole recording."""
    import streaming

    final_path = model_path(args.model, args.model_dir)
    live_path = model_path(args.live_model or args.model, args.model_dir)
    info(f"Loading live model {live_path.name} on {device} ({compute_type})")
    live_model = load_whisper(live_path, device, compute_type)
    blocks, stop = streaming.start_source("stdin" if args.stream else "mic", args.stream_rate, args.stream_format)
    emit({"type": "ready", "live_model": live_path.name, "model": final_path.name, "device": device})

    history, segmenter = streaming.AudioHistory(), streaming.Segmenter()

    def transcribe_utterance(start, end):
        start, end = max(0.0, start - streaming.PAD_SEC), end + streaming.PAD_SEC
        clip = history.get(start, end)
        if len(clip) < SR * 0.3:
            return
        # temperature 0 only: no re-decoding at higher temperatures, which costs several decoder passes per clip
        segments, _ = live_model.transcribe(clip, language=args.language, beam_size=args.live_beam_size,
                                            temperature=0.0, condition_on_previous_text=False, vad_filter=False)
        clip_sec = len(clip) / SR
        for s in segments:
            # a segment ending well past the clip is made up (typically "Thank you." on silence)
            if s.end > clip_sec + 1.0:
                continue
            if s.text.strip() and not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0):
                emit({"type": "live", "start": round(start + s.start, 2), "end": round(start + s.end, 2),
                      "text": s.text.strip()})

    pending = []  # utterances not transcribed yet

    def transcribe_pending():
        # Whisper encodes a full 30 s window per call however short the clip, so the utterances that queued up
        # during the previous call are joined into one clip: the live text catches up instead of falling behind
        while pending:
            start, end = pending.pop(0)
            while pending and pending[0][1] - start <= LIVE_CLIP_SEC:
                end = pending.pop(0)[1]
            transcribe_utterance(start, end)

    finished = False
    try:
        while not finished:
            block = blocks.get()
            while True:  # take every block that arrived meanwhile before transcribing
                if block is None:
                    finished = True
                    break
                history.append(block)
                pending.extend(segmenter.feed(block))
                try:
                    block = blocks.get_nowait()
                except queue.Empty:
                    break
            transcribe_pending()
    except KeyboardInterrupt:  # --mic: Ctrl+C ends the recording
        stop.set()
        # audio that was recorded but not yet transcribed live is kept for the final pass (not lost)
        while (block := blocks.get()) is not None:
            history.append(block)
    pending.extend(segmenter.flush())
    transcribe_pending()

    audio = history.get()
    if args.save_audio:
        save_wav(args.save_audio, audio)
        info(f"Recording saved to {args.save_audio}")
    if len(audio) < SR * 0.3:
        fail(EXIT_AUDIO, "no audio was received")

    progress(0)
    models = [live_model]
    del live_model  # only `models` holds it now, so final_pipeline can free the GPU
    if final_path != live_path:
        models.clear()  # one Whisper model on the GPU at a time (4 GB cards)
        gc.collect()
        info(f"Loading final model {final_path.name}")
        models.append(load_whisper(final_path, device, compute_type))
    result = final_pipeline(audio, models, args, device, final_path.name)
    formats = ["json", "srt", "vtt", "txt"] if args.output_format == "all" else [args.output_format]
    written = write_outputs(result, Path(args.output_dir), args.name, formats)
    emit({"type": "done", "files": [str(p) for p in written], "speakers": result["speakers"],
          "duration": result["duration"], "language": result["language"]})


def main():
    global LIVE
    # Piped stdout/stderr use the ANSI code page on Windows (cp1252), which cannot encode every transcribed character
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if PROBE_MLX in sys.argv[1:]:
        return probe_mlx()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="?", help="input audio (wav, mp3, m4a, ...); not with --stream / --mic")
    parser.add_argument("--audio_path", dest="audio_opt", help="same as the positional audio argument")
    parser.add_argument("--model_dir", required=True, help="folder with the models (see README.md)")
    parser.add_argument("--model", default="whisper-large-v3",
                        help="Whisper model for the (final) transcription: folder name in --model_dir, or a path")
    parser.add_argument("--language", default=None, help="e.g. nl, en; omit to detect it")
    parser.add_argument("--num_speakers", type=int, default=None, help="number of speakers, if known")
    parser.add_argument("--no_diarize", action="store_true", help="text only, no speakers")
    parser.add_argument("--diarize", action="store_true", help="accepted for WhisperX compatibility (on by default)")
    parser.add_argument("--speaker_method", default="silhouette", choices=["silhouette", "threshold"],
                        help="how the number of speakers is estimated (sentence_clustering.py)")
    parser.add_argument("--output_dir", default=".", help="where to write the result files")
    parser.add_argument("--output_format", default="json", choices=["json", "srt", "vtt", "txt", "all"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                        help="auto: cuda (NVIDIA) or mps (Apple GPU, macOS) when available, else cpu")
    parser.add_argument("--compute_type", default="int8", help="Whisper: int8 (default, fits 4 GB GPUs), float16, float32")
    parser.add_argument("--beam_size", type=int, default=5, help="Whisper beam size (final transcription)")
    parser.add_argument("--no_vad", action="store_true", help="do not skip non-speech with voice activity detection")
    parser.add_argument("--list_models", action="store_true", help="print the Whisper models in --model_dir as JSON")
    live_opts = parser.add_argument_group("live mode")
    live_opts.add_argument("--stream", action="store_true", help="live: raw PCM audio on stdin; close stdin to finish")
    live_opts.add_argument("--mic", action="store_true", help="live: record from the microphone; Ctrl+C to finish")
    live_opts.add_argument("--live_model", default=None, help="Whisper model for the live text (default: --model)")
    live_opts.add_argument("--live_beam_size", type=int, default=5, help="live text: smaller = less delay")
    live_opts.add_argument("--stream_rate", type=int, default=16000, help="--stream: sample rate of the PCM on stdin")
    live_opts.add_argument("--stream_format", default="s16le", choices=["s16le", "f32le"],
                           help="--stream: 16-bit integer or 32-bit float samples, little-endian, mono")
    live_opts.add_argument("--name", default="recording", help="live: base name of the result files")
    live_opts.add_argument("--save_audio", default=None, help="live: also save the recording to this .wav file")
    args = parser.parse_args()

    if args.list_models:
        print(json.dumps(whisper_models(args.model_dir)))
        return EXIT_OK
    LIVE = args.stream or args.mic
    if args.stream and args.mic:
        fail(EXIT_ARGS, "use either --stream or --mic")
    audio_path = args.audio or args.audio_opt
    if not LIVE:
        if not audio_path:
            fail(EXIT_ARGS, "no audio file given (or use --stream / --mic)")
        if not Path(audio_path).is_file():
            fail(EXIT_AUDIO, f"audio file not found: {audio_path}")
    final_path = model_path(args.model, args.model_dir)
    if args.live_model:
        model_path(args.live_model, args.model_dir)
    if not args.no_diarize:
        pyannote_folder(args.model_dir)  # fail now, not after minutes of transcription

    device = args.device
    if IS_MACOS:  # no CUDA on a Mac: the Apple GPU through mlx-whisper (Whisper) and PyTorch MPS (the rest)
        if device == "cuda":
            fail(EXIT_ARGS, "CUDA is not available on macOS: use --device mps (Apple GPU) or cpu")
        if device == "auto":
            # Not mlx_available(): importing mlx can kill the process (SIGTRAP, no exception to catch). mlx is only
            # imported for an MLX model folder; PyTorch falls back to the CPU itself where MPS is missing (Intel).
            device = "mps"
    else:
        if device == "mps":
            fail(EXIT_ARGS, "--device mps is only for macOS (Apple GPU): use cuda or cpu")
        cuda_dll_path()
        import ctranslate2

        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute_type = "int8" if device == "cpu" and args.compute_type == "float16" else args.compute_type

    started = time.time()
    try:
        if LIVE:
            live(args, device, compute_type)
            return EXIT_OK
        try:
            audio = decode_audio(audio_path)
        except Exception as e:
            fail(EXIT_AUDIO, f"could not read audio: {e}")
        if len(audio) < SR * 0.1:
            fail(EXIT_AUDIO, "audio is empty")
        progress(2)
        info(f"Transcribing with {final_path.name} on {device} ({compute_type})")
        result = final_pipeline(audio, [load_whisper(final_path, device, compute_type)], args, device, final_path.name)
    except SystemExit:
        raise
    except Exception as e:
        fail(EXIT_RUNTIME, f"failed on {device}: {type(e).__name__}: {e}")

    formats = ["json", "srt", "vtt", "txt"] if args.output_format == "all" else [args.output_format]
    written = write_outputs(result, Path(args.output_dir), Path(audio_path).stem, formats)
    progress(100)
    info(f"Done in {time.time() - started:.0f} s: {len(result['speakers']) or 'no'} speakers, "
         f"{len(result['segments'])} segments -> {', '.join(str(w) for w in written)}")
    return EXIT_OK


if __name__ == "__main__":
    # Frozen build: a multiprocessing child (spawn, e.g. from torch/pyannote) re-runs this program; without this it
    # runs main() without arguments and prints the argparse usage after "Done"
    multiprocessing.freeze_support()
    sys.exit(main())
