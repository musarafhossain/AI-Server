"""Whisper models: finding them under --model_dir, the MLX check (macOS), and loading faster-whisper or mlx-whisper."""
import importlib.util
import sys
import threading
from pathlib import Path

from wx_runtime import IS_MACOS, EXIT_OK, EXIT_MISSING_MODEL, EXIT_RUNTIME, SR, _package_root, fail, info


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

    # the probe re-runs the entry point: whisperx.exe when frozen, whisperx_cli.py from source
    cli = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(Path(__file__).with_name("whisperx_cli.py"))]
    cmd = cli + [PROBE_MLX]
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
