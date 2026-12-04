"""whisperx.exe runtime: environment setup, exit codes, and the stdout/stderr protocol (fail, info, progress).

Imported first by whisperx_cli: it sets the environment before any heavy library is loaded."""
import importlib.util
import json
import os
import sys
import threading
import warnings
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # never download: every model comes from --model_dir
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # macOS: operations MPS lacks run on the CPU
IS_MACOS = sys.platform == "darwin"
warnings.filterwarnings("ignore")  # pyannote warns about torchcodec; audio is passed in memory, so it is unused

EXIT_OK, EXIT_ARGS, EXIT_MISSING_MODEL, EXIT_AUDIO, EXIT_RUNTIME = 0, 2, 3, 4, 5
SR = 16000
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
