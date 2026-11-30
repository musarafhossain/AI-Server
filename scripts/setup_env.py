#!/usr/bin/env python3
"""Creates the project's Python environment (.venv/) from requirements.txt. Works on Windows, Linux and macOS.

Needs Python 3.12: the one running this script when it is 3.12, else `py -3.12` (Windows) or `python3.12`
(Linux/macOS), or --python <path>. Windows/Linux: PyTorch comes from the CUDA 12.8 wheel index.
macOS: plain PyPI (PyTorch with MPS) plus mlx-whisper for the Apple GPU.
build.py and test_build.py use .venv/ automatically once it exists.

  python scripts/setup_env.py
  python scripts/setup_env.py --python /usr/bin/python3.12 --recreate
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
IS_WINDOWS = os.name == "nt"
IS_MACOS = sys.platform == "darwin"


def venv_python():
    return VENV / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def env_python():
    """$PYTHON when it points to a real program; a wrong value (e.g. a folder) is ignored with a warning."""
    value = os.environ.get("PYTHON", "")
    if value and not (Path(value).is_file() or shutil.which(value)):
        print(f"WARNING: ignoring the PYTHON environment variable, it is not a Python executable: {value}")
        return ""
    return value


def base_python(arg):
    """The command that creates the venv: --python / $PYTHON, else a Python 3.12."""
    arg = arg or env_python()
    if arg:
        found = arg if Path(arg).is_file() else shutil.which(arg)
        if not found:
            sys.exit(f"ERROR: not a Python executable: {arg}\n"
                     "(from --python, or the PYTHON environment variable: point it to python.exe or remove it)")
        return [found]
    if sys.version_info[:2] == (3, 12):
        return [sys.executable]
    if IS_WINDOWS and shutil.which("py"):
        return ["py", "-3.12"]
    if shutil.which("python3.12"):
        return ["python3.12"]
    print(f"WARNING: no Python 3.12 found, using {sys.executable} (Python {sys.version.split()[0]})")
    return [sys.executable]


def run(cmd, error):
    if subprocess.call([str(c) for c in cmd]) != 0:
        sys.exit(f"ERROR: {error}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--python", default="", help="Python 3.12 to create the venv with (default: $PYTHON, else found)")
    p.add_argument("--recreate", action="store_true", help="delete an existing .venv first")
    a = p.parse_args()

    if a.recreate and VENV.exists():
        print(f"Deleting {VENV} ...")
        shutil.rmtree(VENV)
    py = venv_python()
    if not py.exists():
        cmd = base_python(a.python)
        print(f"Creating {VENV} with {' '.join(cmd)} ...")
        run(cmd + ["-m", "venv", VENV],
            "creating the venv failed (Python 3.12 + venv needed, e.g. apt install python3.12-venv; or --python <path>)")

    run([py, "-m", "pip", "install", "--upgrade", "pip"], "pip upgrade failed")
    extra = [] if IS_MACOS else ["--extra-index-url", TORCH_INDEX]   # no CUDA wheels for macOS
    run([py, "-m", "pip", "install", "-r", ROOT / "requirements.txt", *extra], "pip install failed")
    print(f"\nDone: {py}")


if __name__ == "__main__":
    main()
