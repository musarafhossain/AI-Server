#!/usr/bin/env python3
"""Creates the project's Python environment (.venv/) from requirements.txt. Works on Windows, Linux and macOS.

Needs Python 3.12: the one running this script when it is 3.12, else `py -3.12` (Windows) or `python3.12`
(Linux/macOS), or --python <path>. Windows/Linux: PyTorch comes from the CUDA 12.8 wheel index.
macOS (Apple Silicon): plain PyPI (PyTorch with MPS) plus mlx-whisper for the Apple GPU.
macOS (Intel): PyPI has no PyTorch 2.8 for Intel Macs, so .venv is a conda environment instead: PyTorch 2.8 from
conda-forge (micromamba, mamba or conda from PATH, or --conda <path>), then requirements-macos-x64.txt with pip.
Windows ARM64: CPU only. requirements-windows-arm64.txt is a full lock installed with --no-deps, torch from the PyTorch
CPU index; torchaudio and ctranslate2 have no Windows ARM64 wheels, so they come from a folder of self-built wheels
(--wheels <dir> or $WHISPERX_WHEELS; .github/workflows/build.yml shows how to build them).
build.py and test_build.py use .venv/ automatically once it exists.

  python scripts/setup_env.py
  python scripts/setup_env.py --python /usr/bin/python3.12 --recreate
  python scripts/setup_env.py --conda "$(command -v micromamba)"        # Intel Mac
  python scripts/setup_env.py --wheels <folder with the built wheels>   # Windows ARM64
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"   # Windows ARM64: the only place with torch wheels for it
IS_WINDOWS = os.name == "nt"
IS_MACOS = sys.platform == "darwin"
IS_INTEL_MAC = IS_MACOS and platform.machine() == "x86_64"
# The platform of the Python running this script (an x64 Python under emulation on an ARM PC builds an x64 engine)
IS_WINDOWS_ARM = IS_WINDOWS and sysconfig.get_platform() == "win-arm64"
# Intel Macs: what conda-forge installs into .venv before requirements-macos-x64.txt (PyPI stops at torch 2.2.2 there)
CONDA_PACKAGES = ["python=3.12", "pytorch=2.8.0", "torchaudio=2.8.0", "torchvision=0.23.0", "torchcodec=0.8.1", "pip"]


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


def conda_tool(arg):
    """--conda / $CONDA_EXE / $MAMBA_EXE, else micromamba, mamba or conda from PATH."""
    for value in (arg, os.environ.get("MAMBA_EXE", ""), os.environ.get("CONDA_EXE", "")):
        if value:
            found = value if Path(value).is_file() else shutil.which(value)
            if found:
                return found
            if value == arg:
                sys.exit(f"ERROR: not a conda executable: {arg}")
    for name in ("micromamba", "mamba", "conda"):
        found = shutil.which(name)
        if found:
            return found
    sys.exit("ERROR: an Intel Mac needs micromamba, mamba or conda for PyTorch 2.8 (conda-forge); "
             "install one (e.g. brew install micromamba) or pass --conda <path>")


def requirements_file():
    if IS_INTEL_MAC:
        return ROOT / "requirements-macos-x64.txt"
    if IS_WINDOWS_ARM:
        return ROOT / "requirements-windows-arm64.txt"
    return ROOT / "requirements.txt"


def wheels_dir(arg):
    """Windows ARM64: the folder with the self-built torchaudio and ctranslate2 wheels (--wheels / $WHISPERX_WHEELS)"""
    value = arg or os.environ.get("WHISPERX_WHEELS", "")
    if not value or not Path(value).is_dir():
        sys.exit("ERROR: Windows ARM64 needs self-built torchaudio and ctranslate2 wheels (none on PyPI): pass "
                 "--wheels <folder> or set WHISPERX_WHEELS (see the 'Windows ARM64 wheels' steps of "
                 f".github/workflows/build.yml){f'; not a folder: {value}' if value else ''}")
    return Path(value).resolve()


def run(cmd, error):
    if subprocess.call([str(c) for c in cmd]) != 0:
        sys.exit(f"ERROR: {error}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--python", default="", help="Python 3.12 to create the venv with (default: $PYTHON, else found)")
    p.add_argument("--recreate", action="store_true", help="delete an existing .venv first")
    p.add_argument("--conda", default="", help="Intel Mac: micromamba/mamba/conda to create .venv with (default: found)")
    p.add_argument("--wheels", default="",
                   help="Windows ARM64: folder with the built torchaudio/ctranslate2 wheels (default: $WHISPERX_WHEELS)")
    a = p.parse_args()
    wheels = wheels_dir(a.wheels) if IS_WINDOWS_ARM else None   # checked before anything is created

    if a.recreate and VENV.exists():
        print(f"Deleting {VENV} ...")
        shutil.rmtree(VENV)
    py = venv_python()
    if not py.exists() and IS_INTEL_MAC:
        tool = conda_tool(a.conda)
        print(f"Creating {VENV} with {tool} (conda-forge PyTorch 2.8) ...")
        run([tool, "create", "--yes", "--prefix", VENV, "--channel", "conda-forge", "--override-channels",
             *CONDA_PACKAGES], "creating the conda environment failed")
    elif not py.exists():
        cmd = base_python(a.python)
        print(f"Creating {VENV} with {' '.join(cmd)} ...")
        run(cmd + ["-m", "venv", VENV],
            "creating the venv failed (Python 3.12 + venv needed, e.g. apt install python3.12-venv; or --python <path>)")

    run([py, "-m", "pip", "install", "--upgrade", "pip"], "pip upgrade failed")
    if IS_WINDOWS_ARM:
        # Full lock without dependency resolution: whisperx/pyannote declare packages with no Windows ARM64 wheel
        extra = ["--no-deps", "--extra-index-url", CPU_INDEX, "--find-links", wheels]
    elif IS_MACOS:
        extra = []   # no CUDA wheels for macOS
    else:
        extra = ["--extra-index-url", TORCH_INDEX]
    run([py, "-m", "pip", "install", "-r", requirements_file(), *extra], "pip install failed")
    print(f"\nDone: {py}")


if __name__ == "__main__":
    main()
