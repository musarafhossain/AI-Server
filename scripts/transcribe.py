#!/usr/bin/env python3
"""Runs the transcription from the Python source (src/whisperx_cli.py), without building whisperx.exe first.
Same options and output as whisperx.exe (see README.md, "Command line"). Windows, Linux, macOS.

Python: --python (or $PYTHON), else the project's .venv (scripts/setup_env.py), else the Python running this script.
--model_dir defaults to dist/models (made by prepare_models.py / build.py --models).

  python scripts/transcribe.py test_audio/nl_radio_interview.wav
  python scripts/transcribe.py meeting.wav --model whisper-large-v3-turbo --language nl --num_speakers 3
  python scripts/transcribe.py meeting.wav --model_dir D:/models --output_dir out --output_format all
  python scripts/transcribe.py --mic --live_model whisper-large-v3-turbo
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "src" / "whisperx_cli.py"
DEFAULT_MODELS = ROOT / "dist" / "models"
IS_WINDOWS = os.name == "nt"


def env_python():
    """$PYTHON when it points to a real program; a wrong value (e.g. a folder) is ignored with a warning."""
    value = os.environ.get("PYTHON", "")
    if value and not (Path(value).is_file() or shutil.which(value)):
        print(f"WARNING: ignoring the PYTHON environment variable, it is not a Python executable: {value}",
              file=sys.stderr)
        return ""
    return value


def find_python(arg):
    """--python / $PYTHON, else .venv, else this Python."""
    arg = arg or env_python()
    if arg:
        found = arg if Path(arg).is_file() else shutil.which(arg)
        if not found:
            sys.exit(f"ERROR: not a Python executable: {arg}\n"
                     "(from --python, or the PYTHON environment variable: point it to python.exe or remove it)")
        return str(found)
    venv = ROOT / ".venv" / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
    return str(venv) if venv.exists() else sys.executable


def main():
    args = sys.argv[1:]
    python = ""
    if "--python" in args:   # our own option; everything else goes to whisperx_cli.py unchanged
        i = args.index("--python")
        if i + 1 >= len(args):
            sys.exit("ERROR: --python needs a path")
        python = args[i + 1]
        del args[i:i + 2]
    wants_help = any(a in ("-h", "--help") for a in args)
    if not wants_help and not any(a == "--model_dir" or a.startswith("--model_dir=") for a in args):
        if not DEFAULT_MODELS.is_dir():
            sys.exit(f"ERROR: no models folder at {DEFAULT_MODELS}\n"
                     "Prepare it first (scripts/prepare_models.py --out dist/models), or pass --model_dir <folder>.")
        args += ["--model_dir", str(DEFAULT_MODELS)]
    if wants_help:
        print(__doc__)
    return subprocess.call([find_python(python), str(CLI), *args])


if __name__ == "__main__":
    sys.exit(main())
