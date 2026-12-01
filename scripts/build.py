#!/usr/bin/env python3
"""Builds whisperx with PyInstaller (one folder), and optionally the models folder and zips. Windows, Linux, macOS.

Result:
  dist/whisperx/whisperx.exe     + _internal/ + pyannote/   (Windows)
  dist/whisperx-bin/whisperx     + _internal/ + pyannote/   (Linux/macOS; whisperx/ would collide with the binary)
  dist/models/   (with --models: the downloadable models, plain folders + models.json)
  dist/zips/     (with --zip: whisperx.zip and one zip per downloadable model, e.g. for a CDN)

Python: --python (or $PYTHON), else the project's .venv (scripts/setup_env.py), else the Python running this
script. PyInstaller is installed into it when missing.
PyInstaller cannot cross-compile: build on each OS you ship for.

  python scripts/build.py
  python scripts/build.py --models --whisper large-v3 large-v3-turbo --align en nl
  python scripts/build.py --models --zip
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
WORK = ROOT / "build"
SPEC = ROOT / "packaging" / "whisperx.spec"
PREPARE = ROOT / "scripts" / "prepare_models.py"
IS_WINDOWS = os.name == "nt"
FOLDER = DIST / ("whisperx" if IS_WINDOWS else "whisperx-bin")   # the spec names it so
EXE = FOLDER / ("whisperx.exe" if IS_WINDOWS else "whisperx")


def env_python():
    """$PYTHON when it points to a real program; a wrong value (e.g. a folder) is ignored with a warning."""
    value = os.environ.get("PYTHON", "")
    if value and not (Path(value).is_file() or shutil.which(value)):
        print(f"WARNING: ignoring the PYTHON environment variable, it is not a Python executable: {value}")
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
    if venv.exists():
        return str(venv)
    return sys.executable


ARCH_NAMES = {"amd64": "x64", "x86_64": "x64", "x64": "x64", "arm64": "arm64", "aarch64": "arm64",
              "win32": "x86", "x86": "x86", "i386": "x86", "i686": "x86", "armv7l": "armv7"}


def default_platform(py):
    """`<os>-<cpu>` of the Python that builds (the program gets its CPU type), e.g. windows-x64, macos-arm64."""
    query = "import platform, sysconfig; print(sysconfig.get_platform()); print(platform.machine())"
    try:
        tag, machine = subprocess.check_output([py, "-c", query], text=True).split()[:2]
    except (OSError, subprocess.CalledProcessError, ValueError):
        tag, machine = "", platform.machine()
    # Windows: the interpreter's own build (win-amd64 / win-arm64 / win32), also right under emulation.
    # macOS/Linux: the running CPU (a universal2 Python reports universal2 as its build).
    raw = tag.split("-")[-1] if IS_WINDOWS and tag.startswith("win") else machine
    arch = ARCH_NAMES.get(raw.lower(), raw.lower() or "unknown")
    system = "windows" if IS_WINDOWS else "macos" if sys.platform == "darwin" else "linux"
    return f"{system}-{arch}"


def split_list(values):
    """Accepts `a b`, `a,b` and mixes of both."""
    return [v for item in values for v in item.split(",") if v]


def run(cmd, error):
    if subprocess.call([str(c) for c in cmd]) != 0:
        sys.exit(f"ERROR: {error}")


def heading(text):
    print(f"\n=== {text} ===", flush=True)


def folder_size(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def zip_folder(folder, out):
    """Flat zip: whisperx[.exe], _internal/ and pyannote/ at the top. Handles zips over 4 GB and keeps the
    Unix permissions (the executable bit of whisperx and the .so files)."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for base, dirs, files in os.walk(folder):
            dirs.sort()
            for name in sorted(files):
                path = os.path.join(base, name)
                z.write(path, os.path.relpath(path, folder))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--python", default="", help="Python environment to build with (default: $PYTHON, else .venv)")
    p.add_argument("--models", action="store_true", help="also prepare dist/models")
    p.add_argument("--whisper", nargs="+", default=["large-v3"], help="Whisper models for --models (default large-v3)")
    p.add_argument("--align", nargs="+", default=["en", "nl"], help="alignment languages for --models (default en nl)")
    p.add_argument("--zip", action="store_true", help="also write the zips to dist/zips")
    p.add_argument("--version", default="1.0.0", help="version in the zip name (default 1.0.0)")
    p.add_argument("--platform", default="",
                   help="platform in the zip name (default: from the build Python, e.g. windows-x64, macos-arm64)")
    p.add_argument("--no-pyannote", action="store_true", help="do not put the speaker model next to the program")
    p.add_argument("--no-mlx", action="store_true",
                   help="CTranslate2 Whisper models for --models even on Apple Silicon (CI: its VMs have no Metal GPU)")
    a = p.parse_args()
    whisper, align = split_list(a.whisper), split_list(a.align)

    py = find_python(a.python)
    platform_name = a.platform or default_platform(py)
    os.chdir(ROOT)
    if subprocess.call([py, "-c", "import PyInstaller"], stderr=subprocess.DEVNULL) != 0:
        print(f"Installing PyInstaller into {py} ...")
        run([py, "-m", "pip", "install", "pyinstaller"], "pip install pyinstaller failed")

    heading("Downloading nltk punkt_tab (sentence splitter for the word alignment)")
    nltk_data = WORK / "nltk_data"
    if not (nltk_data / "tokenizers" / "punkt_tab").is_dir():
        nltk_data.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        # python.org Pythons on macOS have no CA certificates: use certifi's (installed with requests) when present
        ca = subprocess.run([py, "-c", "import certifi; print(certifi.where())"],
                            capture_output=True, text=True).stdout.strip()
        if ca:
            env.setdefault("SSL_CERT_FILE", ca)
        script = "import sys, nltk; sys.exit(0 if nltk.download('punkt_tab', download_dir=sys.argv[1]) else 1)"
        if subprocess.call([py, "-c", script, str(nltk_data)], env=env) != 0:
            sys.exit("ERROR: could not download nltk punkt_tab")
    os.environ["WHISPERX_NLTK_DATA"] = str(nltk_data)   # read by the spec

    heading(f"Building {EXE.name} with {py}")
    started = time.time()
    run([py, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", DIST, "--workpath", WORK, SPEC],
        "PyInstaller failed")
    if not EXE.exists():
        sys.exit(f"ERROR: PyInstaller produced no {EXE}")

    # The speaker model (pyannote, 32 MB) ships with the program: it is the one model that cannot be downloaded
    # without a Hugging Face token. whisperx looks for it in <model_dir>/pyannote first, then in <program folder>/pyannote.
    if not a.no_pyannote:
        heading(f"Adding the pyannote model to {FOLDER.relative_to(ROOT)}/pyannote")
        tmp = WORK / "pyannote_model"
        shutil.rmtree(tmp, ignore_errors=True)
        ok = subprocess.call([py, str(PREPARE), "--out", str(tmp), "--whisper", "--align"]) == 0
        if not ok or not (tmp / "pyannote" / "config.yaml").exists():
            sys.exit("ERROR: pyannote model not found in the Hugging Face cache "
                     "(run once with HF_TOKEN: prepare_models.py --download)")
        target = FOLDER / "pyannote"
        shutil.rmtree(target, ignore_errors=True)
        shutil.move(str(tmp / "pyannote"), str(target))
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"whisperx: {folder_size(FOLDER) / 1024 ** 3:.2f} GB in {(time.time() - started) / 60:.0f} min -> {FOLDER}")

    if a.models:
        heading("Preparing models")
        # downloadable models only: pyannote ships inside the program folder (above)
        cmd = [py, PREPARE, "--out", DIST / "models", "--whisper", *whisper, "--align", *align]
        if not a.no_pyannote:
            cmd.append("--no_pyannote")
        if a.no_mlx:
            cmd.append("--no_mlx")
        if a.zip:
            cmd += ["--zip", DIST / "zips"]
        run(cmd, "prepare_models.py failed")

    if a.zip:
        zips = DIST / "zips"
        zips.mkdir(parents=True, exist_ok=True)
        zip_path = zips / f"whisperx-{a.version}-{platform_name}.zip"
        print(f"Zipping {FOLDER.name} -> {zip_path}", flush=True)
        zip_path.unlink(missing_ok=True)
        zip_folder(FOLDER, zip_path)
        shutil.copyfile(zip_path, zips / "whisperx.zip")   # also keep whisperx.zip for general use

    print("\nDone. Test with: python scripts/test_build.py")


if __name__ == "__main__":
    main()
