#!/usr/bin/env python3
"""Deletes everything generated, keeping only the source: .venv/, build/, dist/ (program, models, zips), models/,
zips/, __pycache__/ folders and the transcripts of test_audio/ (e.g. nl_radio_interview.json). Windows, Linux, macOS.

Shows the list first and asks before deleting (--yes skips the question, --dry-run only shows it).

  python scripts/clean.py
  python scripts/clean.py --keep-venv --keep-models      # only the build output and caches
  python scripts/clean.py --yes
"""
import argparse
import os
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_EXT = {".json", ".srt", ".vtt", ".tsv", ".txt"}            # whisperx_cli output formats
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".webm"}


def targets(keep_venv, keep_models):
    found = []
    if not keep_venv:
        found.append(ROOT / ".venv")
    found += [ROOT / "build", ROOT / "models", ROOT / "zips"]
    dist = ROOT / "dist"
    if keep_models:
        found += [p for p in dist.iterdir() if p.name != "models"] if dist.is_dir() else []
    else:
        found.append(dist)
    for folder in ("src", "scripts", "packaging"):
        found += (ROOT / folder).rglob("__pycache__")
    # transcripts written next to the test audio or in the project folder: <audio name>.<json|srt|...>
    audio = {p.stem for p in (ROOT / "test_audio").glob("*") if p.suffix.lower() in AUDIO_EXT}
    for folder in (ROOT, ROOT / "test_audio"):
        found += [p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in OUTPUT_EXT and p.stem in audio]
    return [p for p in found if p.exists()]


def size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def remove(path):
    def unlock(func, p, _):   # read-only files (e.g. git objects, some wheels on Windows)
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if path.is_dir() and not path.is_symlink():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=unlock)
        else:
            shutil.rmtree(path, onerror=unlock)
    else:
        path.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep-venv", action="store_true", help="keep .venv (no reinstall needed)")
    p.add_argument("--keep-models", action="store_true", help="keep dist/models (no new download needed)")
    p.add_argument("--yes", "-y", action="store_true", help="do not ask")
    p.add_argument("--dry-run", action="store_true", help="only show what would be deleted")
    a = p.parse_args()

    found = targets(a.keep_venv, a.keep_models)
    if not found:
        print("Nothing to clean: only the source is left.")
        return
    total = 0
    for path in found:
        n = size(path)
        total += n
        print(f"  {n / 1024 ** 2:10.1f} MB  {path.relative_to(ROOT)}{'/' if path.is_dir() else ''}")
    print(f"  {total / 1024 ** 2:10.1f} MB  total")
    if a.dry_run:
        return
    if not a.yes and input("Delete these? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Cancelled.")
        return
    failed = False
    for path in found:
        try:
            remove(path)
        except OSError as e:
            failed = True
            print(f"ERROR: could not delete {path} ({e}); is a program using it (e.g. the .venv Python)?")
    print("Done." if not failed else "Done, with errors.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
