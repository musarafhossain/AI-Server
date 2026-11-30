#!/usr/bin/env python3
"""Runs the built whisperx on a test recording and checks its output. Windows, Linux, macOS.

Uses the program from build.py and dist/models (build.py --models). The CUDA Toolkit and any Hugging Face / torch
cache are hidden from the program (PATH, CUDA_PATH*, CUDA_HOME, LD_LIBRARY_PATH, HF_HOME, TORCH_HOME), so the test
shows whether the bundle is self-contained. For a real check, also run it on a computer that never had Python,
CUDA or the models (only the NVIDIA driver), with the internet off.

  python scripts/test_build.py
  python scripts/test_build.py --audio path/to/audio.wav --device cpu --model whisper-large-v3
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
MODELS = DIST / "models"
OUT = DIST / "test_output"
IS_WINDOWS = os.name == "nt"
EXE = DIST / ("whisperx/whisperx.exe" if IS_WINDOWS else "whisperx-bin/whisperx")
DEFAULT_AUDIO = ROOT / "test_audio" / "nl_radio_interview.wav"   # 52 s, 2 speakers, Dutch


def fail(msg):
    sys.exit(f"FAILED: {msg}")


def heading(text):
    print(f"\n=== {text} ===", flush=True)


def hidden_env():
    """The environment without everything the end user will not have."""
    env = dict(os.environ)
    for k in list(env):
        if k.upper() in ("CUDA_PATH", "CUDA_HOME", "LD_LIBRARY_PATH") or k.upper().startswith("CUDA_PATH_V"):
            del env[k]
    if IS_WINDOWS:
        system_root = env.get("SystemRoot", r"C:\Windows")
        env["PATH"] = f"{system_root}\\System32;{system_root}"
    else:
        env["PATH"] = "/usr/bin:/bin"
    env["HF_HOME"] = str(OUT / "no_hf_cache")
    env["TORCH_HOME"] = str(OUT / "no_torch_cache")
    return env


def find_ffmpeg(python_arg):
    """System ffmpeg, else imageio-ffmpeg (from this Python or the build environment)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    candidates = [python_arg] if python_arg else [
        ROOT / ".venv" / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")]
    for py in candidates:
        if py and (Path(py).exists() or shutil.which(str(py))):
            r = subprocess.run([str(py), "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                               capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
    return None


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", default=os.environ.get("AUDIO") or (str(DEFAULT_AUDIO) if DEFAULT_AUDIO.exists() else None),
                   help="test recording (required when the default one does not exist)")
    p.add_argument("--model", default="whisper-large-v3")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--python", default=os.environ.get("PYTHON", ""), help="only for ffmpeg (stream test)")
    a = p.parse_args()

    if not a.audio:
        p.error("pass --audio <file> (or set AUDIO)")
    audio = Path(a.audio).resolve()
    if not audio.is_file():
        p.error(f"audio file not found: {audio}")
    if not EXE.exists():
        fail(f"Not built yet: {EXE} (run python scripts/build.py)")
    if not MODELS.is_dir():
        fail(f"No models folder: {MODELS} (run python scripts/build.py --models)")
    OUT.mkdir(parents=True, exist_ok=True)
    env = hidden_env()
    exe = str(EXE)
    common = ["--model_dir", str(MODELS), "--model", a.model, "--device", a.device]
    name = audio.stem

    heading("models found")
    code = subprocess.call([exe, "--list_models", "--model_dir", str(MODELS)], env=env)
    if code != 0:
        fail(f"--list_models failed (exit {code})")

    heading("transcription + speakers")
    t0 = time.time()
    proc = subprocess.Popen([exe, str(audio), *common, "--output_dir", str(OUT), "--output_format", "all"],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    warnings = []
    for line in proc.stdout:
        line = line.rstrip("\r\n")
        if line.startswith("WARNING:"):
            warnings.append(line)
        if not line.startswith("PROGRESS "):
            print(line, flush=True)
    code = proc.wait()
    # a missing piece in the bundle shows up as a warning, not an error: the run falls back and still succeeds
    if warnings:
        fail("warnings from whisperx: " + " | ".join(warnings))
    print(f"exit code {code}, {time.time() - t0:.0f} s")
    json_path = OUT / f"{name}.json"
    if code != 0 or not json_path.exists():
        fail(f"whisperx failed (exit {code})")
    r = json.loads(json_path.read_text(encoding="utf-8"))
    segs = r.get("segments", [])
    print(f"language {r.get('language')}, device {r.get('device')}, "
          f"{len(r.get('speakers', []))} speakers, {len(segs)} segments")
    for s in segs[:6]:
        print(f"[{s['start']:7.1f} - {s['end']:7.1f}] {s.get('speaker')}: {s['text']}")
    for ext in ("srt", "vtt", "txt"):
        if not (OUT / f"{name}.{ext}").exists():
            fail(f"missing {name}.{ext}")

    heading("text only (--no_diarize)")
    code = subprocess.call([exe, str(audio), *common, "--output_dir", str(OUT / "text_only"), "--no_diarize"], env=env)
    if code != 0:
        fail(f"--no_diarize failed (exit {code})")

    heading("live mode (--stream): audio piped in real time")
    # ffmpeg plays the file at real speed into whisperx's stdin (raw bytes, no shell in between)
    ffmpeg = find_ffmpeg(a.python)
    if ffmpeg:
        feeder = subprocess.Popen([ffmpeg, "-loglevel", "error", "-re", "-i", str(audio),
                                   "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], stdout=subprocess.PIPE)
        stream = subprocess.Popen([exe, "--stream", *common, "--output_dir", str(OUT / "stream"), "--name", "stream"],
                                  env=env, stdin=feeder.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, encoding="utf-8", errors="replace")
        feeder.stdout.close()   # whisperx now owns the read end
        events = []
        for line in stream.stdout:
            if line.startswith("{"):
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
        stream.wait()
        feeder.wait()
        live = [e for e in events if e.get("type") == "live"]
        done = [e for e in events if e.get("type") == "done"]
        print(f"{len(live)} live lines; first: {live[0].get('text') if live else ''}")
        if not live or not done:
            fail("--stream failed")
        print(f"final: {len(done[0].get('speakers', []))} speakers, files: {', '.join(done[0].get('files', []))}")
    else:
        print("skipped (no ffmpeg: install ffmpeg, or pip install imageio-ffmpeg into the build environment)")

    heading("missing model must give exit code 3")
    code = subprocess.call([exe, str(audio), "--model_dir", str(MODELS), "--model", "whisper-does-not-exist"],
                           env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if code != 3:
        fail(f"expected exit code 3, got {code}")
    print("ok")

    print(f"\nAll checks passed. Results in {OUT}")


if __name__ == "__main__":
    main()
