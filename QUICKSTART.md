# Quick start: commands in order

Run every command from the project folder (`Transcription Engine/`). On Linux/macOS use `python3` if `python` is not
Python 3. Details for each step are in [README.md](README.md).

## 1. Create the Python environment (once)

Needs Python 3.12 installed.

```bash
python scripts/setup_env.py
```

Creates `.venv/` with everything from `requirements.txt` (PyTorch with CUDA 12.8; on macOS the normal PyTorch with
Apple GPU support plus mlx-whisper). On macOS use `python3`.

## 2. Get the speaker model (once per build machine)

The pyannote speaker model needs a Hugging Face token one time:

1. Log in at huggingface.co, open `pyannote/speaker-diarization-community-1` and accept its conditions.
2. Create a token (Settings → Access Tokens, type "Read").
3. Download the models:

Windows (PowerShell):

```powershell
$env:HF_TOKEN = "hf_..."; .venv\Scripts\python.exe scripts\prepare_models.py --out dist\models --download
```

Linux / macOS:

```bash
HF_TOKEN=hf_... .venv/bin/python scripts/prepare_models.py --out dist/models --download
```

After this the models are in the local cache; the token is not needed again. On a Mac the Whisper models are
downloaded as MLX models (Apple GPU) automatically.

## Optional: transcribe from Python (no build)

After steps 1 and 2 you can already transcribe from the source:

```bash
python scripts/transcribe.py test_audio/nl_radio_interview.wav
python scripts/transcribe.py meeting.wav --language nl --num_speakers 3 --output_format all
```

Same options as the program (see README.md, "Command line"); models come from `dist/models`.

## Optional: from Node.js

```bash
node examples/node/whisperx.mjs file test_audio/nl_radio_interview.wav   # final result
node examples/node/whisperx.mjs live test_audio/nl_radio_interview.wav   # live text + final (needs ffmpeg)
```

Uses the build in `dist/` if it exists, else the `.venv` source (README.md, "Node.js example").

## 3. Build the program

```bash
python scripts/build.py --models            # program + dist/models
python scripts/build.py --models --zip      # also the zips for distribution (dist/zips)
python scripts/build.py --zip               # Production Build
```

Result: `dist/whisperx/whisperx.exe` (Windows) or `dist/whisperx-bin/whisperx` (Linux/macOS).

## 4. Test the build

```bash
python scripts/test_build.py
python3 scripts/test_build.py --device mps     # macOS (Apple Silicon): test the Apple GPU
```

It must end with `All checks passed`.

## Later

* After a code change: only steps 3 and 4. Once `dist/models` exists, `python scripts/build.py` (without `--models`)
  is enough.

## Start over

```bash
python scripts/clean.py --dry-run                    # first see what would be deleted
python scripts/clean.py                              # deletes .venv, build/, dist/, caches; keeps the source
python scripts/clean.py --keep-venv --keep-models    # only the build output and caches
python scripts/clean.py --yes                        # without the question
```

Then start again from step 1 (more in README.md, "Clean").
