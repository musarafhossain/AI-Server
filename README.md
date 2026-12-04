# Transcription Engine (whisperx.exe)

Python multi-user API example (live transcription, queued final transcription and local LLM):
[বাংলা setup ও AdonisJS integration নির্দেশনা](PYTHON_SERVER.md).

One standalone program (PyInstaller, one folder) that does what the WhisperX command line does: transcription,
word alignment and speakers, in one run, for files and live. Users need no Python, no CUDA Toolkit and no Hugging
Face token: every model is loaded from a models folder, nothing is ever downloaded.

```
whisperx.exe meeting.wav --model_dir models [--model whisper-large-v3] [--language nl] [--num_speakers 3]
             [--output_dir out] [--output_format json|srt|vtt|txt|all] [--no_diarize] [--device auto|cuda|mps|cpu]
whisperx.exe --stream --model_dir models --live_model whisper-large-v3-turbo --model whisper-large-v3 ...  # app pipes audio
whisperx.exe --mic    --model_dir models --live_model whisper-large-v3-turbo --model whisper-large-v3 ...  # microphone
```

1. **Transcribe:** faster-whisper (Whisper on CTranslate2), voice activity detection, word timestamps
2. **Word timing:** aligned to the audio with wav2vec2 (`models/align-<language>`); without that model Whisper's own
   word timing is used and a warning printed (speaker changes without punctuation may then be missed)
3. **Speakers:** words cut into units at punctuation and pauses, one WeSpeaker voice embedding per unit (pyannote),
   units clustered; the silhouette method picks the number of speakers unless `--num_speakers` is given

Size: ≈ 5–7 GB unpacked without models (mostly PyTorch with CUDA), ≈ 2–3 GB as a 7z/zip.

New here? See [QUICKSTART.md](QUICKSTART.md) for the commands in order.

## Project structure

```
Transcription Engine/
├── src/                        source of whisperx.exe
│   ├── whisperx_cli.py           entry point: command line, final pipeline, live mode
│   ├── wx_runtime.py             environment, exit codes, stdout/stderr protocol (fail, info, progress)
│   ├── wx_models.py              Whisper model lookup, MLX check, faster-whisper / mlx-whisper loading
│   ├── wx_audio.py               audio decode and .wav save
│   ├── wx_recovery.py            transcription with recovery of missed speech
│   ├── wx_speakers.py            word alignment, speaker labels, model preloading
│   ├── wx_outputs.py             segments, json/txt/srt/vtt output, result dict
│   ├── streaming.py              live audio: stdin / microphone input, utterance detection
│   └── sentence_clustering.py    speaker clustering
├── scripts/                    developer tools (run from any folder)
│   ├── setup_env.py              creates .venv from requirements.txt
│   ├── build.py                  builds the program, optionally the models folder and zips
│   ├── test_build.py             runs the built program with CUDA Toolkit and model caches hidden, checks the output
│   ├── transcribe.py             runs the transcription from the Python source (no build needed)
│   ├── clean.py                  deletes everything generated, keeps only the source
│   └── prepare_models.py         builds the models\ folder (+ models.json, optional per-model zips) from local caches
├── packaging/                  PyInstaller build definition
│   ├── whisperx.spec
│   ├── version_info.txt          Windows file details (Ilvi company/product name, version)
│   └── whisperx.manifest         Windows manifest
├── examples/node/whisperx.mjs  Node.js example: final and live transcription
├── test_audio/                 test recording for test_build.py
│   ├── nl_radio_interview.wav            Dutch radio interview, 2 speakers (16 kHz mono)
│   └── nl_radio_interview.reference.json what was said, per speaker
├── assets/                     program icon (ilvi_logo.ico on Windows, ilvi_logo.png on macOS)
├── requirements.txt            pinned packages
├── .gitattributes              line endings
├── QUICKSTART.md               the commands in order (setup, models, build, test)
└── README.md

Generated (git-ignored): .venv  build  dist/whisperx (Windows) or dist/whisperx-bin (Linux/macOS)
                         dist/models  dist/zips  dist/test_output
```

## Developer scripts

All scripts are Python and work the same on Windows, Linux and macOS, from any folder. Each has `--help`.
PyInstaller cannot cross-compile: build on every OS you ship for.

| Script | What it does | Run with |
|---|---|---|
| `setup_env.py` | creates `.venv/` from `requirements.txt` ([Setup](#setup)) | any Python 3 |
| `prepare_models.py` | builds the models folder + `models.json` (+ zips) ([Models](#prepare-the-models-folder)) | the `.venv` Python (needs whisperx, faster-whisper, torch) |
| `build.py` | builds the program; `--models` / `--zip` also run `prepare_models.py` ([Build](#build)) | any Python 3 |
| `test_build.py` | checks the built program on `test_audio/` ([Test](#test)) | any Python 3 |
| `transcribe.py` | runs the transcription from the Python source, no build needed ([Run from Python](#run-from-python-no-build)) | any Python 3 |
| `clean.py` | deletes everything generated (`.venv`, `build/`, `dist/`, caches, test transcripts), keeps only the source; asks first | any Python 3 |

`setup_env.py`, `build.py`, `test_build.py`, `transcribe.py` and `clean.py` use only the standard library; `build.py` runs `prepare_models.py`
with the `.venv` Python itself.

## Linux / macOS

Same program, scripts and options. The program is `dist/whisperx-bin/whisperx` (not `dist/whisperx/`: on Linux that
name would collide with the binary).

* Build machine: Python 3.12 with venv (`sudo apt install python3.12 python3.12-venv`), an x86-64 Linux (build on
  the oldest distribution you want to support: the binary needs a glibc at least as new as the build machine's).
* Users: an NVIDIA driver for CUDA 12.8 (otherwise `--device cpu`); `libportaudio2` only for `--mic`
  (`sudo apt install libportaudio2`). `ffmpeg` is optional for the stream test.
* CUDA: cuBLAS comes from the `nvidia-cublas-cu12` wheel; the spec bundles it and `whisperx_cli.py` loads it before
  CTranslate2, so no CUDA Toolkit is needed.
* The zip keeps the executable bit of `whisperx` and the `.so` files.
* Not yet built or run on Linux or macOS. Expect the first build to need spec fixes, as on Windows.

### macOS: Apple GPU (Apple Silicon)

* CTranslate2 has no Apple GPU backend, so on a Mac Whisper runs through **mlx-whisper** (MLX, Apple GPU) and word
  alignment + speakers through **PyTorch MPS**. `--device auto` picks `mps` there; `--device cuda` gives exit code 2.
* `setup_env.py` installs the normal PyTorch wheels (MPS built in) plus `mlx-whisper` on macOS (no CUDA index).
* `prepare_models.py` downloads the Whisper models as MLX models by default on macOS (`mlx-community/...`), into the
  same folder names (`whisper-large-v3`, ...), so `--model whisper-large-v3` works unchanged. `--no_mlx` gives
  CTranslate2 models instead; with those Whisper runs on the CPU (with a warning).
* MLX differences: no beam search (`--beam_size` is ignored, greedy decoding), and the detected language has no
  probability. Voice activity detection silences the non-speech before MLX, so times stay those of the whole audio.
* Intel Macs: no MLX, everything runs on the CPU (`--device cpu`). PyPI has no PyTorch 2.8 for Intel Macs, so
  `setup_env.py` makes `.venv` a conda-forge environment there (PyTorch 2.8 via micromamba, mamba or conda from PATH,
  or `--conda <path>`) and then pip-installs `requirements-macos-x64.txt`. Needs one of them, e.g. `brew install micromamba`.
* Not tested on a real Mac yet: run `python3 scripts/test_build.py --device mps` on an Apple Silicon Mac first.

### Windows ARM64 (Snapdragon)

* CPU only (`--device cpu`): CUDA needs NVIDIA, and CTranslate2/PyTorch have no Qualcomm GPU/NPU backend.
* Needs a native ARM64 Python 3.12 (an x64 Python under emulation builds an x64 engine).
* torchaudio 2.8.0 and ctranslate2 4.8.3 have no Windows ARM64 wheels: the "Windows ARM64 wheels" steps of
  `.github/workflows/build.yml` build them (cached on CI). For a local build, build them the same way and run
  `python scripts/setup_env.py --wheels <folder with the wheels>` (or set `WHISPERX_WHEELS`).
* `setup_env.py` then installs `requirements-windows-arm64.txt`, a full lock with `--no-deps` (torch from the PyTorch
  CPU index; torchvision, torchcodec and the gRPC OpenTelemetry exporter left out: no ARM64 wheels, not needed).
* CTranslate2 there uses Ruy without OpenMP, so Whisper is slower than on x64 CPUs. Not run on CI yet.

## Setup

```bash
python scripts/setup_env.py                 # Python 3.12 -> .venv/ with requirements.txt (PyTorch CUDA 12.8 wheels)
python scripts/setup_env.py --recreate      # delete .venv first; --python <path> picks the Python 3.12
```

It finds Python 3.12 itself (the running Python, `py -3.12` on Windows, `python3.12` on Linux/macOS).
build.py and test_build.py use `.venv` when it exists, otherwise the Python running them; `--python <path>` (or
`$PYTHON`) overrides.

## Run from Python (no build)

`scripts/transcribe.py` runs `src/whisperx_cli.py` with the `.venv` Python: the same options and output as
whisperx.exe, without building first. It needs `.venv` ([Setup](#setup)) and a models folder (default `dist/models`,
from `prepare_models.py` or `build.py --models`).

```bash
python scripts/transcribe.py test_audio/nl_radio_interview.wav                       # -> nl_radio_interview.json
python scripts/transcribe.py meeting.wav --model whisper-large-v3-turbo --language nl --num_speakers 3
python scripts/transcribe.py meeting.wav --model_dir path/to/models --output_dir out --output_format all
python scripts/transcribe.py meeting.wav --no_diarize --device cpu
python scripts/transcribe.py --mic --live_model whisper-large-v3-turbo               # live from the microphone
python scripts/transcribe.py --list_models
```

Or call the source directly (then `--model_dir` is required):

```bash
.venv/bin/python src/whisperx_cli.py meeting.wav --model_dir dist/models             # Windows: .venv\Scripts\python.exe
```

The speaker model is taken from `<model_dir>/pyannote`, else from the built program's `dist/whisperx/pyannote`
(Linux/macOS `dist/whisperx-bin/pyannote`). `--python <path>` (or `$PYTHON`) picks another Python.

## Command line

| Option | Meaning | Default |
|---|---|---|
| `audio` (or `--audio_path`) | input audio/video file (wav, mp3, m4a, ...) | |
| `--model_dir` | models folder (see below) | required |
| `--model` | Whisper model folder name in `--model_dir`, or a path to a CTranslate2 Whisper model (or an MLX model on macOS) | `whisper-large-v3` |
| `--language` | `nl`, `en`, ...; omit to detect it (from the first 30 s) | detect |
| `--num_speakers` | number of speakers, if known | estimate |
| `--no_diarize` | text only, no speakers (then one segment per sentence) | off |
| `--diarize` | accepted for WhisperX compatibility (diarization is on by default) | |
| `--speaker_method` | `silhouette` or `threshold` (sentence_clustering.py) | `silhouette` |
| `--output_dir` | where to write the results | `.` |
| `--output_format` | `json`, `srt`, `vtt`, `txt` or `all` | `json` |
| `--device` | `auto`, `cuda` (NVIDIA), `mps` (Apple GPU, macOS), `cpu`; `auto` picks `cuda` / `mps` when available | `auto` |
| `--compute_type` | Whisper: `int8` (fits 4 GB GPUs), `float16`, `float32` | `int8` |
| `--beam_size` | Whisper beam size | `5` |
| `--no_vad` | do not skip non-speech | off |
| `--list_models` | print the Whisper models in `--model_dir` as JSON and exit | |

Output `<output_dir>/<audio name>.json`:

```json
{"language": "nl", "model": "whisper-large-v3", "device": "cuda", "duration": 90.0,
 "speakers": ["SPEAKER_00", "SPEAKER_01"],
 "segments": [{"speaker": "SPEAKER_00", "start": 0.645, "end": 5.82,
               "text": "Welkom in de studio, Wim. Je hebt net een boek geschreven over fietsen in Nederland.",
               "words": [{"word": "Welkom", "start": 0.645, "end": 0.95, "speaker": "SPEAKER_00"}, ...]}, ...]}
```

`srt` / `vtt` / `txt` have one line per segment, as `[SPEAKER_00]: text`.

* Progress on stdout (file mode): lines `PROGRESS <0-100>`. Errors on stderr: `ERROR: <message>`; warnings:
  `WARNING: ...`.

## Live mode

| Option | Meaning | Default |
|---|---|---|
| `--stream` | read raw PCM audio from stdin (an app sends the recording); closing stdin ends it | |
| `--mic` | record from the default microphone; Ctrl+C ends it | |
| `--live_model` | Whisper model for the live text (a small/fast one), separate from `--model` | `--model` |
| `--live_beam_size` | live text beam size; smaller = less delay | `5` |
| `--stream_rate`, `--stream_format` | `--stream` input: sample rate, `s16le` (16-bit) or `f32le` (32-bit float), mono | `16000`, `s16le` |
| `--name` | base name of the result files | `recording` |
| `--save_audio` | also save the whole recording as a .wav | |

The live model transcribes each utterance as soon as it ends (after a 0.5 s pause, or at most 10 s). When the
recording ends, the live model is unloaded, the whole recording is transcribed again with `--model` (full context,
more accurate) and the speakers are added, exactly as in file mode. Audio received but not yet transcribed live is
never lost. In live mode stdout carries only JSON lines (messages go to stderr):

```json
{"type": "ready", "live_model": "whisper-large-v3-turbo", "model": "whisper-large-v3", "device": "cuda"}
{"type": "live", "start": 12.4, "end": 15.1, "text": "Ik ben Belg en toen ik in Amsterdam kwam wonen ..."}
{"type": "progress", "stage": "final", "value": 40}
{"type": "done", "files": ["out\\recording.json"], "speakers": ["SPEAKER_00", "SPEAKER_01"], "duration": 95.2, "language": "nl"}
```

* Send audio only after `ready` (the models take ~10 s to load; audio sent earlier waits and the live text starts
  behind).
* An app writes the PCM to the process's stdin and closes stdin to finish, e.g. in Node:
  `proc.stdin.write(pcmChunk)` … `proc.stdin.end()`, reading `proc.stdout` line by line (full example:
  [Node.js example](#nodejs-example-live-and-final)).
* From a shell: `ffmpeg -re -i in.wav -f s16le -ac 1 -ar 16000 - | whisperx.exe --stream --model_dir models`.
* Speakers are only in the final result, not in the live text (live speaker labels were measured less reliable).

Tested (Python sources, CUDA Toolkit and caches hidden, audio piped at real speed, live model = final model =
large-v3 on a GTX 1650): live lines arrived in order with ~5–8 s delay (large-v3 is slow on this GPU; a smaller
`--live_model` lowers it); the final result equalled file mode (nl/meeting5: 1.5 % WER, 98.5 % of words with the
right speaker), and the saved recording was complete. The microphone input was tested separately.
* Exit codes: `0` ok, `2` bad arguments, `3` missing model (`ERROR: missing model: <name>`, lists the available
  ones), `4` audio unreadable or empty, `5` runtime error (e.g. CUDA failed: retry with `--device cpu`).
* No downloads ever (`HF_HUB_OFFLINE=1`); `HF_TOKEN` is not used.

## Node.js example (live and final)

[examples/node/whisperx.mjs](examples/node/whisperx.mjs) runs whisperx from Node.js 18+ (no npm packages). It finds
the program itself: `$WHISPERX_EXE`, else the build in `dist/`, else the Python source with `.venv`. Models come from
`$WHISPERX_MODELS`, else `dist/models`.

```bash
node examples/node/whisperx.mjs file test_audio/nl_radio_interview.wav   # final result with speakers
node examples/node/whisperx.mjs live test_audio/nl_radio_interview.wav   # live text, then the final result
node examples/node/whisperx.mjs mic                                      # microphone, Ctrl+C to stop
```

`live` plays the file at real speed through ffmpeg (ffmpeg must be on PATH), as a stand-in for a real audio source.

In your own app:

```js
import { transcribeFile, startLive } from "./examples/node/whisperx.mjs";

// final transcription of a file
const result = await transcribeFile("meeting.wav", {
  language: "nl", numSpeakers: 3,
  onProgress: (p) => console.log(`${p}%`),
});
// result = {language, duration, speakers, segments: [{speaker, start, end, text, words}]}

// live: send raw 16 kHz mono 16-bit PCM, end() when the recording stops
const session = startLive({
  liveModel: "whisper-large-v3-turbo",                 // optional: less delay for the live text
  onReady: () => { /* start sending audio now */ },
  onLive: ({ start, end, text }) => console.log(text), // live text, no speakers
  onProgress: (stage, value) => console.log(stage, value), // after end(): "final" | "align" | "speakers"
});
session.write(pcmChunk);                               // for every chunk (Buffer)
session.end();
const final = await session.result;                    // same shape as transcribeFile
```

Options (all optional): `command` (`[program, ...args]`), `modelDir`, `model`, `language`, `numSpeakers`, `device`
(`auto`/`cuda`/`cpu`), `outputDir` (default: a new temp folder), `name`, `sampleRate`, `onLog`. Errors reject with
the `ERROR:` message and `exitCode` (see Exit codes above); `transcribeFile` retries on CPU after exit code 5.

`startMic()` (whisperx records the microphone itself) returns `{stop, result}`; `stop()` works on Linux/macOS only,
because Windows cannot send Ctrl+C to a child process. On Windows an app records the audio itself (e.g.
`ffmpeg -f dshow -i audio="Microphone ..." -f s16le -ac 1 -ar 16000 -`) and uses `startLive`.

## Models

**Shipped with the program:** the speaker model `pyannote` (32 MB). It is the only model that cannot be downloaded
without a Hugging Face token (gated), so `scripts/build.py` copies it to `dist\whisperx\pyannote\` and it is part of
`whisperx.zip`. whisperx.exe uses `<model_dir>\pyannote` when that exists (e.g. a newer copy), otherwise
`<exe folder>\pyannote`; with neither it stops at once with exit code 3.

**Downloaded separately** into `--model_dir`: the Whisper models and the word-alignment models. They are public, so
an app can download them straight from their source (no token), or from your own server (`scripts/prepare_models.py --zip`):

| Folder in `--model_dir` | Source | Files |
|---|---|---|
| `whisper-small`, `whisper-medium` | `https://huggingface.co/Systran/faster-whisper-<size>/resolve/main/<file>` | `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt` |
| `whisper-large-v3` | `https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/<file>` | `config.json`, `model.bin`, `preprocessor_config.json`, `tokenizer.json`, `vocabulary.json` |
| `whisper-large-v3-turbo` | `https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo/resolve/main/<file>` | as large-v3 |
| `align-nl` | `https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-dutch/resolve/main/<file>` | `config.json`, `pytorch_model.bin`, `preprocessor_config.json`, `special_tokens_map.json`, `vocab.json` |
| `align-en/checkpoints` | `https://download.pytorch.org/torchaudio/models/wav2vec2_fairseq_base_ls960_asr_ls960.pth` | that one file |

(The turbo repository moved from `mobiuslabsgmbh/` to `dropbox-dash/`; the old URL redirects.)

```
models/
  whisper-large-v3/            model.bin, config.json, tokenizer.json, vocabulary.json, preprocessor_config.json
  whisper-large-v3-turbo/      (any number of Whisper models: tiny, base, small, medium, large-v3, large-v3-turbo)
  align-en/checkpoints/        wav2vec2_fairseq_base_ls960_asr_ls960.pth   (torchaudio: en, fr, de, es, it)
  align-nl/                    config.json, pytorch_model.bin, vocab.json, ...  (Hugging Face wav2vec2)
  pyannote/                    optional here (ships next to whisperx.exe): config.yaml, segmentation/, embedding/, plda/
  models.json                  name, kind, language, size and SHA-256 of every file (and of its zip)
```

`scripts/prepare_models.py` adds to an existing folder: running it again with another model keeps the earlier entries in
`models.json` (as long as their folders are there). Use `--no_pyannote` for the downloadable set.

Sizes: whisper-large-v3 3.1 GB, large-v3-turbo 1.6 GB, medium 1.5 GB, small 0.48 GB, base 0.15 GB, tiny 0.08 GB;
align-en 0.38 GB, align-nl 1.26 GB; pyannote 0.03 GB. Model weights barely compress (≈ 90–92 % of their size), so
the zips are stored, not compressed. Each model can be shipped and downloaded on its own; an app can compare its
files with `models.json`. `pyannote` is needed for speakers, `align-<language>` for accurate word timing.

### Prepare the models folder

`build.py --models` does this for you. To run it on its own, use the `.venv` Python (it imports whisperx,
faster-whisper and torch to find the models). It copies the models from this computer's Hugging Face / torch caches;
`--download` fetches the missing ones (pyannote then needs `HF_TOKEN` once, on the build machine only).

Windows:

```powershell
.venv\Scripts\python.exe scripts\prepare_models.py --out dist\models --whisper large-v3 large-v3-turbo --align en nl
.venv\Scripts\python.exe scripts\prepare_models.py --out dist\models --whisper small medium --no_pyannote --zip dist\zips
$env:HF_TOKEN = "hf_..."; .venv\Scripts\python.exe scripts\prepare_models.py --out dist\models --download
```

Linux / macOS:

```bash
.venv/bin/python scripts/prepare_models.py --out dist/models --whisper large-v3 large-v3-turbo --align en nl
.venv/bin/python scripts/prepare_models.py --out dist/models --whisper small medium --no_pyannote --zip dist/zips
HF_TOKEN=hf_... .venv/bin/python scripts/prepare_models.py --out dist/models --download
```

| Option | Meaning |
|---|---|
| `--out <folder>` | models folder to create or update (default `models`; earlier models stay) |
| `--whisper <names>` | Whisper models: `tiny base small medium large-v3 large-v3-turbo` (default `large-v3`) |
| `--align <languages>` | word-alignment languages (default `en nl`) |
| `--no_pyannote` | leave out the speaker model (it already ships next to the program) |
| `--download` | download models that are not in the cache yet |
| `--zip <folder>` | also write one `<name>.zip` per model, e.g. for a CDN |
| `--mlx` / `--no_mlx` | Whisper as MLX models (Apple GPU; default on macOS) or CTranslate2 (default elsewhere) |

**Licences:** check every model's licence before redistributing it. pyannote/speaker-diarization-community-1 is a
gated model on Hugging Face (users accept its conditions to download it); Whisper is MIT; the WhisperX alignment
models are wav2vec2 models with their own licences (see their model cards).

## Build

```bash
python scripts/build.py                     # dist/whisperx/whisperx.exe (Linux/macOS: dist/whisperx-bin/whisperx), + pyannote/
python scripts/build.py --models --whisper large-v3 large-v3-turbo --align en nl   # + downloadable models in dist/models
python scripts/build.py --models --zip      # dist/zips/whisperx-<version>-<platform>.zip (and one zip per model)
                                            # (whisperx zip is flat: whisperx[.exe], _internal/, pyannote/)
```

* Other options: `--version 1.2.0`, `--platform windows-x64` (zip name), `--no-pyannote`.
* Python: see Setup; PyInstaller is installed into it when missing.
* CUDA: CTranslate2 needs cuBLAS. The exe does not bundle it twice: `src/whisperx_cli.py` puts PyTorch's own
  `_internal\torch\lib` (with `cublas64_12.dll`, `cublasLt64_12.dll`) on `PATH` before CTranslate2 loads. Tested with
  the CUDA Toolkit hidden: Whisper ran on the GPU. Users need an NVIDIA driver for CUDA 12.8, otherwise `--device cpu`.
* `packaging/whisperx.spec` keeps torchvision and matplotlib: pyannote's dependencies import them.
* The first builds usually show missing hidden imports or data files; add them to the spec and build again.

## Test

```bash
python scripts/test_build.py                # uses test_audio/nl_radio_interview.wav
python scripts/test_build.py --audio path/to/audio.wav --device cpu --model whisper-large-v3-turbo
```

It hides the CUDA Toolkit (`CUDA_PATH`, `CUDA_HOME`, `LD_LIBRARY_PATH`, `PATH`) and the Hugging Face / torch caches from the exe, then checks
`--list_models`, a full run (json, srt, vtt, txt), `--no_diarize`, `--stream` (the file piped in at real speed with
ffmpeg), and that a missing model gives exit code 3. The real
check is a computer (or a new Windows user) that never had Python, CUDA or the models, with the internet off.

Before building, `whisperx_cli.py` was run the same way (CUDA Toolkit and caches hidden, models only from a
`scripts/prepare_models.py` folder; it ran on the GPU): nl/meeting5 1.5 % WER and 98.5 % of words with the right speaker
(2/2), en/meeting3 0.5 % WER and 100 % (3/3).

## Clean (keep only the source)

```bash
python scripts/clean.py                              # shows the list with sizes, asks, then deletes
python scripts/clean.py --dry-run                    # only shows what would be deleted
python scripts/clean.py --keep-venv                  # keeps .venv (no reinstall)
python scripts/clean.py --keep-models                # keeps dist/models (no new download)
python scripts/clean.py --keep-venv --keep-models    # only the build output and caches
python scripts/clean.py --yes                        # deletes without asking
```

Deleted: `.venv/`, `build/`, `dist/` (program, models, zips), `models/`, `zips/`, every `__pycache__/`, and the
transcripts of `test_audio/` (files named like a test audio, e.g. `nl_radio_interview.json`; no other `.json`/`.txt`).
Kept: `src/`, `scripts/`, `packaging/`, `assets/`, `test_audio/` audio, the docs and `requirements.txt`.
Close programs that use the `.venv` Python first (Windows locks its files). To start again: [Setup](#setup).

## Using it from an app (e.g. Ilvi)

1. Run `whisperx.exe <recording> --model_dir <models> --model <user's choice> --output_dir <dir>` and read
   `<dir>/<recording name>.json`.
2. Read `PROGRESS` lines for a progress bar; on exit code `5` with `--device cuda` (or `mps`), retry with `--device cpu`.
3. On exit code `3`, download the model named in the error (see `models.json`) and run again.
4. Windows Defender can quarantine DLLs in `_internal\`; the app should check that folder exists (Ilvi already does
   this for diarize.exe).
