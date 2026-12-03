# Setup and run

## Prerequisites

- Python 3.11 or newer, with `pip` and `venv` available.
- macOS on Apple Silicon, Linux x64, or Windows x64.
- [Ollama](https://ollama.com/download) installed and running at `http://127.0.0.1:11434`.
- Internet access for the initial engine and model downloads, plus enough free disk space for the downloaded archives, extracted engine, and models.

Ollama is the default local LLM provider for chat and meeting notes. Open the Ollama application, or run `ollama serve` in a separate terminal if it is not already running. Keep it running while using the server. No C++ compiler is required for this default setup.

This guide treats `python_server/` as the project root. Your terminal should already be open in this folder, alongside `setup.py`, `run.py`, and `requirements.txt`. All commands and paths below are relative to this root; no `cd` command is needed.

## 1. Set up the server

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python setup.py
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python setup.py
```

Create `.venv` only on the first setup. In a new terminal, run just the activation command to reuse it. To leave the environment, run `deactivate`. Activation is optional when using the explicit `.venv` Python paths shown below.

Setup reuses the local `.venv` (or creates it if missing), installs dependencies, downloads the engine for your platform, prepares transcription models with English/Dutch alignment, and pulls the selected model through Ollama. Initial downloads can take a while.

English/Dutch are only the default alignment packs, not a language restriction. To install another alignment pack, add `--align-repo LANG=HF_REPO` using a compatible model repository. Transcription can use other languages supported by the engine without a dedicated alignment pack, using its timestamp fallback. Meeting notes accept any language name or code, with `auto` as the default; output quality depends on the selected LLM.

The default models are `large-v3` for final transcription, `large-v3-turbo` for live transcription, and Ollama's `gemma3:4b` for the LLM. To use smaller models, run this setup command instead:

```bash
python3 setup.py --final-model small --live-model base --llm-model qwen2.5:1.5b
```

On Windows, replace `python3` with `python`.

You can pass any model tag supported by your Ollama installation with `--llm-model`. Use `--ollama-url` if Ollama listens at a different local address.

Optional: to run GGUF files directly through llama.cpp instead of Ollama:

```bash
python3 setup.py --llm-provider llama_cpp --llm-model gemma-3-4b
```

Only the optional `llama_cpp` provider requires a native C/C++ compiler: Xcode Command Line Tools on macOS, GCC/G++ or Clang on Linux, or Visual Studio C++ Build Tools on Windows. It defaults to Metal on Apple Silicon and CPU elsewhere. For CUDA, install the CUDA Toolkit and add `--llm-backend cuda`; for CPU, use `--llm-backend cpu`. These build flags do not control Ollama.

GGUF catalog choices: `gemma-3-4b`, `qwen-1.5b`, `qwen-3b`, `qwen-7b`, `llama-1b`.

To switch an existing GGUF setup to Ollama, stop the server, start Ollama, then run `python3 setup.py --llm-provider ollama --llm-model gemma3:4b`. Your API key and completed Whisper downloads are preserved. Existing GGUF configurations remain usable until you switch providers.

Setup saves the server configuration and generated API key in `runtime/config.json`. Keep this file private. Completed engine and model downloads are reused when you run setup again. Stop the server before rerunning setup.

## 2. Start the server

Run from the same project root.

### macOS / Linux

```bash
.venv/bin/python run.py --host 127.0.0.1 --port 8765
```

### Windows PowerShell

```powershell
.venv/Scripts/python.exe run.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/healthz` to check that the server is running. The response should be:

```json
{"status":"ok"}
```

This checks the server process; it does not test model inference.

On Apple Silicon Macs, setup installs the inference dependencies into the server's
virtual environment and configures a persistent worker. Keep the complete repository
(including `src/`) alongside this example. Both final and live Whisper model weights
are loaded before `Application startup complete` and reused across requests, including
when switching between live and final transcription. This uses memory for both models;
choose smaller models during setup if needed. Alignment and speaker models still load
during processing. For an existing Mac installation, stop the server, rerun `python3
setup.py` with your chosen model options, then restart. Downloaded models are reused.

## 3. Allow access from your AdonisJS server

If AdonisJS runs on a different machine, start the Python server with `--host 0.0.0.0`:

```bash
# macOS / Linux
.venv/bin/python run.py --host 0.0.0.0 --port 8765
```

```powershell
# Windows PowerShell
.venv/Scripts/python.exe run.py --host 0.0.0.0 --port 8765
```

Use `http://<python-server-private-ip>:8765` as the AdonisJS connection URL. Allow the AdonisJS host through your firewall; use a TLS reverse proxy for access over a public network.

Copy `api_key` from `runtime/config.json` into your AdonisJS secret configuration. Protected requests require `X-API-Key` and `X-User-ID` headers. Keep the API key on the backend.

## 4. Stop and restart

Uploaded jobs can now be followed over WebSocket instead of polling. Keep the raw
HTTP upload to `POST /v1/transcriptions`, then connect to the returned `events_url`
(`ws://127.0.0.1:8765/v1/jobs/{job_id}/events`) using the same `X-API-Key` and
`X-User-ID` headers. See [the event contract and backend migration prompt](ADONISJS.md#job-events-over-websocket).

Press `Ctrl+C` to stop the server. To restart, run the same start command; you do not need to rerun setup.

## 5. Update the transcription engine

Stop the server first, then run from this project root:

### macOS / Linux

```bash
.venv/bin/python setup.py --update-engine
```

### Windows PowerShell

```powershell
.venv/Scripts/python.exe setup.py --update-engine
```

If the virtual environment is already activated, you can use `python setup.py --update-engine` on either platform. For a custom runtime add `--data-dir /path/to/runtime`.
Every invocation downloads the engine again from your platform's release URL. It validates the ZIP, bundled speaker model and `--list_models` command before replacing the engine. Models, API key, configuration and queued jobs are preserved. The previous engine is kept in the printed `runtime/engine-backup-*` folder. Restart the server and test a real transcription after updating. To roll back, stop the server, move the new `runtime/engine` aside and rename the printed backup folder to `runtime/engine`.

To change processing concurrency, edit `slots` in `runtime/config.json` while the server is stopped, then restart. Start with the default of `1` and increase only after checking memory usage and performance. Run one server process per runtime folder; do not add multiple Uvicorn workers.

## 6. Update the LLM model

Stop the Python server first. For Ollama, keep the Ollama application/service running. From this project root:

```bash
# macOS / Linux
.venv/bin/python setup.py --update-llm
```

```powershell
# Windows PowerShell
.venv/Scripts/python.exe setup.py --update-llm
```

With the virtual environment activated, use `python setup.py --update-llm`. For a custom runtime, add `--data-dir /path/to/runtime`.

This refreshes the provider and model already selected in `runtime/config.json`. Ollama pulls the latest version of that model tag, reusing unchanged layers. The optional GGUF provider downloads its catalog file again, checks its header and expected size, and keeps the previous file as a `.backup-*` file. If the publisher changes the GGUF file size, the catalog must be updated before that new file can be installed. This command updates model weights, not the Ollama application or llama.cpp library. Restart the Python server afterwards.

To choose a different Ollama model instead, run `python setup.py --llm-provider ollama --llm-model MODEL_TAG` while the server is stopped.
