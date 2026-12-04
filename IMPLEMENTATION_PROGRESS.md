# Implementation Progress — Python AI Server Refactor

Audit date: 2026-12-04. Audited against the working tree on branch `main` (HEAD `16a1c9e`). **Nothing from this work is committed.**
Scope: `examples/python_server/` (the server), plus the engine split in `src/`.

> Note on requirement numbering: the 30 items below restate the "Refactor Existing Python AI Server — Architecture Requirements" prompt in my own words and order. If the original numbering differs, match on the item names.

---

## A. Overview

The server works today as an **HTTP + per-job WebSocket** service:
- FastAPI app, durable SQLite job store (WAL, `BEGIN IMMEDIATE`), worker pools by kind
- a persistent preloaded Whisper worker (CTranslate2 / CUDA / MLX)
- Ollama or llama.cpp LLM, with chat and notes

All of this works and is tested: 80 unit tests pass (38 server/LLM tests + 42 store tests from T01).

The refactor target is **one persistent multiplexed `/v1/ai` WebSocket** that carries a meeting pipeline (live → final → diarize → merge → notes) with Retry All and Retry Notes, idempotency, stale-attempt rejection, LLM token streaming and blob transfer. **Most of that has not been started.**

Groundwork already in place:
- `JobStore.submit_job` holds the identity, idempotency, attempt, priority and fair-key logic.
- `JobStore.list_jobs` and `JobStore.cancel` exist.
- `WhisperEngine.diarize` and the worker's `diarize` command exist.

None of this groundwork is called by the service or the API yet. Since T01 the store-level behaviour (`submit_job`, `claim` ordering, `list_jobs`, `cancel`) is unit-tested; the wiring is not.

## B. Summary counts

| Status | Count |
|---|---|
| COMPLETED_AND_VERIFIED | 19 |
| IMPLEMENTED_BUT_UNTESTED | 0 |
| PARTIALLY_IMPLEMENTED | 9 |
| NOT_STARTED | 2 |
| BROKEN | 0 |
| BLOCKED | 0 |
| **Total** | **30** |

## C. Feature matrix

Paths below are relative to `examples/python_server/`.

| # | Requirement | Status | Files / symbols | Summary | Evidence | Remaining work |
|---|---|---|---|---|---|---|
| 1 | One persistent Adonis↔Python WebSocket | COMPLETED_AND_VERIFIED (fixtures) | `server/api/ai_socket.py` (`/v1/ai`), `api/app.py:check_owner`/`register_ai_socket` | **T07:** one authenticated backend socket multiplexes many owners/meetings/jobs/artifacts; versioned envelope, correlation ids, acks/structured errors, job and artifact commands, subscriptions with seq/epoch replay and snapshot fallback, bounded two-lane outbox | `tests/test_ai_socket.py` (12) | Token streaming (T10) |
| 2 | Many meetings multiplexed on that socket | COMPLETED_AND_VERIFIED (fixtures) | `server/api/ai_socket.py` | **T07:** every command carries owner/meeting/session/workflow; `sync` by meeting/workflow; concurrent multi-owner commands correlated by `id` | `tests/test_ai_socket.py` | — (T09 live sessions done) |
| 3 | Live transcription | COMPLETED_AND_VERIFIED (fixtures) | `jobs/live_mux.py:LiveMux`, `jobs/live.py:LiveSession`, `adapters/whisper/worker.py` (live cmd), `src/streaming.py:Segmenter` | Energy VAD (PAUSE_SEC 0.5, clip ≤28 s), bounded PCM bridge, rate limit, multiplexed live in the worker | `test_native_live_bridge_and_final_result`, `test_multiplexed_live_sessions_do_not_hold_the_file_slot`, `test_live_waits_for_slot_and_rejects_early_audio` + **T09:** `live.start/audio/status/stop/cancel` on `/v1/ai`, many owners/sessions per socket, seq-checked binary frames, bounded per-session buffer, reconnect grace + resume | + `tests/test_ai_live.py` (9) | Real-model live run not re-verified (manual) |
| 4 | Final transcription | PARTIALLY_IMPLEMENTED | `POST /v1/transcriptions`, `jobs/service.py`, `engine.transcribe` | Works over HTTP upload with job events | `test_auth_upload_limits_isolation_and_final`, `test_job_socket_progress_result_and_reconnect` | Make it a pipeline stage with `meeting_id`/attempt; take audio from BlobStore |
| 5 | Diarization as its own stage | COMPLETED_AND_VERIFIED (fixtures) | `POST /v1/diarizations`, `jobs/service.py:_run_diarization` → `engine.diarize` (worker `diarize` cmd) | Reuses the completed transcription's words and audio (hard link/copy); no re-transcription on the persistent worker; priority 30; never triggers merge | `tests/test_stages.py` (reuse, idempotency, progress, cancel, owner isolation, missing audio) | Real-model check; without the worker the engine still re-transcribes (existing behaviour) |
| 6 | Merge stage (transcript + speakers) | COMPLETED_AND_VERIFIED | `POST /v1/merges`, `jobs/stages.py:merge` → engine `wx_outputs.to_segments` (unchanged) | CPU-only `merge` pool (1 slot), priority 35; no model; output shape equals `build_result` | `tests/test_stages.py` (`to_segments` spy, equality with `build_result`, 409 while diarization runs) | Live-transcript merge is not included |
| 7 | Notes generation | PARTIALLY_IMPLEMENTED | `POST /v1/llm/notes`, `adapters/llm/notes.py:NotesFlow` | Single and hierarchical notes over HTTP | `test_notes_catalog_and_transcription_cpu_retry`, `test_hierarchical_reduction_respects_context_and_fresh_history` | Make it a pipeline stage that reads the merge output |
| 8 | Pipeline orchestration (live→final→diarize→merge→notes) | COMPLETED_AND_VERIFIED (fixtures; backend-driven by design) | `api/app.py:start_job`/`stage_input`, `jobs/service.py:source_audio`, `jobs/stages.py:transcript_text` | **T08:** AdonisJS owns orchestration and dispatches each stage over `/v1/ai` (`transcription` with `diarize:false` → `diarization` → `merge` → `notes` from `source_job_id`). Python validates inputs/ownership/meeting/kind/completion and never starts a downstream stage; no Python workflow runner, by design | `tests/test_stage_dispatch.py` (6) | — (T09: stop returns final-transcription metadata; AdonisJS submits) |
| 9 | Retry All | COMPLETED_AND_VERIFIED (fixtures) | same as #8 | **T08:** AdonisJS re-dispatches every stage with attempt+1 from the committed original-recording artifact; no live session needed; earlier attempts stay readable, late older attempts → `stale_attempt`, repeats are idempotent duplicates | `test_retry_all_from_original_recording_without_live_session` | Depends on the artifact still existing (BlobStore TTL) |
| 10 | Retry Notes | COMPLETED_AND_VERIFIED (fixtures) | `api/schemas.py:NotesRequest` (`transcript` xor `source_job_id`) | **T08:** notes accept a speaker-aware transcript supplied by AdonisJS, or a completed `merge` job (`source_job_id`) rendered as `[HH:MM:SS] SPEAKER_xx: text`; no transcription/diarization runs | `test_retry_notes_only_from_backend_transcript` | — |
| 11 | Honest progress (Whisper) | PARTIALLY_IMPLEMENTED | `engine._run_on_worker` → `on_progress`, worker `report(…)` | Real 0–99 stage progress for transcribe; diarize reports stages | `test_job_socket_progress_result_and_reconnect` | Normalize the event schema (`stage`, `value`, `eta?`) for the unified socket |
| 12 | LLM progress | COMPLETED_AND_VERIFIED (mocked) | `jobs/llm_progress.py` (LLMProgress), `jobs/service.py:_call_llm`, `adapters/llm/notes.py`, `adapters/llm/model.py`, `llm/worker.py`, `config.py` | **T11:** throttled `progress` events on EventHub/`/v1/ai`: phases preparing/model_loading/analyzing_chunks/combining/generating/processing/finalizing; determinate only for real chunk/group counts, estimated overall from calls planned (≤99), otherwise indeterminate; provider tokens/speed only when reported; in reconnect snapshots; attempt-isolated; dropped after cancel/supersede; metrics in `done` after persistence | `tests/test_ai_llm_progress.py` (16) | Real-model check (T13) |
| 13 | LLM token streaming | COMPLETED_AND_VERIFIED (fixtures) | `server/jobs/text_stream.py:TextStream`, `jobs/service.py:_call_llm/_end_stream`, `adapters/llm/model.py` (Ollama `_stream_chat`, LocalLlama `_wait/_drain`), `llm/worker.py:DeltaFile`, `llm/notes.py:collect_stream` | **T10:** real provider deltas → batched, bounded `text_delta`/`text_reset` events through EventHub and `/v1/ai`; NotesFlow streams only its final call; snapshot `stream.text`; terminal `stream {chars, truncated, consistent|partial}` | `tests/test_ai_llm_stream.py` (21) | Real-model streaming not run (manual); GGUF inline reasoning tags not filtered |
| 14 | Idempotency keys | COMPLETED_AND_VERIFIED | `store.py:submit_job` (+`request_hash`), `jobs/policy.py:request_hash`, `service.submit_job`, `Idempotency-Key` header / `idempotency_key` query | Same owner+key+equivalent request returns the existing job (`duplicate: true`, real status), never runs twice; a different payload, identity or audio digest under the same key → 409 `idempotency_conflict` with the original `job_id`; atomic under `BEGIN IMMEDIATE` (concurrent duplicates → one job); duplicate uploads delete their new audio folder | `tests/test_store.py::IdempotencyTests`, `tests/test_identity.py` (StoreHash, Service duplicate/concurrent, HTTP duplicate/conflict/no double execution) | Same on `/v1/ai` (T07) |
| 15 | Stale-attempt rejection / supersede / cancellation | PARTIALLY_IMPLEMENTED | `store.py:StaleAttemptError`, `service.submit_job`, `service.running` (RunningJob registry), `service.cancel_job`, `_execute`, `DELETE /v1/jobs/{id}`, `whisper/engine.py:_confirm_worker_stop`, `processes.py:CancellationUnconfirmed` | Stale → 409; newer attempt cancels older rows in its transaction, then (after commit) signals the running task. Queued cancel: never runs. Running cancel: request recorded, success blocked, handler cancelled, slot freed only when the handler really ended; `execution` = stopping/stopped/unconfirmed (requested ≠ confirmed). Late progress/results dropped; no duplicate terminal events. **Scheduler/registry verified with fixtures (T03); real-engine stop NOT verified against real models** | `tests/test_store.py::AttemptTests`, `tests/test_identity.py`, `tests/test_cancel.py` (16) | Verify the stop with real Whisper/llama.cpp/Ollama on the target machine; Ollama server-side abort is unconfirmed |
| 16 | Reconnect and reconciliation | PARTIALLY_IMPLEMENTED | `jobs/events.py:EventHub`, `/v1/jobs/{id}/events?after_seq=&epoch=`, `store.list_jobs` | **T05:** per-job event streams with monotonic `seq` and a process `epoch`; reconnect with a cursor replays missed events in order (no replay/live race); expired/invalid/reset/unavailable cursors → explicit `resync` plus a durable SQLite snapshot. `list_jobs(meeting_id, workflow_id)` is still unused | `tests/test_events.py` (25), `test_job_socket_progress_result_and_reconnect` | `sync` command on `/v1/ai` returning jobs by meeting (T07); history is lost on restart (snapshot only) |
| 17 | Durable job state and restart recovery | COMPLETED_AND_VERIFIED | `store.py:recover`, FileLock in `run.py`/`app.py` | Running jobs re-queue; live jobs fail on restart | `test_atomic_admission_fifo_owner_and_recovery`, `test_shared_concurrency_and_restart` | — |
| 18 | Priority scheduling | COMPLETED_AND_VERIFIED | `jobs/policy.py`, `jobs/resources.py` (ResourceManager, ModelRegistry), `jobs/service.py`, `store.claim` ORDER BY priority, running-per-owner, seq | Server-assigned priorities plus **T12 global resource-aware admission**: memory budget with atomic reservations, pressure hysteresis, owner fairness, starvation guard, structured overload errors, model reuse/dedup/idle eviction, graceful drain. Shared by legacy and `/v1/ai` APIs. No preemption of running inference | `tests/test_resources.py` (21), `tests/test_store.py::SchedulingTests`, `tests/test_identity.py` | Real-hardware cost calibration (T13) |
| 19 | Per-user fairness | COMPLETED_AND_VERIFIED | `service.submit_job` sets `fair_key=owner` (authenticated user), `store.claim` | Within a priority, the owner with the fewest running jobs wins; clients cannot override `fair_key` | `tests/test_store.py::SchedulingTests`, `tests/test_identity.py` (fair_key default, owner isolation, ignored `fair_key` query) | Counts running jobs only, not strict round-robin |
| 20 | Centralized pools and concurrency limits | COMPLETED_AND_VERIFIED | `jobs/service.py` pools, `store.claim(kinds)` | Separate Whisper and LLM pools; live multiplexed beside file jobs | `test_claim_by_kind_and_queue_position_per_pool`, `test_llm_runs_while_whisper_slot_is_busy`, `test_concurrent_claims_are_unique` | — |
| 21 | Model sharing and preload | COMPLETED_AND_VERIFIED | `adapters/whisper/worker.py`, `engine.start`, Ollama preload | One preloaded worker serves all jobs | `test_weights_loaded_before_first_request_and_reused_across_switches`, `test_ollama_preload_warms_model_on_start` | — |
| 22 | Mac mini M4 16 GB resource policy (memory-aware admission, drain) | PARTIALLY_IMPLEMENTED | `config.py` slots, worker `low_vram` | Fixed slot counts; low-VRAM sequential mode | `test_status_reports_pools` | Memory-aware admission, graceful drain on shutdown, M4 profile defaults |
| 23 | Cancellation | PARTIALLY_IMPLEMENTED | `store.cancel`, LLM process termination | Store cancel exists, untested and without an endpoint; no running-task registry | `test_cancellation_terminates_native_process` (LLM only) | Cancel registry in the service; `cancel` command and HTTP route |
| 24 | Blob chunk transfer | COMPLETED_AND_VERIFIED | `server/jobs/blobs.py` (`BlobStore`, `LocalStorage`), `/v1/artifacts*` routes, `service._pin_inputs`/`release_pins`/`artifact_path` | **T06:** owner-scoped resumable chunked upload (init / chunk at offset / status / commit / abort), size + SHA-256 verified at commit, atomic publish, SQLite metadata, durable job pins, quotas, TTL cleanup, restart recovery; transcription and diarization reuse one file via hardlink | `tests/test_blobs.py` (25) | Same commands over `/v1/ai` (T07); multipart upload stays as legacy |
| 25 | Health and capacity reporting | COMPLETED_AND_VERIFIED | `GET /healthz`, `GET /v1/status` | Pools, queue and model state | `test_status_reports_pools`, `test_queue_admission_response` | Expose it on the socket later |
| 26 | Security (auth, limits, isolation) | COMPLETED_AND_VERIFIED | `x-api-key`/`x-user-id`, upload and body limits, owner checks | Owner isolation; archive traversal rejected | `test_auth_upload_limits_isolation_and_final`, `test_archive_traversal_rejected`, `test_job_socket_auth_owner_and_unknown_job`, `test_invalid_chat_and_large_body` | Same checks on `/v1/ai` |
| 27 | Observability | PARTIALLY_IMPLEMENTED | `logging`, worker stderr drain, `engine.log` | Logs only; no metrics or request IDs | code read | Structured logs with `request_id`/`meeting_id`; counters in `/v1/status` |
| 28 | Tests with a mock backend | PARTIALLY_IMPLEMENTED | `tests/fake_engine.py`, FixtureLLM | 38 legacy tests use fakes + 42 store tests (T01) + EventHub tests (T05); no `/v1/ai` socket or pipeline tests | **186 tests, OK (T06 run)** | `tests/test_ai_socket.py` covering every new command |
| 29 | `AI_SOCKET_PROTOCOL.md` | NOT_STARTED | — | Missing | file missing | Write it after the protocol is implemented |
| 30 | `ADONISJS_INTEGRATION_PROMPT.md` plus Bengali report | NOT_STARTED | — (`ADONISJS.md` describes the legacy HTTP API) | Missing | file missing | Write it last |

## D. Current processing flows

### Implemented today
- **Normal (file):** Adonis sends `POST /v1/transcriptions` (multipart) → `store.submit` (priority 50, FIFO) → a Whisper pool claims it → `engine.transcribe` runs on the persistent worker, which diarizes in the same pass by default → result is stored. The client either polls `GET /v1/jobs/{id}` or watches `WS /v1/jobs/{id}/events` (progress → result). Notes are a separate `POST /v1/llm/notes` call with the transcript text.
- **Live:** `WS /v1/live` waits for a slot → the engine emits `ready` → the client sends PCM frames (real-time rate limit) → `live` segment events → `end` → final result from `recording.json`.
- **Progress:** Whisper progress events, 0–99, by stage. Nothing for the LLM.
- **Recovery:** on server restart, running jobs re-queue and live jobs fail. The per-job event socket can be re-opened and replays the current state.

### Planned, not implemented
- The meeting pipeline (live → final → diarize → merge → notes) driven by the server.
- **Retry All:** submit every stage with attempt+1, which supersedes the old attempts.
- **Retry Notes:** a notes stage with attempt+1, reading the stored merge result.
- LLM streaming: `token` events, plus chunk progress for hierarchical notes.
- Reconnect over `/v1/ai`: `hello` → `sync {meeting_ids}` → job snapshots plus missed events.

## E. Current WebSocket protocol and its inconsistencies

| Endpoint | Client → server | Server → client |
|---|---|---|
| `WS /v1/jobs/{id}/events[?after_seq=N&epoch=E]` | (none; auth by header) | `submitted`, `status`, `progress {stage,value}`, `result`, `error`, `cancelled`, `superseded`, `execution`, `resync`; since T05 every event also carries `seq`, `timestamp`, `epoch` |
| `WS /v1/live` | binary PCM s16le 16 kHz, `{"type":"ping"}`, `{"type":"end"}` | `ready`, `live {start,end,text…}`, `pong`, final result, `error` |

Inconsistencies:
1. Two sockets with different message shapes; no shared envelope (`type`, `request_id`, `meeting_id`, `seq`).
2. A socket is tied to one job or one live session, so Adonis needs N sockets for N meetings.
3. ~~No sequence numbers.~~ **Resolved by T05** for the job socket (`after_seq` + `epoch`); the live socket has no seq.
4. Live control accepts only exact `{"type":"ping"}` and `{"type":"end"}`; extra fields are rejected (`live.py:52`).
5. Progress events have different shapes from the worker path (`report(...)`) and from the in-process path (`stage:'processing'`).
6. No LLM events over any socket.

## F. Files changed (all uncommitted)

**Modified (tracked):**
- `README.md`
- `packaging/whisperx.spec`
- `src/streaming.py`
- `src/whisperx_cli.py` (−711 lines, split into the new `wx_*` modules)

**New (untracked):**
- `PYTHON_SERVER.md`
- `src/wx_audio.py`, `src/wx_models.py`, `src/wx_outputs.py`, `src/wx_recovery.py`, `src/wx_runtime.py`, `src/wx_speakers.py`
- `test_audio/benchmark/`
- the whole `examples/python_server/` tree:
  - `run.py`, `setup.py`, `adonis_client.mjs`, `ADONISJS.md`, `README.md`, `requirements*.txt`, `runtime/`
  - `server/config.py`, `server/catalog.py`
  - `server/api/` (`app.py`, `schemas.py`)
  - `server/jobs/` (`service.py`, `store.py`, `live.py`)
  - `server/adapters/` (`processes.py`, `whisper/engine.py`, `whisper/worker.py`, `llm/model.py`, `llm/notes.py`, `llm/worker.py`)
  - `server/jobs/events.py` (T05, EventHub)
  - `server/jobs/blobs.py` (T06, BlobStore)
  - `server/jobs/live_mux.py` (T09, multiplexed live sessions; `api/ai_socket.py` live ops; `config.py` live settings), `tests/test_ai_live.py`
  - `tests/` (`test_server.py`, `test_llm.py`, `test_mac_preload.py`, `fake_engine.py`, `test_store.py`, `test_identity.py`, `test_cancel.py`, `test_stages.py`, `test_events.py`, `test_blobs.py`)
- `IMPLEMENTATION_PROGRESS.md` (this file)

**Deleted:** none.

✅ **T00 done (2026-12-04):** `examples/python_server/runtime/config.json` (which holds the API key) is ignored and has never been tracked. See "T00 verification" below.

### T00 verification — protect secrets

- **Already in place:** `examples/python_server/.gitignore` ignores `.venv/`, `.env`, `runtime/` and `__pycache__/`. This covers `runtime/config.json`, `runtime/jobs.sqlite3`, `runtime/jobs/`, `runtime/models/`, `runtime/engine/` and `runtime/downloads/`.
- **Added to the root `.gitignore`:**
  - `.env`, `.env.*` (but not `.env.example`)
  - `**/runtime/`
  - `*.sqlite3`, `*.sqlite3-wal`, `*.sqlite3-shm`
  - `*.log` (the benchmark `server.*.log` and `cloudflared.*.log` files)
  - `test_audio/benchmark/tools/` (a bundled third-party `py-spy.exe`)
- **`git check-ignore -v` matched:**
  - `runtime/config.json`, `runtime/jobs.sqlite3` and `.env`
  - the benchmark `*.log` files
  - `tools/bin/py-spy.exe`
- **Still visible to Git, as intended:**
  - `server/config.py`, `server/jobs/store.py`, `tests/test_server.py`, `requirements.txt`, `setup.py`
  - `src/wx_runtime.py`
  - `run_benchmark.py`, `jfk.flac`
  - `PYTHON_SERVER.md`, this file
- **Tracked files that match an ignore rule** (`git ls-files -ci --exclude-standard`): none.
- **Sensitive files in Git history** (`git log --all -- '*runtime/config.json' '*.env' '*.sqlite3'`): 0 commits.
- **Hard-coded keys:** the benchmark scripts read `config['api_key']` at run time and contain no key value. A count-only grep found no key or token strings in the logs or JSON results.
- **Untracked files Git would add:** 55 (was 67). None are under `runtime/` and none are `.env`, `.log`, `sqlite` or `py-spy` files.
- **Working tree:** every source change was kept; nothing was committed, stashed, reset or deleted. The only edits were `.gitignore` and this file.
- **Still open:**
  - The benchmark result JSONs, `jfk.flac` and `vosk_test.wav` (about 6 MB in all) are still visible to Git. Decide before committing whether they belong in the repo.
  - The changes themselves are still uncommitted (issue H8).

### T01 verification (2026-12-04)

- **New file:** `examples/python_server/tests/test_store.py` has 42 tests. Each test gets its own temporary SQLite database.
  - `IdempotencyTests`: 5
  - `AttemptTests`: 10
  - `SchedulingTests`: 7
  - `ListJobsTests`: 8
  - `CancelTests`: 7
  - `OwnerIsolationTests`: 5
- **Modified:** `IMPLEMENTATION_PROGRESS.md`.
- **Unchanged:** production code (`server/jobs/store.py`) and the existing tests.
- **Results:**
  - `python -m unittest tests.test_store`: 42 OK
  - full suite: 80 OK, 0 failed
- **Defects found:** none. Section H9 lists the behaviours callers need to know about.

### T02 verification (2026-12-04)

- **Status:** COMPLETED_AND_VERIFIED, within T02 scope.
- **New files:**
  - `server/jobs/policy.py`: the one priority table, `priority_for()`, `request_hash()`
  - `tests/test_identity.py`: 28 tests (StoreHash 4, Policy 3, Service 11, HTTP 10)
- **Modified:**
  - `server/jobs/store.py`: `request_hash` column (migrated), `IdempotencyConflictError`, stale check on an idempotent match
  - `server/jobs/service.py`: `submit_job(...)` returns `{job_id, status, duplicate, superseded}`; legacy `submit()` delegates to it; publishes `cancelled` events for superseded jobs
  - `server/jobs/__init__.py`: exports
  - `server/config.py`: `job_priorities` override
  - `server/api/schemas.py`: `JobIdentity` (identifier pattern `[A-Za-z0-9._:-]{1,128}`, attempt 0..1,000,000, attempt requires `meeting_id`+`stage`)
  - `server/api/app.py`: optional query fields `meeting_id`, `session_id`, `workflow_id`, `stage`, `attempt`, `idempotency_key` (or the `Idempotency-Key` header; a mismatch → 422) on `/v1/transcriptions`, `/v1/llm/chat`, `/v1/llm/notes`; 409 mapping; streamed sha256 of the audio feeds the request hash
- **Behaviour:**
  - The owner and `fair_key` come from authentication.
  - Priority comes from the policy, not from the client.
  - Responses add `duplicate` and `superseded` and report the real status.
  - A duplicate, 409, 422 or 429 leaves no upload folder and no job row.
  - The live socket and legacy requests are unchanged.
  - `InferenceService.submit_job` is the reusable entry point for the future `/v1/ai` socket.
- **Results:**
  - `tests.test_identity`: 28 OK (3 repeat runs)
  - full suite: 108 OK, 0 failed
- **Not done (by design):**
  - running-task cancellation (T03)
  - global resource-aware scheduling or preemption
  - diarization kind
  - unified WebSocket

### T03 verification (2026-12-04)

- **Changed:**
  - `server/jobs/service.py`: `RunningJob` registry, `_request_stop`, `cancel_job`, guarded `report_progress`, `_execute` (slot held until the handler really ends; skip when cancelled before start; shutdown leaves the row running for `recover()`)
  - `server/api/app.py`: `DELETE /v1/jobs/{id}?wait=` (auth, owner isolation, 404, idempotent, returns `previous_status`, `cancel_requested`, `execution`, `confirmed`)
  - `server/adapters/whisper/engine.py`: worker cancel → half-close, wait for EOF (30 s grace), else `CancellationUnconfirmed`
  - `server/adapters/whisper/worker.py`: stops at the next progress hook when the connection is gone
  - `server/adapters/processes.py`: `CancellationUnconfirmed`
  - `tests/test_cancel.py` (new, 16 tests)
- **Engine stop mechanisms (code, not verified with real models):**
  - Whisper per-job subprocess and llama.cpp: process killed (`stop_process`)
  - Whisper persistent worker: cooperative stop at the next progress hook; the shared worker and model stay loaded
  - Ollama: the HTTP request is closed; whether the server stops generating is unverified
- **Results:** `tests.test_cancel`: 16 OK; full suite: 124 OK, 0 failed.
- **Known gap:** the live socket's disconnect path still finishes the row directly (pre-existing, unchanged).

### T04 verification (2026-12-04)

- **Capabilities discovered:** live (`LiveSession`, worker `live`), final (`transcription` kind), combined (transcribe with `diarize=true` = align + diarize + `label_speakers` + `to_segments` in one worker pass), `engine.diarize` / worker `diarize` (align + speakers from given words), speaker assignment (`label_speakers`), merge (`wx_outputs.to_segments`, `build_result`), `ModelCache` reuse, progress hooks, T03 cancellation.
- **Reused unchanged:** all of `src/` (engine, merge, speaker assignment), `engine.py`, `worker.py`, models, CLI, live, output formats, device support.
- **Engine changes:** none.
- **Server changes:**
  - `server/jobs/stages.py` (new): lazy import of engine `wx_outputs` (restores env/warnings), `merge()` calls `to_segments` — no second merge algorithm
  - `server/jobs/service.py`: `diarization` handler (validates source transcription, links/copies its audio, calls `engine.diarize` with the stored transcript), `merge` handler, `merge` pool (1 slot), `stage_source()`
  - `server/jobs/policy.py`: `merge` priority 35
  - `server/api/schemas.py`: `DiarizationRequest`, `MergeRequest`
  - `server/api/app.py`: `POST /v1/diarizations`, `POST /v1/merges` (identity/idempotency headers, owner isolation 404, wrong kind or not completed 409)
  - `tests/test_stages.py` (new, 12 tests)
- **Independently executable:** final transcription (`diarize=false`), diarization (from a completed transcription), merge (from a completed diarization). Python never starts a downstream stage; Adonis decides.
- **Combined compatibility:** `POST /v1/transcriptions` with diarize still runs once in one pass (tested).
- **Results:** `tests.test_stages`: 12 OK; full suite: 136 OK, 0 failed. No real models, no benchmarks.
- **Limitations:** without the persistent worker `engine.diarize` re-transcribes; engine diarize already returns merged segments, so the merge stage regroups the same words with the same function; retention cleanup of the source job's audio makes diarization fail cleanly; diarization with real models is not verified; no orchestration, Retry All or Retry Notes (later tasks).

### T05 verification (2026-12-04)

- **Files:** `server/jobs/events.py` (new: `EventHub`, `Event`, `Subscription`), `server/jobs/service.py` (old per-job subscriber sets and `publish` replaced by the hub; `publish_state`/`publish_execution` go through it; `cancel_job` publishes the logical cancel before waiting on execution), `server/api/app.py` (job socket uses `hub.subscribe(..., after_seq, epoch)`), `tests/test_events.py` (new, 25 tests), `tests/test_cancel.py` (one helper lambda adapted). No new dependencies.
- **Architecture:** one in-process `EventHub` per service on the asyncio loop, transport-independent (no FastAPI imports). Jobs publish whether or not anyone subscribes. All producers (submission, lifecycle `status`, `progress`, stage `result`, `error`, `cancelled`, `superseded`, `execution`) go through one `publish()`; no other publish path remains.
- **Event structure:** `type, seq, timestamp, job_id, owner, meeting_id, session_id, workflow_id, stage, attempt, payload`. Wire format (backward compatible): payload keys at top level plus `type, job_id, seq, timestamp, epoch` and the identity fields; `owner` is never sent.
- **Seq/cursor semantics:** `seq` starts at 1 and is strictly monotonic per job stream. `after_seq` = last seq the client saw. `epoch` = random id of this server process; a different epoch means seqs are not comparable.
- **Replay statuses:** `none` (no cursor → snapshot + live), `ok` (missed events replayed in order, then live), `expired` (cursor older than the bounded history), `invalid` (negative/non-int or ahead of the stream), `reset` (epoch mismatch, e.g. after restart), `unavailable` (no in-memory history for this job, cursor without epoch). Every non-`ok` status sends `{"type":"resync","reason":...}` plus the current durable SQLite snapshot (terminal result/error included), so a terminal state is always recoverable.
- **No replay/live race:** the subscription is registered and history copied in the same synchronous step on the loop; nothing is missed or delivered twice; clients still drop events with `seq <= cursor`.
- **Routing/isolation:** per-job subscriptions with owner check (WS close 1008 for another owner), plus live-only `subscribe_scope(owner, meeting_id)` for every job of one owner/meeting (groundwork for T07; no replay, cursors are per job). Owners never see other owners' events.
- **Memory policy:** `HISTORY_PER_STREAM=128`, `MAX_STREAMS=2048` (terminal streams evicted first), `STREAM_TTL_SEC=3600` after terminal, `SUBSCRIBER_QUEUE=64`, `MAX_SUBSCRIBERS_PER_STREAM=16` (WS close 1013), total subscribers ≤ `max_live_connections`, `SUBSCRIBER_IDLE_SEC=300`, `MAX_EVENT_BYTES=256 KiB` (oversized events kept compacted in history: lifecycle fields only, the result stays in the store).
- **Backpressure:** consecutive `progress` events of one job are coalesced in history and in subscriber queues (latest wins, so `seq` may jump; loss is never inferred from jumps); if a slow subscriber still overflows, it receives one `resync` (`overflow`) and the snapshot instead of blocking producers. Terminal events are never dropped silently.
- **Cancellation (T02/T03 kept):** logical `cancelled` is published at once; confirmed termination follows as a separate `execution` event (stopping/stopped/unconfirmed/not_started); late progress/results after cancel are dropped; exactly one terminal event per job; supersede requires a newer attempt.
- **Restart limits:** history is memory-only. After a restart the epoch changes, so old cursors get `reset` + snapshot; no Redis/Kafka.
- **WS compatibility:** `/v1/jobs/{id}/events` without parameters behaves as before (snapshot, then live events, same field names); `after_seq`/`epoch` are optional query params.
- **Results:** `tests/test_events.py`: 25 OK; full suite: `Ran 161 tests — OK`. No real models, no benchmarks.
- **Remaining limitations:** no event history across restarts; no meeting-level multiplexed socket yet (T07); live socket events have no seq; real-engine cancellation, diarization fallback (re-transcription without the worker) and source-audio retention limits are unchanged.

### T06 verification (2026-12-04)

- **Files:** `server/jobs/blobs.py` (new), `server/jobs/service.py` (pins, artifact input, cleanup, recovery), `server/api/app.py` (`/v1/artifacts` routes), `server/api/schemas.py` (`ArtifactUpload`), `server/config.py` (blob limits), `server/jobs/__init__.py`, `tests/test_blobs.py` (new, 25 tests). No new dependencies; no engine changes.
- **Design:** `BlobStore` is transport-neutral (no FastAPI imports) over a `LocalStorage` abstraction (S3 can be added behind the same methods later). Metadata lives in the shared `jobs.sqlite3` (`blobs`, `blob_pins`). Files: `<data_dir>/blobs/<sha256(owner)[:32]>/<artifact_id>[.part]`. Python storage is temporary; AdonisJS keeps the permanent originals.
- **HTTP:** `POST /v1/artifacts` `{size, sha256, meeting_id?}` → 201; `PUT /v1/artifacts/{id}/chunks?offset=N` (raw body, streamed, capped at `blob_chunk_bytes`); `GET /v1/artifacts/{id}`; `POST /v1/artifacts/{id}/commit`; `DELETE /v1/artifacts/{id}` → 204 (409 `in_use` while pinned); `POST /v1/artifacts/{id}/transcriptions` → 202 (same options/identity/Idempotency-Key as the multipart route; `input_digest` = artifact SHA-256). Errors: `{"error": code, "message", ...}`; 404 other owner/unknown, 409 conflicts, 413 too large, 429 upload limits, 507 quota/disk.
- **Upload semantics:** chunks must start at `received` (resume = `GET` status, continue at `received`); a retried chunk wholly inside received bytes with identical content is an idempotent `duplicate`; different bytes → `chunk_conflict`; gaps → `offset_mismatch`; past the declared size → `beyond_size`. Commit requires every byte, verifies SHA-256, publishes with `os.replace`; mismatch marks the artifact failed and frees its quota. Commit is idempotent.
- **Concurrency/limits:** reservations (size, total/owner quota, open-upload counts, minimum free disk) happen in one `BEGIN IMMEDIATE` transaction; per-artifact locks serialize chunk/commit/abort; memory per request ≤ one chunk.
- **Pins:** jobs pin their input artifact in SQLite at submission (strict for transcription; diarization also pins the source job's artifact when present). Pins survive restart, keep queued/requeued jobs safe, and are kept for a cancelled job until its handler really stops; released on terminal state, on a rejected or duplicate (idempotent) submit, and by the periodic cleanup for finished jobs.
- **Cleanup:** abandoned uploads and failed rows after `blob_upload_ttl`; unpinned committed artifacts unused for `blob_artifact_ttl`. Pins and TTL are re-checked inside the delete transaction, and artifacts whose lock is busy are skipped, so a racing chunk or pin always wins.
- **Recovery (`start()`):** truncates unrecorded partial bytes, finishes a commit interrupted after the rename (re-verified SHA-256), marks lost files failed, removes orphans and any symlinked entries.
- **Security:** artifact ids are validated (`art_` + hex); owner directories are hashed; paths are checked to stay under the root; symlinks are refused (`O_NOFOLLOW`, `unsafe_path`) and swept by recovery; owners only see their own artifacts; a meeting-scoped artifact can only be used by jobs of that meeting.
- **Reuse without copies:** the job folder gets a hardlink to the committed file (copy only if hardlinks fail); diarization reads the same file.
- **Configuration (`server/config.py`):** `blob_max_bytes`=2 GiB, `blob_chunk_bytes`=8 MiB, `blob_quota_bytes`=50 GiB, `blob_owner_quota_bytes`=10 GiB, `blob_max_uploads`=16, `blob_owner_max_uploads`=4, `blob_upload_ttl`=3600 s, `blob_artifact_ttl`=86400 s; uses `min_free_bytes`.
- **Results:** `tests/test_blobs.py`: 25 OK; full suite: `Ran 186 tests — OK` (≈34 s). No real models, no benchmarks.
- **Remaining limitations:** local filesystem only (no S3); no upload over `/v1/ai` yet (T07); the hardlink falls back to a copy across filesystems; the symlink test is skipped where the OS forbids symlinks; legacy multipart uploads do not create artifacts.

### T07 verification (2026-12-04) — unified `/v1/ai` socket

- **Files:** `server/api/ai_socket.py` (new), `server/api/app.py` (`check_owner`, `register_ai_socket`), `server/jobs/events.py` (T05a budget/limits), `server/config.py` (`ai_*`, `events_*`), `server/jobs/service.py` (EventHub settings), `tests/test_ai_socket.py` (new, 12 tests). Reuses InferenceService, JobStore, EventHub and BlobStore unchanged in their semantics; HTTP and legacy sockets untouched.
- **Handshake:** first frame `{v:1,id,op:"hello",api_key?}` (or `X-API-Key` header) within 10 s and ≤4 KiB; bad key → error 401 + close 1008; non-hello/bad frame → 400 + 1008; over `ai_max_connections` → 429 + 1013. Ack carries `protocol`, `connection_id`, `epoch`, `limits`. Service auth (key) is separate from the delegated `owner` that every command must carry (1–128 printable chars).
- **Envelope:** JSON `{v:1, id, op, owner, ...}`; replies `ack`/`error` echo `id`+`op`; errors `{code,message,status}` (400/401/404/409/413/422/429). Events `{type:"event", owner, job_id, event:{type,seq,...}}`, then `unsubscribed` (`terminal`/`stream_closed`); idle `heartbeat`.
- **Operations:** `ping`; `submit` (transcription via `artifact_id`, diarization, merge, llm, notes; identity/idempotency/attempt/supersede/pins as HTTP); `status`; `cancel` (`wait` ≤30 s); `sync` (by meeting/workflow, active_only); `result` (bounded pages ≤`ai_result_chunk_bytes`, `sha256`, `next_offset`); `subscribe` (`after_seq`, `epoch` → `replay_status` + replay or snapshot); `unsubscribe`; `artifact.create/status/commit/abort`; `artifact.chunk` as binary frame `>I header_len + JSON{id,owner,artifact_id,offset} + raw bytes` (no base64).
- **Concurrency/backpressure:** commands run as tasks (≤`ai_max_inflight`, else 429); ≤4 chunk writes in flight; one writer drains a two-lane outbox (control first, bulk ≤ half of `ai_queue_bytes`; overflow → close 1013). Subscriptions ≤`ai_max_subscriptions`. Disconnect cancels command tasks and subscriptions only; durable jobs keep running.
- **T05a (partial):** global `events_max_bytes` budget (idle terminal streams trimmed first; trimmed cursors → `expired` + snapshot), `events_scoped_per_owner` limit; large results are omitted from events/snapshots (`result_omitted`, `result_bytes`) and fetched with `result`, never truncated.
- **Configuration:** `ai_max_connections`=8, `ai_max_inflight`=32, `ai_max_subscriptions`=512, `ai_max_message_bytes`=8 MiB, `ai_queue_bytes`=32 MiB, `ai_result_chunk_bytes`=256 KiB, `events_max_bytes`=64 MiB, `events_scoped_per_owner`=8; chunks use `blob_chunk_bytes`.
- **Tests (fixtures only):** auth/handshake, connection limit + disconnect cleanup with durable job, multi-owner isolation + concurrent correlation, binary upload with duplicate/resume/commit then transcription subscription, replay + stale-epoch snapshot, result paging with SHA-256, cancellation, malformed/oversized/bad binary input, outbox lanes/overload/close, EventHub byte budget and scoped limit. `tests/test_ai_socket.py`: 12 OK; full suite: `Ran 198 tests — OK` (≈34 s).
- **Limitations:** single process, memory-only event history (restart → snapshot); no live audio, workflow runner or LLM token streaming on `/v1/ai`; no protocol doc yet (`AI_SOCKET_PROTOCOL.md`); concurrent replay/snapshot stress from T05a not separately tested.

### T08 verification (2026-12-04) — independent stage dispatch and retry

- **Design:** AdonisJS sequences stages; Python only executes and validates. No `jobs/sessions.py`, no workflow runner, no automatic downstream dispatch (verified: no extra job appears after each stage).
- **Changes:** `NotesRequest` takes exactly one of `transcript` / `source_job_id` (else 422); `stage_input()` returns structured errors `source_not_found` (404, also for another owner), `source_wrong_kind` (409), `source_not_completed` (409, `recoverable: true` while queued/running), `meeting_mismatch` (409); merge with mismatched sources → 409 `source_mismatch`; diarization whose audio is gone (job folder and committed artifact) → 410 `source_audio_expired` at admission; audio that expires after admission fails the job with `source_audio_expired:` (`StageInputError`) instead of an unhandled crash; notes from a merge with no usable text → 422 `source_unusable`.
- **Preserved:** idempotency, attempt isolation (`stale_attempt`), cancellation, supersede, artifact pins; legacy HTTP routes unchanged.
- **Tests (fixtures only):** `tests/test_stage_dispatch.py`: 6 OK (backend-driven sequence, Retry All, Retry Notes, invalid dependencies + cross-owner, missing/expired artifacts, expiry after admission); `test_stages` missing-audio test now expects the 410 at admission. Full suite: `Ran 204 tests — OK` (≈32 s).
- **Limitations:** notes from a merge job use plain speaker lines (no summary-specific formatting); artifact availability depends on BlobStore TTL/cleanup; no live → final hand-off over `/v1/ai` (T09).

### T09 verification (2026-12-04) — multiplexed live audio on `/v1/ai`
- **Ops:** `live.start {owner, session_id, meeting_id?, language?…}` → `{job_id, state, resumed, resume_from_seq}`; binary `live.audio` frame header `{id, op:'live.audio', owner, session_id, seq, format:'s16le/16000/1'}` + PCM; `live.status`; `live.stop {timeout?}` (flush, final view); `live.cancel`. Hello `limits` adds `live_format`, `live_max_frame_bytes`, `live_buffer_frames`, `live_reconnect_grace_sec`, `live_durable:false`.
- **Design:** `server/jobs/live_mux.py` (transport-neutral `LiveMux`/`MuxSession`) feeds the existing engine live worker (same VAD/resampling/chunking/workers, dedicated live pool); one `live` job per session, never per packet. Events `live.partial`/`live.final` with `session_id`, `processed_seq` go through EventHub (per-job seq). Audio is handled inline in the receive loop (ordered, never on the bulk lane); acks via the control lane.
- **Guarantees:** seq starts at 1; duplicates acked `status:'duplicate'` (not re-fed); gaps → `sequence_gap` 409 + `expected_seq`; invalid format/seq/frame → 422/413; full buffer → `live_overloaded` 429 + `retry_after` (refused packet not accepted, client resends; accepted audio never dropped). Acks carry `received_seq`, `buffered_frames`, `processed_seq`, `durable:false`. start/stop/cancel idempotent (`duplicate:true`); restart of a closed id → `session_closed`. Disconnect detaches only; after `live_reconnect_grace_sec` (30) the session is `abandoned`. After restart `live.status` → `state:'lost'`, `recoverable_from:'backend_artifact'`. Final view: `final_seq`, `bytes`, `duration_sec`, `segments`, `final_transcription {submitted:false, source:'original_audio_artifact'}` — Python never starts the final stage.
- **Config:** `live_reconnect_grace_sec=30`, `live_buffer_frames=32`.
- **Tests (fixtures only):** `tests/test_ai_live.py`: 9 OK (concurrency/owner isolation, duplicate/missing/invalid packets, overload + control traffic, stop/flush/handoff, cancel, disconnect/resume, grace expiry, restart lost state, no interference with artifacts/durable jobs). Full suite: `Ran 213 tests — OK` (≈31 s).
- **Limitations:** no audio durability (in-memory buffer); sessions are single-process; real-model live run not re-verified; legacy `/v1/live` unchanged.

### T10 — Real-time LLM token streaming (COMPLETED 2026-12-04)

- **Providers:** Ollama (`supports_streaming`): `/api/chat` with `stream:true`, NDJSON; only `message.content` is forwarded (never `thinking`); an `error` chunk or a stream without `done` raises. llama.cpp (`LocalLlama`): the isolated worker calls `create_chat_completion(stream=True)` and appends each real delta as a JSON line to `stream.jsonl` (`DeltaFile`); the parent tails it every 50 ms (`_drain` keeps partial lines). A GPU→CPU retry sends `text_reset {reason:'retry'}`. Providers without `supports_streaming` (or `llm_stream=false`) are called exactly as before and emit no stream events.
- **Events (EventHub, per-job seq/epoch, identity kept):** `text_delta {status:'running', offset, text, chars[, truncated:true]}` where `offset`/`chars` count code points; `text_reset {status:'running', reason:'retry'|'final_mismatch', chars:0}`; terminal `done`/`error` add `stream {chars, truncated, consistent}` (ok) or `stream {chars, truncated, partial:true}` (failure). Status snapshots of running jobs add `stream {text, chars, truncated}` for resync after history expiry.
- **Guarantees:** deltas batched by `llm_stream_batch_chars` (256) or `llm_stream_interval_ms` (100); one delta ≤ 16384 chars; total capped by `llm_stream_max_chars` (131072, then `truncated`). Coalescing concatenates, never drops. Writes are dropped once the job is cancelled, superseded, closed or no longer the registered attempt (no late/stale deltas). The final result is persisted before `done`; a mismatch with the streamed text sends `text_reset {final_mismatch}` and `consistent:false`. NotesFlow (single or hierarchical) streams only the final user-facing call; extraction/reduction steps and prompts never stream.
- **Tests (mocked streams only):** `tests/test_ai_llm_stream.py`: 21 OK (incremental delivery before completion, concurrent isolation, Unicode/whitespace/Markdown, final consistency, notes, reconnect/replay without duplicates, cancel, supersede, partial failure, mismatch reset, non-streaming and disabled compatibility, TextStream batching/split/cap/stale, Ollama NDJSON, NotesFlow sync/async final-only, llama.cpp drain). Full suite: `Ran 234 tests — OK` (≈32 s).
- **Limitations:** real-model streaming not run (manual check needed); ~~inline reasoning tags in GGUF output are not filtered~~ (OBSOLETE after T13A: GGUF removed; Ollama reasoning is stripped); event history (128/stream) expiry falls back to the snapshot `stream.text`; text beyond the cap is only in `done.result` (authoritative); ~~llama.cpp latency includes the 50 ms poll~~ (OBSOLETE after T13A: no polling); cancelled/superseded jobs get no stream summary.

### T11 — Accurate LLM processing progress (2026-12-04)

- **Tracker:** `jobs/llm_progress.py:LLMProgress`, one per running chat/notes job (`llm_progress=true`, throttle `llm_progress_interval_ms`=500). Providers report only real events through `apply(event)`; no timers drive values, nothing is guessed, `max_tokens` is never used as an expected length.
- **Events:** `progress {status:'running', stage, mode, value?, chunks?, groups?, round?, calls?, overall?, metrics, attempt, fallback?}`, separate from `text_delta`/`text_reset`. Stages: preparing, model_loading, analyzing_chunks, combining, generating, processing (providers without progress), finalizing. `determinate` only from real chunk/group counts; `overall {mode:'estimated', basis:'calls_planned'}` ≤ 99 for hierarchical notes; otherwise `indeterminate`. Metrics: elapsed, phase elapsed, generated_chars, generated_tokens (only when every call reported tokens), tokens_per_sec (only Ollama eval time), load_ms.
- **Reliability:** phase/attempt changes publish at once, others throttled; the hub keeps only the latest progress in replay and status snapshots carry it; events dropped after cancel, supersede, finish or for a stale attempt; GPU→CPU fallback resets counts (`attempt:2, fallback:'cpu'`); `finalizing` before persistence, final metrics in `done.metrics` only after the result is persisted. AdonisJS still owns overall workflow progress.
- **Tests (mocked):** `tests/test_ai_llm_progress.py`: 16 OK. Full suite: `Ran 250 tests — OK` (≈33 s).
- **Limitations:** no real-model run; ~~llama.cpp gives no token counts~~ (OBSOLETE after T13A); follow-ups listed under T13.

### T12 — M4 resource-aware admission, scheduling and drain (2026-12-04)

- **Config (`config.py`):** `resource_admission` (true); budget = `resource_memory_budget_mb` or detected total RAM (psutil) − `resource_reserve_mb` (3072), falling back to `resource_fallback_budget_mb` (8192) without psutil; `resource_job_costs_mb` defaults live 384, transcription 1536, diarization 2048, merge 128, llm 1024, notes 1024; `resource_model_costs_mb` (per model, optional); `resource_max_live_sessions`, `resource_max_queued` (1000); `resource_pressure_high/low` (0.90/0.80), `resource_cpu_high` (0.95); `resource_starvation_sec` (120); `resource_metrics_interval_sec` (2); `resource_drain_timeout_sec` (30); `model_idle_evict_sec` (0 = never).
- **Scheduling:** claim order = priority (live 10 < transcription 20 < diarization 30 < merge 35 < llm 40 < notes 45), then running jobs of the same owner (`fair_key`), then FIFO. Admission (`ResourceManager.admit`, under a lock) reserves `job cost + unloaded model cost` atomically; if nothing is reserved a job always fits (no deadlock on small budgets). Above high pressure only live work is admitted until below low (hysteresis). A job queued longer than `resource_starvation_sec` blocks lower-priority bypassing. Submit-time errors: `draining` (503, retry 30 s), `queue_full`, `live_capacity` (429 with retry hint). Running inference is never interrupted or preempted.
- **Model lifecycle (`ModelRegistry`):** loaded models reused; concurrent loads of the same model deduplicated; models in use are never evicted; idle eviction only when configured; memory is released only after the provider confirms unload (unconfirmed stays charged); provider-managed models (e.g. Ollama) are not evicted. **Diarization audit:** without the persistent worker, diarization re-transcribes in-process — exposed as `diarize_reuses_transcript` in `model_status`.
- **Guarantees:** reservations released on every exit path (done, error, cancel, supersede, crash); same limits for legacy HTTP and `/v1/ai`; status in health, `/v1/status` and `/v1/ai` (budget, committed, pressure, queue, models, draining). **Drain:** shutdown stops new submits, waits up to `resource_drain_timeout_sec` for batch jobs; live sessions are stopped and reported `lost` (honest restart state).
- **Bugs fixed:** idle workers used `asyncio.wait_for`, which on Python 3.11 could swallow `stop()`'s cancel and hang shutdown → `asyncio.timeout`; drain waited on live sockets → live excluded.
- **Tests (mocked metrics, fixture engines):** `tests/test_resources.py`: 21 OK (budget/fallback, atomic reserve/release, pressure hysteresis, fairness, starvation, overload codes, model dedup/eviction/confirmation, drain). Full suite: `Ran 271 tests — OK` (≈42 s).
- **Limitations:** costs are defaults, not measured; EventHub, WebSocket queues, LLM buffers and blobs are bounded by existing config but not dynamically reserved; single process only (no cross-process accounting); psutil not installed here, so pressure came only from mocks.
- **T13 must validate on the Mac mini M4 16 GB:** install psutil; measure real per-job and per-model memory (Whisper, pyannote, LLM) and set `resource_*_costs_mb`; calibrate pressure thresholds against unified-memory/Metal behavior; check concurrent live + batch load; time drain with real jobs; confirm real model unload releases memory.

### T13A — llama.cpp removed; Ollama is the only LLM provider (2026-12-04)

- **Removed:** `LocalLlama` adapter, isolated GGUF worker (`adapters/llm/worker.py`), GGUF catalog (`catalog.py`), `stream.jsonl` delta file and 50 ms polling, native subprocess management, GPU→CPU retry/fallback, `requirements-llm.txt`, llama-cpp-python install/packaging steps, `setup.py --llm-backend` and GGUF download. Transcription and diarization never used them.
- **Kept (Ollama):** chat and notes incl. hierarchical NotesFlow (async `arun` only), `text_delta`/`text_reset` streaming, progress, reconnect/replay/snapshot, cancel/supersede, attempt isolation and idempotency, resource admission, model reuse; provider-managed models are never evicted (`model_status` state `provider_managed`). Endpoint, model and parameters stay configurable. API and WebSocket contracts unchanged; `/v1/models` reports the active Ollama provider/model with `installed: null`.
- **Reasoning:** `adapters/llm/reasoning.py` removes `<think>`/`<thinking>`/`<reasoning>` blocks from streamed and non-streamed text, including tags split across chunks; an unterminated block is dropped; Ollama `thinking` is never forwarded.
- **Errors:** `adapters/llm/errors.py:LLMError` with codes `llm_unavailable`, `llm_model_missing`, `llm_timeout`, `llm_malformed_stream`, `llm_interrupted`, `llm_provider_error`, `llm_config_obsolete`; job errors persist as `code: message`. A missing model is reported, never replaced by another model.
- **Config migration:** `llm_provider` accepts only `ollama`; `llama_cpp` is rejected at startup with a migration message (`python3 setup.py --llm-model gemma3:4b`). Obsolete `llm_path`/`llm_gpu_layers` keys are ignored with a warning. Existing GGUF files, job history and the API key are not touched.
- **Tests:** removed 5 obsolete llama.cpp tests (native CPU retry, native process cancel, sync NotesFlow streaming, two local-drain tests); merged sync/async hierarchical test into async; added 7 (error codes, split think tags, non-stream reasoning strip, every-chunking reasoning, unterminated block, llama_cpp rejection, persisted error code + provider-managed model). Full suite: 271 − 5 + 7 = `Ran 273 tests — OK` (≈39 s).
- **Limitations:** closing a stream does not prove Ollama stopped inference or freed memory (Ollama gives no unload confirmation, so the model stays charged as provider-managed); `installed` is null because model presence is checked only at call time; no real Ollama run (mocked HTTP only).
- **Pending (T13B/T13C and M4 validation above):** unchanged.

### T13B — Integration, stress, security and reliability verification (2026-12-04)

- **Scope:** mock/fixture engines and mocked Ollama only; no real model, no hardware benchmark (T13C). Existing coverage was reused, not duplicated (Ollama errors/reasoning: `test_ai_llm_stream`, `test_llm`, `test_ai_llm_progress`; artifact quota/pins/TTL: `test_blobs`).
- **`tests/test_t13b_reliability.py` (10 tests):** full meeting workflow over `/v1/ai` with two owners (live → stop → final ASR → diarization → merge → notes, Retry Notes Only, Retry All); live audio racing stop and cancel; errors never leak paths or credentials; queued and running jobs resume after restart; cancel stays unconfirmed until the provider stops; EventHub replay/overflow/expired-cursor with Bengali text (no lost or duplicated text, explicit resync); live memory budget and global live-session limit; shared-database read-then-write races (below).
- **`tests/stress_harness.py` + `tests/test_t13b_stress.py` (1 smoke test):** repeatable, bounded, increasing-concurrency mixed load (live, LLM, artifact upload, plus a slow subscriber that never reads). Records ops/s, p50/p95/mean latency, backpressure vs failures, queue depth, running jobs, reserved MB, live sessions, Python heap peak, hung workers and post-run cleanup; always closes its sockets. Run: `python tests/stress_harness.py --levels 1,4,8 --duration 3 [--json out.json]`. **Fixture only; its numbers are NOT AI capacity.**
- **Harness result (Windows dev box, fixtures, 3 s/level):** L1 31 ops, 0 errors; L4 43 ops, p95 live 428 / llm 218 / upload 298 ms, max queue 3; L8 51 ops, p95 live 752 / llm 514 / upload 614 ms, 2 `live_capacity` backpressure (correct, retried), 0 failures, max 4 live, 2560 MB reserved, heap ≤ 6 MB; every level cleaned up (no reservations, jobs, live sessions or sessions left).
- **Bug found and fixed:** `BlobStore.unpin` and `abort` read then wrote inside a deferred `BEGIN`; on the shared WAL `jobs.sqlite3`, a commit by another connection between the read and the write made SQLite fail immediately with `database is locked` (no busy wait), so `unpin` could leave an artifact pinned for ever (seen once under the L8 stress run). Both now use `BEGIN IMMEDIATE` (`server/jobs/blobs.py`); a deterministic test reproduces it (failed before, passes after). Not seen in 2 later harness runs. `JobStore` already used `BEGIN IMMEDIATE`.
- **Harness note:** the default `ai_max_connections` (8) is a deliberate limit; the harness raises it to the largest level + 1 for its own run only.
- **Tests:** T13B 11/11 OK three runs in a row (≈36 s); full suite `Ran 284 tests — OK` (273 + 11, ≈75 s).
- **Not covered / pending:** real Ollama, Whisper and pyannote behaviour, real memory and latency on the Mac mini M4 16 GB, and Ollama unload confirmation → T13C. T13 stays open until T13C passes.

### T13B.1 — Cross-platform compatibility audit (2026-12-04)

- **Scope:** targeted code audit plus mocked tests. Only Windows 11 x64 (dev box, CPU, Python 3.11) has physically run the suite; every other row below is **mocked or by code inspection, not physically verified**. No real model or benchmark was run.
- **Support matrix (server process; engines run in their own worker processes):**

| Platform / runtime | Status | Acceleration path |
|---|---|---|
| Windows 11 x64, CPU, Py 3.11 | Physically verified (full suite) | Whisper `auto` → CPU when no CUDA |
| Windows/Linux x64 + NVIDIA CUDA | Mocked / code path only | Whisper `auto` → CUDA (CTranslate2); CPU retry on `EXIT_GPU_UNAVAILABLE`; low-VRAM mode from detected VRAM |
| Linux x64/arm64 CPU-only | Mocked / code path only | CPU; no CUDA, Metal or MLX import in the server process |
| macOS arm64 (Apple silicon, e.g. Mac mini M4) | Mocked; real check is T13C | Unified-memory budget; Whisper `mps`/int8 (CTranslate2 on CPU, MLX models if `mlx` present); pyannote on MPS |
| macOS x86_64 (Intel) | Mocked only | Not unified; MPS check falls back to CPU; MLX refused with a clear error |
| Windows on ARM, Linux arm64 + GPU, AMD ROCm, Intel GPU | **Unsupported / untested** | CPU only at best; no backend added (out of scope) |
| Python < 3.11 | **Unsupported**: `setup.py` and now `run.py` exit with a clear message | — |
| Ollama (any OS) | Supported via configurable `ollama_url`; Ollama owns its own devices and memory | Provider-managed; the server never loads LLM weights |

- **Reused (already correct):** psutil detection with the conservative `resource_fallback_budget_mb`; configurable budget, reserve, per-kind costs, live limit and pressure thresholds (no hardcoded M4 values); Apple-silicon-only unified-memory detection; Whisper device auto-select with CPU retry; MPS→CPU and MLX guards; terminate-then-kill subprocess lifecycle; `pathlib` paths and `runtime/` data dir (no `/tmp`); FastAPI lifespan shutdown with grace period; WAL SQLite with `BEGIN IMMEDIATE` quota reservation; symlinked storage refused; platform-neutral API/WebSocket contracts; `SERVER_CONFIG` override; `setup.py` per-platform runtime manifest.
- **Changes:**
  - `server/jobs/service.py` `_link_or_copy`: when hardlinking fails (cross-volume, FAT/exFAT, some network shares), it checks free space first (`shutil.disk_usage`, 64 MiB margin) and fails the job with `insufficient_storage` instead of filling the disk. It logs the copied bytes, because the copy sits outside the blob quota, and removes a partial copy on failure. It returns `'link'` or `'copy'`.
  - `server/jobs/resources.py` `accelerator_info()`: the snapshot reports `apple_unified`, `cpu`, or `dedicated_or_cpu` with `vram_budgeted: false`. This is computed from settings and the platform only (no torch import). Dedicated VRAM is not budgeted separately; job costs are charged to host RAM, which is conservative.
  - `run.py`: Python ≥ 3.11 guard; the docstring is no longer Mac-specific.
- **Tests:** `tests/test_t13b1_platform.py` (8 mocked tests: platform matrix, accelerator kinds, fallback budget without telemetry on every platform, no torch/MLX import, hardlink, copy fallback, disk-full refusal, partial-copy cleanup). Focused 8/8 OK; full suite `Ran 292 tests — OK` (284 + 8, ≈76 s).
- **Remaining limitations:** no VRAM telemetry or separate VRAM budget; the copy fallback is guarded and logged but not charged to the blob quota; CUDA, Linux and macOS are not physically verified; there is no Windows service or launchd/systemd integration (signal handling is uvicorn's default).
- **T13C needs a reusable cross-platform hardware benchmark harness that:**
  - records OS, architecture, CPU, RAM, accelerator kind, VRAM, Python, Ollama and model versions;
  - measures per-job and per-model peak RSS and VRAM/unified memory, latency and RTF for Whisper, pyannote and Ollama models across the same matrix;
  - outputs `resource_job_costs_mb` and model-cost suggestions plus pressure-threshold calibration, without changing configured models;
  - verifies Ollama unload releases memory;
  - stores JSON results labelled per host, kept separate from the fixture-only `stress_harness.py` numbers.

### T13C — Portable real-model benchmark harness and resource calibration (2026-12-04)

- **Status:** harness and resource fixes implemented and unit-tested (332 tests OK, Windows 11 x64 CPU only). **Physical validation pending** on every host: no real model, download or benchmark has been run, so no capacity figure exists yet. Mac mini M4 16 GB is the first target.
- **Resource gaps closed (`server/jobs/resources.py`):** separate RAM and VRAM budgets where telemetry is reliable; one unified pool on Apple Silicon; conservative admission when telemetry is missing; hardlink-fallback copies count against the blob quota; reservations are held while termination is unconfirmed (`tests/test_t13c_resources.py`, 20 tests).
- **Harness (`examples/python_server/tools/benchmark.py`):** uses the existing `/v1/ai` WebSocket protocol only. Modes: hardware, model, live, batch, mixed, stress, recovery. Every metric is labelled measured, estimated or unavailable; percentiles are p50/p95/p99 with n. Ollama memory release is reported only from `/api/ps` evidence. The capacity ramp stops at the error, rejection, p95, memory-pressure, live-backlog or RTF thresholds. It writes `report.json`, `report.txt` and `recommendations.json` (advisory, `applied: false`) under `runtime/benchmarks/<timestamp>/`. It never writes `config.json`, never switches models and never prints the API key. Every mode except `hardware` is a dry-run plan unless `--enable-real` or `WX_BENCHMARK_REAL=1` is set (`tests/test_t13c_benchmark.py`, 20 tests, no network).
- **Commands:** start the server first. psutil is optional (`pip install psutil`) and adds host memory telemetry.
  - Windows (PowerShell): `cd examples\python_server; python toolsenchmark.py --mode hardware` and then `$env:WX_API_KEY='<key>'; python toolsenchmark.py --mode batch --fixture C:\path\clip.wav --levels 1,2,4 --enable-real`
  - macOS / Linux: `cd examples/python_server && python3 tools/benchmark.py --mode hardware` and then `WX_API_KEY='<key>' python3 tools/benchmark.py --mode live --fixture ~/clip16k.wav --levels 1,2,4 --enable-real` (also `--mode model`, `mixed --llm`, `stress`, `recovery`)
- **Next:** run the modes on the Mac mini M4, then on Windows/Linux GPU hosts, and review `recommendations.json` before changing any config by hand.

### T14 — AI_SOCKET_PROTOCOL.md: authoritative integration contract (2026-12-04)

- **New doc:** `AI_SOCKET_PROTOCOL.md` (repo root). Documentation only; no protocol or runtime code changed.
- **Covers:** architecture split, `/v1/ai` endpoint/auth/hello/version, envelopes and JobIdentity, every socket op (submit, status, resources, cancel, subscribe/unsubscribe, sync, result, artifact.*, live.*), events/replay/resync/snapshots, binary framing, live audio, artifacts, stage contracts, LLM streaming (`text_delta`/`text_reset`, progress, `cutOff`), cancellation/recovery, resources/admission, error codes, security, legacy HTTP API, cross-platform verification and the benchmark harness.
- **Examples (§19):** connect+auth, several owners on one socket, live → final ASR → diarization → merge → notes, Retry All, Retry Notes Only, reconnect+replay, snapshot recovery, resumed upload, cancel/supersede/overload, paginated result. §20 explains durable vs memory-only state, accepted vs processed audio, logical cancellation vs confirmed termination, provider attempt vs workflow attempt.
- **Discrepancies recorded (§18), not fixed:**
  1. A binary header failure is reported with op `artifact.chunk` even for `live.audio` frames.
  2. Scoped EventHub subscriptions exist in code but are not exposed on `/v1/ai`.
  3. Cancel `wait` defaults to 0 on the socket but 2.0 on HTTP DELETE.
  4. Status codes 504, 500 and 410 are used but missing from the CODES table.
  5. `live_max_sessions` reports the `max_live_connections` value.
  6. The `superseded`/`reason` extras appear only on terminal states.
  7. The `Overloaded` docstring lists a `memory` code that is never raised.
  8. Ollama never retries, so `text_reset` appears only for `final_mismatch`.
  9. Output-limit (`cutOff`) recovery is not automatic.
- **Verification:** the doc was checked against the code (schemas, store, socket, service). Full unit suite **332 OK** on Windows. Not done: physical macOS/Linux runs and real-model benchmarks.

### T15 — ADONISJS_INTEGRATION_PROMPT.md (2026-12-04)

- **Delivered:** `ADONISJS_INTEGRATION_PROMPT.md` (docs only, no runtime change). Covers integration architecture and ownership split, the persistent multiplexed gateway (auth/owner, correlation/timeouts, binary framing, reconnect/replay/snapshot, backpressure, affinity, shutdown), durable AdonisJS-orchestrated workflow, Retry All / Retry Notes Only / cancel / supersede, progress and streaming, storage and recovery matrix, all 9 discrepancies (D1–D9) with handling, a read-only backend audit checklist, and acceptance criteria (fixture vs real-hardware kept separate).
- **Cross-check:** §18.1 corrected: `live.audio` is routed before the size/in-flight checks; only unparseable headers or invalid ids get `id:null` + `op:"artifact.chunk"`.
- **Recommended Python fixes (not implemented, not blocking):** D1 echo header id/op, D4 add 410/500/504 to the code table, D5 effective `live_max_sessions`, D7 `Overloaded` docstring, D3 optional cancel `wait` alignment, optional scoped subscriptions.

## T16. Protocol bug fixes before AdonisJS integration (COMPLETED 2026-12-04)

- **D1:** binary header errors: unparseable → `id:null, op:null`; invalid id → `id:null` + recoverable op (`live.audio`/`artifact.chunk`, else null) (`server/api/ai_socket.py`).
- **D4:** `CODES` adds 410 `gone`, 500 `internal`, 504 `timeout`; explicit `error` keys still win.
- **D5:** `limits.live_max_sessions` = `min(max_live_connections, resource_max_live_sessions or live_sessions)` (`server/jobs/live_mux.py`).
- **D7:** `Overloaded` docstring corrected (no `memory` code) (`server/jobs/resources.py`).
- **Tests:** `tests/test_t16_protocol_fixes.py` (8 tests); full suite **340 OK**.
- **Docs:** AI_SOCKET_PROTOCOL.md §6/§13/§18, ADONISJS_INTEGRATION_PROMPT.md §2.4/§7/§10/§11 synced.

## G. Testing status

- **Command:** `cd examples/python_server && PYTHONIOENCODING=utf-8 python -m unittest discover -s tests`
- **Result in the audit:** `Ran 38 tests in 6.872s — OK`
- **Result after T11 (2026-12-04):** `tests/test_ai_llm_progress.py`: 16 OK; full suite: `Ran 250 tests — OK` (≈33 s)
- **Result after T10 (2026-12-04):** `tests/test_ai_llm_stream.py`: 21 OK; full suite: `Ran 234 tests — OK` (≈32 s)
- **Result after T09 (2026-12-04):** `tests/test_ai_live.py`: 9 OK; full suite: `Ran 213 tests — OK` (≈31 s)
- **Result after T08 (2026-12-04):** `tests/test_stage_dispatch.py`: 6 OK; full suite: `Ran 204 tests — OK` (≈32 s)
- **Result after T07 (2026-12-04):** `tests/test_ai_socket.py`: 12 OK; full suite: `Ran 198 tests — OK` (≈34 s)
- **Result after T06 (2026-12-04):** `tests/test_blobs.py`: 25 OK; full suite: `Ran 186 tests — OK` (≈34 s)
- **Result after T05 (2026-12-04):** `tests/test_events.py`: 25 OK; full suite: `Ran 161 tests — OK` (≈18 s)
- **Result after T04 (2026-12-04):** `tests.test_stages`: 12 OK; full suite: `Ran 136 tests — OK`
- **Result after T03 (2026-12-04):** `tests.test_cancel`: 16 OK; full suite: `Ran 124 tests — OK`
- **Result after T02 (2026-12-04):** `tests.test_identity`: 28 OK; full suite: `Ran 108 tests — OK` (0 failures, 0 errors)
- **Result after T01 (2026-12-04):** `tests.test_store`: `Ran 42 tests — OK`; full suite: `Ran 80 tests in 11.765s — OK` (0 failures, 0 errors)
- **Coverage:**
  - legacy HTTP, job socket and live socket
  - pools and claims, restart recovery, auth and limits
  - LLM chat and notes, Ollama and llama.cpp fallback, Mac preload
  - cancellation (T03, fixtures only): queued/running/uninterruptible/unconfirmed cancel, idempotency, owner isolation, cancel-vs-completion race, late progress, supersede running/queued, rejected admission, cancel before start, shutdown, worker stop confirmation, HTTP DELETE
  - store (T01): `submit_job` idempotency, stale/same/newer attempts, supersede and its rollback, stale `finish()`, priority, fair_key, FIFO, `list_jobs` filters, `cancel` transitions, owner isolation
- **Not covered:**
  - `engine.diarize`
- **Not run:** real-engine cancellation tests, real-model tests, benchmarks and load tests (out of scope; models not exercised).
- **Missing:** real-model live verification (manual). Stage dispatch/retry is covered by T08; there is no Python workflow runner to test, by design.

## H. Known issues and blockers

1. ~~Store identity features unused by the service.~~ **Resolved by T02.**
2. ~~Superseding cancels only the DB row.~~ **Resolved by T03 (fixtures).** Real-engine stop is not yet verified on real models; Ollama may keep generating server-side after the request is closed; a persistent-worker job only stops at its next progress hook.
3. ~~`engine.diarize` has no caller.~~ **Resolved by T04** (`diarization` kind). Without the persistent worker it falls back to a full re-transcription, which is slow.
4. ~~No cancel endpoint and no task registry.~~ **Resolved by T03.** The live socket disconnect still bypasses the registry (pre-existing).
4a. Event history (T05) is memory-only: after a restart clients get `resync` + snapshot, not missed intermediate events.
4b. BlobStore (T06) is local-disk only and temporary; AdonisJS must keep the permanent originals.
5. ~~The Ollama call is non-streaming~~ Fixed in T10 (real `text_delta` streaming).
6. No memory-aware admission on the 16 GB M4: fixed slots only.
7. ~~A secret in `runtime/config.json` sits in an untracked folder and could be committed by accident.~~ **Resolved by T00:** the file is git-ignored and was verified with `git check-ignore`.
8. Nothing is committed: a large uncommitted change set is at risk.
9. Store behaviours confirmed by T01 that callers must know (not defects, documented by tests):
   - The same attempt after a `failed` or `cancelled` job creates a new job; only queued/running/completed count as duplicates.
   - At store level, a repeated key without a `request_hash` still ignores a different payload; the service always passes a hash, so API callers get 409 `idempotency_conflict` (T02).
   - ~~A reused key never raises `StaleAttemptError`.~~ Changed in T02: an idempotent match whose meeting stage has a newer attempt raises `StaleAttemptError`.
   - Fairness counts only *running* jobs per fair_key; it is not strict round-robin. Jobs with NULL fair_key always rank as 0 running.
   - `list_jobs(limit=0)` returns nothing.

T01 found no production defect in `store.py`.

10. T14 documented 9 protocol inconsistencies in `AI_SOCKET_PROTOCOL.md` §18; none are fixed yet (candidates for a later protocol-cleanup task).

Nothing is BROKEN or BLOCKED.

## I. Task list (dependency-ordered; each fits one fresh session)

| ID | Title | Objective / changes | Files | Depends on | Acceptance criteria and tests | Priority |
|---|---|---|---|---|---|---|
| T01 ✅ DONE | Test the store's identity features | Unit tests for `submit_job`: idempotency duplicate, stale `StaleAttemptError`, same-attempt duplicate, supersede, priority ordering, fair_key ordering, `list_jobs` filters, `cancel` | `tests/test_store.py` (new) | — | New tests pass; existing 38 still pass. Moves items 14, 15, 18 and 19 to VERIFIED | P0 |
| T02 ✅ DONE | Wire identity and priority into the service | `InferenceService.submit(...)` accepts meeting, session, workflow, attempt, stage, idempotency and priority; default priority per kind; `fair_key=owner`; optional HTTP fields | `jobs/service.py`, `api/app.py`, `api/schemas.py` | T01 | HTTP test: the same idempotency key returns the same job; a stale attempt returns 409 | P0 |
| T03 ✅ DONE | Cancel registry and endpoint | Track running tasks by job_id; cancel a running task when cancelled or superseded; `DELETE /v1/jobs/{id}` | `jobs/service.py`, `api/app.py` | T02 | Test: cancel a running fixture job and its slot frees; superseding kills the old task | P0 |
| T04 ✅ DONE | Diarize and merge job kinds | `diarize` kind calls `engine.diarize`; `merge` kind is a pure function joining transcript and speakers | `jobs/service.py`, `jobs/merge.py` (new) | T02 | FixtureEngine diarize test; merge unit tests | P1 |
| T05 ✅ DONE | EventHub | In-process pub/sub with a per-job `seq` and a bounded replay buffer; the job socket uses it | `jobs/events.py` (new), `api/app.py` | — | Test: reconnect with `after_seq` gets the missed events | P1 |
| T06 ✅ DONE | BlobStore | Chunked upload: init / chunk (offset, sha256) / commit, plus resume, pins, quotas, cleanup, recovery | `jobs/blobs.py` (new) | — | `tests/test_blobs.py` (25) | P1 |
| T05a ◐ PARTIAL (with T07; concurrent replay/overflow/slow-consumer verified in T13B) | EventHub hardening (T05 follow-up) | Global EventHub memory bounds, scoped subscriber limits and replay/snapshot consistency under concurrent updates | `jobs/events.py` | T05 | Tests for global bounds, scope limits and concurrent replay/snapshot | P2 |
| T07 ✅ DONE | `/v1/ai` socket skeleton | Envelope, hello/auth, ping, `submit`, `status`, `cancel`, `sync` | `api/ai_socket.py` (new) | T02, T03, T05 | TestClient tests for each command and for auth failure | P1 |
| T08 ✅ DONE | Independent stage dispatch and retry (no Python orchestrator, by design) | Stages dispatched separately by AdonisJS over `/v1/ai`; dependency validation; Retry All from the original recording; Retry Notes from a backend transcript | `api/app.py`, `api/schemas.py`, `jobs/service.py`, `jobs/stages.py`, `tests/test_stage_dispatch.py` | T04, T07 | Fixture pipeline test; Retry Notes re-runs only notes; stale attempts rejected | P1 |
| T09 ✅ DONE | Live audio over `/v1/ai` | Session audio frames multiplexed by `meeting_id` | `api/ai_socket.py`, `jobs/live.py` | T07 | Two concurrent fixture live sessions on one socket | P2 |
| T10 | LLM token streaming | **COMPLETED (2026-12-04)**: real Ollama NDJSON + llama.cpp delta-file streaming → `text_delta` events | `jobs/text_stream.py`, `jobs/service.py`, `adapters/llm/model.py`, `llm/worker.py`, `llm/notes.py`, `config.py` | T05 | `tests/test_ai_llm_stream.py` 21 OK; full suite 234 OK | P2 |
| T11 | LLM progress | **COMPLETED (2026-12-04)**: real phase/chunk/group/call/token progress events, no fabricated values | `jobs/llm_progress.py`, `jobs/service.py`, `adapters/llm/notes.py`, `adapters/llm/model.py`, `llm/worker.py`, `config.py` | T05, T10 | `tests/test_ai_llm_progress.py` 16 OK; full suite 250 OK | P2 |
| T12 | M4 admission and drain | Memory-aware admission (psutil), graceful drain on shutdown, M4 profile defaults | `jobs/service.py`, `config.py` | T03 | Tests with mocked memory; drain finishes running jobs | P2 |
| T13 ◐ IN PROGRESS (T13A, T13B, T13B.1 done; T13C real-model/hardware pending) | Socket and pipeline test suite with a mock backend | End-to-end mock-backend tests, plus a mock Adonis client update. **T11 follow-ups:** GGUF reasoning-tag leakage in streamed/final text; streaming output-limit (`finish_reason=length`) recovery; llama.cpp 50 ms polling overhead; real-model streaming/progress verification (Ollama + llama.cpp) | `tests/test_ai_socket.py`, `adonis_client.mjs` | T08–T11 | All pass | P2 |
| T14 ✅ DONE | `AI_SOCKET_PROTOCOL.md` | Document the implemented protocol | new doc | T13 | Matches the code | P3 |
| T15 | `ADONISJS_INTEGRATION_PROMPT.md` plus Bengali report | Integration prompt for the Adonis team; Bengali summary | new docs | T14 | ✅ DONE | P3 |

## J. Recommended next task: none left in the T-plan (T16 done). Next: T13C real-hardware runs, then AdonisJS audit + integration

T03 is done: running-job registry, queued/running cancellation, supersede stops running work after commit, `DELETE /v1/jobs/{id}` (124 tests OK). Real-engine stop still needs a manual check with real models. T04 is done: independent `diarization` and `merge` stages over HTTP, reusing the engine unchanged (136 tests OK). T05 is done: centralized in-process EventHub with per-job `seq`, `epoch`, bounded ordered replay, explicit resync statuses with SQLite snapshot fallback, progress coalescing (161 tests OK). T06 is done: local BlobStore with resumable chunked artifacts, pins, quotas, TTL cleanup and recovery; `BlobStore` and `service.artifact_path`/`release_pins` are ready for T07 (186 tests OK). T07 is done: unified multiplexed `/v1/ai` socket with job/artifact commands, replay and bounded backpressure (198 tests OK). T08 is done: independent stage dispatch and retry over `/v1/ai`, orchestration owned by AdonisJS (204 tests OK). T09 is done: multiplexed live audio sessions on `/v1/ai` (213 tests OK). T10 is done: real LLM token streaming as `text_delta` events (234 tests OK). T11 is done: accurate LLM progress events (250 tests OK). T12 is done: resource-aware admission, fair scheduling, model lifecycle and graceful drain (271 tests OK). T14 is done: `AI_SOCKET_PROTOCOL.md` documents the implemented protocol with 9 recorded discrepancies (332 tests OK). T15 is done: `ADONISJS_INTEGRATION_PROMPT.md` (docs only). T16 is done: protocol fixes D1/D4/D5/D7 (340 tests OK). T13C real-model/hardware runs and T05a remain open.

## K. Fresh-session handoff

- **Repo root:** `C:\Users\mysel\Desktop\Transcription Engine`.
- **Server:** `examples/python_server/`. Python FastAPI on port 8765; auth headers `x-api-key` and `x-user-id`.
- **Run tests:** from `examples/python_server`, run `PYTHONIOENCODING=utf-8 python -m unittest discover -s tests`. The baseline is **340 OK** (after T16). On a Windows console, `PYTHONIOENCODING` is required.
- **Key code:**
  - `server/jobs/store.py` (SQLite, `submit_job`, `claim`)
  - `server/jobs/service.py` (pools, handlers by kind)
  - `server/api/app.py` (routes)
  - `server/adapters/whisper/engine.py` and `worker.py` (persistent worker, cmds: transcribe, diarize, live)
  - `server/adapters/llm/` (model, notes, worker)
- **Test fakes:** `tests/fake_engine.py` (FixtureEngine); FixtureLLM in `tests/test_llm.py` and `tests/test_server.py`.
- **Rules:**
  - Do not commit or push unless asked.
  - Never print or copy the API key in `runtime/config.json`.
  - Reply to the user in Bengali.
  - Do not run real-model benchmarks.
- **T00 (protect secrets): COMPLETED** on 2026-12-04. See section F.
- **T01 (store tests): COMPLETED** on 2026-12-04: `tests/test_store.py`, 42 tests, full suite 80 OK, no production change.
- **T02 (identity, idempotency, priority, fairness): COMPLETED** on 2026-12-04: `jobs/policy.py`, `tests/test_identity.py` (28 tests), full suite 108 OK.
- **T03 (cancellation and supersede execution): COMPLETED** on 2026-12-04: `tests/test_cancel.py` (16 tests), full suite 124 OK; real-engine stop not verified.
- **T04 (diarization and merge stages): COMPLETED** on 2026-12-04: `tests/test_stages.py` (12 tests), full suite 136 OK.
- **T05 (EventHub, seq, replay): COMPLETED** on 2026-12-04: `server/jobs/events.py`, `tests/test_events.py` (25 tests), full suite 161 OK.
- **T06 (BlobStore): COMPLETED** on 2026-12-04: `server/jobs/blobs.py`, `/v1/artifacts` routes, `tests/test_blobs.py` (25 tests), full suite 186 OK.
- **T07 (`/v1/ai` socket): COMPLETED** on 2026-12-04: `server/api/ai_socket.py`, `tests/test_ai_socket.py` (12 tests), full suite 198 OK.
- **T08 (stage dispatch and retry): COMPLETED** on 2026-12-04: `tests/test_stage_dispatch.py` (6 tests), full suite 204 OK; no Python orchestrator, by design.
- **T09 (live audio on `/v1/ai`): COMPLETED** on 2026-12-04: `tests/test_ai_live.py` (9 tests), full suite 213 OK.
- **T10 (LLM token streaming): COMPLETED** on 2026-12-04: `tests/test_ai_llm_stream.py` (21 tests), full suite 234 OK.
- **T11 (LLM progress): COMPLETED** on 2026-12-04: `tests/test_ai_llm_progress.py` (16 tests), full suite 250 OK.
- **T14 (protocol doc): COMPLETED** on 2026-12-04: `AI_SOCKET_PROTOCOL.md`, docs only, full suite 332 OK.
- **T15 (integration prompt): COMPLETED** on 2026-12-04: `ADONISJS_INTEGRATION_PROMPT.md`, docs only.
- **T16 (protocol fixes D1/D4/D5/D7): COMPLETED** on 2026-12-04: `tests/test_t16_protocol_fixes.py` (8 tests), full suite 340 OK.
- **Next:** run the AdonisJS audit (prompt §8) before any integration code. Still open: T13C (reusable cross-platform hardware benchmark harness, real Ollama/Whisper/pyannote measurements starting on the M4; T13A, T13B and T13B.1 are done); T05a concurrency stress tests remain. After each task, update the matrix in section C and the counts in section B.
