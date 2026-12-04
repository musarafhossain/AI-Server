# AI Socket Protocol: Python AI Server Integration Contract

**Audience:** AdonisJS integration engineers.
**Status:** authoritative. It describes the protocol as implemented in `examples/python_server/server/` (protocol version **1**).
**Rule:** if this document and the code disagree, the code wins, and the disagreement is a documentation bug. Known inconsistencies are listed in [§18](#18-known-inconsistencies).

Source of truth:
- `api/ai_socket.py` (socket multiplexer)
- `api/schemas.py` (validation)
- `api/app.py` (stage wiring and HTTP routes)
- `jobs/service.py`, `jobs/store.py`, `jobs/events.py`, `jobs/live.py`, `jobs/blobs.py`, `jobs/resources.py`, `jobs/policy.py`, `jobs/text_stream.py`, `jobs/llm_progress.py`
- `adapters/llm/*`
- `tools/benchmark.py`

---

## 1. Architecture and responsibility split

```
Browser ⇄ AdonisJS (auth, users, storage, orchestration, client state)
              │  one (or a few) authenticated WebSocket(s): /v1/ai
              ▼
         Python AI server (stateless worker for AI stages; single process)
              ├── Whisper ASR (final + live), diarization, merge
              └── Ollama (only LLM provider): chat, AI Notes
```

| Concern | Owner |
|---|---|
| End-user authentication, sessions, permissions | **AdonisJS** |
| Permanent storage of original audio, transcripts, notes | **AdonisJS** (S3 is deferred, out of scope) |
| Workflow orchestration (which stage runs next, retries, Retry All / Retry Notes) | **AdonisJS**. Python never starts a follow-up stage: "No stage ever starts another: AdonisJS sequences them." |
| Client-facing subscriptions and UI state | **AdonisJS** |
| Running one AI stage per job, admission, queueing, fairness, model loading | **Python** |
| Short-lived audio artifacts (upload buffer), job rows and results | **Python** (SQLite, temporary blob store with TTLs) |

Python trusts a single shared API key. The `owner` field identifies an AdonisJS tenant or user. It is an isolation key, not an authentication credential.

## 2. Endpoint, authentication, handshake, protocol version

- **Endpoint:** `WS /v1/ai` on the server's HTTP port (benchmark default `http://127.0.0.1:8000`).
- **Protocol version:** `PROTOCOL_VERSION = 1`. Every client message carries `"v": 1`; any other value gets `400 bad_request`.
- **Hello:** the first message must be a hello, sent within **10 s**, of at most **4096 bytes**:

```json
{"v":1,"id":"h1","op":"hello","api_key":"<key>"}
```

The key may instead be sent in the `X-API-Key` upgrade header. It is compared with `hmac.compare_digest`.

| Failure | Result |
|---|---|
| Malformed or oversized hello, or hello timeout | `error` 400, then close **1008** |
| Wrong key | close **1008** |
| More than `ai_max_connections` sockets (default **8**) | `error` 429, then close **1013** |

Hello ack:

```json
{"v":1,"type":"ack","id":"h1","op":"hello","protocol":1,
 "connection_id":"aic_0123456789abcdef","epoch":"a1b2c3d4e5f6",
 "limits":{"max_message_bytes":8388608,"max_inflight":32,"max_subscriptions":512,
   "max_chunk_bytes":8388608,"max_header_bytes":4096,"result_chunk_bytes":262144,
   "queue_bytes":33554432,"live_format":"s16le/16000/1","live_max_frame_bytes":65536,
   "live_buffer_frames":8,"live_max_burst_sec":2,"live_max_seconds":"<config>",
   "live_reconnect_grace_sec":30,"live_max_sessions":"<min(max_live_connections, resource_max_live_sessions or live_sessions)>","live_durable":false}}
```

Read `limits` at runtime and do not hard-code the values. `epoch` identifies this server process (12 hex characters) and changes on every restart.

**Keepalive:**
- `{"v":1,"id":"p1","op":"ping"}` → `{"type":"pong", "connection_id", "inflight", "subscriptions", "queued_bytes", ...}`.
- The server sends `{"v":1,"type":"heartbeat"}` when its outbox has been idle for 15 s.

## 3. Envelopes, correlation, identity, idempotency

**Request:** `{"v":1, "id":"<corr>", "op":"<op>", "owner":"<owner>", ...}`
- `id` matches `^[A-Za-z0-9._:-]{1,64}$`. It is the correlation key and is echoed in the reply.
- `owner` is 1–128 characters with no control characters.
- Limits:
  - The whole message is at most **8 MiB** (413 `too_large`).
  - Invalid JSON gets 400.
  - An unknown op gets 400 `"Unknown op"`.
  - More than **32** commands in flight gets 429 `busy`.

**Replies:**

```json
{"v":1,"type":"ack","id":"<corr>","op":"<op>", ...fields}
{"v":1,"type":"error","id":"<corr>","op":"<op>","error":{"code":"...","message":"...","status":409, ...extra}}
```

**Owner isolation:**
- Every job, artifact, live session and subscription is scoped by `owner`.
- Another owner's object behaves as if it did not exist (404).
- One socket may carry many owners at once ([§19.2](#192-several-owners-on-one-socket)).

**Identity (`JobIdentity`, the `identity` object on `submit`):**

| Field | Rule |
|---|---|
| `meeting_id`, `session_id`, `workflow_id`, `stage`, `idempotency_key` | optional, `^[A-Za-z0-9._:-]{1,128}$` |
| `attempt` | int 0…1 000 000, default 0. A non-zero `attempt` requires `meeting_id` **and** `stage`. |

The stored identity (meeting_id, session_id, workflow_id, stage, attempt) is echoed on events and in `sync`.

**Idempotency (`jobs/store.py`):**
- Same `owner` + `idempotency_key`: the server returns the existing job with `duplicate: true`.
  - If both requests carry a request hash and the hashes differ: **409 `idempotency_conflict`** (`job_id` = existing job).
  - If the key's job belongs to an attempt that a newer attempt has replaced: **409 `stale_attempt`** (`current_attempt`).
- `meeting_id` + `stage` scope the workflow attempts:
  - A **lower** attempt than the newest is rejected: 409 `stale_attempt`.
  - A **higher** attempt cancels the still-active older jobs. They are returned in the ack's `superseded` list and end with `reason: "superseded"`.

**Job ids** are `uuid4().hex` (validated by `^[A-Za-z0-9_-]{1,64}$`). **Artifact ids** are `art_` + 32 hex characters.

## 4. Command reference (`/v1/ai`)

Ops: `hello`, `ping`, `submit`, `status`, `resources`, `cancel`, `subscribe`, `unsubscribe`, `sync`, `result`, `artifact.create`, `artifact.status`, `artifact.commit`, `artifact.abort`, `live.start`, `live.status`, `live.stop`, `live.cancel`.
Binary-only ops: `artifact.chunk` and `live.audio` ([§6](#6-binary-framing)). No other ops exist.

### 4.1 `submit`

| Field | Req | Notes |
|---|---|---|
| `kind` | yes | `transcription` \| `diarization` \| `merge` \| `llm` \| `notes` (`live` is started only with `live.start`) |
| `params` | no | object, validated per kind (below) |
| `identity` | no | `JobIdentity` |
| `artifact_id` | transcription only | required for `transcription`, **forbidden** for every other kind |

Ack: `{"owner","job_id","status","duplicate","superseded":[...],"epoch"}`.

`params` per kind:

| Kind | Schema | Fields and defaults |
|---|---|---|
| transcription | `TranscriptionOptions` | `language` `^[a-z]{2,3}$` or `"auto"` (becomes null, so autodetect); `diarize` = true; `num_speakers` 1–32 |
| diarization | `DiarizationRequest` | `source_job_id` (completed **transcription**, required); `num_speakers` 1–32 |
| merge | `MergeRequest` | `diarization_job_id` (required); `transcription_job_id` (optional; defaults to the diarization's source, and a different value gets 409 `source_mismatch`) |
| llm | `ChatRequest` | `messages` 1–64 items, each `content` 1–16000 characters, total ≤ 16000 characters; `max_tokens` 1024 (1–4096); `temperature` 0.7 (0–2); `use_gpu` true; `context_size` 16384 (4096–32768) |
| notes | `NotesRequest` | exactly one of `transcript` (1–1 000 000 characters) or `source_job_id` (a completed **merge** job); `language` "auto"; `template` ≤ 8000; `max_tokens` 2048 (1–4096); `temperature` 0.3; `use_gpu` true; `context_size` 16384 (4096–32768) |

A validation failure gets **422 `invalid`** with `fields:[{loc,msg}]` (at most 10 entries).

### 4.2 `status`

`{job_id}` → `{"owner","job_id","snapshot"}`. The snapshot is described in [§5](#5-events-seq-epoch-replay-snapshots-resync).

### 4.3 `resources`

→ `{"resources": {...}}` ([§12](#12-resources-admission-priority-fairness-overload-draining)).

### 4.4 `cancel`

`{job_id, wait?}`. `wait` is 0–30 s, float, default **0** on the socket.

→ `{"owner","job_id","previous_status","status","cancel_requested","execution","confirmed"}` ([§11](#11-cancellation-supersede-termination-stale-results-recovery)).

### 4.5 `subscribe` / `unsubscribe`

`subscribe {job_id, after_seq?, epoch?}` → `{"owner","job_id","replay_status","epoch"}`.
- At most **512** subscriptions per socket; over that gets 429 `subscription_limit`.
- Events then arrive as `{"v":1,"type":"event","owner","job_id","event":{...}}`.
- When the stream ends, the server sends `{"type":"unsubscribed","owner","job_id","reason":"terminal"|"stream_closed"}`.

`unsubscribe {job_id}` → `{"owner","job_id","removed"}`.

### 4.6 `sync`

`{meeting_id?, workflow_id?, limit?=100 (1–200), active_only?}` → `{"owner","epoch","jobs":[...]}`.

Each job: `job_id, kind, status, queue_position, meeting_id, session_id, workflow_id, stage, attempt, created, updated, has_result, error, seq`. Job statuses are `queued`, `running`, `completed`, `failed`, `cancelled`. Active means `queued` or `running`.

### 4.7 `result` (pagination)

`{job_id, offset?=0, limit?}`. `limit` is at most 256 KiB.

→ `{"owner","job_id","offset","next_offset","total_bytes","sha256","done","data"}`.
- `data` is a slice of the ASCII-only JSON serialization of the result, so offsets are byte offsets. Concatenate the slices, check `sha256`, then parse.
- A job that is not completed gets **409 `not_completed`**.
- A result larger than 256 KiB is replaced in events and snapshots by `result_omitted:true, result_bytes`. Fetch it with `result`.

### 4.8 Artifacts and live

The artifact ops are described in [§8](#8-artifact-lifecycle) and the live ops in [§7](#7-live-audio-lifecycle).

## 5. Events: seq, epoch, replay, snapshots, resync

Wire event: `{...payload, type, job_id, seq, timestamp, identity?, compact?, epoch?}`.

**Ordering:**
- `seq` increases per job but is **not dense**: progress events are coalesced.
- Terminal types are `done` and `error`. After a terminal event, at most one `execution` event follows.

**Event types:**

| Type | When | Notes |
|---|---|---|
| `submitted` | | `{status, kind, duplicate:false}` |
| `progress` | generic | `{status:"running", stage, value}`. `value` is clamped to 0–99 and never decreases. |
| `progress` | LLM | described in [§10](#10-streaming-semantics) |
| `text_delta`, `text_reset` | LLM streaming | |
| `live.partial`, `live.final`, `live.<kind>` | live sessions | |
| `done` | success | carries `result` |
| `error` | failure or cancellation | |
| `execution` | | `{execution, confirmed}` ([§11](#11-cancellation-supersede-termination-stale-results-recovery)) |
| `resync` | replay unavailable | |

**Replay:** `subscribe` with `after_seq` and the `epoch` you last saw.

| `replay_status` | Meaning and what follows |
|---|---|
| `ok` | Missed events are replayed from history. Compacted events have their result and error restored. If the job is terminal and no terminal event was replayed, a terminal snapshot is appended. |
| `none` | No `after_seq` was given. You get the current snapshot only. |
| `expired` | Your `after_seq` is older than the retained history. You get a resync. |
| `invalid` | Your `after_seq` is ahead of the stream. You get a resync. |
| `reset` | The epoch differs (the server restarted). You get a resync. |
| `unavailable` | The stream is not retained. You get a resync. |

Resync: `{"type":"resync","job_id","reason","requested_after_seq","oldest_seq","last_seq","epoch"}` followed by a snapshot. A slow subscriber also gets a resync: its queue holds 64 messages, and overflow triggers it.

**Snapshot:** `{type: done|error|status, job_id, status, queue_position, result, error, progress, seq, epoch}`.
- A completed job has `progress = {stage:"complete", value:100}`.
- A non-terminal job with a text stream also carries `stream`, the text flushed so far.

**Limits (memory only):**

| Limit | Value |
|---|---|
| History per job | 128 events |
| Streams | 2048 |
| Stream TTL | 3600 s |
| Subscribers per stream | 16 |
| Subscriber idle limit | 300 s |
| Event size | 256 KiB (larger events are compacted) |
| Total hub memory | 64 MiB |

**History is lost on restart.** The durable truth is the job row (`status`, `sync`, `result`).

## 6. Binary framing

```
[4-byte big-endian header length N, 1..4096][N bytes UTF-8 JSON header][payload bytes]
```

**Artifact chunk:**
- Header: `{"id","owner","artifact_id","offset"}`.
- Payload: non-empty, at most 8 MiB. At most **4** chunks in flight per socket; over that gets 429 "Too many chunks in flight".
- Ack: `{"op":"artifact.chunk","owner","artifact_id","offset","received","duplicate"}`.

**Live audio:**
- Header: `{"id","owner","op":"live.audio","session_id","seq","format":"s16le/16000/1"}`.
- Ack: `{"op":"live.audio","owner","received":true,"status",...view,"seq","duplicate","accepted"}`.

Binary error correlation (T16):

- A header that can't be parsed (frame under 4 bytes, bad length, invalid JSON, not an object) gets a 400 error with `id:null` **and** `op:null`. Nothing is invented.
- A parsed header without a valid `id` gets 400 "Binary header needs a valid id" with `id:null`. Its `op` is echoed when it is `live.audio` or `artifact.chunk`, otherwise `null`.
- With a valid `id`, every later error carries that `id` and the frame's op (`live.audio` is routed before the chunk size and in-flight checks).

## 7. Live audio lifecycle

**Format:** PCM signed 16-bit little-endian, 16 kHz, mono (32 000 bytes/s).

**Flow control:**
- Frame size: at most 65 536 bytes.
- Burst: at most 2 s ahead of real time.
- Server buffer: 8 frames.

**Steps:**
1. `live.start {session_id, meeting_id?, options?}`
   - `options` is validated as `TranscriptionOptions`. `session_id` and `meeting_id` use the identifier pattern; an invalid value gets 422.
   - Returns the view plus `resumed` and `resume_from_seq`.
   - View: `{session_id, job_id, meeting_id, state, attached, format, bytes, received_seq, buffered_frames, processed_seq, durable:false}`.
   - States: `starting`, `ready`, `stopping`, `stopped`, `cancelled`, `abandoned`, `failed`, `lost`.
2. Send `live.audio` binary frames with consecutive `seq` values.
   - A duplicate `seq` is acked with `accepted:false`.
   - Subscribe to the session's `job_id` to receive `live.partial` and `live.final` events (`session_id`, `index`, `processed_seq`).
3. `live.stop {session_id, timeout?=30 (0 < t ≤ 600)}`
   - Drains the buffered audio and returns the final view plus `final_transcription:{submitted:false, source:"original_audio_artifact", next:...}`.
   - **Live output is a draft.** The final transcript must come from a separate `transcription` submit on the uploaded original audio ([§19.3](#193-live-recording--final-asr--diarization--merge--ai-notes)).
4. `live.cancel {session_id}` → `{...view, duplicate}`.
5. `live.status {session_id}` → the view.

**Reconnect:**
- A detached session stays resumable for **30 s**. Call `live.start` again with the same `session_id` and continue from `resume_from_seq`.
- After the grace period the session becomes `abandoned`.
- After a server restart, status reports `lost` with `recoverable_from:"backend_artifact"`. Live sessions are **not durable**.
- The last 256 closed sessions are remembered; an unknown session gets 404 `session_not_found`.

**Errors:**

| Status | Codes |
|---|---|
| 409 | `session_conflict`, `session_closed`, `session_detached`, `not_ready`, `session_ended`, `sequence_gap` (`expected_seq`), `duration_limit` |
| 422 | `invalid_format`, `invalid_seq` |
| 413 or 422 | `invalid_frame` |
| 429 | `rate_exceeded` (retry 0.1 s), `live_overloaded` (retry 0.1 s), `live_capacity` (retry 5 s), `busy` |
| 503 | `live_unavailable` |
| 504 | `stop_timeout` |

**Accepted vs processed audio:**
- `received_seq` and `bytes` count audio the server **accepted** into its buffer.
- `processed_seq` counts audio the ASR has actually **consumed**.
- Only processed audio is reflected in partials and finals. Accepted but unprocessed audio is lost if the process dies.

## 8. Artifact lifecycle

States: `uploading` → `committed` (or `failed`). View: `{artifact_id, status, size, sha256, received, meeting_id, pinned?}`.

1. `artifact.create {size ≥ 1, sha256 (64 hex), meeting_id?}` → `{owner, ...view}`.
   - Errors: `too_large`, `too_many_uploads` (4 per owner), `quota_exceeded`, `insufficient_storage` (507).
2. Send `artifact.chunk` frames at increasing offsets.
   - Resending an already-received range returns `duplicate:true`.
   - Errors: `invalid_offset`, `empty_chunk`, `chunk_too_large`, `beyond_size`, `chunk_conflict`, `not_uploading`, `offset_mismatch`.
3. `artifact.status` → `{owner, ...view}`. `received` tells you where to resume.
4. `artifact.commit`
   - Verifies the size and sha256. Committing an artifact that is already committed returns the view (idempotent).
   - Errors: `not_uploading` (with `status`), `incomplete`, `checksum_mismatch`.
5. `submit kind=transcription artifact_id=...`. The job's input digest is the artifact's sha256.
   - Errors when using an artifact: `not_committed`, `meeting_mismatch`.
6. `artifact.abort` → `{owner, artifact_id, status:"deleted"}`.
   - Errors: `in_use`.

**Retention:**
- Unfinished uploads expire after 3600 s; committed artifacts after 86 400 s.
- Quotas: 50 GiB global, 10 GiB per owner. Maximum blob size is 2 GiB. Disk reserve is 2 GiB.
- The artifact is a **temporary** copy. AdonisJS keeps the original audio permanently and re-uploads it when the artifact has expired.

Throttling errors (429 and 507) carry `Retry-After` / `retry_after`.

## 9. Stage contracts

Each stage is one job. AdonisJS submits the next stage only after the previous one is `completed`.

| Stage | Input | Output and rules |
|---|---|---|
| **Final ASR** (`transcription`) | committed `artifact_id` + `TranscriptionOptions` | transcript result. Default model whisper-large-v3 (live uses whisper-large-v3-turbo). |
| **Diarization** | `source_job_id` = completed transcription | Uses the source's audio and language. If the source audio has gone: 410 `source_audio_expired`. |
| **Merge** | `diarization_job_id` (+ optional `transcription_job_id`) | speaker-attributed transcript. Mismatched transcription: 409 `source_mismatch`. |
| **AI Notes** (`notes`) | `transcript` text **or** `source_job_id` = merge job | `{markdown, language, mode, contextSize, gpuLayers:null, blocks, consolidationRounds, calls, cutOff, summary, runtime:"ollama", token_budget_method:"conservative_utf8_bytes"}`. Effective context = `min(context_size, server llm_context)`. A transcript that can't be built from the source: 422 `source_unusable`. |
| **Chat** (`llm`) | `ChatRequest` | The last Ollama response object, with an assembled `message:{role:"assistant",content}` and Ollama fields such as `done_reason`. |

Source errors (each carries `source_job_id` and `recoverable`):

| Status | Code | Extra |
|---|---|---|
| 404 | `source_not_found` | |
| 409 | `source_wrong_kind` | |
| 409 | `source_not_completed` | `source_status`; `recoverable` is true while the source is queued or running |
| 409 | `meeting_mismatch` | |

LLM model: Ollama at `127.0.0.1:11434`, default `gemma3:4b`. The server never silently substitutes another model; a missing model fails with `llm_model_missing`.

## 10. Streaming semantics

**`text_delta`:** `{type:"text_delta", status:"running", offset, text, chars, truncated?}`, plus identity, seq and epoch.
- `offset` = number of Unicode **code points** streamed before this delta. Append only if `offset` equals your current length.
- One delta is at most 16 384 characters.
- Deltas are batched by `llm_stream_batch_chars` / `llm_stream_interval_ms`. The total is capped by `llm_stream_max_chars`; beyond the cap, `truncated` is set.

**`text_reset`:** `{status:"running", reason, chars:0}`. Discard the streamed text. It is emitted with `reason:"final_mismatch"` when the final result differs from the stream. **`done.result` is authoritative.**

**Stream summary** on `done` / `error` as `stream`: `{chars, truncated}`, plus `consistent` on success or `partial:true` on failure. Partial text is never a result.

**Reasoning filtering:**
- Only the final user-facing text is streamed: never prompts, intermediate NotesFlow steps or model reasoning.
- `<think>…</think>` and `<thinking>…</thinking>` are removed, case-insensitive. An unclosed block is removed to the end.

**LLM progress:**
`{type:"progress", status:"running", stage, mode, value?, chunks?, round?, groups?, calls?, overall?, metrics:{elapsed_ms, phase_elapsed_ms, generated_chars?, generated_tokens?, tokens_per_sec?, load_ms?}, attempt, fallback?}`

- **Stages:** `preparing`, `model_loading`, `analyzing_chunks`, `combining`, `generating`, `processing`, `finalizing`. A provider without progress support reports only `processing`.
- **`mode`:**
  - `determinate`: `value` is 0–100 of the current phase's units.
  - `indeterminate`: no `value`.
- **`overall`:** `{mode:"estimated", value ≤ 99, basis:"calls_planned"}`.
- **Metrics:**
  - Missing metrics are omitted, never guessed.
  - `generated_tokens` appears only if every completed call reported tokens.
  - `tokens_per_sec` comes only from Ollama's measured eval time.
  - The final summary is attached as `metrics` on `done`, after the result is persisted.
- **`attempt`:** the **provider execution attempt**; counters reset when it changes. It is not `identity.attempt` (the workflow attempt). The Ollama adapter never retries internally.
- After cancel, supersede, finish, or replacement of the registered attempt, late progress and deltas are dropped.

**Output-limit recovery:**
- Notes set `cutOff:true` when any call ended with `done_reason == "length"`. Chat exposes `done_reason`.
- Recovery is **not automatic**. AdonisJS decides whether to resubmit, for example Retry AI Notes Only with a higher `max_tokens` ([§19.5](#195-retry-ai-notes-only-from-a-finalized-transcript)).

## 11. Cancellation, supersede, termination, stale results, recovery

**Logical cancellation vs confirmed termination:**
- `cancel` marks the job `cancelled` immediately: the error event has reason `cancelled`, and the job's status is final. The engine may still be running.
- `execution` is one of `not_started`, `running`, `stopping`, `stopped`, `unconfirmed`, `finished`. `confirmed` is true for `not_started`, `stopped` and `finished`.
- `cancel` with `wait > 0` waits up to `min(wait, 30)` s for confirmation. The later `execution` event reports the outcome.
- If termination stays `unconfirmed`, the job's memory reservation is **held** until the provider confirms it stopped.
- A job cancelled between claim and start is never launched (`stopped`).

**Supersede:** a higher `identity.attempt` for the same `meeting_id` + `stage` cancels the older active jobs. Their terminal event carries `{reason:"superseded", superseded_by}`.

**Stale-result protection:** results are written only to an **active** row. A result that finishes after a cancel or supersede is discarded, and so is its progress.

**Failures:**
- `job_timeout`: failed with "Processing failed; consult server logs with job ID".
- Stage input or LLM errors: failed with `"<code>: <message>"`.
- A client disconnect during legacy streaming: cancelled with "Client disconnected".

**Durable vs memory-only state:**

| Durable (SQLite / disk, survives restart) | Memory only (lost on restart) |
|---|---|
| Job rows: status, identity, result, error | Event history, seq replay, subscriptions |
| Committed artifacts (until TTL) | Live sessions and their buffered audio (`durable:false`) |
| Idempotency keys and attempts | Text stream buffers, progress state, resource reservations |

**Restart recovery:**
- At startup, `store.recover()` requeues rows left `running`, then the blob store recovers.
- The epoch changes, so clients get `replay_status:"reset"` and resync from the snapshot.
- Only one server process may run (file lock `server.lock`).

## 12. Resources: admission, priority, fairness, overload, draining

**Admission (`check_submit`):**

| Reason | Status | `retry_after` | Extras |
|---|---|---|---|
| `draining` | 503 | 30 | |
| `queue_full` | 429 | 10 | `queued`, `limit` (`resource_max_queued` = 1000) |
| `live_capacity` | 429 | 5 | `limit` (live only) |

Overload body: `{"error":"overloaded", "reason":<code>, "message", "retry_after", ...extra}`. A full disk reserve gets 507.

**Memory pressure** (high 0.90 / low 0.80) never rejects a submit. It **defers** queued jobs (counted in `deferred`). Live work is limited only by the memory budget and the global live limit.

**Priority** is set by the server; clients cannot change it:

| Kind | Priority |
|---|---|
| live | 10 |
| transcription | 20 |
| diarization | 30 |
| merge | 35 |
| llm | 40 |
| notes | 45 |
| anything else | 50 |

Fairness is round-robin by `owner`.

**`resources` snapshot keys:**
- `admission`: `draining` \| `pressure` \| `open` \| `disabled`
- `memory`: `budget_mb`, `budget_source`, `reserve_mb`, `committed_mb`, `free_mb`, `unified`
- `host`, `accelerator` (`pool_mode`), `vram`
- `reservations` per kind: `jobs`, `reserved_mb`
- `live`: `active`, `limit`
- `deferred`

**Draining** (shutdown):
- Admission becomes `draining`.
- Non-live jobs get up to the drain timeout (30 s).
- Live sessions become `lost`.
- `/healthz` → `{"status":"ok"|"draining","accepting":bool}`.

## 13. Error codes and retry guidance

Generic codes by status:

| Status | Code |
|---|---|
| 400 | `bad_request` |
| 401 | `unauthorized` |
| 403 | `forbidden` |
| 404 | `not_found` |
| 409 | `conflict` |
| 413 | `too_large` |
| 422 | `invalid` |
| 410 | `gone` |
| 429 | `busy` |
| 500 | `internal` (an unhandled error) |
| 503 | `unavailable` |
| 504 | `timeout` |
| 507 | `storage_full` |

A specific `error` key in the server detail **overrides** the generic code, and its other keys become extras.

| Code(s) | Retry? |
|---|---|
| `busy`, `subscription_limit`, `too_many_uploads`, `queue_full`, `live_capacity`, `rate_exceeded`, `live_overloaded` | Yes, after `retry_after` (or with backoff) |
| `draining`, `unavailable`, `live_unavailable` | Yes, after `retry_after`, or on another instance after a restart |
| `storage_full`, `insufficient_storage`, `quota_exceeded` | Later, once space frees up (`Retry-After`) |
| `not_completed`, `source_not_completed` (`recoverable:true`) | Yes, once the source completes (subscribe first) |
| `sequence_gap` | Resend from `expected_seq` |
| `incomplete`, `offset_mismatch` | Read `artifact.status.received` and resume |
| `stop_timeout` (504) | Poll `live.status` or retry `live.stop` |
| `stale_attempt`, `idempotency_conflict`, `session_conflict`, `source_mismatch`, `meeting_mismatch`, `checksum_mismatch`, `chunk_conflict`, `invalid`, `bad_request` | No. Fix the request. |
| `source_audio_expired` (410), `session_not_found`, `not_found` | No. Re-upload, or restart the workflow. |
| `llm_unavailable`, `llm_timeout`, `llm_interrupted`, `llm_malformed_stream`, `llm_provider_error` (in the job error) | Resubmit with a new attempt |
| `llm_model_missing`, `llm_config_obsolete` | No. An operator must fix the config. |
| `internal` | Report it with the job id |

## 14. Security, isolation, limits, deployment

- Bind to localhost or a private network. Only AdonisJS should reach the port.
- The API key lives in `runtime/config.json` and must never be logged. The benchmark never prints it.
- `owner` provides isolation, not authentication. AdonisJS must set it from its own authenticated user or tenant, never from browser input.
- Size limits: hello 4 KiB, message 8 MiB, chunk 8 MiB, binary header 4 KiB, live frame 64 KiB, outbox 32 MiB.
  - The control lane is served before the bulk lane, and bulk data may use half of the outbox.
  - Going past 2× the outbox limit closes the socket with 1013. The send timeout is 30 s.
- Deployment rules:
  - Run a single process; the file lock enforces this.
  - Ollama runs as a separate local service.

## 15. Legacy API compatibility

The HTTP routes are still served and map to the same job store.

**Status:**
- `GET /healthz`, `GET /v1/status`, `GET /v1/models`

**Submissions** (each returns 202 with `status_url` and `events_url`):
- `POST /v1/transcriptions`: raw body. Options and identity go in the query; the `Idempotency-Key` header must equal the query value, or 422.
- `POST /v1/llm/chat`, `POST /v1/llm/notes`, `POST /v1/diarizations`, `POST /v1/merges`

**Artifacts:**
- `POST /v1/artifacts` (201)
- `PUT /v1/artifacts/{id}/chunks?offset=`
- `GET /v1/artifacts/{id}`
- `POST /v1/artifacts/{id}/commit`
- `DELETE /v1/artifacts/{id}` (204)
- `POST /v1/artifacts/{id}/transcriptions` (202)

**Jobs:**
- `GET /v1/jobs/{id}`
- `DELETE /v1/jobs/{id}?wait=2.0` (note: the default wait **differs** from the socket's 0)

**WebSockets:**
- `WS /v1/jobs/{id}/events`: headers `x-api-key` and `x-user-id`; query `after_seq` and `epoch`.
- `WS /v1/live`: also accepts `{type:"ping"}` (answered with `{type:"pong"}`) and `{type:"end"}`. Over capacity it sends `{type:"retry"}` and closes with 1013.

New integrations should use `/v1/ai` only.

## 16. Cross-platform support and verification status

| Platform | Status |
|---|---|
| Windows | Unit suite run in this task (see IMPLEMENTATION_PROGRESS.md T14). Real-model benchmarks need `--enable-real` and were **not** run here. |
| macOS (Apple Silicon, MLX) | Packaging fixes are in git history (mlx.metallib bundling, nltk punkt_tab, freeze_support). CI covers CTranslate2 models. **No physical verification was done in T14.** |
| Linux | No platform-specific code paths beyond config. **Not physically verified in T14.** |

Unified-memory hosts report `memory.unified:true`. VRAM metrics appear only where the host can measure them.

## 17. Benchmark harness

`examples/python_server/tools/benchmark.py`

Modes: `hardware`, `model`, `live`, `batch`, `mixed`, `stress`, `recovery`.
- Only `hardware` runs real work by default. Every other mode prints a **DRY RUN** plan unless `--enable-real` (or `WX_BENCHMARK_REAL=1`) is set.

```
python tools/benchmark.py --mode hardware
python tools/benchmark.py --mode batch --fixture audio.wav --levels 1,2 --enable-real
python tools/benchmark.py --mode live --fixture audio.wav --live-seconds 30 --enable-real
python tools/benchmark.py --mode mixed --fixture audio.wav --diarize --llm --enable-real
```

**Flags:**
- Connection:
  - `--endpoint` (default `http://127.0.0.1:8000`, env `WX_BENCHMARK_ENDPOINT`)
  - `--api-key-env` (default `WX_API_KEY`), `--api-key-file`
- Workload:
  - `--fixture`, `--language`, `--models`, `--device`
  - `--levels` (default `1,2`), `--warmup` (1), `--repetitions` (1)
  - `--live-seconds` (30), `--diarize`, `--llm`, `--llm-prompt`, `--llm-model`, `--ollama-url`, `--recovery-delay` (2.0)
- Timing: `--timeout` (600), `--poll-interval` (0.5), `--sample-interval` (1.0)
- Pass/fail gates: `--max-error-rate`, `--max-rejection-rate`, `--max-p95-ms`, `--max-memory-pressure`

**Limitations:**
- The benchmark drives the legacy HTTP surface, not the `/v1/ai` socket.
- The results reflect the measuring host only.
- No real-model numbers were produced in T14.

## 18. Known inconsistencies

These were recorded in T14. Items 1, 4, 5 and 7 were fixed in T16; the rest are unchanged.

1. **Fixed in T16.** Binary header errors no longer default to `op:"artifact.chunk"`: unparseable headers get `id:null, op:null`; an invalid id keeps the recoverable op (see [§6](#6-binary-framing)).
2. The EventHub supports scoped subscriptions (per owner or meeting), but `/v1/ai` exposes only per-job `subscribe`. Use `sync` to discover jobs.
3. The `cancel` `wait` default is 0 on the socket but 2.0 on `DELETE /v1/jobs/{id}`.
4. **Fixed in T16.** 410 `gone`, 500 `internal` and 504 `timeout` are in the status→code table. Explicit codes (`source_audio_expired`, `stop_timeout`) still take precedence.
5. **Fixed in T16.** `limits.live_max_sessions` reports the effective limit: `min(max_live_connections, resource_max_live_sessions or live_sessions)`.
6. The `superseded` / `reason` extras appear only on terminal (`done` / `error`) published states.
7. **Fixed in T16 (docstring).** `Overloaded` codes are `queue_full | draining | live_capacity`; memory pressure only defers jobs.
8. Progress carries a provider `attempt`, but the Ollama adapter never retries, so in practice `text_reset` appears only with `final_mismatch`.
9. Output-limit recovery is not automatic. `cutOff` and `done_reason` are only reported.

## 19. End-to-end examples

`→` = client to server, `←` = server to client. Field values are illustrative. `B[...]` marks a binary frame: `B[header JSON | payload]`.

### 19.1 Connect and authenticate

```
→ {"v":1,"id":"h1","op":"hello","api_key":"<key>"}
← {"v":1,"type":"ack","id":"h1","op":"hello","protocol":1,"connection_id":"aic_9f2c...","epoch":"5d1e0a9b33c2","limits":{...}}
```

### 19.2 Several owners on one socket

```
→ {"v":1,"id":"a1","op":"sync","owner":"user_17","active_only":true}
→ {"v":1,"id":"b1","op":"sync","owner":"user_42","active_only":true}
← {"v":1,"type":"ack","id":"b1","op":"sync","owner":"user_42","epoch":"5d1e0a9b33c2","jobs":[]}
← {"v":1,"type":"ack","id":"a1","op":"sync","owner":"user_17","epoch":"5d1e0a9b33c2","jobs":[{"job_id":"3fa8...","kind":"notes","status":"running",...}]}
→ {"v":1,"id":"b2","op":"status","owner":"user_42","job_id":"3fa8..."}
← {"v":1,"type":"error","id":"b2","op":"status","error":{"code":"not_found","message":"...","status":404}}
```

Replies may arrive out of order. Correlate them by `id`.

### 19.3 Live recording → final ASR → diarization → merge → AI Notes

```
→ {"v":1,"id":"l1","op":"live.start","owner":"u1","session_id":"live-m7-1","meeting_id":"m7","options":{"language":"en"}}
← {"type":"ack","id":"l1","op":"live.start","session_id":"live-m7-1","job_id":"c01d...","state":"ready","resumed":false,"resume_from_seq":0,"durable":false,...}
→ {"v":1,"id":"s1","op":"subscribe","owner":"u1","job_id":"c01d..."}
→ B[{"id":"f1","owner":"u1","op":"live.audio","session_id":"live-m7-1","seq":1,"format":"s16le/16000/1"} | 32000 bytes PCM]
← {"type":"ack","id":"f1","op":"live.audio","received":true,"seq":1,"duplicate":false,"accepted":true,...}
← {"type":"event","owner":"u1","job_id":"c01d...","event":{"type":"live.partial","session_id":"live-m7-1","index":0,"processed_seq":1,"seq":4,...}}
→ {"v":1,"id":"l2","op":"live.stop","owner":"u1","session_id":"live-m7-1","timeout":30}
← {"type":"ack","id":"l2","op":"live.stop","state":"stopped","final_transcription":{"submitted":false,"source":"original_audio_artifact","next":"..."},...}
```

AdonisJS now uploads its stored original recording ([§19.8](#198-interrupted-upload-resumed) shows chunking), then runs each stage in turn:

```
→ {"v":1,"id":"t1","op":"submit","owner":"u1","kind":"transcription","artifact_id":"art_<32hex>",
   "params":{"language":"en","diarize":true},
   "identity":{"meeting_id":"m7","stage":"transcription","attempt":1,"idempotency_key":"m7-tx-1"}}
← {"type":"ack","id":"t1","op":"submit","owner":"u1","job_id":"tx01...","status":"queued","duplicate":false,"superseded":[],"epoch":"..."}
   ... subscribe → progress … done
→ {"v":1,"id":"d1","op":"submit","owner":"u1","kind":"diarization","params":{"source_job_id":"tx01..."},
   "identity":{"meeting_id":"m7","stage":"diarization","attempt":1}}
   ... done
→ {"v":1,"id":"g1","op":"submit","owner":"u1","kind":"merge","params":{"diarization_job_id":"di01..."},
   "identity":{"meeting_id":"m7","stage":"merge","attempt":1}}
   ... done
→ {"v":1,"id":"n1","op":"submit","owner":"u1","kind":"notes","params":{"source_job_id":"mg01..."},
   "identity":{"meeting_id":"m7","stage":"notes","attempt":1}}
← event {"type":"progress","stage":"analyzing_chunks","mode":"determinate","value":50,"metrics":{"elapsed_ms":4200,"phase_elapsed_ms":1900},"attempt":1}
← event {"type":"text_delta","offset":0,"text":"## Summary\n","chars":11,"status":"running"}
← event {"type":"done","result":{"markdown":"## Summary\n...","cutOff":false,"runtime":"ollama",...},"stream":{"chars":1834,"truncated":false,"consistent":true},"metrics":{...}}
```

### 19.4 Retry All from the stored original audio

The workflow attempt goes up by one. If the artifact has expired, AdonisJS re-uploads its permanent copy first.

```
→ {"v":1,"id":"t2","op":"submit","owner":"u1","kind":"transcription","artifact_id":"art_<32hex>",
   "params":{"language":"en"},"identity":{"meeting_id":"m7","stage":"transcription","attempt":2,"idempotency_key":"m7-tx-2"}}
← ack {"job_id":"tx02...","status":"queued","duplicate":false,"superseded":["tx01..."]}
```

`superseded` is non-empty only if attempt 1 was still active. Then submit diarization, merge and notes with `attempt:2`. A late submit with `attempt:1` gets `409 stale_attempt` (`current_attempt:2`).

### 19.5 Retry AI Notes Only from a finalized transcript

```
→ {"v":1,"id":"n2","op":"submit","owner":"u1","kind":"notes",
   "params":{"source_job_id":"mg01...","max_tokens":4096},
   "identity":{"meeting_id":"m7","stage":"notes","attempt":2}}
```

Alternatively, AdonisJS sends `"transcript":"<finalized text>"` in place of `source_job_id`, for example when the Python job row is gone.

### 19.6 Reconnect and replay

```
(socket drops; last event seen for job tx02 was seq 41, epoch 5d1e0a9b33c2)
→ hello …
→ {"v":1,"id":"r1","op":"subscribe","owner":"u1","job_id":"tx02...","after_seq":41,"epoch":"5d1e0a9b33c2"}
← ack {"replay_status":"ok","epoch":"5d1e0a9b33c2"}
← event {...seq 44...} ← event {...seq 47, "type":"done"...}
← {"type":"unsubscribed","owner":"u1","job_id":"tx02...","reason":"terminal"}
```

### 19.7 Snapshot recovery after history expiry or restart

```
→ {"v":1,"id":"r2","op":"subscribe","owner":"u1","job_id":"tx02...","after_seq":3,"epoch":"5d1e0a9b33c2"}
← ack {"replay_status":"expired","epoch":"5d1e0a9b33c2"}     (or "reset" with a new epoch after a restart)
← event {"type":"resync","reason":"expired","requested_after_seq":3,"oldest_seq":120,"last_seq":247,"epoch":"..."}
← event {"type":"status","status":"running","queue_position":0,"progress":{...},"seq":247,"epoch":"..."}
```

Replace your local state with the snapshot and continue from its `seq`.

### 19.8 Interrupted upload resumed

```
→ {"v":1,"id":"u1","op":"artifact.create","owner":"u1","size":20971520,"sha256":"<64hex>","meeting_id":"m7"}
← ack {"artifact_id":"art_<32hex>","status":"uploading","received":0,...}
→ B[{"id":"c1","owner":"u1","artifact_id":"art_…","offset":0} | 8 MiB]
← ack {"op":"artifact.chunk","offset":0,"received":8388608,"duplicate":false}
(connection lost)
→ hello …
→ {"v":1,"id":"u2","op":"artifact.status","owner":"u1","artifact_id":"art_…"}
← ack {"status":"uploading","received":8388608,...}
→ B[{"id":"c2","owner":"u1","artifact_id":"art_…","offset":8388608} | 8 MiB]
→ B[{"id":"c3","owner":"u1","artifact_id":"art_…","offset":16777216} | 4 MiB]
→ {"v":1,"id":"u3","op":"artifact.commit","owner":"u1","artifact_id":"art_…"}
← ack {"status":"committed","size":20971520,"sha256":"<64hex>",...}
```

### 19.9 Cancellation, supersede, overload

```
→ {"v":1,"id":"x1","op":"cancel","owner":"u1","job_id":"n2...","wait":5}
← ack {"previous_status":"running","status":"cancelled","cancel_requested":true,"execution":"stopped","confirmed":true}
   (with wait 0 you may get "execution":"stopping","confirmed":false, followed later by event {"type":"execution","execution":"stopped","confirmed":true})

supersede: older job's terminal event → {"type":"error","status":"cancelled","reason":"superseded","superseded_by":"tx02..."}

overload:
← {"type":"error","id":"t9","op":"submit","error":{"code":"overloaded","reason":"queue_full","message":"...","retry_after":10,"queued":1000,"limit":1000,"status":429}}
```

Wait `retry_after` seconds, then resend with the **same** `idempotency_key`.

### 19.10 Paginated result retrieval

```
→ {"v":1,"id":"q1","op":"result","owner":"u1","job_id":"tx02...","offset":0,"limit":262144}
← ack {"offset":0,"next_offset":262144,"total_bytes":610001,"sha256":"<64hex>","done":false,"data":"{\"segments\":[..."}
→ {"v":1,"id":"q2","op":"result","owner":"u1","job_id":"tx02...","offset":262144,"limit":262144}
→ {"v":1,"id":"q3","op":"result","owner":"u1","job_id":"tx02...","offset":524288,"limit":262144}
← ack {...,"next_offset":610001,"done":true}
```

Concatenate the `data` slices, verify `sha256`, then `JSON.parse`.

## 20. Distinctions summary

- **Durable vs memory-only:** see the table in [§11](#11-cancellation-supersede-termination-stale-results-recovery). Rebuild client state from `sync`, `status` and `result`, never from replay alone.
- **Accepted vs processed audio:** `received_seq` and `bytes` vs `processed_seq` ([§7](#7-live-audio-lifecycle)).
- **Logical cancellation vs confirmed termination:** `status:"cancelled"` vs `execution` + `confirmed` ([§11](#11-cancellation-supersede-termination-stale-results-recovery)).
- **Provider execution attempt vs workflow attempt:** `progress.attempt` vs `identity.attempt` ([§10](#10-streaming-semantics), [§3](#3-envelopes-correlation-identity-idempotency)).
