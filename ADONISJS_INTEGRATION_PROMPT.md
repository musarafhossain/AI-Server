# AdonisJS Integration Prompt: Python AI Server

**Audience:** the engineer or coding agent who will integrate the Python AI server (`examples/python_server/`) into the existing AdonisJS backend.
**Status:** requirements and handoff (T15). This is not an implementation. The Python side is described as built. The AdonisJS side is described **only as requirements**, because nobody has inspected its repository yet.
**Wire contract:** [`AI_SOCKET_PROTOCOL.md`](AI_SOCKET_PROTOCOL.md) (protocol v1) is authoritative. If this prompt and that document disagree, the protocol document wins. If the protocol document and the code disagree, the code wins.

> **Read this first: ground rules for the integrator**
> 1. **Audit before designing.** Complete [§8](#8-existing-backend-audit-requirements-read-only) before writing any code. Reuse the backend's existing auth, models, queue, storage, WebSocket and service structure.
> 2. **Assume nothing.** This prompt does not prescribe an ORM, queue library, table layout, route names or a frontend contract. Where it says "persist X", map X onto whatever the backend already has, or extend it in that backend's own style.
> 3. **Preserve existing client and API contracts.** Any change visible to the frontend needs explicit sign-off.
> 4. **No new infrastructure.** No S3 (deferred), no shared filesystem, no distributed broker beyond what the backend already uses, and no new AI engines.
> 5. **Do not change Python runtime behavior** as part of the integration. Python changes go through the separate fixes list in [§11](#11-recommended-python-side-fixes-not-implemented).

---

## 1. Integration architecture

```
Browser ⇄ AdonisJS ──(client WebSocket / HTTP; existing contracts)
              │
              │  persistent multiplexed WS: /v1/ai (protocol v1), one per AdonisJS-instance ↔ Python-worker pair
              ▼
         Python AI server (single process per host; file lock server.lock)
              ├── buffering / VAD / resampling / chunking, live + final ASR (Whisper)
              ├── diarization, merge
              └── Ollama (local, 127.0.0.1:11434): AI Notes, chat
```

| AdonisJS owns | Python owns |
|---|---|
| End-user authentication and authorization | Audio buffering, VAD, resampling, chunking |
| Subscriptions, entitlements, usage accounting | Live (draft) ASR and final ASR |
| Meeting lifecycle and state | Diarization and transcript/speaker merge |
| **Permanent** storage of the original recording | Ollama AI Notes and chat (the only LLM provider) |
| Durable workflow orchestration (which stage runs next) | Inference scheduling: admission, priority, owner fairness |
| Job and attempt tracking (the system of record) | Model lifecycle (loading, memory reservations) |
| Retry, cancel and recovery **decisions** | Temporary artifacts, job rows and results (SQLite, TTLs) |
| The client-facing WebSocket and UI state | Per-job event stream (memory-only replay) |
| Persistent transcripts, notes and status | |

Hard rules from the Python side:
- **Python never starts a follow-up stage** (`AI_SOCKET_PROTOCOL.md` §1, §9). Each stage is one job, and AdonisJS submits the next stage only after the previous one is `completed`.
- Python trusts a **single shared API key**. `owner` is an isolation key, not a credential (§1, §14). AdonisJS must derive `owner` from its own authenticated user or tenant, **never** from browser input.
- Python's job rows and artifacts are **temporary working state**. AdonisJS's database is the durable record.

## 2. Persistent AI gateway

Build one gateway component in AdonisJS (its placement depends on the audit) that owns the `/v1/ai` socket(s).

### 2.1 Topology
- Use **one persistent socket per AdonisJS-instance ↔ Python-worker pair**, multiplexing every user, meeting, live session, upload and job. Never open one socket per user, per meeting or per stage.
- Python caps sockets at `ai_max_connections` (default **8**). Going over gets `error 429` and close **1013** (§2). Budget for this across all AdonisJS instances.
- A pair may use 2 sockets (for example, one for control and one for bulk upload) only if measurement shows head-of-line blocking. The server already serves the control lane ahead of bulk (§14).

### 2.2 Authentication and owner isolation
- First message is `hello` with the API key, within 10 s and at most 4 KiB, or send the `X-API-Key` upgrade header (§2). Load the key from the backend's existing secret or config mechanism. **Never log it.**
- Read the `limits` object from the hello ack at runtime. Do not hard-code values (§2).
- Record the ack's `epoch` (it changes on every Python restart) and `connection_id`.
- Put `owner` on every request. Use a stable, opaque tenant/user id of 1–128 characters with no control characters. Another owner's object returns 404 (§3). Choose the owner granularity (user vs organization) during the audit, document it, and never change it for an existing meeting.

### 2.3 Correlation and command timeouts
- Every request carries a unique `id` matching `^[A-Za-z0-9._:-]{1,64}$`. Keep a pending map `id → {resolve, reject, timer}`. Replies may arrive **out of order** (§19.2).
- At most **32** commands in flight per socket (`max_inflight`); over that gets 429 `busy`. Gate sends with a local semaphore sized from `limits.max_inflight`.
- Put a client-side timeout on every command. Suggested defaults: 15 s for control ops; `live.stop` = its `timeout` + margin; `cancel` = `wait` + margin. On timeout, **do not assume failure**. Reconcile through `status` / `sync` (writes may have been applied).
- On socket loss, reject every pending command with a retryable "disconnected" error. Callers then reconcile idempotently (§3.2).

### 2.4 Binary framing (audio and artifacts)
- Frame layout: `[4-byte big-endian header length N (1..4096)][N bytes UTF-8 JSON header][payload]` (§6).
- `artifact.chunk` header `{id, owner, artifact_id, offset}`, payload at most `limits.max_chunk_bytes` (8 MiB). At most **4 chunks in flight** per socket.
- `live.audio` header `{id, owner, op:"live.audio", session_id, seq, format:"s16le/16000/1"}`, frame at most `limits.live_max_frame_bytes` (64 KiB).
- Binary header errors (fixed in T16, D1): unparseable header → `id:null, op:null`; invalid id → `id:null` with the recoverable op; valid id → errors carry that `id` and op.

### 2.5 Reconnect, backoff, replay, snapshot recovery
- Reconnect with exponential backoff plus jitter (for example 0.5 s → 30 s cap). Honor close 1013 / 429 `retry_after`.
- After reconnecting: `hello` → compare `epoch`.
  - **Same epoch:** re-`subscribe` every tracked active job with `after_seq` = last seen `seq` and the old `epoch` (§5, §19.6).
  - **New epoch (Python restarted):** replay returns `reset`. Treat the snapshot as truth (§19.7). Live sessions are `lost` ([§4.5](#45-recovery-when-live-memory-only-state-is-lost)).
- Also run `sync {meeting_id?, active_only}` per owner to discover jobs whose acks were lost (§4.6).
- On `resync` (reasons `expired`, `invalid`, `reset`, `unavailable`, or slow-subscriber overflow): **replace** local job state with the following snapshot and continue from its `seq` (§5).
- `seq` is per-job, increasing, and **not dense**. Never treat a gap as loss. Detect loss only by `resync`.
- Rebuild state from `sync` / `status` / `result`, **never from replay alone** (§20). Event history is memory-only.

### 2.6 Backpressure and bounded buffers
- Server limits: message 8 MiB, outbox 32 MiB, subscriptions 512 per socket, subscriber queue 64 messages (overflow → resync), live buffer 8 frames, burst ≤ 2 s ahead of real time (§2, §5, §7, §14).
- The gateway must keep **bounded** queues: a per-socket send queue, per-live-session audio queue and per-upload chunk window. When a bound is reached, either apply backpressure upstream (pause reading from the client socket or the storage stream) or fail the operation explicitly. **Never grow memory without limit and never drop audio silently.**
- Retryable live codes: `rate_exceeded` / `live_overloaded` (retry 0.1 s), `live_capacity` (5 s), `busy` (§7).
- Unsubscribe from jobs the backend no longer needs, to stay under 512.

### 2.7 Session affinity
- Python is single-process with local state (artifacts, live sessions, event hub). **Every operation for a meeting/workflow must go to the same Python worker** that holds its artifact or live session.
- Persist the chosen worker id with the job/attempt record. If that worker is gone, start a new attempt on another worker: re-upload from the permanent recording, then resubmit.
- On the AdonisJS side, route each live session's client audio to the instance that owns its gateway socket (or forward it internally). How depends on the existing deployment, so decide during the audit.

### 2.8 Graceful shutdown
- **AdonisJS shutting down:** stop accepting new work, let in-flight commands settle (bounded), close sockets cleanly. Do **not** cancel Python jobs just because AdonisJS restarts. Recover them after restart via `sync`.
- **Python draining:** admission becomes `draining` (503, `retry_after` 30). Non-live jobs get ≤ 30 s, live sessions become `lost`, and `/healthz` reports `{"status":"draining","accepting":false}` (§12). The gateway stops routing new work to a draining worker.

## 3. Durable workflow (AdonisJS-orchestrated)

Pipeline: **live → stop & flush → final ASR → diarization → merge → AI Notes → persistent completion.**

### 3.1 State model (requirement, not a schema)
Persist at least the following, mapped onto existing tables/models after the audit:
- **Workflow** per meeting: current `attempt`, overall state, `cutOff` flag, final transcript/notes references.
- **Stage execution** per (meeting, attempt, stage): `python_job_id`, worker id, Python `epoch` at submit, `idempotency_key`, request hash or params, status, last `seq`, error code/message, timestamps.
- Allowed overall states: `recording → finalizing_live → uploading → transcribing → diarizing → merging → generating_notes → completed`. Also `failed(stage, code)` and `cancelled`. Each stage moves `pending → submitted → running → completed | failed | cancelled`.
- Transitions are **compare-and-set** on (workflow id, attempt, expected state). A transition that loses the race is a no-op.

### 3.2 Idempotency and attempt identity
Every `submit` carries `identity` (§3):
- `meeting_id`, `stage` and `attempt` are **required for workflow stages** (a non-zero attempt requires `meeting_id` and `stage`).
- `workflow_id`, `session_id` optional; `idempotency_key` deterministic, e.g. `${meetingId}-${stage}-${attempt}`.
- Same key → existing job with `duplicate:true`. Safe to resend after timeouts, reconnects and overload (§19.9).
- Different params under the same key → **409 `idempotency_conflict`**. This is a backend bug; do not retry.
- Lower attempt → **409 `stale_attempt`** (`current_attempt`). Higher attempt → supersedes older active jobs (ack `superseded:[...]`).
- Write the stage record (with its key) **before** sending `submit`, so a crash between the two is recovered by resending the same key.

### 3.3 Dependency validation
- Submit the next stage only when the previous stage is `completed` **in AdonisJS's own record** for the same attempt.
- Python validates as well: `source_not_found` (404), `source_wrong_kind` / `source_not_completed` / `meeting_mismatch` / `source_mismatch` (409), `source_audio_expired` (410), `source_unusable` (422) (§9). These are guards, not orchestration.
- Stage inputs: transcription `artifact_id` + options; diarization `source_job_id` = transcription job; merge `diarization_job_id` (+ optional `transcription_job_id`); notes `source_job_id` = merge job **or** `transcript` text (≤ 1 000 000 chars) (§4.1).

### 3.4 Stale-result protection (both sides)
- Python writes results only to active rows and drops late progress (§11).
- AdonisJS must also **ignore any event or result whose `identity.attempt` ≠ the workflow's current attempt**, or whose job id ≠ the stage record's `python_job_id`. Apply that check inside the same transaction as the write.

### 3.5 Transactional persistence
- On `done`: fetch the full result (via `result` pagination when `result_omitted:true`; verify `sha256`). In **one transaction**, check attempt and state, store the stage output, and advance the state. Only then submit the next stage.
- Python results are temporary, so copy them into AdonisJS storage as soon as they complete.
- "Completed" for the workflow means the final transcript and notes are **persisted in AdonisJS**, not merely `done` on Python.

### 3.6 Restart recovery
After an AdonisJS restart, for every non-terminal workflow:
1. Load the stage records. Reconnect the gateway.
2. `sync` / `status` each stored `python_job_id` (on its stored worker).
3. Python job completed → persist its result (idempotent) and advance. Running or queued → re-subscribe. Missing (404), or the worker was replaced → resubmit using the same idempotency key, or as a new attempt if inputs must be re-uploaded.
4. A stage `submitted` locally but unknown to Python → resend with the **same** idempotency key.

Python's own restart behavior: `store.recover()` requeues rows left `running`. The epoch changes. Live sessions report `lost` (§11).

## 4. Retry and cancellation

### 4.1 Retry All
- Bump the workflow attempt (N+1). Run from the **stored original recording**: if the artifact has expired or is gone, re-upload it, then run transcription → diarization → merge → notes, all with `attempt:N+1` (§19.4).
- **Do not repeat live transcription.** Live output is a draft only.
- Older active jobs are superseded automatically. Late attempt-N submits get `stale_attempt`.

### 4.2 Retry AI Notes Only
- Bump only the notes stage's attempt. Submit `notes` with `source_job_id` = the completed merge job, or with `transcript` = the **finalized speaker-aware transcript persisted in AdonisJS** (preferred when the Python row may have expired) (§19.5).
- Transcript retention on the Python side is not guaranteed. The AdonisJS copy is the source.
- Use this path for `cutOff:true` recovery (for example with a higher `max_tokens`, ≤ 4096). Recovery is a **user or policy decision**, never automatic.

### 4.3 Cancel and supersede
- `cancel {job_id, wait}`: socket default `wait` = **0** (§4.4, D3). The status becomes `cancelled` immediately (**logical**). `execution` / `confirmed` report **termination**.
- Show "cancelled" to the user on logical cancel. For resource accounting and for "safe to start heavy work again", wait for `confirmed:true` or the later `execution` event. If termination stays `unconfirmed`, Python keeps holding the memory reservation (§11).
- Supersede: the terminal event carries `reason:"superseded"`, `superseded_by` (only on terminal states, D6). AdonisJS already knows the new attempt, so treat it as expected and do not mark the workflow failed.
- Cancel a meeting by cancelling its active stage job and marking the workflow `cancelled` in the same transaction. Ignore later events (§3.4).

### 4.4 Retryable vs permanent errors (from §13)
| Class | Codes | Backend action |
|---|---|---|
| Transient capacity | `busy`, `queue_full`, `live_capacity`, `rate_exceeded`, `live_overloaded`, `subscription_limit`, `too_many_uploads` | Retry the same request after `retry_after` with backoff (same idempotency key) |
| Availability | `draining`, `unavailable`, `live_unavailable` | Retry later or on another worker |
| Storage | `storage_full`, `insufficient_storage`, `quota_exceeded` (507/429) | Defer, alert operators, retry later |
| Dependency not ready | `not_completed`, `source_not_completed` (`recoverable:true`) | Subscribe to the source, then retry |
| Resume | `sequence_gap` (`expected_seq`), `incomplete`, `offset_mismatch` | Resume from the reported position |
| Inputs gone | `source_audio_expired` (410), `not_found`, `session_not_found` | Re-upload from the permanent recording; new attempt |
| LLM runtime (in the job error) | `llm_unavailable`, `llm_timeout`, `llm_interrupted`, `llm_malformed_stream`, `llm_provider_error` | Resubmit as a **new attempt** (bounded count) |
| Permanent | `stale_attempt`, `idempotency_conflict`, `session_conflict`, `source_mismatch`, `meeting_mismatch`, `checksum_mismatch`, `chunk_conflict`, `invalid`, `bad_request`, `llm_model_missing`, `llm_config_obsolete` | Do not retry. Fix the request or config, alert. |
| `job_timeout`, `internal` | | Bounded retry as a new attempt; record the job id for operators |

Job errors arrive as strings `"<code>: <message>"`. Parse the code prefix defensively.

### 4.5 Recovery when live memory-only state is lost
- Live sessions are **not durable** (`durable:false`). After a Python restart, drain, or more than 30 s detached, the state is `lost` / `abandoned` with `recoverable_from:"backend_artifact"` (§7).
- AdonisJS must therefore **record the original audio itself** while the meeting is live (it already owns permanent storage). Accepted but unprocessed audio on Python is lost on crash (`received_seq` vs `processed_seq`).
- On loss: keep the draft partials/finals already persisted, mark live as interrupted, and continue straight to the final pipeline from the stored recording. If the meeting is still ongoing, start a new live session (new `session_id`) for drafts.

## 5. Progress and streaming

### 5.1 Live partials and finals
- Subscribe to the live session's `job_id`. Forward `live.partial` (replaceable) and `live.final` (append) with `session_id`, `index`, `processed_seq` to the client, through the existing client WebSocket contract.
- Persist live finals as a **draft** transcript, clearly separate from the final ASR transcript.
- Deduplicate by (`session_id`, `index`) across reconnects.

### 5.2 Stage progress
- Generic `progress`: `{stage, value}` clamped 0–99 and never decreasing (§5). Forward it as real stage progress where a value exists. Whether the Whisper path emits fine-grained values depends on the engine, so render whatever arrives and never interpolate.
- LLM `progress` (§10): `mode:"determinate"` (`value` 0–100 of the current phase) or `"indeterminate"` (no `value`, so show a spinner or phase label). `overall` is an **estimate** (≤ 99, `basis:"calls_planned"`).
- `progress.attempt` is the **provider execution attempt**, not `identity.attempt`. Reset per-phase counters when it changes.

### 5.3 Overall progress (backend-owned)
- AdonisJS computes overall workflow progress from stage states plus the current stage's real progress, using its own stage weighting.
- **100 % is shown only after persistent completion** (§3.5). Python's `value:100` / `done` on the last stage is not enough.
- **No artificial progress:** no timers, fake increments or guesses. Indeterminate stays indeterminate.

### 5.4 `text_delta` and `text_reset`
- `text_delta {offset, text, chars, truncated?}`: `offset` = the number of Unicode **code points** streamed before this delta. Append only when `offset == currentLength` (in code points, not UTF-16 units). If `offset < currentLength`, it is a duplicate: drop it. If `offset > currentLength`, there is a gap: refetch the `status` snapshot (non-terminal snapshots carry `stream`) (§5, §10).
- `text_reset {reason}`: discard the streamed text. In practice it appears only with `final_mismatch` (D8).
- **`done.result` is authoritative.** Replace the streamed text with the final `markdown` on `done`. Partial text from a failed job is never a result.
- `truncated` = the stream hit `llm_stream_max_chars`. The final result is still complete in `done`.

### 5.5 Replay, snapshots, pagination
- Follow §2.5 for replay and resync.
- Results larger than 256 KiB arrive as `result_omitted:true`. Fetch them with `result {offset, limit ≤ 256 KiB}`, concatenate, verify `sha256`, then parse (§4.7, §19.10). `offset` is a **byte** offset into ASCII-only JSON.

### 5.6 `cutOff`
- Notes `cutOff:true` = at least one LLM call stopped on `done_reason == "length"`. Persist the flag, show the user that the notes may be incomplete, and offer Retry AI Notes Only (§4.2). Chat exposes `done_reason`.

## 6. Storage and reliability

### 6.1 Ownership
- AdonisJS stores the **original recording permanently** (existing storage; S3 stays deferred). Python artifacts are **temporary copies** (committed TTL 86 400 s, unfinished 3600 s) (§8).
- **No shared filesystem is assumed.** All audio reaches Python over the socket (artifact chunks or live frames).

### 6.2 Bounded resumable upload
1. Compute size and SHA-256 of the stored original (streaming, bounded memory).
2. `artifact.create {size, sha256, meeting_id}`. Record `artifact_id` against the stage record.
3. Stream `artifact.chunk` frames (≤ 8 MiB, ≤ 4 in flight), reading from storage with backpressure.
4. On interruption: `artifact.status` → resume from `received` (§19.8). Duplicate ranges are acked `duplicate:true`.
5. `artifact.commit` (idempotent) → `submit transcription`.
6. Errors: `checksum_mismatch` / `chunk_conflict` mean restart the upload (and check the stored file's integrity). `too_many_uploads` (4 per owner), `quota_exceeded` (10 GiB per owner, 50 GiB global), `insufficient_storage` (507), max blob 2 GiB.

### 6.3 Cleanup
- `artifact.abort` unfinished or abandoned uploads. Python TTLs reclaim everything else. Never depend on a Python artifact still existing later.
- `abort` of an artifact in use → `in_use`. Do not force it.

### 6.4 Recovery matrix
| Event | Required behavior |
|---|---|
| AdonisJS restart | §3.6. Jobs keep running on Python; reconcile via `sync`/`status`. |
| Python restart | New `epoch` → `reset` + snapshot. `running` rows are requeued. Live sessions `lost` (§4.5). Artifacts survive until TTL (verify with `artifact.status`). |
| Connection failure | Reconnect with backoff; resubscribe with `after_seq`; resume uploads; live sessions are resumable for 30 s via `live.start` with the same `session_id` from `resume_from_seq`. |
| Overload (`queue_full`, `busy`) | Retry after `retry_after` with the same idempotency key. Show the user "queued" or "waiting", not "failed". |
| Resource rejection (`draining`, 507, `live_capacity`) | Route to another worker or retry later. Memory pressure only **defers** jobs and never rejects them (§12). |
| Artifact expired / 410 | Re-upload from the permanent recording; new attempt. |
| Safe retry | Same request → same idempotency key; changed inputs → new attempt. |

## 7. Known protocol discrepancies

All nine items in `AI_SOCKET_PROTOCOL.md` §18, re-checked against source for T15. **None is changed by this task.**

| # | Actual behavior | Integration impact | Bug or intentional | Safe backend handling | Python fix before integration? |
|---|---|---|---|---|---|
| D1 | **Fixed in T16.** Unparseable binary headers get `id:null, op:null` (nothing invented). A parsed header with an invalid `id` gets `id:null` and its op (`live.audio`/`artifact.chunk`, else `null`). Valid ids are always echoed. | An `id:null` error still cannot be tied to one frame. | Fixed | Always build headers with a validated `id`. On an `id:null` binary error, fail pending binary sends of that op (or all, if `op:null`) and reconcile (`artifact.status` / `live.status`). | Done |
| D2 | `/v1/ai` exposes only per-job `subscribe`. Scoped (owner/meeting) EventHub subscriptions are not exposed. | Discover new jobs with `sync`, then subscribe per job. ≤ 512 subscriptions per socket. | Intentional limitation | Subscribe per job; unsubscribe on terminal; use `sync` after reconnect. | No |
| D3 | `cancel` `wait` default is 0 on the socket, 2.0 on `DELETE /v1/jobs/{id}` (`ai_socket.py` L422, `app.py` L407). | Callers that copy HTTP behavior get unconfirmed acks. | Inconsistency (both documented) | Always send `wait` explicitly. Rely on `execution` events for confirmation. | Optional (doc or align) |
| D4 | **Fixed in T16.** Status→code table now has 410 `gone`, 500 `internal`, 504 `timeout`. Explicit codes (`source_audio_expired`, `stop_timeout`) still win. | None. | Fixed | Branch on `error.code` first, `status` second. | Done |
| D5 | **Fixed in T16.** `limits.live_max_sessions` = `min(max_live_connections, resource_max_live_sessions or live_sessions)`. | None. | Fixed | Use it (or `resources.live.limit`) for capacity hints. Still handle `live_capacity` 429. | Done |
| D6 | `superseded` / `reason` extras appear only on terminal (`done`/`error`) states. | No early "superseded" signal on non-terminal events. | Intentional | Supersede is backend-initiated, so the backend already knows. Use the ack's `superseded` list. | No |
| D7 | **Fixed in T16 (docstring).** `Overloaded` codes: `queue_full | draining | live_capacity`. Memory pressure only defers jobs. | Do not expect a `memory` rejection. | Fixed | Handle `deferred` as "queued". Treat an unknown `reason` as retryable overload. | Done |
| D8 | `progress.attempt` exists, but the Ollama adapter never retries, so `text_reset` appears only with `final_mismatch`. | Reset handling is rarely exercised. | Intentional (current state) | Implement reset handling fully anyway (discard, re-append from offset 0). | No |
| D9 | Output-limit recovery is not automatic. `cutOff` / `done_reason` are only reported. | Notes may be truncated silently unless the backend acts. | Intentional | Persist `cutOff`, surface it, offer Retry AI Notes Only (§4.2). | No |

**Conclusion:** no discrepancy blocks integration if the backend applies the handling above. D1, D4, D5 and D7 were fixed in T16.

## 8. Existing backend audit requirements (read-only)

Perform this audit **before** designing anything. Produce a written findings document that maps each requirement in §1–§6 to existing code, or marks it as "new".

- [ ] **Services, controllers, routes:** list meeting, recording, transcription and notes endpoints, with their request and response shapes.
- [ ] **AI architecture:** any existing AI/transcription client (HTTP? another vendor?), and how it is called, configured and retried.
- [ ] **WebSocket architecture:** the client-facing socket library, auth on connect, channel/room model, message formats the frontend depends on, and horizontal-scaling setup (sticky sessions, pub/sub).
- [ ] **Database models and migrations:** meeting, recording, transcript, notes, job/attempt and usage tables; existing status enums; transaction patterns.
- [ ] **Meeting and recording lifecycle:** how recordings are captured, stored (driver, path layout, retention), checksummed and streamed.
- [ ] **Job queues and orchestration:** the existing queue or scheduler library, worker processes, retry policy, dead-letter handling, idempotency practice.
- [ ] **Transcription and notes processing:** the current pipeline steps, formats (segments, speakers, timestamps), and where results are stored.
- [ ] **Auth and subscriptions:** user/tenant model (it determines `owner`), entitlement checks, usage metering (what is billed: minutes? notes?), plan limits.
- [ ] **Retry, cancel, recovery:** existing user-facing retry/cancel actions and their semantics; startup recovery hooks.
- [ ] **Client contracts and frontend dependencies:** progress events, status strings, transcript and notes payloads, error messages. Mark everything that must stay backward-compatible.
- [ ] **Tests and deployment configuration:** test framework, fixtures, CI, environment/secret management, process manager, number of instances, network path to the Python host.

Rules: reuse existing functionality. Do not prescribe an ORM, queue library or service layout until this audit is done. Record gaps as questions for the user.

## 9. Integration acceptance criteria

### 9.1 Fixture-based (automated, no real models; a Python test double or the real server with fake engines)
- [ ] **Concurrent users on the gateway:** ≥ 10 owners and many meetings over one socket; replies correlated correctly out of order; no cross-owner leakage.
- [ ] **Full workflow:** live → stop → upload → transcription → diarization → merge → notes → persisted completion; 100 % only after persistence.
- [ ] **Retry All:** new attempt from the stored recording, no live repeat, older jobs superseded, late old-attempt events ignored.
- [ ] **Retry Notes Only:** from the persisted finalized transcript; other stages untouched.
- [ ] **Duplicate commands and stale attempts:** resending the same key → `duplicate:true` with no second job; lower attempt → `stale_attempt` handled as permanent; changed params under the same key → `idempotency_conflict` surfaced as a bug.
- [ ] **Reconnect and restart recovery:** socket drop mid-job (replay `ok`); Python restart (`reset` + snapshot; `lost` live session → final pipeline); AdonisJS restart mid-stage (reconciled without duplicate jobs).
- [ ] **Backpressure:** large upload with bounded memory and ≤ 4 chunks in flight; live burst limits respected; resume after interruption; handling of `rate_exceeded`/`busy`.
- [ ] **Streaming correctness:** `text_delta` offsets in code points (include non-BMP text such as emoji and Bengali), duplicate/gap handling, `text_reset`, final replacement by `done.result`, paginated results with `sha256` checks.
- [ ] **Cancel and overload:** logical vs confirmed cancel; `queue_full`/`draining` retried with the same key; user sees queued, not failed.
- [ ] **Tenant isolation:** owner derived from the authenticated user only; cross-owner access → 404; browser-supplied owner ignored.
- [ ] **Durable persistence:** transcripts and notes in the AdonisJS DB survive Python artifact/job expiry.
- [ ] **Existing API compatibility:** existing client contract tests pass unchanged.
- [ ] **Discrepancies D1–D9:** each handled as in §7 (include an `id:null` binary error case).

### 9.2 Real-model and physical-hardware validation (separate; manual or gated)
- [ ] Real Whisper, diarization and Ollama on each target OS (Windows, macOS Apple Silicon, Linux). **Not yet done** (T13C pending).
- [ ] `tools/benchmark.py` runs with `--enable-real` (batch, live, mixed, stress, recovery) on target hardware. Record the results; do not extrapolate between hosts.
- [ ] Real-engine stop and cancel confirmation (`execution:"stopped"`) verified with loaded models.
- [ ] Long meetings (≥ 1 h) end to end, including notes `cutOff` behavior.

Do not report production readiness until 9.2 passes.

---

## 10. Python server handoff summary

- **Built (T01–T14):**
  - Multiplexed `/v1/ai` socket with auth, limits, correlation, binary framing.
  - Job identity, idempotency, attempts and supersede.
  - Stage jobs (transcription, diarization, merge, notes, chat), each submitted separately.
  - Resumable checksummed artifacts with quotas and TTLs.
  - Live sessions with flow control and 30 s reconnect grace.
  - EventHub with seq/epoch replay and snapshot fallback; paginated results.
  - Real LLM progress and `text_delta` streaming with reasoning filtering.
  - Resource-aware admission, priorities, owner fairness, draining; logical vs confirmed cancellation.
  - Legacy HTTP routes preserved.
  - Benchmark harness (dry-run by default).
- **Verified:** unit suite **340 tests OK on Windows** (after T16) (fixtures and fakes).
- **Not verified:** real-model runs, physical macOS/Linux, real-engine stop under load, performance numbers.
- **Durability:** job rows, idempotency and committed artifacts (until TTL) are durable. Event history, live sessions, stream buffers and reservations are memory-only.
- **Deployment:** single process per host (`server.lock`), localhost/private network only, Ollama as a separate local service, API key in `runtime/config.json` (never log it).

## 11. Remaining blockers and recommended Python-side fixes

**Blockers before claiming production readiness:**
1. T13C real-model and physical-hardware benchmarks not run (Windows/macOS/Linux).
2. Real-engine stop/cancel confirmation not verified with loaded models.
3. T05a EventHub hardening is partial; event history is memory-only (restart → snapshot only).
4. The AdonisJS repository has not been audited (§8). All AdonisJS design decisions are pending.
5. Nothing from T01–T16 is committed to git yet.

**Done in T16:** D1, D4, D5, D7.

**Remaining optional Python fixes (none blocking integration):**
1. D3: optionally align the cancel `wait` defaults (or keep documenting both).
2. Optional: expose scoped (meeting-level) subscriptions on `/v1/ai` to reduce per-job subscription counts (D2).
