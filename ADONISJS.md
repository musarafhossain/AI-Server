# Using the Transcription & LLM API in AdonisJS

This guide explains how to integrate the local Python inference server ([adonis_client.mjs](adonis_client.mjs)) into an AdonisJS backend while following Ilvi's engineering rules: strict types, no default parameters, typed contracts, dependency injection, layered architecture, `AbortSignal` cancellation, typed errors, and structured logging.

## Architecture Overview

### Job events over WebSocket

Use this flow for uploaded transcription jobs. The polling examples later in this
guide remain a legacy fallback; new integrations should use this event subscription.
The existing `/v1/live` endpoint is for microphone audio and is unchanged.

1. Upload the raw audio body with `POST /v1/transcriptions` as before.
2. Save `job_id`; connect to the returned `events_url`, `/v1/jobs/{job_id}/events`,
   using `ws:` for HTTP or `wss:` for HTTPS and the same backend-only
   `X-API-Key` and authenticated `X-User-ID` headers.
3. Consume JSON messages until `done` or `error`. The socket then closes normally.

```json
{"type":"status","job_id":"...","status":"running","queue_position":null,"result":null,"error":null,"progress":null}
{"type":"progress","job_id":"...","status":"running","stage":"final","value":35}
{"type":"progress","job_id":"...","status":"running","stage":"align","value":62}
{"type":"progress","job_id":"...","status":"running","stage":"speakers","value":88}
{"type":"done","job_id":"...","status":"completed","queue_position":null,"result":{"segments":[]},"error":null,"progress":{"stage":"complete","value":100}}
```

`status` snapshots may be queued or running. `progress` in a snapshot is null or
`{stage,value}`. Failure/cancellation sends `type: "error"`, the terminal `status`,
and an `error` message. Stage names are `final`, `align`, `speakers`, or `processing`
for packaged engines. Percentages are pipeline milestones, not elapsed-time estimates;
100 is reserved for successful completion. MLX may report fewer intermediate updates.
Slow subscribers may miss intermediate progress events; terminal results are retained
in the job store. Queue position is a snapshot, not a continuously updated countdown.

The server sends `{type:"heartbeat",job_id}` after 15 seconds without an event.
Disconnecting does not cancel a file job. Reconnect to the same job with bounded
exponential backoff: the current snapshot or saved terminal result is sent immediately.
Intermediate event history is not replayed. Expired jobs cannot be recovered after
the configured retention period. Invalid credentials, another user's job, and unknown
jobs are rejected before accepting the WebSocket. Subscription capacity is bounded.
Persist terminal results idempotently because reconnects can deliver them again.

The example client exposes `watchJob(userId, jobId, {onEvent,onError,onClose})` and
returns a `close()` method. It performs one subscription; implement reconnect/backoff
and deadline/AbortSignal handling in your backend service. Keep the API key on the
backend and relay events only to that user's authorized frontend channel.

```js
const queued = await inference.transcribe(user.id, audioPath)
const subscription = inference.watchJob(user.id, queued.job_id, {
  onEvent: (event) => handleInferenceEvent(user.id, event),
  onError: (error) => logConnectionError(error),
  onClose: (code, reason) => handleSubscriptionClose(queued.job_id, code, reason),
})
```

#### Backend migration prompt

```text
Update this backend's Python inference integration to replace repeated GET
/v1/jobs/{job_id} polling with a WebSocket job subscription. Inspect existing
services and conventions first, and implement the change with tests.

Keep POST /v1/transcriptions as a raw HTTP audio upload. Save its job_id and
events_url. Connect to /v1/jobs/{job_id}/events using ws/wss and server-only
X-API-Key plus X-User-ID derived from the authenticated user. This is a standard
WebSocket, not Socket.IO. Do not change the microphone /v1/live protocol.

Handle JSON types status, progress, heartbeat, done, error. Progress carries
stage and value (0..99); status carries status, queue_position, result, error,
and progress: null or {stage,value}. Done carries status=completed, result,
and progress={stage:complete,value:100}. Error carries status=failed/cancelled
and error. Persist final results idempotently by job_id, and relay progress
only through the existing authorized frontend channel. Never expose the API key.

On unexpected disconnect before a terminal event, reconnect to the same job
with bounded exponential backoff and jitter; do not upload again. Each connection
gets the current snapshot or saved terminal result; intermediate events are not
replayed. Recognize 15-second heartbeat messages, configure proxy WebSocket upgrade
and idle timeouts, and support AbortSignal/deadlines and resource cleanup. Closing
the subscription must not imply cancelling the transcription. Stop reconnecting
after done/error, auth/not-found rejection, explicit abort, or deadline. Remove
normal polling timers; keep GET status only for explicit diagnostics if needed.

Use typed contracts, existing service layers, and structured logs without secrets.
Test progress/result relay, auth isolation, reconnect without reupload, duplicate
completion, failure, heartbeat handling, and cleanup. Explain changed files and
any required frontend event-contract changes.
```

```text
Frontend (Ilvi UI / Web / Mobile)
   │  HTTP (user auth token) & WebSocket
   ▼
AdonisJS Backend (auth, DB persistence, rate limits, WS bridge)
   │  HTTP + WS /v1/jobs/{id}/events or /v1/live (X-API-Key + X-User-ID)
   ▼
Python AI Server (WhisperX transcription, live ASR, Ollama/llama.cpp)
```

- **Frontend** never talks directly to the Python AI server and never sees `INFERENCE_API_KEY`.
- **AdonisJS** authenticates the user, stores permanent records (meetings, transcripts, notes) in its own database, and forwards AI work to the Python server.
- **Python AI Server** runs in a private network and keeps jobs only temporarily (`retention_hours`, default `24`).

---

## 1. Prerequisites

1. **Python server running and reachable**
   - Same machine: `http://127.0.0.1:8765`
   - Remote machine: start the Python server with `--host 0.0.0.0` and allow port `8765` through the firewall (use a TLS reverse proxy over public networks):
     ```powershell
     .venv\Scripts\python.exe run.py --host 0.0.0.0 --port 8765
     ```
2. **Node.js 20+** and the `ws` package in your AdonisJS project:
   ```bash
   npm install ws
   ```
3. **API Key** from `runtime/config.json` (`api_key`). Keep it in server `.env` only—never expose it to clients or log it.

---

## 2. Environment Configuration (Single Source of Truth)

Add to `.env` (never commit `.env`):

```env
INFERENCE_URL=http://127.0.0.1:8765
INFERENCE_API_KEY=your_api_key_from_runtime_config_json
```

Validate in `start/env.ts`:

```ts
INFERENCE_URL: Env.schema.string(),
INFERENCE_API_KEY: Env.schema.string(),
```

---

## 3. Typed Contracts & Errors

Create `app/services/inference/types.ts` with explicit request, response, event, and error types (no `any`, no loose casts):

```ts
export type JobKind = 'transcription' | 'llm' | 'notes' | 'live'
export type JobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'

export interface QueuedJobResponse {
  job_id: string
  status: 'queued'
  status_url: string
  events_url: string
}

export interface JobResponse<TResult> {
  id: string
  kind: JobKind
  status: JobStatus
  queue_position: number | null
  result: TResult | null
  error: string | null
  created: number
  updated: number
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

export interface TranscribeOptions {
  language: string | null
  diarize: boolean
}

export interface NotesOptions {
  language: string
  template: string | null
  maxTokens: number
}

export interface WaitForJobOptions {
  intervalMs: number
  timeoutMs: number
  signal: AbortSignal
}

export type LiveEvent =
  | { type: 'queued'; job_id: string; status: 'queued'; status_url: string }
  | { type: 'ready' }
  | { type: 'partial'; text: string }
  | { type: 'transcript'; text: string }
  | { type: 'pong' }
  | { type: 'retry'; retry_after: number; message: string }
  | { type: 'done'; job_id: string; result: unknown }
  | { type: 'error'; job_id?: string; message: string }

export interface LiveSessionHandle {
  write: (pcm: Buffer) => Promise<void>
  end: () => void
  close: () => void
}

export class InferenceApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly retryAfter: number,
    message: string
  ) {
    super(message)
    this.name = 'InferenceApiError'
  }
}

export class JobFailedError extends Error {
  constructor(
    public readonly jobId: string,
    public readonly status: 'failed' | 'cancelled',
    message: string
  ) {
    super(message)
    this.name = 'JobFailedError'
  }
}

export class JobTimeoutError extends Error {
  constructor(public readonly jobId: string) {
    super(`Timed out waiting for job ${jobId}`)
    this.name = 'JobTimeoutError'
  }
}
```

---

## 4. Constants & Interface

Create `app/services/inference/constants.ts` (no magic values):

```ts
export const INFERENCE_LIMITS = {
  POLL_INTERVAL_MS: 1000,
  JOB_TIMEOUT_MS: 10 * 60 * 1000,
  DEFAULT_CHAT_MAX_TOKENS: 1024,
  DEFAULT_NOTES_MAX_TOKENS: 2048,
  MAX_AUDIO_UPLOAD_SIZE: '500mb',
} as const
```

Create an interface `app/services/inference/inference_gateway.ts` so services and tests depend on an abstraction rather than a concrete class:

```ts
import type {
  ChatMessage,
  JobResponse,
  LiveEvent,
  LiveSessionHandle,
  NotesOptions,
  QueuedJobResponse,
  TranscribeOptions,
} from './types.js'

export abstract class InferenceGateway {
  abstract transcribe(
    userId: string | number,
    filePath: string,
    options: TranscribeOptions
  ): Promise<QueuedJobResponse>

  abstract chat(
    userId: string | number,
    messages: ChatMessage[],
    maxTokens: number
  ): Promise<QueuedJobResponse>

  abstract notes(
    userId: string | number,
    transcript: string,
    options: NotesOptions
  ): Promise<QueuedJobResponse>

  abstract getJob<TResult>(
    userId: string | number,
    jobId: string
  ): Promise<JobResponse<TResult>>

  abstract openLiveSession(
    userId: string | number,
    language: string | null,
    handlers: {
      onEvent: (event: LiveEvent) => void
      onError: (error: Error) => void
      onClose: (code: number, reason: string) => void
    }
  ): LiveSessionHandle
}
```

---

## 5. Concrete Gateway Implementation (DI, No Module Singletons)

Copy [adonis_client.mjs](adonis_client.mjs) to `app/services/inference/adonis_client.mjs`, then wrap it in `app/services/inference/python_inference_gateway.ts`:

```ts
import env from '#start/env'
import { InferenceClient } from './adonis_client.mjs'
import { InferenceGateway } from './inference_gateway.js'
import {
  InferenceApiError,
  type ChatMessage,
  type JobResponse,
  type LiveEvent,
  type LiveSessionHandle,
  type NotesOptions,
  type QueuedJobResponse,
  type TranscribeOptions,
} from './types.js'

export class PythonInferenceGateway extends InferenceGateway {
  private readonly client: InferenceClient

  constructor() {
    super()
    this.client = new InferenceClient(
      env.get('INFERENCE_URL'),
      env.get('INFERENCE_API_KEY')
    )
  }

  private rethrowTyped(error: unknown): never {
    if (error instanceof Error && 'status' in error && 'retryAfter' in error) {
      const apiErr = error as Error & { status: number; retryAfter: number }
      throw new InferenceApiError(apiErr.status, apiErr.retryAfter, apiErr.message)
    }
    throw error instanceof Error ? error : new Error('Unknown inference error')
  }

  async transcribe(
    userId: string | number,
    filePath: string,
    options: TranscribeOptions
  ): Promise<QueuedJobResponse> {
    try {
      return await this.client.transcribe(userId, filePath, {
        language: options.language ?? undefined,
        diarize: options.diarize,
      })
    } catch (error) {
      this.rethrowTyped(error)
    }
  }

  async chat(
    userId: string | number,
    messages: ChatMessage[],
    maxTokens: number
  ): Promise<QueuedJobResponse> {
    try {
      return await this.client.chat(userId, messages, maxTokens)
    } catch (error) {
      this.rethrowTyped(error)
    }
  }

  async notes(
    userId: string | number,
    transcript: string,
    options: NotesOptions
  ): Promise<QueuedJobResponse> {
    try {
      return await this.client.notes(userId, transcript, {
        language: options.language,
        template: options.template ?? undefined,
        maxTokens: options.maxTokens,
      })
    } catch (error) {
      this.rethrowTyped(error)
    }
  }

  async getJob<TResult>(
    userId: string | number,
    jobId: string
  ): Promise<JobResponse<TResult>> {
    try {
      return await this.client.job(userId, jobId)
    } catch (error) {
      this.rethrowTyped(error)
    }
  }

  openLiveSession(
    userId: string | number,
    language: string | null,
    handlers: {
      onEvent: (event: LiveEvent) => void
      onError: (error: Error) => void
      onClose: (code: number, reason: string) => void
    }
  ): LiveSessionHandle {
    return this.client.live(userId, {
      language: language ?? undefined,
      onEvent: handlers.onEvent,
      onError: handlers.onError,
      onClose: handlers.onClose,
    })
  }
}
```

Bind `InferenceGateway` to `PythonInferenceGateway` in `providers/app_provider.ts` so AdonisJS injects it via DI:

```ts
import type { ApplicationService } from '@adonisjs/core/types'
import { InferenceGateway } from '#services/inference/inference_gateway'
import { PythonInferenceGateway } from '#services/inference/python_inference_gateway'

export default class AppProvider {
  constructor(protected app: ApplicationService) {}

  register() {
    this.app.container.singleton(InferenceGateway, () => new PythonInferenceGateway())
  }
}
```

---

## 6. Service Layer (Polling with `AbortSignal`)

Create `app/services/inference/inference_service.ts`. Notice:
- Dependencies are injected via `@inject()`.
- `waitForJob` accepts an explicit `WaitForJobOptions` (including `AbortSignal`, no default parameters).
- Uses AdonisJS `logger` (never `console.log`, and never logs `api_key` or user data).

```ts
import { inject } from '@adonisjs/core'
import logger from '@adonisjs/core/services/logger'
import { InferenceGateway } from './inference_gateway.js'
import {
  JobFailedError,
  JobTimeoutError,
  type ChatMessage,
  type LiveEvent,
  type LiveSessionHandle,
  type NotesOptions,
  type QueuedJobResponse,
  type TranscribeOptions,
  type WaitForJobOptions,
} from './types.js'

@inject()
export class InferenceService {
  constructor(private readonly gateway: InferenceGateway) {}

  submitTranscription(
    userId: string | number,
    filePath: string,
    options: TranscribeOptions
  ): Promise<QueuedJobResponse> {
    return this.gateway.transcribe(userId, filePath, options)
  }

  submitChat(
    userId: string | number,
    messages: ChatMessage[],
    maxTokens: number
  ): Promise<QueuedJobResponse> {
    return this.gateway.chat(userId, messages, maxTokens)
  }

  submitNotes(
    userId: string | number,
    transcript: string,
    options: NotesOptions
  ): Promise<QueuedJobResponse> {
    return this.gateway.notes(userId, transcript, options)
  }

  async waitForJob<TResult>(
    userId: string | number,
    jobId: string,
    options: WaitForJobOptions
  ): Promise<TResult> {
    const deadline = Date.now() + options.timeoutMs

    while (Date.now() < deadline) {
      options.signal.throwIfAborted()

      const job = await this.gateway.getJob<TResult>(userId, jobId)
      if (job.status === 'completed') {
        if (job.result === null) {
          throw new JobFailedError(jobId, 'failed', 'Job completed without a result')
        }
        return job.result
      }

      if (job.status === 'failed' || job.status === 'cancelled') {
        throw new JobFailedError(jobId, job.status, job.error ?? `Job ${jobId} ${job.status}`)
      }

      await new Promise<void>((resolve, reject) => {
        const onAbort = () => {
          clearTimeout(timer)
          reject(options.signal.reason)
        }
        const timer = setTimeout(() => {
          options.signal.removeEventListener('abort', onAbort)
          resolve()
        }, options.intervalMs)

        options.signal.addEventListener('abort', onAbort, { once: true })
      })
    }

    logger.warn({ jobId }, 'Inference job polling timed out')
    throw new JobTimeoutError(jobId)
  }

  openLiveSession(
    userId: string | number,
    language: string | null,
    handlers: {
      onEvent: (event: LiveEvent) => void
      onError: (error: Error) => void
      onClose: (code: number, reason: string) => void
    }
  ): LiveSessionHandle {
    return this.gateway.openLiveSession(userId, language, handlers)
  }
}
```

---

## 7. Controller Layer (VineJS Validation + HTTP Only)

Always validate incoming inputs with VineJS and pass the authenticated user's ID (`auth.user!.id`). Never trust a client-supplied `X-User-ID` header.

Create `app/validators/transcription.ts`:

```ts
import vine from '@vinejs/vine'

export const createTranscriptionValidator = vine.compile(
  vine.object({
    language: vine.string().regex(/^[a-z]{2,3}$/).optional(),
    diarize: vine.boolean().optional(),
  })
)
```

Create `app/controllers/transcriptions_controller.ts`:

```ts
import { inject } from '@adonisjs/core'
import type { HttpContext } from '@adonisjs/core/http'
import { INFERENCE_LIMITS } from '#services/inference/constants'
import { InferenceService } from '#services/inference/inference_service'
import { InferenceApiError } from '#services/inference/types'
import { createTranscriptionValidator } from '#validators/transcription'

@inject()
export default class TranscriptionsController {
  constructor(private readonly inferenceService: InferenceService) {}

  async store({ auth, request, response }: HttpContext) {
    const userId = auth.user!.id
    const payload = await request.validateUsing(createTranscriptionValidator)
    const audio = request.file('audio', {
      size: INFERENCE_LIMITS.MAX_AUDIO_UPLOAD_SIZE,
      extnames: ['wav', 'mp3', 'm4a', 'ogg', 'flac', 'webm'],
    })

    if (!audio || !audio.tmpPath) {
      return response.badRequest({ error: 'Valid audio file is required' })
    }

    try {
      const queued = await this.inferenceService.submitTranscription(userId, audio.tmpPath, {
        language: payload.language ?? null,
        diarize: payload.diarize ?? true,
      })
      return response.accepted(queued)
    } catch (error) {
      if (error instanceof InferenceApiError) {
        if (error.status === 429) {
          response.header('Retry-After', String(error.retryAfter))
        }
        return response.status(error.status).send({ error: error.message })
      }
      throw error
    }
  }
}
```

### Live WebSocket Bridge (Frontend ⟵WS⟶ AdonisJS ⟵WS⟶ Python)

When your frontend connects to AdonisJS over WebSocket, bridge the client socket to `inferenceService.openLiveSession(...)`. Audio sent from the frontend must be **PCM `s16le`, mono, `16000 Hz`** (`2..65536` bytes per frame, sent at real-time speed).

```ts
import logger from '@adonisjs/core/services/logger'
import type { WebSocket } from 'ws'
import type { InferenceService } from '#services/inference/inference_service'
import type { LiveEvent } from '#services/inference/types'

export function attachLiveBridge(
  clientWs: WebSocket,
  inferenceService: InferenceService,
  userId: string | number,
  language: string | null,
  onCompleted: (result: unknown) => Promise<void>
) {
  const aiSession = inferenceService.openLiveSession(userId, language, {
    onEvent: (event: LiveEvent) => {
      if (clientWs.readyState === clientWs.OPEN) {
        clientWs.send(JSON.stringify(event))
      }
      if (event.type === 'done') {
        void onCompleted(event.result).catch((err: unknown) => {
          logger.error({ err }, 'Failed to persist live transcription result')
        })
      }
    },
    onError: (err: Error) => {
      logger.error({ err }, 'Python live transcription socket error')
      if (clientWs.readyState === clientWs.OPEN) {
        clientWs.close(1011, 'Inference error')
      }
    },
    onClose: (code: number, reason: string) => {
      if (clientWs.readyState === clientWs.OPEN) {
        clientWs.close(code, reason)
      }
    },
  })

  clientWs.on('message', async (data: Buffer | string, isBinary: boolean) => {
    try {
      if (isBinary && Buffer.isBuffer(data)) {
        await aiSession.write(data)
        return
      }
      const msg = JSON.parse(data.toString()) as { type?: string }
      if (msg.type === 'end') {
        aiSession.end()
      }
    } catch (err) {
      logger.warn({ err }, 'Invalid live audio or control frame from client')
      aiSession.close()
      clientWs.close(1008, 'Invalid frame')
    }
  })

  // Always dispose the Python session when the frontend disconnects
  clientWs.on('close', () => {
    aiSession.close()
  })
  clientWs.on('error', () => {
    aiSession.close()
  })
}
```

---

## 8. Unit Testing (Fake Gateway, No Network Calls)

Follow the test rules: mock `InferenceGateway` with a typed fake implementation—never hit a live or production server in unit tests.

```ts
import { test } from '@japa/runner'
import { InferenceGateway } from '#services/inference/inference_gateway'
import { InferenceService } from '#services/inference/inference_service'
import { JobFailedError, type JobResponse } from '#services/inference/types'

class FakeInferenceGateway<TResult> extends InferenceGateway {
  constructor(private readonly jobResponse: JobResponse<TResult>) {
    super()
  }

  async transcribe() {
    return { job_id: 'job-1', status: 'queued' as const, status_url: '/v1/jobs/job-1' }
  }
  async chat() {
    return { job_id: 'job-1', status: 'queued' as const, status_url: '/v1/jobs/job-1' }
  }
  async notes() {
    return { job_id: 'job-1', status: 'queued' as const, status_url: '/v1/jobs/job-1' }
  }
  async getJob<T>(): Promise<JobResponse<T>> {
    return this.jobResponse as JobResponse<unknown> as JobResponse<T>
  }
  openLiveSession() {
    return { write: async () => {}, end: () => {}, close: () => {} }
  }
}

test.group('InferenceService', () => {
  test('throws JobFailedError when job fails', async ({ assert }) => {
    const gateway = new FakeInferenceGateway<{ text: string }>({
      id: 'job-1',
      kind: 'llm',
      status: 'failed',
      queue_position: null,
      result: null,
      error: 'Processing failed',
      created: 0,
      updated: 0,
    })
    const service = new InferenceService(gateway)
    const controller = new AbortController()

    await assert.rejects(
      () =>
        service.waitForJob('user-1', 'job-1', {
          intervalMs: 10,
          timeoutMs: 1000,
          signal: controller.signal,
        }),
      JobFailedError
    )
  })
})
```


---

## 9. Backend implementation command: online meetings with dummy AI

Copy the following instruction into the **AdonisJS backend repository** and execute
it there. This section is an implementation brief, not an executable shell command.
It supersedes the real-GPU binding and raw-WebSocket example above for the Ilvi
meeting recording flow. The existing sections remain references for enabling the
Python GPU integration later.

> Implement the online meeting recording backend against the exact frontend socket
> contract in section 9.2 below. Complete the implementation and tests, not just a
> plan. Follow the backend repository's AGENTS.md / CLAUDE.md and established module,
> DI, persistence, authentication, logging and test conventions. Use a dummy AI
> provider now. Keep real GPU calls and their production provider binding commented
> out, with clear TODOs for enabling them later. Do not change the frontend contract
> or require a running GPU server to exercise the complete recording flow.

### 9.0 Mandatory engineering rules and stepwise execution

Read and follow this file before designing or implementing:

`C:\Users\mysel\Desktop\Workspace\mtech\Ilvi\Ilvi-ui\CLAUDE.md`

Also read the backend repository's applicable `AGENTS.md`, `CLAUDE.md`, existing
architecture, and test/build configuration. Apply the UI CLAUDE.md's engineering
principles to the backend using its established AdonisJS structure, DI container,
logger, migrations and test runner. Do not copy frontend-only folders, framework
APIs, Electron dependencies or test commands into the backend. If guidance conflicts,
identify the exact conflict and resolve it using the task scope and applicable
repository instructions; explain any material decision rather than silently
ignoring a rule. Existing examples earlier in this guide are reference material:
correct any loose casts, generic result assumptions, default parameters or other
rule violations when adapting them into production code.

Work with the judgment of a senior software architect and engineer: inspect evidence,
explain decisions, implement small coherent steps, and verify each step. Use LLD
(low-level design), Clean Code and SOLID where they make responsibilities clear.
Avoid speculative abstractions, unrelated refactors, duplicated state and oversized
services. Do not merely produce a design document and stop.

Before implementation, record a concise LLD in the backend's established documentation
location. Include:

- Existing modules to reuse, proposed files and each component's single responsibility.
- Dependency direction: socket transport/validation -> application services ->
  repositories/storage and AI-provider interfaces. Domain rules must not depend on
  Socket.IO, Python clients, UI code or process APIs.
- Typed contracts, provider interfaces and explicit state transitions, including
  failure, cancellation, session expiry and retry boundaries.
- Ownership/lifetime of sessions, jobs, subscriptions, timers, decoders and AbortSignals.
- START, chunk ACK, PAUSE, RESUME, STOP, completion and reconnect sequence diagrams.
- Persistence/transaction boundaries, ordered durable audio storage, idempotency keys,
  concurrent requests, restart recovery, migrations and result publication ordering.
- The dummy-versus-GPU provider boundary, WebM-to-PCM conversion, error propagation,
  configuration, authorization and the test plan.

Implement in these steps, adjusting only when repository evidence warrants it:

1. **Discovery and baseline:** inspect existing code, read the required rules, run
   related tests, identify gaps and document the concise LLD and implementation plan.
2. **Contracts and state:** introduce or align typed DTOs, validation, state-machine
   transitions, ownership, persistence and any necessary migrations.
3. **Reliable recording transport:** implement room authorization, correlated controls,
   ordered durable chunk ACKs, deduplication, pause/resume/stop, reconnect and STATUS.
4. **Dummy AI processing:** wire the injectable dummy provider into the real job and
   persistence flow; return live snapshots, speaker transcript, progress and notes.
   Leave real GPU calls and the real-provider binding commented with precise TODOs.
5. **Recovery and cleanup:** implement cancellation, bounded resource use, session
   expiry, stale-run rejection, observer behavior and transcript retention on notes
   failure. Preserve compatibility with the existing frontend retry path.
6. **Integration and handoff:** run relevant tests, lint, formatting and type checks;
   exercise the complete flow with the dev backend and fake audio/AI; review the
   diff for unnecessary code; report results and remaining integration prerequisites.

For each step, briefly state its purpose and affected files, implement it, add
meaningful tests, run related checks and fix regressions before proceeding. Keep a
short progress checklist. Continue through routine reversible implementation steps
without asking for approval after each one. Ask only when a genuine unresolved
requirement or a destructive change prevents safe progress. If an external dependency
is unavailable, complete independently testable work and state precisely what remains
unverified; never claim an unrun test passed.

Clean Code requirements throughout:

- Strict types: no `any`, loose casts, guessed payload fallbacks or default parameters.
- Single responsibility, descriptive names, small cohesive methods and one source of truth.
- Framework DI, interface-based providers and existing public module boundaries;
  no hidden mutable module globals or manually constructed service dependencies.
- Explicit state transitions; typed errors propagated to the appropriate boundary;
  no swallowed errors or user-facing text embedded in domain services.
- Resumable/idempotent long work with AbortSignal cancellation and owner-scoped cleanup.
- Named limits/configuration, structured logging without secrets or personal data,
  migrations for persisted changes, and tests for every behavioral change.
- Keep only the explicitly requested future-GPU integration comments; remove obsolete
  commented-out code and duplicated implementations in the changed scope.
- Use development/test infrastructure only. Never commit credentials or env files.

### 9.1 Required implementation work

1. **Inspect before editing.** Locate the existing Socket.IO handlers, meeting state
   machine, room authorization, audio storage, transcription/segment/summary models,
   processing queue and workspace sync. Extend them through existing services and
   providers. Do not create a second meeting lifecycle or competing result writer.
   Run the relevant baseline tests first.

2. **Implement all four events and the exact actions below.** Use typed request,
   response, error and audio-acknowledgment contracts. Authenticate the socket and
   authorize each meeting operation. Correlate control replies with `requestId`;
   preserve `sessionId` and `runId`. Validate untrusted inputs at the socket boundary.
   `STOP` acknowledges with `transcriptions / UPDATED`, not a new `STOPPED` action.
   Send that reply promptly after accepting the durable audio boundary; final AI
   processing happens asynchronously and must not block the control acknowledgment.

3. **Keep storage and session behavior real even with dummy AI.** Persist received
   audio in sequence, deduplicate replays and ACK only the highest contiguous
   durably saved sequence. Persist session ownership, status, duration and recoverable
   job state. Repeated control requests return the original result without truncating
   audio or duplicating work. Give the requesting socket its correlated reply and
   broadcast relevant state/results to authorized room subscribers.

4. **Add a typed AI provider interface with a development/test dummy implementation.**
   Inject it through the application's DI container. Implement live text, final
   transcription with speaker segments, and notes. Bind the dummy provider for the
   current development workflow; keep the real Python/GPU provider binding commented.
   Dummy mode must be explicit in server configuration and unavailable accidentally
   in production. Keep demo text clearly marked `[DEMO]` so it cannot be mistaken for
   a real transcription. Do not fake authentication, DB writes, audio persistence,
   chunk acknowledgments or cancellation.

5. **Return deterministic dummy results through the real socket flow.** After
   STARTED and accepted audio, emit `transcriptions / UPDATED` with complete
   `live: { finalPart, partialPart, revision }` snapshots. Use monotonically increasing
   revisions starting at 1. STOP starts a cancellable dummy processing job that emits
   the normal stages, saves a synthetic final transcript and timestamped speaker
   segments, emits `transcriptions / COMPLETED`, then saves demo notes and emits
   `summarizes / COMPLETED` and `meetings / COMPLETED`. Short, configurable delays
   may demonstrate progress; progress describes completion of the dummy stages,
   not real GPU work. Bound segment timestamps to the supplied recording duration.
   Do not emit a completed result for a canceled run.

   Suggested dummy content:
   - Final text: `[DEMO] This is a sample meeting transcript. We will review the next steps.`
   - Speakers: `SPEAKER_00` and `SPEAKER_01`, with ordered non-overlapping segments.
   - Notes: `## [DEMO] Meeting notes`, a short sample summary and a sample action item.
   - Live snapshots: a partial demo sentence followed by a confirmed demo sentence;
     snapshots replace previous text instead of repeatedly appending the same words.

6. **Make failure modes testable.** Give the dummy provider injected test options
   for transcription failure, notes-only failure and delayed completion. A notes
   failure must retain the completed transcript and segments, expose the failed
   stage through STATUS, and emit `SUMMARY_FAILED`. Do not expose arbitrary failure
   switches to untrusted socket clients. Support cancellation with `AbortSignal`;
   dispose timers/listeners and reject stale callbacks from canceled or replaced runs.

7. **Prepare the GPU integration boundary, but leave calls commented.** Keep clear
   commented call sites/TODOs for these existing APIs:
   - `inferenceService.openLiveSession(...)` -> Python `/v1/live`.
   - `inferenceService.submitTranscription(...)` -> `/v1/transcriptions` for the saved recording.
   - `inferenceService.waitForJob(...)` -> `/v1/jobs/:jobId`.
   - `inferenceService.submitNotes(...)` -> `/v1/llm/notes`.
   - The real provider's DI binding, disabled while the dummy provider is active.

   **Audio conversion is required:** the frontend sends MediaRecorder WebM/Opus,
   while the Python live endpoint requires PCM s16le, mono, 16000 Hz. Plan a
   session-scoped streaming decoder with backpressure and ordered PCM writes; never
   forward compressed WebM bytes directly into the Python live socket. Handle new
   container headers after capture recovery. Only write PCM after the GPU sends
   `ready`; dispose the decoder and GPU connection with the owning session. The
   commented live mapping must accumulate Python transcript events into the
   frontend's full final/partial snapshot and assign revisions. Validate Python
   final results into the typed frontend segment shape; do not cast unknown results.

   Keep `INFERENCE_URL` and `INFERENCE_API_KEY` server-side. Use the authenticated
   user ID for GPU requests. Dummy mode must not instantiate a GPU client, require
   GPU credentials, download models or issue HTTP/WebSocket requests to the GPU.
   The previous real-GPU setup examples are not the default binding for this task.

8. **Support recovery and observers.** JOIN/STATUS must not pause or take over another
   window's recording. Keep the owner session across temporary disconnects, return
   its cumulative ACK in STATUS, and support replay within the frontend's 60-second
   buffer window. Define the server grace/lease timeout explicitly, including loss
   of the owner window when a shared workspace socket remains connected. After
   expiry, finish or fail the saved recording explicitly; do not leave ghost jobs.
   STATUS must recover live text, duration, progress, saved results and failures
   after reload or missed terminal events. LEAVE only removes the subscription.

9. **Preserve the existing retry path.** Keep recordings downloadable and transcripts
   available so the frontend's existing local-AI MeetingRetryService can retry all
   processing or notes only. Do not invent a new socket RETRY action for this task.
   Any stored-format/schema change requires a migration.

10. **Verify and hand back the implementation.** Test every request/reply pairing,
    room authorization, ownership, duplicate controls/chunks, out-of-order chunks,
    durable ACK boundaries, pause/resume, final-chunk STOP, reconnect, snapshot
    recovery, cancellation, stale runs, and notes failure preserving transcript.
    Run a full dummy recording against the dev backend without a GPU server and
    confirm frontend live text, speaker transcript, notes and progress. Never run
    against production. Return changed files, tests/check results and the exact
    commented locations to enable when the GPU integration is ready.

### 9.2 Exact frontend contract to implement

This contract is copied from the Ilvi UI's
`docs/reference/cloud-recording-sockets.md`. It governs the backend implementation
above. Future contract changes must be coordinated with the frontend types.

#### Events and actions

| Event            | Client requests                     | Server responses/broadcasts                                       |
| ---------------- | ----------------------------------- | ----------------------------------------------------------------- |
| `meetings`       | `JOIN`, `LEAVE`, `STATUS`, `CANCEL` | `JOINED`, `STATUS`, `UPDATED`, `CANCELLED`, `COMPLETED`, `FAILED` |
| `transcriptions` | `START`, `PAUSE`, `RESUME`, `STOP`  | `STARTED`, `PAUSED`, `RESUMED`, `UPDATED`, `COMPLETED`, `FAILED`  |
| `streams`        | Binary chunk; no action/envelope    | Socket.IO acknowledgment callback                                 |
| `summarizes`     | None                                | `UPDATED`, `COMPLETED`, `FAILED`                                  |

#### Envelope and correlation

All events except `streams` use `{ header, body }`:

```json
{
  "header": {
    "meetingId": "meeting-123",
    "entityId": "meeting-123",
    "action": "STOP",
    "status": "REQUEST",
    "requestId": "unique-control-request-id",
    "sessionId": "recording-session-id",
    "runId": "processing-run-id"
  },
  "body": {
    "clientId": "window-lifetime-id",
    "deviceId": "device-id",
    "lastSequence": 32,
    "duration": 31,
    "prompt": "Resolved meeting notes prompt"
  }
}
```

- Requests use `REQUEST`. Successful replies use `SUCCESS`. Failures use `ERROR`
  with `body.error`. `PROCESSING` and `COMPLETED` remain declared header statuses;
  meeting state belongs in `body.status`, not in this header field.
- Echo the request's `requestId` in its response. The requesting client waits up to
  15 seconds. Use the same request ID for replay and cache the result server-side;
  replay must never restart/truncate recording or launch a second processing job.
- `STARTED` must supply a server-generated `sessionId` and `runId` in its header.
  Every subsequent session/run event must carry both. Generate a new run ID for a
  new processing attempt. The frontend rejects events from other sessions/runs.
- `JOIN` and initial `STATUS` may have no session/run ID. Authorize access using the
  authenticated user and meeting membership, never client-supplied ownership alone.
- Each control body includes `clientId` and `deviceId`. A window owns capture;
  another window subscribes as an observer. Only the owner may start/pause/resume/
  stop its session. Do not silently transfer ownership on JOIN or STATUS.
- JOIN replies with JOINED before the frontend requests STATUS. LEAVE removes only
  that socket's room subscription, and requires no response. It is not STOP.

#### Recording controls

| Request | Extra body fields                               | Required response                                                                                   |
| ------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| START   | `audio: { mimeType }`, `prompt: string \| null` | `transcriptions/STARTED` with session/run IDs                                                       |
| PAUSE   | `lastSequence`, optional `duration`             | `transcriptions/PAUSED`                                                                             |
| RESUME  | None                                            | `transcriptions/RESUMED`                                                                            |
| STOP    | `lastSequence`, `duration`, `prompt`            | `transcriptions/UPDATED`, echoing requestId; then `meetings/UPDATED` with PROCESSING state/progress |
| CANCEL  | Header identifies session/run                   | `meetings/CANCELLED` after cancellation finishes                                                    |

START negotiates the actual MediaRecorder MIME type, normally
`audio/webm;codecs=opus`, otherwise `audio/webm`. Chunks are ordered pieces of a
continuous recording, not independent audio files. Retain the saved audio for
playback and retry. The server must support capture restarts/container boundaries
caused by device recovery, or explicitly fail the session rather than lose audio.

PAUSE is sent only after capture pauses and buffered audio has been acknowledged.
STOP is sent once after capture has flushed and all audio is durably acknowledged.
Validate `lastSequence` before confirming either. Continue the same session on
RESUME; reject a missing session. Capture does not resume until RESUMED arrives.

CANCEL must also release a recording session whose microphone failed. Preserve
saved audio and existing successful transcript/notes. A rejected CANCEL must not
broadcast CANCELLED. A timed-out cancellation remains unresolved in the UI until
a later status update confirms the actual state.

#### Audio delivery and reconnect

`streams` receives the bare binary payload:

```ts
{
  meetingId: string;
  sessionId: string;
  sequence: number;
  chunk: ArrayBuffer;
}
```

Sequence starts at **1**, increasing within a session. Zero means no saved chunk.
Call the supplied Socket.IO acknowledgment callback only after durable storage:

```ts
{
  status: 'SUCCESS';
  sessionId: string;
  acknowledgedSequence: number;
}
// Or:
{
  status: 'ERROR';
  sessionId: string;
  error: CloudRecordingError;
}
```

`acknowledgedSequence` is the highest **contiguous** persisted sequence. Receiving
chunk 3 before chunk 2 cannot acknowledge 3. Deduplicate by `(sessionId, sequence)`.
Repeated chunks must not append audio twice. Never acknowledge beyond received data.

On disconnect the frontend buffers up to 16 MiB or 120 pending chunks. Each pending
chunk expires after 60 seconds. It rejoins the room, requests STATUS, removes chunks
already acknowledged in the snapshot, then replays the remaining original sequences.
The backend must retain the session and ownership through a documented reconnect
grace period compatible with this window. After expiry, finalize or fail explicitly;
never recreate a vanished session as an empty recording.

#### STATUS snapshot and live transcript

The frontend requests STATUS on join/reconnect and every 10 seconds while active.
Return the state/results even when no more broadcasts will be sent:

```json
{
  "status": "PROCESSING",
  "duration": 31,
  "session": {
    "id": "recording-session-id",
    "ownerClientId": "window-lifetime-id",
    "ownerDeviceId": "device-id",
    "acknowledgedSequence": 32
  },
  "live": { "finalPart": "Confirmed words.", "partialPart": "Still speaking", "revision": 12 },
  "processing": { "stage": "diarization", "percent": 45, "diarize": true },
  "transcript": "Available final transcript",
  "segments": [{ "speaker": "SPEAKER_00", "start": 0, "end": 2.4, "text": "Available final transcript" }],
  "summary": "Available notes"
}
```

Fields not yet available can be omitted. PENDING has no session. Keep the original
session identity in terminal snapshots as well. Active snapshots require session
ownership and a run ID. `duration` is recorded seconds excluding pauses.

`transcriptions/UPDATED` carries `live` with the same shape. It is a complete
snapshot, **not a text delta**. Revision starts at 1 and strictly increases within
the run. The frontend replaces final/partial text and ignores stale revisions.

#### Processing and completion

`meetings/UPDATED` carries `status: 'PROCESSING'` plus `processing`.
`summarizes/UPDATED` may carry the same progress structure for notes. Both must read
the same authoritative job state; do not calculate independent percentages.

Stages match the offline processing UI:

1. `final-transcription`
2. `diarization` when enabled
3. `transcript-merge` when applicable
4. `ai-analysis`
5. `document-update` when applicable

`percent` is 0–100 within a stage; omit it when unknown. Optional `diarize` and
`notesOnly` fields select the existing UI presentation. Do not invent progress.

The backend performs the final pass over the saved recording and persists transcript
and speaker segments before emitting `transcriptions/COMPLETED`:

```ts
{
  text: string;
  segments: Array<{ speaker?: string; start: number; end: number; text: string }>;
}
```

`start`/`end` are seconds on the recorded audio timeline. Use `segments`, not
`transcript_segments`. Existing `startTime`/`endTime` aliases remain readable.

Persist notes before `summarizes/COMPLETED { response: string }`. Then emit
`meetings/COMPLETED` with `status: 'COMPLETED'`, `transcript`, `segments`, `summary`.
The frontend deduplicates completion and uses existing workspace synchronization
and document completion services.

If notes fail, retain the completed transcript/segments, emit summarizes/FAILED
and reflect that failure in STATUS. Do not emit a successful meeting completion.
The existing MeetingRetryService remains the desktop **local AI retry**, including
downloading server audio when necessary; this change adds no server retry action.

#### Typed errors

```ts
interface CloudRecordingError {
  code: 'CONNECTION_LOST' | 'TIMEOUT' | 'BUFFER_FULL' | 'SESSION_LOST' | 'NOT_OWNER' | 'CAPTURE_FAILED' | 'TRANSCRIPTION_FAILED' | 'SUMMARY_FAILED' | 'CANCEL_FAILED' | 'PROTOCOL_ERROR';
  failedStage?: 'final-transcription' | 'diarization' | 'transcript-merge' | 'ai-analysis' | 'document-update';
  retryable: boolean;
}
```

Errors use `body.error`; the UI provides translated messages. Summary failure uses
`SUMMARY_FAILED`, `failedStage: 'ai-analysis'`. Do not put private transcript content
or credentials in errors/logs. Frontend-only delivery errors share this union.

#### Backend acceptance checks

- Ordered/duplicate/out-of-order chunks, durable cumulative ACK, reconnect replay.
- Pause/resume and STOP preserve the last words; duplicate controls are idempotent.
- Observer windows never pause or take over the owner's recording.
- Session loss, canceled runs and stale run events cannot revive recording.
- STATUS restores progress/live text/results after reload and missed broadcasts.
- Final speaker transcript remains usable when notes fail; retry preserves results.
- Run integration checks against the dev backend with fake mic/AI, then manually
  verify microphone plus system audio. Never use production for these tests.


---


## 10. AI settings update: follow-up backend implementation

This extends the existing socket contract. Implement this update on top of the
previous backend work; do not rebuild or change the established recording protocol.
It also supersedes older START/STOP examples that omitted settings.

### Backend-owned settings (supersedes the previous settings prompt)

The following values are fixed by backend configuration and MUST NOT be sent or
controlled by the frontend:

- `settings.liveModel`
- `settings.finalModel`
- `settings.notes.contextSize`
- `settings.notes.maxOutputTokens`

Do not use the earlier sample values as requirements or hardcoded defaults. Read
these four values from the backend's validated configuration. Reject requests that
attempt to override them, including forged or legacy payloads containing these keys.
At START, combine backend values with the validated client settings into an internal
effective job snapshot; persist it so reconnect, retries of the same request and
restart recovery do not pick up later configuration changes. Do not re-resolve the
four values at STOP. These internal fields are not part of the client socket DTO.
Offline/local AI settings and their behavior remain unchanged. `llmModel` and
`notes.temperature` remain client-controlled; this restriction covers only the four
fields listed above. Test that absent fields are accepted, forged overrides are
rejected and backend-configured values reach the providers and remain stable.

### START payload

`transcriptions / START` now includes required `body.settings`, in addition to the
existing `clientId`, `deviceId`, `audio` and `prompt` fields. These values come from
AiConfigService, the same settings source used by offline recordings.

```json
{
  "clientId": "window-id",
  "deviceId": "device-id",
  "audio": { "mimeType": "audio/webm;codecs=opus" },
  "prompt": "Write meeting notes and action items.",
  "settings": {
    "language": "auto",
    "liveTranscription": true,
    "diarize": true,
    "numSpeakers": 0,
    "notesLanguage": null,
    "llmModel": null,
    "transcription": { "useGpu": true },
    "notes": {
      "useGpu": true,
      "temperature": 0.2
    }
  }
}
```

The values above are examples, not backend defaults. The frontend sends the user's
actual choices, including `false` and `0`. The JSON is the **body only**; retain the
existing event header and request/session/run correlation.

```ts
interface CloudRecordingSettings {
  language: string;
  liveTranscription: boolean;
  diarize: boolean;
  numSpeakers: number;
  notesLanguage: 'en' | 'nl' | null;
  llmModel: string | null;
  transcription: { useGpu: boolean };
  notes: {
    useGpu: boolean;
    temperature: number;
  };
}
```

Semantics:

- `language: "auto"` means language detection; otherwise validate a supported language.
- `liveTranscription: false` disables live inference and live transcript broadcasts,
  while audio capture/storage and final transcription continue.
- `diarize: false` disables speaker identification and its progress stage. Emit
  speakerless final segments; set `processing.diarize` consistently.
- `numSpeakers: 0` means automatic speaker count; a positive integer is an explicit
  request when diarization is enabled. Do not coerce zero to another default.
- `notesLanguage: null` follows the meeting's language; `en`/`nl` explicitly select
  English/Dutch. The frontend normalizes its UI choice `same` to null.
- `llmModel: null` requests the configured server default. A non-null string is the
  selected model preference (possibly a model filename), not permission to open a
  client-provided filesystem path. Resolve it through a server-owned model allowlist.
  The online flow does not inspect/download local models or resolve local file paths.
- Reject unsupported client settings explicitly; do not silently replace an explicit LLM choice.
- Both `useGpu` flags are explicit requested execution preferences, independently for
  transcription and notes. Validate capabilities in the real provider. In dummy mode,
  validate and retain them without initializing GPU/model infrastructure.
- Forward the requested temperature to the notes provider. Validate finite values
  and configured capability limits; preserve a temperature of 0.

### STOP payload and session snapshot

`transcriptions / STOP` now also sends `body.language` with the latest transcription
language. It continues to send the latest `prompt`, `duration` and `lastSequence`.

```json
{
  "clientId": "window-id",
  "deviceId": "device-id",
  "lastSequence": 32,
  "duration": 31,
  "prompt": "Updated meeting notes prompt.",
  "language": "nl"
}
```

For online recording, merge the client settings with backend-owned configuration
and persist the effective snapshot at START, then
apply **only language and prompt overrides** at STOP. Do not reread server/user defaults
or overwrite models, diarization, notes options or execution preferences at STOP.
The frontend does not send another full settings object on STOP, PAUSE, RESUME or
chunks. Replayed requests retain their original settings and request IDs.

### Backend tasks for this incremental update

1. Update typed DTOs and runtime validation. Require the complete settings object for
   the new START contract; keep existing control acknowledgments unchanged. Validate
   settings before STARTED or job allocation. Return a correlated ERROR with the
   existing typed `PROTOCOL_ERROR` and `retryable: false` for invalid/unsupported
   settings. If supporting older clients is necessary, make that compatibility policy
   explicit rather than guessing missing settings.
2. Persist the validated START snapshot with the session/job and preserve it through
   reconnect and restart recovery. Use a migration for persisted schema changes.
   Apply the STOP language/prompt overrides atomically before queuing final processing.
   Duplicate requests must not mutate the previously accepted snapshot.
3. Pass the snapshot into the injectable dummy provider and future GPU provider.
   Dummy mode must honor live on/off, diarization on/off, requested speaker count and
   supported notes language with deterministic demo fixtures. Inspect provider inputs
   in tests to verify model, GPU and numeric preferences are forwarded; do not claim
   that dummy output verifies real inference quality or GPU execution.
4. Keep GPU calls/provider binding commented. Document mappings for options not yet
   exposed by the Python API (models, speaker count, GPU selection and advanced notes
   controls). Extend its typed request contract when enabling GPU mode; never silently
   drop these fields or assume the current Python endpoints already accept them.
5. Add tests for custom settings, false/zero/null values, invalid/unsupported settings,
   snapshot isolation, duplicate/reconnect requests, restart recovery, STOP overrides,
   live disabled, diarization disabled and notes failure retaining the transcript.
   Run the relevant backend tests, lint and type checks on development infrastructure.

Follow the existing backend instructions, LLD and Clean Code rules. Work in small
steps: inspect the current implementation, update the design/contracts, implement
validation and persistence, wire providers, then verify and report actual results.
The frontend is on a separate device: use a Socket.IO integration test client on the
server and report real frontend end-to-end verification as pending until performed.
