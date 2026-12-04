import asyncio
import hashlib
import hmac
import shutil
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from filelock import FileLock
from pydantic import ValidationError

from ..adapters import WhisperEngine, create_language_model
from ..config import Settings
from ..jobs import BlobError, CapacityError, IdempotencyConflictError, InferenceService, LiveSession, StaleAttemptError
from ..jobs.resources import Overloaded
from ..jobs.events import REPLAY_NONE, REPLAY_OK, TERMINAL_TYPES, SubscriptionLimit
from ..jobs import stages
from .ai_socket import register_ai_socket
from .schemas import (ArtifactUpload, ChatRequest, DiarizationRequest, JobIdentity, MergeRequest, Message, NotesRequest,
                      TranscriptionOptions)

__all__ = ['create_app', 'ChatRequest', 'Message', 'NotesRequest', 'TranscriptionOptions']

UPLOAD_TIMEOUT_SEC = 600         # whole audio upload
JSON_TIMEOUT_SEC = 30            # chat / notes request body
CHAT_BODY_LIMIT = 128 * 1024
STAGE_BODY_LIMIT = 4 * 1024
NOTES_BODY_LIMIT = 6 * 1024 * 1024
WS_SEND_TIMEOUT_SEC = 30
HEARTBEAT_SEC = 15               # job-events socket sends a heartbeat when idle this long
RETRY_AFTER_SEC = 10             # hint sent with 429 / live 'retry' responses



def _cursor(params):
    """Optional replay cursor of the job-events socket: ?after_seq=N[&epoch=E]. A malformed N is invalid (-1)."""
    raw = params.get('after_seq')
    if raw is None or raw == '':
        return None, params.get('epoch') or None
    try:
        return int(raw), params.get('epoch') or None
    except ValueError:
        return -1, params.get('epoch') or None


def _snapshot_message(service, job_id, owner):
    """The durable state from the store, stamped with the stream position it reflects."""
    snapshot = service.snapshot(job_id, owner)
    if snapshot is None:
        return None
    return {**snapshot, 'seq': service.events.last_seq(job_id), 'epoch': service.events.epoch}


def _resync(service, job_id, owner, reason, requested):
    """History cannot continue the client's cursor: say so explicitly, then send the durable snapshot."""
    info = service.events.stream_info(job_id) or {'horizon': 0, 'last_seq': 0}
    notice = {'type': 'resync', 'job_id': job_id, 'reason': reason, 'requested_after_seq': requested,
              'oldest_seq': info['horizon'] + 1, 'last_seq': info['last_seq'], 'epoch': service.events.epoch}
    snapshot = _snapshot_message(service, job_id, owner)
    return [notice] + ([snapshot] if snapshot else [])


def _initial_messages(service, subscription, job_id, owner, after_seq):
    """Built synchronously right after subscribing, so it lines up exactly with the live queue."""
    status = subscription.replay_status
    if status == REPLAY_NONE:   # legacy behaviour: current snapshot first (now with seq/epoch)
        snapshot = _snapshot_message(service, job_id, owner)
        return [snapshot] if snapshot else []
    if status != REPLAY_OK:
        return _resync(service, job_id, owner, status, after_seq)
    epoch, snapshot = service.events.epoch, service.snapshot(job_id, owner)
    messages = []
    for event in subscription.replay:
        message = event.wire(epoch)
        if event.compact and snapshot and snapshot['type'] == event.type:
            message.update({k: snapshot[k] for k in ('result', 'error') if k in snapshot})
            message.pop('compact', None)   # restored from the durable row
        messages.append(message)
    if snapshot and snapshot['type'] in TERMINAL_TYPES and not any(m['type'] in TERMINAL_TYPES for m in messages):
        messages.append({**snapshot, 'seq': service.events.last_seq(job_id), 'epoch': epoch})
    return messages


async def _first_completed(tasks):
    """Waits for the first task to finish and re-raises its exception, if any."""
    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in done:
        task.result()


async def _shutdown(ws, tasks, on_stopped=None):
    """Cancels a socket's tasks, runs final bookkeeping, and closes it, even while being cancelled."""
    for task in tasks:
        task.cancel()
    with anyio.CancelScope(shield=True):
        await asyncio.gather(*tasks, return_exceptions=True)
        if on_stopped:
            on_stopped()
        try:
            await ws.close()
        except (RuntimeError, OSError, WebSocketDisconnect):
            pass


def create_app(settings=None, engine=None, llm=None):
    @asynccontextmanager
    async def lifespan(app):
        s = settings or Settings.load()
        s.data_dir.mkdir(parents=True, exist_ok=True)
        # Multiple Uvicorn workers would duplicate the GPU budget and live socket registry.
        with FileLock(str(s.data_dir / 'server.lock'), timeout=0):
            service = InferenceService(s, engine or WhisperEngine(s), llm or create_language_model(s))
            app.state.settings = s
            app.state.service = service
            app.state.uploads = 0
            await service.start()
            try:
                yield
            finally:
                await service.drain()   # T12: refuse new work, let running jobs finish (bounded)
                await service.stop()

    app = FastAPI(title='Ilvi local inference service', lifespan=lifespan)

    def check_key(key):
        if not isinstance(key, str) or not key or not hmac.compare_digest(key, app.state.settings.api_key):
            raise HTTPException(401, 'Invalid service API key')

    def check_owner(owner):
        if not isinstance(owner, str) or not owner or len(owner) > 128 or any(ord(c) < 32 for c in owner):
            raise HTTPException(400, 'X-User-ID must contain 1..128 printable characters')
        return owner

    def authenticate(key, owner):
        check_key(key)
        return check_owner(owner)

    def owner(x_api_key: str = Header(default=''), x_user_id: str = Header(default='')):
        return authenticate(x_api_key, x_user_id)

    async def ws_owner(ws):
        """Returns the authenticated user, or closes the socket as a policy violation and returns None."""
        try:
            return authenticate(ws.headers.get('x-api-key'), ws.headers.get('x-user-id'))
        except HTTPException:
            await ws.close(code=1008)
            return None

    def disk_available():
        s = app.state.settings
        if shutil.disk_usage(s.data_dir).free < s.min_free_bytes:
            raise HTTPException(507, 'Disk reserve reached; retry after storage is available')

    def job_identity(meeting_id: str | None = None, session_id: str | None = None, workflow_id: str | None = None,
                     stage: str | None = None, attempt: int = 0, idempotency_key: str | None = None,
                     header_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None):
        """Optional identity fields from the query string; the key may also come as an Idempotency-Key header."""
        if header_key is not None and idempotency_key is not None and header_key != idempotency_key:
            raise HTTPException(422, 'Idempotency-Key header and idempotency_key query value differ')
        try:
            return JobIdentity(meeting_id=meeting_id, session_id=session_id, workflow_id=workflow_id, stage=stage,
                               attempt=attempt, idempotency_key=idempotency_key or header_key)
        except ValidationError as exc:
            raise HTTPException(422, 'Invalid job identity: ' + str(exc)) from exc

    def blob_http(exc):
        headers = {'Retry-After': str(RETRY_AFTER_SEC)} if exc.status in (429, 507) else None
        return HTTPException(exc.status, {'error': exc.code, 'message': str(exc), **exc.details}, headers=headers)

    async def blob_call(function, *args):
        # BlobStore does blocking file and SQLite work: keep it off the event loop.
        try:
            return await asyncio.to_thread(function, *args)
        except BlobError as exc:
            raise blob_http(exc) from exc

    def submit(user, kind, payload, job_id=None, identity=None, input_digest=None):
        disk_available()
        fields = identity.store_fields() if identity else {}
        try:
            result = app.state.service.submit_job(user, kind, payload, job_id=job_id, input_digest=input_digest,
                                                  **fields)
        except Overloaded as exc:
            raise HTTPException(exc.status, exc.body(), headers={'Retry-After': str(int(exc.retry_after))}) from exc
        except CapacityError as exc:
            raise HTTPException(429, str(exc), headers={'Retry-After': str(RETRY_AFTER_SEC)}) from exc
        except StaleAttemptError as exc:
            raise HTTPException(409, {'error': 'stale_attempt', 'message': str(exc),
                                      'current_attempt': exc.current_attempt}) from exc
        except IdempotencyConflictError as exc:
            raise HTTPException(409, {'error': 'idempotency_conflict', 'message': str(exc),
                                      'job_id': exc.job_id}) from exc
        except BlobError as exc:
            raise blob_http(exc) from exc
        job_id = result['job_id']
        return {'job_id': job_id, 'status': result['status'], 'duplicate': result['duplicate'],
                'superseded': result['superseded'], 'status_url': f'/v1/jobs/{job_id}',
                'events_url': f'/v1/jobs/{job_id}/events'}

    @app.get('/healthz')
    async def health():
        service = getattr(app.state, 'service', None)
        draining = bool(service and service.draining)
        return {'status': 'draining' if draining else 'ok', 'accepting': not draining}

    @app.get('/v1/status')
    async def status(user=Depends(owner)):
        s = app.state.settings
        return {'slots': s.slots, 'llm_slots': s.llm_slots, 'live_sessions': s.live_sessions, 'jobs': app.state.service.store.counts(),
                'resources': app.state.service.resource_status()}

    @app.post('/v1/transcriptions', status_code=202)
    async def transcribe(request: Request, options: Annotated[TranscriptionOptions, Query()],
                         identity: Annotated[JobIdentity, Depends(job_identity)], user=Depends(owner)):
        # Raw body upload avoids multipart parser buffering and permits an incremental byte limit.
        s, service = app.state.settings, app.state.service
        if app.state.uploads >= s.max_uploads:
            raise HTTPException(429, 'Upload capacity reached', headers={'Retry-After': str(RETRY_AFTER_SEC)})
        disk_available()
        app.state.uploads += 1
        job_id = uuid.uuid4().hex
        folder = service.folder(job_id)
        accepted = False
        try:
            folder.mkdir(parents=True)
            size = 0
            digest = hashlib.sha256()
            async with asyncio.timeout(UPLOAD_TIMEOUT_SEC):
                with (folder / 'audio').open('wb') as target:
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > s.max_upload_bytes:
                            raise HTTPException(413, 'Audio upload too large')
                        disk_available()
                        digest.update(chunk)
                        await asyncio.to_thread(target.write, chunk)
            if not size:
                raise HTTPException(400, 'Empty audio')
            response = submit(user, 'transcription', options.model_dump(), job_id, identity, digest.hexdigest())
            # A duplicate points at the earlier job and its audio; this upload is not needed.
            accepted = not response['duplicate']
            return response
        except TimeoutError as exc:
            raise HTTPException(408, 'Upload timed out') from exc
        finally:
            app.state.uploads -= 1
            if not accepted and folder.exists():
                await asyncio.to_thread(shutil.rmtree, folder)

    # --- artifacts (T06): resumable, verified, owner-scoped temporary audio -------------------------------------

    @app.post('/v1/artifacts', status_code=201)
    async def create_artifact(request: Request, user=Depends(owner)):
        body = await read_json(request, ArtifactUpload, STAGE_BODY_LIMIT)
        return await blob_call(app.state.service.blobs.init_upload, user, body.size, body.sha256, body.meeting_id)

    @app.put('/v1/artifacts/{artifact_id}/chunks')
    async def upload_chunk(artifact_id: str, request: Request, offset: int = Query(ge=0), user=Depends(owner)):
        # Bounded memory: one chunk (blob_chunk_bytes) at most; larger bodies are rejected while streaming.
        limit = app.state.settings.blob_chunk_bytes
        data = bytearray()
        try:
            async with asyncio.timeout(UPLOAD_TIMEOUT_SEC):
                async for part in request.stream():
                    data.extend(part)
                    if len(data) > limit:
                        raise HTTPException(413, {'error': 'chunk_too_large', 'message': 'Chunk too large',
                                                  'max_chunk_bytes': limit})
        except TimeoutError as exc:
            raise HTTPException(408, 'Chunk upload timed out') from exc
        return await blob_call(app.state.service.blobs.write_chunk, user, artifact_id, offset, bytes(data))

    @app.get('/v1/artifacts/{artifact_id}')
    async def artifact_status(artifact_id: str, user=Depends(owner)):
        return await blob_call(app.state.service.blobs.status, user, artifact_id)

    @app.post('/v1/artifacts/{artifact_id}/commit')
    async def commit_artifact(artifact_id: str, user=Depends(owner)):
        return await blob_call(app.state.service.blobs.commit, user, artifact_id)

    @app.delete('/v1/artifacts/{artifact_id}', status_code=204)
    async def delete_artifact(artifact_id: str, user=Depends(owner)):
        await blob_call(app.state.service.blobs.abort, user, artifact_id)

    @app.post('/v1/artifacts/{artifact_id}/transcriptions', status_code=202)
    async def transcribe_artifact(artifact_id: str, options: Annotated[TranscriptionOptions, Query()],
                                  identity: Annotated[JobIdentity, Depends(job_identity)], user=Depends(owner)):
        # The committed artifact is pinned by submit_job and hardlinked into the job folder: no copy, no re-upload.
        return await start_job(user, 'transcription', options, identity, artifact_id=artifact_id)

    async def read_json(request, schema, limit):
        # Reject before building a large JSON object.
        raw = bytearray()
        try:
            async with asyncio.timeout(JSON_TIMEOUT_SEC):
                async for chunk in request.stream():
                    raw.extend(chunk)
                    if len(raw) > limit:
                        raise HTTPException(413, 'JSON body too large')
        except TimeoutError as exc:
            raise HTTPException(408, 'Chat upload timed out') from exc
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            raise HTTPException(422, 'Invalid request: ' + str(exc)) from exc

    @app.post('/v1/llm/chat', status_code=202)
    async def chat(request: Request, identity: Annotated[JobIdentity, Depends(job_identity)], user=Depends(owner)):
        return await start_job(user, 'llm', await read_json(request, ChatRequest, CHAT_BODY_LIMIT), identity)

    @app.post('/v1/llm/notes', status_code=202)
    async def notes(request: Request, identity: Annotated[JobIdentity, Depends(job_identity)], user=Depends(owner)):
        return await start_job(user, 'notes', await read_json(request, NotesRequest, NOTES_BODY_LIMIT), identity)

    def stage_input(user, job_id, kind, identity=None):
        """The caller's completed job a stage reads. Another owner's job is reported as missing. Errors carry a
        stable code and `recoverable`: whether the same request can succeed later without new inputs."""
        job = app.state.service.store.get(job_id, user)
        if job is None:
            raise HTTPException(404, {'error': 'source_not_found', 'message': 'Source job not found',
                                      'source_job_id': job_id, 'recoverable': False})
        if job['kind'] != kind:
            raise HTTPException(409, {'error': 'source_wrong_kind', 'message': f'Source job is not a {kind} job',
                                      'source_job_id': job_id, 'recoverable': False})
        if job['status'] != 'completed' or not job.get('result'):
            raise HTTPException(409, {'error': 'source_not_completed', 'message': 'Source job has not completed',
                                      'source_job_id': job_id, 'source_status': job['status'],
                                      'recoverable': job['status'] in ('queued', 'running')})
        meeting = identity.meeting_id if identity else None
        if meeting and job.get('meeting_id') and job['meeting_id'] != meeting:
            raise HTTPException(409, {'error': 'meeting_mismatch', 'message': 'Source job belongs to another meeting',
                                      'source_job_id': job_id, 'recoverable': False})
        return job

    async def start_job(user, kind, body, identity, artifact_id=None):
        """Submits one independently requested stage from a validated body; shared by HTTP and /v1/ai.
        Inputs are checked here, at admission, so a missing or expired dependency is a structured error now
        instead of a failed job later. No stage ever starts another: AdonisJS sequences them."""
        if kind == 'transcription':
            # The committed artifact is pinned by submit_job and hardlinked into the job folder.
            info = await blob_call(app.state.service.blobs.status, user, artifact_id)
            payload = {**body.model_dump(), 'artifact_id': artifact_id}
            return submit(user, kind, payload, identity=identity, input_digest=info['sha256'])
        if kind == 'diarization':
            source = stage_input(user, body.source_job_id, 'transcription', identity)
            if await asyncio.to_thread(app.state.service.source_audio, user, source) is None:
                raise HTTPException(410, {'error': 'source_audio_expired', 'recoverable': False,
                                          'message': 'The recording of the source transcription is no longer '
                                                     'available; upload it again and run a new transcription',
                                          'source_job_id': body.source_job_id})
            payload = {**body.model_dump(), 'language': source['result'].get('language')
                       or source['payload'].get('language')}
            return submit(user, kind, payload, identity=identity)
        if kind == 'merge':
            diarized = stage_input(user, body.diarization_job_id, 'diarization', identity)
            origin = diarized['payload'].get('source_job_id')
            transcription_id = body.transcription_job_id or origin
            if transcription_id != origin:
                raise HTTPException(409, {'error': 'source_mismatch', 'recoverable': False,
                                          'message': 'Diarization was not made from this transcription'})
            stage_input(user, transcription_id, 'transcription', identity)
            payload = {'diarization_job_id': body.diarization_job_id, 'transcription_job_id': transcription_id}
            return submit(user, kind, payload, identity=identity)
        if kind == 'notes':
            payload = body.model_dump(exclude={'source_job_id'})
            if body.source_job_id:
                merged = stage_input(user, body.source_job_id, 'merge', identity)
                try:
                    payload['transcript'] = stages.transcript_text(merged['result'])
                except ValueError as exc:
                    raise HTTPException(422, {'error': 'source_unusable', 'message': str(exc),
                                              'source_job_id': body.source_job_id, 'recoverable': False}) from exc
            return submit(user, kind, payload, identity=identity)
        return submit(user, kind, body.model_dump(), identity=identity)   # llm

    # Each stage is started only by the caller (AdonisJS controls the workflow); none starts the next one.
    @app.post('/v1/diarizations', status_code=202)
    async def diarization(request: Request, identity: Annotated[JobIdentity, Depends(job_identity)],
                          user=Depends(owner)):
        body = await read_json(request, DiarizationRequest, STAGE_BODY_LIMIT)
        return await start_job(user, 'diarization', body, identity)

    @app.post('/v1/merges', status_code=202)
    async def merge(request: Request, identity: Annotated[JobIdentity, Depends(job_identity)], user=Depends(owner)):
        body = await read_json(request, MergeRequest, STAGE_BODY_LIMIT)
        return await start_job(user, 'merge', body, identity)

    @app.get('/v1/models')
    async def models(user=Depends(owner)):
        # T13A: Ollama is the only LLM provider. The configured tag is reported as-is (never swapped);
        # whether it is pulled is only known to Ollama, so a missing model surfaces as llm_model_missing on use.
        s = app.state.settings
        return {'provider': s.llm_provider, 'selected_model': s.llm_model,
                'llm': [{'id': s.llm_model, 'provider': s.llm_provider, 'selected': True, 'installed': None}],
                'transcription': {'live': s.live_model, 'final': s.final_model, 'device': s.device}}

    @app.get('/v1/jobs/{job_id}')
    async def get_job(job_id: str, user=Depends(owner)):
        job = app.state.service.store.get(job_id, user)
        if job is None:
            raise HTTPException(404, 'Job not found')
        return {key: job[key] for key in ('id', 'kind', 'status', 'queue_position', 'result', 'error', 'created', 'updated')}

    @app.delete('/v1/jobs/{job_id}')
    async def cancel_job(job_id: str, wait: float = 2.0, user=Depends(owner)):
        """Cancels a queued or running job. Idempotent; a finished job is left untouched. `wait` (0-30 s) is how
        long to wait for the engine to confirm the work stopped; 'confirmed' false means it is still stopping
        (or could not be confirmed) even though no result will be published."""
        outcome = await app.state.service.cancel_job(user, job_id, wait=max(0.0, min(wait, 30.0)))
        if outcome is None:
            raise HTTPException(404, 'Job not found')
        return outcome

    @app.websocket('/v1/jobs/{job_id}/events')
    async def job_events(ws: WebSocket, job_id: str):
        user = await ws_owner(ws)
        if user is None:
            return
        service = app.state.service
        if service.store.get(job_id, user) is None:
            await ws.close(code=1008)
            return
        hub = service.events
        after_seq, epoch = _cursor(ws.query_params)
        try:
            # Registration and replay are one synchronous step: nothing published after it is missed.
            subscription = hub.subscribe(job_id, user, after_seq=after_seq, epoch=epoch)
        except SubscriptionLimit:
            await ws.close(code=1013)
            return
        except PermissionError:
            await ws.close(code=1008)
            return
        tasks = []
        try:
            initial = _initial_messages(service, subscription, job_id, user, after_seq)
            await ws.accept()

            async def send_events():
                sent = max([m.get('seq') or 0 for m in initial] + [
                    after_seq if subscription.replay_status == REPLAY_OK else 0])
                for message in initial:
                    async with asyncio.timeout(WS_SEND_TIMEOUT_SEC):
                        await ws.send_json(message)
                    if message['type'] in TERMINAL_TYPES:
                        await ws.close(code=1000)
                        return
                while True:
                    item = await subscription.get(timeout=HEARTBEAT_SEC)
                    if item is None:
                        if subscription.closed:   # stream dropped by retention or idle prune
                            await ws.close(code=1001)
                            return
                        messages = [{'type': 'heartbeat', 'job_id': job_id}]
                    elif isinstance(item, tuple):   # overflow: the backlog was dropped, resync from the store
                        messages = _resync(service, job_id, user, item[1], None)
                    elif item.seq <= sent:
                        continue   # duplicate-safe: already delivered by replay or a snapshot
                    else:
                        messages = [item.wire(hub.epoch)]
                    for message in messages:
                        async with asyncio.timeout(WS_SEND_TIMEOUT_SEC):
                            await ws.send_json(message)
                        sent = max(sent, message.get('seq') or 0)
                        if message['type'] in TERMINAL_TYPES:
                            await ws.close(code=1000)
                            return

            async def receive_disconnect():
                while True:
                    message = await ws.receive()
                    if message['type'] == 'websocket.disconnect':
                        return

            tasks = [asyncio.create_task(send_events()), asyncio.create_task(receive_disconnect())]
            await _first_completed(tasks)
        except (WebSocketDisconnect, OSError, RuntimeError, TimeoutError):
            pass
        finally:
            await _shutdown(ws, tasks, subscription.close)

    @app.websocket('/v1/live')
    async def live(ws: WebSocket):
        user = await ws_owner(ws)
        if user is None:
            return
        try:
            options = TranscriptionOptions.model_validate(dict(ws.query_params))
        except ValidationError:
            await ws.close(code=1008)
            return
        s, service = app.state.settings, app.state.service
        await ws.accept()
        if len(service.sessions) >= s.max_live_connections:
            await ws.send_json({'type': 'retry', 'retry_after': RETRY_AFTER_SEC, 'message': 'Live connection limit reached'})
            await ws.close(code=1013)
            return
        job_id = uuid.uuid4().hex
        session = LiveSession(ws, s)
        service.sessions[job_id] = session
        tasks = []
        try:
            info = submit(user, 'live', options.model_dump(), job_id)
            await session.emit({'type': 'queued', **info})
            tasks = [asyncio.create_task(session.receive()), asyncio.create_task(session.finished.wait())]
            await _first_completed(tasks)
        except HTTPException as exc:
            await session.emit({'type': 'retry', 'message': exc.detail, 'retry_after': RETRY_AFTER_SEC})
        except ConnectionError:
            service.store.finish(job_id, 'cancelled', error='Client disconnected')
        except Exception as exc:
            service.store.finish(job_id, 'cancelled', error='Live connection ended before completion')
            try:
                await session.emit({'type': 'error', 'message': str(exc)})
            except Exception:
                pass
        finally:
            session.disconnected.set()
            service.sessions.pop(job_id, None)
            service.store.finish(job_id, 'cancelled', error='Live connection closed')
            await _shutdown(ws, tasks)

    register_ai_socket(app, check_key=check_key, check_owner=check_owner, start_job=start_job,
                       blob_call=blob_call)
    return app
