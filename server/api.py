import asyncio
import hmac
import shutil
import unicodedata
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from filelock import FileLock
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .adapters import create_language_model, WhisperEngine
from .config import Settings
from .live import LiveSession
from .service import InferenceService
from .store import CapacityError


class TranscriptionOptions(BaseModel):
    language: str | None = Field(default=None, pattern=r'^[a-z]{2,3}$')
    diarize: bool = True
    num_speakers: int | None = Field(default=None, ge=1, le=32)

    @field_validator('language', mode='before')
    @classmethod
    def normalize_language(cls, value):
        if isinstance(value, str):
            value = value.strip().lower()
            return None if value == 'auto' else value
        return value


class Message(BaseModel):
    role: Literal['system', 'user', 'assistant']
    content: str = Field(min_length=1, max_length=16000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=1024, ge=1, le=4096)
    temperature: float = Field(default=.7, ge=0, le=2)
    use_gpu: bool = True
    context_size: int = Field(default=16384, ge=4096, le=32768)

    @model_validator(mode='after')
    def bounded_prompt(self):
        if sum(len(m.content) for m in self.messages) > 16000:
            raise ValueError('Total prompt must be at most 16000 characters')
        return self


class NotesRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=1000000)
    language: str = Field(default='auto', min_length=1, max_length=80)
    template: str | None = Field(default=None, max_length=8000)
    max_tokens: int = Field(default=2048, ge=1, le=4096)
    temperature: float = Field(default=.3, ge=0, le=2)
    use_gpu: bool = True
    context_size: int = Field(default=16384, ge=4096, le=32768)

    @field_validator('language')
    @classmethod
    def validate_language(cls, value):
        value = value.strip()
        if not value or not any(c.isalpha() for c in value) or not all(
            c.isalnum() or c in " -_()'" or unicodedata.category(c).startswith('M')
            for c in value
        ):
            raise ValueError('Use a language name, language code, or auto')
        return 'auto' if value.casefold() == 'auto' else value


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
                await service.stop()

    app = FastAPI(title='Ilvi local inference service', lifespan=lifespan)

    def authenticate(key, owner):
        if not key or not hmac.compare_digest(key, app.state.settings.api_key):
            raise HTTPException(401, 'Invalid service API key')
        if not owner or len(owner) > 128 or any(ord(c) < 32 for c in owner):
            raise HTTPException(400, 'X-User-ID must contain 1..128 printable characters')
        return owner

    def owner(x_api_key: str = Header(default=''), x_user_id: str = Header(default='')):
        return authenticate(x_api_key, x_user_id)

    def disk_available():
        s = app.state.settings
        if shutil.disk_usage(s.data_dir).free < s.min_free_bytes:
            raise HTTPException(507, 'Disk reserve reached; retry after storage is available')

    def submit(user, kind, payload, job_id=None):
        disk_available()
        try:
            job_id = app.state.service.store.submit(user, kind, payload, job_id)
        except CapacityError as exc:
            raise HTTPException(429, str(exc), headers={'Retry-After': '10'}) from exc
        return {'job_id': job_id, 'status': 'queued', 'status_url': f'/v1/jobs/{job_id}',
                'events_url': f'/v1/jobs/{job_id}/events'}

    @app.get('/healthz')
    async def health():
        return {'status': 'ok'}

    @app.get('/v1/status')
    async def status(user=Depends(owner)):
        return {'slots': app.state.settings.slots, 'jobs': app.state.service.store.counts()}

    @app.post('/v1/transcriptions', status_code=202)
    async def transcribe(request: Request, options: Annotated[TranscriptionOptions, Query()], user=Depends(owner)):
        # Raw body upload avoids multipart parser buffering and permits an incremental byte limit.
        s, service = app.state.settings, app.state.service
        if app.state.uploads >= s.max_uploads:
            raise HTTPException(429, 'Upload capacity reached', headers={'Retry-After': '10'})
        disk_available()
        app.state.uploads += 1
        job_id = uuid.uuid4().hex
        folder = service.folder(job_id)
        accepted = False
        try:
            folder.mkdir(parents=True)
            size = 0
            async with asyncio.timeout(600):
                with (folder / 'audio').open('wb') as target:
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > s.max_upload_bytes:
                            raise HTTPException(413, 'Audio upload too large')
                        disk_available()
                        await asyncio.to_thread(target.write, chunk)
            if not size:
                raise HTTPException(400, 'Empty audio')
            response = submit(user, 'transcription', options.model_dump(), job_id)
            accepted = True
            return response
        except TimeoutError as exc:
            raise HTTPException(408, 'Upload timed out') from exc
        finally:
            app.state.uploads -= 1
            if not accepted and folder.exists():
                await asyncio.to_thread(shutil.rmtree, folder)

    async def read_json(request, schema, limit):
        # Reject before building a large JSON object.
        raw = bytearray()
        try:
            async with asyncio.timeout(30):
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
    async def chat(request: Request, user=Depends(owner)):
        payload = await read_json(request, ChatRequest, 128 * 1024)
        return submit(user, 'llm', payload.model_dump())

    @app.post('/v1/llm/notes', status_code=202)
    async def notes(request: Request, user=Depends(owner)):
        payload = await read_json(request, NotesRequest, 6 * 1024 * 1024)
        return submit(user, 'notes', payload.model_dump())

    @app.get('/v1/models')
    async def models(user=Depends(owner)):
        from .catalog import LLM_MODELS
        s = app.state.settings
        return {'provider': s.llm_provider, 'selected_model': s.llm_model,
                'llm': [{'id': key, 'filename': model.filename, 'size_bytes': model.size,
                         'selected': s.llm_provider == 'llama_cpp' and key == s.llm_model,
                         'installed': (s.llm_path if key == s.llm_model and s.llm_path else
                                       s.data_dir / 'llm' / model.filename).is_file()}
                        for key, model in LLM_MODELS.items()],
                'transcription': {'live': s.live_model, 'final': s.final_model, 'device': s.device}}

    @app.get('/v1/jobs/{job_id}')
    async def get_job(job_id: str, user=Depends(owner)):
        job = app.state.service.store.get(job_id, user)
        if job is None:
            raise HTTPException(404, 'Job not found')
        return {key: job[key] for key in ('id', 'kind', 'status', 'queue_position', 'result', 'error', 'created', 'updated')}

    @app.websocket('/v1/jobs/{job_id}/events')
    async def job_events(ws: WebSocket, job_id: str):
        try:
            user = authenticate(ws.headers.get('x-api-key'), ws.headers.get('x-user-id'))
        except HTTPException:
            await ws.close(code=1008)
            return
        service = app.state.service
        if service.store.get(job_id, user) is None:
            await ws.close(code=1008)
            return
        if sum(map(len, service.subscribers.values())) >= app.state.settings.max_live_connections:
            await ws.close(code=1013)
            return
        queue = asyncio.Queue(maxsize=1)
        service.subscribers.setdefault(job_id, set()).add(queue)
        tasks = []
        try:
            initial = service.snapshot(job_id, user)
            await ws.accept()

            async def send_events():
                event = initial
                while True:
                    async with asyncio.timeout(30):
                        await ws.send_json(event)
                    if event['type'] in ('done', 'error'):
                        await ws.close(code=1000)
                        return
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        event = {'type': 'heartbeat', 'job_id': job_id}

            async def receive_disconnect():
                while True:
                    message = await ws.receive()
                    if message['type'] == 'websocket.disconnect':
                        return

            tasks = [asyncio.create_task(send_events()), asyncio.create_task(receive_disconnect())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, OSError, RuntimeError, TimeoutError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)
                service.subscribers[job_id].discard(queue)
                if not service.subscribers[job_id]:
                    service.subscribers.pop(job_id)
                try:
                    await ws.close()
                except (RuntimeError, OSError):
                    pass

    @app.websocket('/v1/live')
    async def live(ws: WebSocket):
        try:
            user = authenticate(ws.headers.get('x-api-key'), ws.headers.get('x-user-id'))
            options = TranscriptionOptions.model_validate(dict(ws.query_params))
        except (HTTPException, ValidationError):
            await ws.close(code=1008)
            return
        s, service = app.state.settings, app.state.service
        await ws.accept()
        if len(service.sessions) >= s.max_live_connections:
            await ws.send_json({'type': 'retry', 'retry_after': 10, 'message': 'Live connection limit reached'})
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
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except HTTPException as exc:
            await session.emit({'type': 'retry', 'message': exc.detail, 'retry_after': 10})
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
            for task in tasks:
                task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)
                try:
                    await ws.close()
                except (RuntimeError, OSError, WebSocketDisconnect):
                    pass

    return app
