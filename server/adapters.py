"""External process and local LLM adapters; no shell interpolation."""
import asyncio
import json
import logging
import os
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


class Transcriber(Protocol):
    async def transcribe(self, folder: Path, payload: dict) -> dict: ...


class LanguageModel(Protocol):
    async def chat(self, payload: dict) -> dict: ...
    async def notes(self, payload: dict) -> dict: ...


class Ollama:
    """Local Ollama HTTP adapter; shares the queue budget with Whisper and GGUF jobs."""
    def __init__(self, settings):
        self.settings = settings

    async def start(self):
        s = self.settings
        if not getattr(s, 'preload_models', True) or s.llm_keep_alive == 0:
            return
        try:
            log.info('Preloading Ollama model (%s)...', s.llm_model)
            async with httpx.AsyncClient(base_url=s.ollama_url, timeout=300, trust_env=False) as client:
                response = await client.post('/api/chat', json={
                    'model': s.llm_model,
                    'messages': [],
                    'stream': False,
                    'keep_alive': s.llm_keep_alive,
                    'options': {'num_ctx': s.llm_context},
                })
                response.raise_for_status()
                value = response.json()
                if value.get('error'):
                    raise RuntimeError(value['error'])
            log.info('Ollama model preloaded (%s, keep_alive=%r)', s.llm_model, s.llm_keep_alive)
        except Exception as exc:
            log.warning('Could not preload Ollama model %s: %s', s.llm_model, exc)

    async def chat(self, payload):
        s = self.settings
        context = min(payload.get('context_size', s.llm_context), s.llm_context)
        options = {'num_predict': payload['max_tokens'], 'num_ctx': context,
                   'temperature': payload['temperature']}
        if not payload.get('use_gpu', True):
            options['num_gpu'] = 0
        async with httpx.AsyncClient(base_url=s.ollama_url, timeout=s.job_timeout, trust_env=False) as client:
            response = await client.post('/api/chat', json={
                'model': s.llm_model, 'messages': payload['messages'], 'stream': False,
                'options': options, 'keep_alive': s.llm_keep_alive,
            })
            response.raise_for_status()
            value = response.json()
            if value.get('error'):
                raise RuntimeError(value['error'])
            return value

    async def notes(self, payload):
        from .notes import NotesFlow
        adapter = self

        class RemoteModel:
            @staticmethod
            def tokenize(text, add_bos=False):
                # Ollama has no tokenizer endpoint. UTF-8 byte count deliberately overestimates tokens.
                return range(len(text))

            @staticmethod
            def reset():
                pass

            async def create_chat_completion(self, **request):
                response = await adapter.chat({**payload, **request})
                return {'choices': [{'message': response['message'],
                                     'finish_reason': response.get('done_reason', 'stop')}]}

        context = min(payload.get('context_size', self.settings.llm_context), self.settings.llm_context)
        result = await NotesFlow(RemoteModel(), context, -1 if payload.get('use_gpu', True) else 0).arun(payload)
        result.update(runtime='ollama', token_budget_method='conservative_utf8_bytes', gpuLayers=None)
        result['summary'] = f"{result['mode']}, {result['calls']} call(s), context {context}, Ollama-managed device"
        return result


def create_language_model(settings):
    return Ollama(settings) if settings.llm_provider == 'ollama' else LocalLlama(settings)


class _PersistentStdin:
    def __init__(self, writer: asyncio.StreamWriter):
        self._writer = writer
        self._closed = False

    def write(self, data: bytes):
        self._writer.write(data)

    async def drain(self):
        await self._writer.drain()

    def close(self):
        if not self._closed:
            self._closed = True
            if self._writer.can_write_eof():
                try:
                    self._writer.write_eof()
                except OSError:
                    self._writer.close()
            else:
                self._writer.close()

    async def wait_closed(self):
        pass


class _PersistentStdout:
    def __init__(self, reader: asyncio.StreamReader, owner):
        self._reader = reader
        self._owner = owner

    async def readline(self) -> bytes:
        line = await self._reader.readline()
        if line:
            try:
                event = json.loads(line)
                if event.get('type') == 'done':
                    self._owner.returncode = event.get('code', 0)
                elif event.get('type') == 'error':
                    self._owner.returncode = event.get('code', 1)
            except ValueError:
                pass
        elif self._owner.returncode is None:
            self._owner.returncode = 1
        return line


class _PersistentLiveProcess:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self.stdin = _PersistentStdin(writer)
        self.stdout = _PersistentStdout(reader, self)
        self.returncode: int | None = None

    async def wait(self) -> int:
        while self.returncode is None:
            line = await self.stdout.readline()
            if not line:
                break
        return 1 if self.returncode is None else self.returncode

    def terminate(self):
        self._writer.close()

    def kill(self):
        self._writer.close()


class WhisperEngine:
    def __init__(self, settings):
        self.settings = settings
        self._worker_proc = None
        self._worker_port: int | None = None
        self._worker_lock = asyncio.Lock()

    def _find_worker_python(self) -> Path | None:
        s = self.settings
        if not getattr(s, 'preload_models', True):
            return None
        if not s.engine.name.startswith('whisperx'):
            return None
        if getattr(s, 'worker_python', None):
            p = Path(s.worker_python)
            if not p.is_file():
                raise RuntimeError(f'Configured worker Python is missing: {p}; rerun setup.py')
            return p
        roots = [
            r for r in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[3])
            if (r / 'src' / 'whisperx_cli.py').is_file()
        ] or [Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[3]]
        candidates = [
            *(r / '.venv' / 'Scripts' / 'python.exe' for r in roots),
            *(r / '.venv' / 'bin' / 'python' for r in roots),
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    async def start(self):
        async with self._worker_lock:
            if self._worker_proc is not None and self._worker_proc.returncode is None:
                return
            python_exe = self._find_worker_python()
            if python_exe is None:
                return
            worker_script = Path(__file__).resolve().with_name('whisper_worker.py')
            s = self.settings
            log.info('Preloading Whisper models via persistent worker (%s)...', s.final_model)
            proc = await asyncio.create_subprocess_exec(
                str(python_exe),
                str(worker_script),
                '--model-dir', str(s.models),
                '--engine-dir', str(s.engine.parent),
                '--final-model', self.resolve_model(live=False),
                '--live-model', self.resolve_model(live=True),
                '--device', s.device,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=1024 * 1024,
            )
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=300)
            if not line:
                err = (await proc.stderr.read()).decode('utf-8', errors='replace')
                proc.kill()
                await proc.wait()
                raise RuntimeError(f'Persistent Whisper worker failed to start: {err}')
            info_msg = json.loads(line)
            if info_msg.get('type') != 'worker_ready':
                raise RuntimeError(f'Unexpected worker startup message: {info_msg}')
            self._worker_proc = proc
            self._worker_port = int(info_msg['port'])
            log.info(
                'Whisper worker ready on port %d (device=%s, preloaded=%s)',
                self._worker_port,
                info_msg.get('device'),
                info_msg.get('preloaded'),
            )

    async def stop(self):
        async with self._worker_lock:
            proc = self._worker_proc
            self._worker_proc = None
            self._worker_port = None
            if proc is not None and proc.returncode is None:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 5)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()

    async def _ensure_worker(self) -> int | None:
        if self._worker_proc is None or self._worker_proc.returncode is not None:
            await self.start()
        return self._worker_port

    def resolve_model(self, live=False):
        s = self.settings
        candidates = [s.live_model, s.final_model] if live else [s.final_model, s.live_model]
        for name in candidates:
            folder = s.models / name
            if (folder / 'config.json').exists() and any(
                (folder / weight).is_file() for weight in ('model.bin', 'weights.safetensors', 'weights.npz')
            ):
                return name
        return candidates[0]  # Let the engine report its normal missing-model error.

    def arguments(self, folder, payload):
        s = self.settings
        args = [str(s.engine), '--model_dir', str(s.models), '--model', self.resolve_model(),
                '--device', payload.get('_device', s.device), '--output_dir', str(folder), '--output_format', 'json']
        if payload.get('language'):
            args += ['--language', payload['language']]
        if payload.get('num_speakers'):
            args += ['--num_speakers', str(payload['num_speakers'])]
        if not payload.get('diarize', True):
            args += ['--no_diarize']
        return args

    @asynccontextmanager
    async def process(self, folder, payload, live=False):
        port = await self._ensure_worker() if live else None
        if port is not None and live:
            reader, writer = await asyncio.open_connection('127.0.0.1', port)
            proc = _PersistentLiveProcess(reader, writer)
            header = {
                'cmd': 'live',
                'folder': str(folder),
                'payload': {
                    **payload,
                    '_model': self.resolve_model(live=False),
                    '_live_model': self.resolve_model(live=True),
                },
            }
            writer.write((json.dumps(header) + '\n').encode('utf-8'))
            await writer.drain()
            try:
                yield proc
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass
            return

        args = self.arguments(folder, payload)
        args += ['--stream', '--live_model', self.resolve_model(live=True), '--stream_rate', '16000',
                 '--stream_format', 's16le', '--name', 'recording'] if live else [str(folder / 'audio')]
        # Log to disk instead of an unbounded in-memory stderr buffer.
        with (folder / 'engine.log').open('ab') as log_f:
            proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.PIPE if live else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=log_f,
                limit=1024 * 1024,
            )
            try:
                yield proc
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), 5)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
                if proc.stdin:
                    try:
                        await proc.stdin.wait_closed()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                if proc.stdout:
                    while await proc.stdout.read(65536):
                        pass

    supports_progress = True

    async def transcribe(self, folder, payload, on_progress=None):
        port = await self._ensure_worker()
        if port is not None:
            reader, writer = await asyncio.open_connection('127.0.0.1', port)
            try:
                header = {
                    'cmd': 'transcribe',
                    'folder': str(folder),
                    'payload': {**payload, '_model': self.resolve_model(live=False)},
                }
                writer.write((json.dumps(header) + '\n').encode('utf-8'))
                await writer.drain()
                while True:
                    line = await reader.readline()
                    if not line:
                        raise RuntimeError('Persistent Whisper worker closed connection unexpectedly')
                    event = json.loads(line)
                    if event.get('type') == 'progress' and on_progress:
                        on_progress(event)
                    if event.get('type') == 'done':
                        break
                    if event.get('type') == 'error':
                        raise RuntimeError(event.get('message', 'Transcription failed; inspect engine.log'))
                return json.loads((folder / 'audio.json').read_text(encoding='utf-8'))
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass

        for device in ([self.settings.device, 'cpu'] if self.settings.device != 'cpu' else ['cpu']):
            (folder / 'audio.json').unlink(missing_ok=True)
            async with self.process(folder, {**payload, '_device': device}) as proc:
                with (folder / 'engine.log').open('ab') as log_file:
                    while line := await proc.stdout.readline():
                        log_file.write(line)
                        if line.startswith(b'PROGRESS ') and on_progress:
                            try:
                                value = int(line.split()[1])
                            except (ValueError, IndexError):
                                continue
                            on_progress({'type': 'progress', 'stage': 'processing', 'value': value})
                code = await proc.wait()
            if code == 0:
                break
            if code != 5 or device == 'cpu':
                raise RuntimeError(f'Engine exited with code {code}; inspect engine.log')
        return json.loads((folder / 'audio.json').read_text(encoding='utf-8'))


class LocalLlama:
    """One isolated llama.cpp process per job; native crashes cannot terminate the API."""
    def __init__(self, settings):
        self.settings = settings

    async def chat(self, payload):
        return await self.run('chat', payload)

    async def notes(self, payload):
        return await self.run('notes', payload)

    async def run(self, kind, payload):
        from .catalog import LLM_MODELS
        s = self.settings
        model = s.llm_path or s.data_dir / 'llm' / LLM_MODELS[s.llm_model].filename
        if not model.is_file():
            raise RuntimeError('GGUF model is missing; run setup.py first')
        context = min(payload.get('context_size', s.llm_context), s.llm_context)
        layers = s.llm_gpu_layers if payload.get('use_gpu', True) else 0
        # Both attempts stay inside the same queue slot and overall job timeout.
        attempts = [layers, 0] if layers != 0 else [0]
        with tempfile.TemporaryDirectory(prefix='llm-', dir=s.data_dir) as temp:
            folder = Path(temp)
            source, result = folder / 'request.json', folder / 'result.json'
            for gpu_layers in attempts:
                source.write_text(json.dumps({'kind': kind, 'payload': payload, 'model': str(model),
                                              'context': context, 'gpu_layers': gpu_layers}), encoding='utf-8')
                with (folder / 'worker.log').open('wb') as log:
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable, '-m', 'server.llm_worker', str(source), str(result),
                        cwd=str(Path(__file__).resolve().parents[1]),
                        stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=log,
                    )
                    try:
                        code = await proc.wait()
                    finally:
                        if proc.returncode is None:
                            proc.terminate()
                            try:
                                await asyncio.wait_for(proc.wait(), 5)
                            except asyncio.TimeoutError:
                                proc.kill()
                                await proc.wait()
                if code == 0:
                    return json.loads(result.read_text(encoding='utf-8'))
                if code == 2 or gpu_layers == 0:
                    # Bounded diagnostics go to the server log, not the client response.
                    with (folder / 'worker.log').open('rb') as log:
                        log.seek(max(0, log.seek(0, 2) - 4096))
                        detail = log.read().decode('utf-8', errors='replace')
                    raise RuntimeError(f'Local LLM worker exited {code}: {detail}')
