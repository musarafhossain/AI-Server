"""Whisper transcription: a persistent preloaded worker when available, else one engine process per job."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

from ..processes import CancellationUnconfirmed, PersistentLiveProcess, stop_process, worker_connection

log = logging.getLogger(__name__)

WORKER_STARTUP_TIMEOUT_SEC = 300   # model preload can be slow on first run
STREAM_LIMIT = 1024 * 1024         # longest JSON line read from an engine process
EXIT_GPU_UNAVAILABLE = 5           # engine exit code that asks for a CPU retry
WORKER_CANCEL_GRACE_SEC = 30       # how long a cancelled worker job may take to reach its next safe point


class Transcriber(Protocol):
    """What InferenceService needs from a transcription engine.

    Optional, read with getattr so simple test fakes stay small:
      supports_progress: bool  -- transcribe() accepts on_progress=callback
      supports_multiplex: bool -- live sessions may run beside file jobs
      async start() / async stop()
    """
    async def transcribe(self, folder: Path, payload: dict) -> dict: ...


class WhisperEngine:
    supports_progress = True

    def __init__(self, settings):
        self.settings = settings
        self._worker_proc = None
        self._worker_port: int | None = None
        self._worker_low_vram = False
        self._worker_lock = asyncio.Lock()
        self._stderr_task: asyncio.Task | None = None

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
        here = Path(__file__).resolve()
        default_roots = [here.parents[3], here.parents[5]]  # python_server, repo root
        roots = [r for r in default_roots if (r / 'src' / 'whisperx_cli.py').is_file()] or default_roots
        candidates = [
            *(r / '.venv' / 'Scripts' / 'python.exe' for r in roots),
            *(r / '.venv' / 'bin' / 'python' for r in roots),
        ]
        return next((c for c in candidates if c.is_file()), None)

    async def start(self):
        async with self._worker_lock:
            if self._worker_proc is not None and self._worker_proc.returncode is None:
                return
            python_exe = self._find_worker_python()
            if python_exe is None:
                return
            worker_script = Path(__file__).resolve().with_name('worker.py')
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
                limit=STREAM_LIMIT,
            )
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=WORKER_STARTUP_TIMEOUT_SEC)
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
            self._worker_low_vram = bool(info_msg.get('low_vram'))
            # Nothing else reads the pipe, and a full pipe would block the worker on its next write.
            self._stderr_task = asyncio.create_task(self._drain_stderr(proc))
            log.info(
                'Whisper worker ready on port %d (device=%s, preloaded=%s)',
                self._worker_port,
                info_msg.get('device'),
                info_msg.get('preloaded'),
            )

    @staticmethod
    async def _drain_stderr(proc):
        while line := await proc.stderr.readline():
            text = line.decode('utf-8', errors='replace').rstrip()
            if text.startswith(('WARNING', 'ERROR', 'Traceback')):
                log.warning('whisper worker: %s', text)
            else:
                log.debug('whisper worker: %s', text)

    async def stop(self):
        async with self._worker_lock:
            proc = self._worker_proc
            self._worker_proc = None
            self._worker_port = None
            if proc is not None and proc.returncode is None:
                if proc.stdin:
                    proc.stdin.close()
                await stop_process(proc)

    async def _ensure_worker(self) -> int | None:
        if self._worker_proc is None or self._worker_proc.returncode is not None:
            await self.start()
        return self._worker_port

    @property
    def supports_multiplex(self):
        # The persistent worker time-slices many live sessions between file transcriptions;
        # low-VRAM mode loads one model at a time, so it stays strictly sequential.
        return self._worker_port is not None and not self._worker_low_vram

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
        if port is not None:
            header = {'cmd': 'live', 'folder': str(folder),
                      'payload': {**payload, '_model': self.resolve_model(live=False),
                                  '_live_model': self.resolve_model(live=True)}}
            async with worker_connection(port, header) as (reader, writer):
                yield PersistentLiveProcess(reader, writer)
            return

        args = self.arguments(folder, payload)
        args += ['--stream', '--live_model', self.resolve_model(live=True), '--stream_rate', '16000',
                 '--stream_format', 's16le', '--name', 'recording'] if live else [str(folder / 'audio')]
        # Log to disk instead of an unbounded in-memory stderr buffer.
        with (folder / 'engine.log').open('ab') as log_f:
            proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.PIPE if live else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=log_f,
                limit=STREAM_LIMIT,
            )
            try:
                yield proc
            finally:
                if proc.stdin:
                    proc.stdin.close()
                await stop_process(proc)
                if proc.stdin:
                    try:
                        await proc.stdin.wait_closed()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                if proc.stdout:
                    while await proc.stdout.read(65536):
                        pass

    async def transcribe(self, folder, payload, on_progress=None):
        port = await self._ensure_worker()
        if port is not None:
            await self._run_on_worker(port, 'transcribe', folder, payload, on_progress)
        else:
            await self._transcribe_in_process(folder, payload, on_progress)
        return json.loads((folder / 'audio.json').read_text(encoding='utf-8'))

    async def diarize(self, folder, payload, transcript, on_progress=None):
        """Speaker labels for an existing transcript of folder/audio. The persistent worker aligns and labels
        the given words; without it the engine has no separate speaker step, so the file is transcribed
        again with diarization (slower, same output format)."""
        port = await self._ensure_worker()
        if port is not None:
            (folder / 'transcript.json').write_text(json.dumps(transcript, ensure_ascii=False), encoding='utf-8')
            await self._run_on_worker(port, 'diarize', folder, payload, on_progress)
            return json.loads((folder / 'diarized.json').read_text(encoding='utf-8'))
        await self._transcribe_in_process(folder, {**payload, 'diarize': True}, on_progress)
        return json.loads((folder / 'audio.json').read_text(encoding='utf-8'))

    async def _run_on_worker(self, port, cmd, folder, payload, on_progress):
        header = {'cmd': cmd, 'folder': str(folder),
                  'payload': {**payload, '_model': self.resolve_model(live=False)}}
        async with worker_connection(port, header) as (reader, writer):
            try:
                while True:
                    line = await reader.readline()
                    if not line:
                        raise RuntimeError('Persistent Whisper worker closed connection unexpectedly')
                    event = json.loads(line)
                    if event.get('type') == 'progress' and on_progress:
                        on_progress(event)
                    if event.get('type') == 'done':
                        return
                    if event.get('type') == 'error':
                        raise RuntimeError(event.get('message', f'{cmd} failed; inspect engine.log'))
            except asyncio.CancelledError:
                if not await self._confirm_worker_stop(reader, writer):
                    proc = self._worker_proc
                    raise CancellationUnconfirmed(
                        f'Whisper worker did not confirm stopping {cmd} within {WORKER_CANCEL_GRACE_SEC}s',
                        wait_stopped=(proc.wait if proc is not None else None)) from None
                raise

    @staticmethod
    async def _confirm_worker_stop(reader, writer, grace=None):
        """Asks the shared worker to drop this job and waits until it closes the connection.

        Half-closing the socket marks the job dead in the worker: a queued job is skipped and a running one
        raises at its next progress hook (a cooperative safe point; native code is never killed and the
        worker keeps serving other jobs and live sessions). The worker closes the socket only once the job
        has left inference, so EOF here confirms the stop. Stages without progress hooks can outlast the grace.
        """
        try:
            writer.write_eof()
        except (OSError, RuntimeError):
            return True  # connection already gone, so the worker has already dropped the job
        try:
            async with asyncio.timeout(WORKER_CANCEL_GRACE_SEC if grace is None else grace):
                while await reader.read(65536):
                    pass
            return True
        except TimeoutError:
            return False
        except OSError:
            return True  # a reset also means the worker closed its end

    async def _transcribe_in_process(self, folder, payload, on_progress):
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
                return
            if code != EXIT_GPU_UNAVAILABLE or device == 'cpu':
                raise RuntimeError(f'Engine exited with code {code}; inspect engine.log')
