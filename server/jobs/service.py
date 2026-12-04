import asyncio
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field

from ..adapters.llm.errors import LLMError
from ..adapters.processes import CancellationUnconfirmed
from . import policy, stages
from .blobs import BlobError, BlobStore
from .events import IDENTITY_FIELDS, EventHub
from .resources import ModelRegistry, ResourceManager
from .store import JobStore
from .llm_progress import LLMProgress
from .text_stream import TextStream

class StageInputError(RuntimeError):
    """A stage's dependency disappeared between admission and execution. str() is '<code>: <message>'."""

    def __init__(self, code, message):
        super().__init__(f'{code}: {message}')
        self.code = code


log = logging.getLogger(__name__)
COPY_MARGIN_BYTES = 64 * 2 ** 20

def _link_or_copy(source, target, reserve=None, release=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    # Never write through an existing target: it may be a hardlink to a shared artifact or source audio.
    try:
        target.unlink()
    except FileNotFoundError:
        pass
    try:
        os.link(source, target)
        if release is not None:
            release()   # a retry that now links drops any copy charge left by an earlier attempt
        return 'link'
    except OSError as error:
        # Hardlinks fail across volumes, on FAT/exFAT and on some network shares (all platforms). The copy is a
        # second on-disk instance outside the blob quota, so refuse it up front when the volume cannot hold it
        # (plus a 64 MiB margin) instead of filling the disk, and log the bytes so the extra usage is visible.
        size = os.path.getsize(source)
        free = shutil.disk_usage(target.parent).free
        if free < size + COPY_MARGIN_BYTES:
            raise StageInputError('insufficient_storage', f'Not enough free disk space to copy job audio '
                                  f'({size} bytes needed, {free} free)') from error
        if reserve is not None:
            # T13C: the copy is charged to the owner's storage quota before a byte is written (atomic reservation).
            try:
                reserve(size)
            except BlobError as refused:
                raise StageInputError(refused.code, f'Audio copy refused: {refused.message}') from error
        log.warning('hardlink unavailable (%s); copying %d bytes into the job folder', error, size)
        try:
            shutil.copyfile(source, target)
        except BaseException:
            try:
                target.unlink()
            except OSError:
                pass
            if release is not None:
                release()
            raise
        return 'copy'


WHISPER_KINDS = ('transcription', 'diarization', 'live')
MERGE_KINDS = ('merge',)   # no model: its own small pool so it never waits behind AI work
LLM_KINDS = ('llm', 'notes')

IDLE_POLL_SEC = .25        # fallback poll when no submit wake-up arrives (e.g. jobs recovered on restart)
WORKER_RETRY_SEC = 1       # back-off after an unexpected worker error
CLEANUP_INTERVAL_SEC = 60
SHUTDOWN_GRACE_SEC = 10    # how long service shutdown waits for a cancelled handler to unwind
MAX_CANCEL_WAIT_SEC = 30   # longest a cancel caller may wait for termination to be confirmed

# Physical execution states, kept apart from the durable job status: 'cancelled' in the database says the
# job will never publish a result; these say whether the engine work has actually ended.
EXECUTION_NOT_STARTED = 'not_started'   # cancelled while queued: never executed
EXECUTION_RUNNING = 'running'
EXECUTION_STOPPING = 'stopping'         # cancel requested, handler still unwinding (slot still held)
EXECUTION_STOPPED = 'stopped'           # handler ended; termination confirmed
EXECUTION_UNCONFIRMED = 'unconfirmed'   # handler ended but the engine could not confirm it stopped computing
EXECUTION_FINISHED = 'finished'         # ended normally (completed or failed)


@dataclass(eq=False)
class RunningJob:
    """One claimed job between claim and the real end of its handler. Lives in InferenceService.running."""
    job_id: str
    owner: str
    kind: str
    started: float
    task: asyncio.Task | None = None
    cancel_reason: str | None = None
    cancel_requested_at: float | None = None
    execution: str = EXECUTION_RUNNING
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    wait_stopped: object = None   # T13C: set when a cancel was unconfirmed; the reservation is held until it returns


class InferenceService:
    def __init__(self, settings, engine, llm):
        self.settings = settings
        self.engine = engine
        self.llm = llm
        self.store = JobStore(settings.data_dir / 'jobs.sqlite3', settings.queue_limit, settings.per_user_limit)
        # Temporary, transport-neutral audio artifacts (T06); AdonisJS keeps the permanent originals.
        self.blobs = BlobStore(
            settings.data_dir / 'jobs.sqlite3', settings.data_dir / 'blobs',
            max_bytes=settings.blob_max_bytes, chunk_bytes=settings.blob_chunk_bytes,
            quota_bytes=settings.blob_quota_bytes, owner_quota_bytes=settings.blob_owner_quota_bytes,
            max_uploads=settings.blob_max_uploads, owner_max_uploads=settings.blob_owner_max_uploads,
            min_free_bytes=settings.min_free_bytes, upload_ttl=settings.blob_upload_ttl,
            artifact_ttl=settings.blob_artifact_ttl)
        # T12: one admission point for every kind and both APIs (legacy + unified share these limits).
        self.resources = ResourceManager(settings)
        self.models = ModelRegistry(settings)
        self.resources.models = self.models
        self.draining = False
        self._configure_pools(multiplex=False)
        self._wakeup = asyncio.Event()
        self._holds = set()   # T13C: tasks holding reservations of unconfirmed cancels
        self.sessions = {}
        self.tasks = []
        # The one event system for job streams (T05): sequencing, bounded replay, bounded subscribers.
        self.events = EventHub(max_subscribers=settings.max_live_connections + settings.ai_max_subscriptions * settings.ai_max_connections,
                               max_bytes=settings.events_max_bytes, per_owner_scoped=settings.events_scoped_per_owner)
        self.progress = {}
        self.llm_progress: dict[str, LLMProgress] = {}   # T11: job_id -> LLM progress tracker
        self.streams: dict[str, TextStream] = {}   # T10: job_id -> live LLM text stream
        self.running: dict[str, RunningJob] = {}   # job_id -> claimed job; removed only when its handler ended
        self.handlers = {'transcription': self._run_transcription, 'llm': self._run_chat,
                         'notes': self._run_notes, 'live': self._run_live,
                         'diarization': self._run_diarization, 'merge': self._run_merge}

    def _configure_pools(self, multiplex):
        """Splits the job kinds into worker pools, each with its own slot count."""
        s = self.settings
        # Whisper and the LLM are separate processes, so each gets its own worker pool;
        # llm_slots=0 keeps the legacy single shared pool.
        if s.llm_slots:
            pools = [(WHISPER_KINDS, s.slots), (LLM_KINDS, s.llm_slots)]
        else:
            pools = [(WHISPER_KINDS + LLM_KINDS, s.slots)]
        if multiplex:
            # The worker interleaves live decodes itself, so live sessions get their own pool and
            # no longer hold the slot a file transcription needs.
            pools = [(tuple(k for k in kinds if k != 'live'), count) for kinds, count in pools]
            pools.append((('live',), s.live_sessions))
        pools.append((MERGE_KINDS, 1))
        self.pools = pools
        self.store.groups = [kinds for kinds, _ in pools]

    def priority_for(self, kind):
        return policy.priority_for(kind, getattr(self.settings, 'job_priorities', None))

    def submit_job(self, owner, kind, payload, *, job_id=None, meeting_id=None, session_id=None, workflow_id=None,
                   stage=None, attempt=0, idempotency_key=None, input_digest=None):
        """Queues a job with its identity and wakes idle workers. Transport-neutral: HTTP and the WebSocket use it.

        The priority comes from the kind (policy.py) and fair_key from the authenticated owner, so a client
        controls neither. Returns {'job_id', 'status', 'duplicate', 'superseded'}. Raises CapacityError
        (queue full), StaleAttemptError (an older attempt) or IdempotencyConflictError (key reused for a
        different request). Superseded jobs are cancelled in the store's admitting transaction; only after
        it commits are running ones asked to stop (a rolled-back admission raises and touches nothing). The new
        attempt may queue while an old one is still stopping: the old one keeps its worker slot until its
        handler really ends, so resources are never oversubscribed.
        """
        identity = {'meeting_id': meeting_id, 'session_id': session_id, 'workflow_id': workflow_id,
                    'stage': stage, 'attempt': attempt}
        # T12 global limits: draining refuses new work; the global queue and live-session caps are shared by
        # the legacy and unified APIs.
        self.resources.check_submit(kind, self.store.counts(),
                                    self.store.active_by_kind().get('live', 0) if kind == 'live' else 0)
        digest = policy.request_hash(kind, payload, identity, input_digest) if idempotency_key else None
        job_id = job_id or uuid.uuid4().hex
        pinned = self._pin_inputs(owner, kind, payload, job_id, meeting_id)
        try:
            result = self.store.submit_job(
                owner, kind, payload, job_id=job_id, idempotency_key=idempotency_key, request_hash=digest,
                priority=self.priority_for(kind), fair_key=owner, **identity)
        except BaseException:
            if pinned:
                self.blobs.unpin(job_id)
            raise
        if pinned and result['job_id'] != job_id:
            self.blobs.unpin(job_id)   # an idempotent duplicate: the original job holds its own pin
        if not result['duplicate']:
            self._wakeup.set()
            self.events.publish(result['job_id'], owner, 'submitted',
                                {'status': result['status'], 'kind': kind, 'duplicate': False},
                                identity=identity, first=True)
        for old_id in result['superseded']:
            entry = self.running.get(old_id)
            if entry is not None:
                self._request_stop(entry, 'Superseded by a newer attempt')
            self.publish_state(old_id, owner, {'reason': 'superseded', 'superseded_by': result['job_id']})
            if entry is None:
                # It was still queued: it never started, so termination is already confirmed.
                self.publish_execution(old_id, owner, EXECUTION_NOT_STARTED)
        return result

    def _pin_inputs(self, owner, kind, payload, job_id, meeting_id):
        """Leases the artifacts a job reads before it is admitted, so cleanup cannot delete them while it is
        queued or running (pins are durable and survive a restart). Raises BlobError for a transcription whose
        artifact is unusable; a diarization's source artifact is only a fallback, so its pin is best-effort."""
        artifact_id = payload.get('artifact_id') if isinstance(payload, dict) else None
        if kind == 'transcription' and artifact_id:
            self.blobs.pin(owner, artifact_id, job_id, meeting_id)
            return True
        if kind == 'diarization' and isinstance(payload, dict) and payload.get('source_job_id'):
            source = self.store.get(payload['source_job_id'], owner)
            artifact_id = source and isinstance(source.get('payload'), dict) and source['payload'].get('artifact_id')
            if artifact_id:
                try:
                    self.blobs.pin(owner, artifact_id, job_id)
                    return True
                except BlobError:
                    return False
        return False

    def release_pins(self):
        """Drops pins of jobs that can no longer read their input: not queued/running and no handler alive
        (a cancelled job whose handler is still stopping keeps its pin until it really ends)."""
        for job_id in self.blobs.pinned_jobs():
            if job_id in self.running:
                continue
            if self.store.status(job_id) not in ('queued', 'running'):
                self.blobs.unpin(job_id)

    def artifact_path(self, owner, artifact_id):
        """Reusable for T07: the committed file of an owner's artifact (raises BlobError)."""
        return self.blobs.committed_path(owner, artifact_id)

    def _request_stop(self, entry, reason):
        """Records the cancel and signals the handler. Idempotent; never touches other jobs or the engine."""
        if entry.cancel_reason is not None:
            return
        entry.cancel_reason = reason
        entry.cancel_requested_at = time.time()
        if entry.execution == EXECUTION_RUNNING:
            entry.execution = EXECUTION_STOPPING
        self.progress.pop(entry.job_id, None)
        tracker = self.llm_progress.pop(entry.job_id, None)
        if tracker is not None:
            tracker.close()
        stream = self.streams.pop(entry.job_id, None)
        if stream is not None:
            stream.close()   # no deltas after a cancel or supersede
        if entry.task is not None and not entry.task.done():
            entry.task.cancel()

    async def cancel_job(self, owner, job_id, reason='Cancelled by client', wait=0.0):
        """Cancels a queued or running job of this owner. Transport-neutral (HTTP DELETE; future WebSocket).

        Returns None when the job does not exist for this owner, else
        {'job_id', 'previous_status', 'status', 'cancel_requested', 'execution', 'confirmed'}.
        'cancel_requested' is True only for the call that cancelled an active job; repeats and terminal jobs
        are no-ops that report the current state (a completed result is never touched). 'confirmed' is True
        only once the work is known to have ended (or never started). `wait` seconds (capped) lets the
        caller wait for that confirmation; the cancel itself never waits.
        """
        previous = self.store.cancel(job_id, owner, reason)
        if previous is None:
            return None
        entry = self.running.get(job_id)
        if entry is not None and entry.owner != owner:
            entry = None  # unreachable: store.cancel already matched the owner
        requested = previous in ('queued', 'running')
        if requested:
            # The logical cancel is published at once, before any wait; confirmed termination follows as a
            # separate 'execution' event from _execute (or here for a job that never started).
            self.publish_state(job_id, owner, {'reason': 'cancelled'})
        if previous == 'queued':
            execution = EXECUTION_NOT_STARTED
            self.publish_execution(job_id, owner, EXECUTION_NOT_STARTED)
            self._wakeup.set()  # capacity was freed
        elif entry is not None:
            if requested:
                self._request_stop(entry, reason)
            if wait and entry.execution == EXECUTION_STOPPING:
                try:
                    await asyncio.wait_for(asyncio.shield(entry.ended.wait()), min(wait, MAX_CANCEL_WAIT_SEC))
                except TimeoutError:
                    pass
            execution = entry.execution
        elif previous == 'running':
            execution = EXECUTION_UNCONFIRMED  # no local handler to signal (should not happen in one process)
        else:
            execution = EXECUTION_FINISHED if previous in ('completed', 'failed') else EXECUTION_STOPPED
        return {'job_id': job_id, 'previous_status': previous, 'status': self.store.status(job_id),
                'cancel_requested': requested, 'execution': execution,
                'confirmed': execution in (EXECUTION_NOT_STARTED, EXECUTION_STOPPED, EXECUTION_FINISHED)}

    def submit(self, owner, kind, payload, job_id=None):
        """Legacy entry point: no identity fields; raises CapacityError when the queue is full."""
        return self.submit_job(owner, kind, payload, job_id=job_id)['job_id']

    async def _wait_for_work(self):
        # asyncio.timeout, not wait_for: on Python 3.11 wait_for can swallow a cancel that races with the
        # wakeup firing, which left stop() waiting forever on an idle worker.
        try:
            async with asyncio.timeout(IDLE_POLL_SEC):
                await self._wakeup.wait()
        except TimeoutError:
            pass

    def publish(self, job_id, owner, event, identity=None):
        """Publishes one legacy-shaped event dict ({'type', 'job_id', ...}) to the job's hub stream."""
        payload = {k: v for k, v in event.items() if k not in ('type', 'job_id')}
        return self.events.publish(job_id, owner, event['type'], payload, identity=identity)

    def publish_state(self, job_id, owner, extra=None):
        """Publishes the job's durable state (status/done/error) read once from the store."""
        job = self.store.get(job_id, owner)
        if job is None:
            return None
        event = self._snapshot_of(job)
        if extra and event['type'] in ('done', 'error'):
            event.update(extra)
        return self.publish(job_id, owner, event, identity={k: job.get(k) for k in IDENTITY_FIELDS})

    def publish_execution(self, job_id, owner, execution):
        """Confirmed-termination status after a logical cancel (distinct from the cancelled state itself)."""
        return self.events.publish(job_id, owner, 'execution', {
            'execution': execution,
            'confirmed': execution in (EXECUTION_NOT_STARTED, EXECUTION_STOPPED, EXECUTION_FINISHED)})

    def snapshot(self, job_id, owner):
        job = self.store.get(job_id, owner)
        return None if job is None else self._snapshot_of(job)

    def _snapshot_of(self, job):
        job_id = job['id']
        terminal = job['status'] in ('completed', 'failed', 'cancelled')
        progress = {'stage': 'complete', 'value': 100} if job['status'] == 'completed' else self.progress.get(job_id)
        snapshot = {'type': 'done' if job['status'] == 'completed' else 'error' if terminal else 'status',
                'job_id': job_id, **{k: job[k] for k in ('status', 'queue_position', 'result', 'error')},
                'progress': progress}
        if not terminal and job_id in self.streams:
            # Flushed text only, so it is exactly what the deltas up to the snapshot's seq carried.
            snapshot['stream'] = self.streams[job_id].snapshot()
        return snapshot

    def report_progress(self, job_id, event):
        entry = self.running.get(job_id)
        if entry is None or entry.cancel_reason is not None:
            return  # late progress from a cancelled, superseded or already finished job
        value = max(0, min(99, int(event['value'])))
        previous = self.progress.get(job_id)
        if previous:
            value = max(value, previous['value'])
        self.progress[job_id] = {'stage': event.get('stage', 'processing'), 'value': value}
        self.publish(job_id, entry.owner, {'type': 'progress', 'job_id': job_id, 'status': 'running',
                                           **self.progress[job_id]})

    def folder(self, job_id):
        return self.settings.data_dir / 'jobs' / job_id

    async def start(self):
        self.store.recover()
        await asyncio.to_thread(self.blobs.recover)
        startup = []
        if hasattr(self.engine, 'start'):
            startup.append(self.engine.start())
        if hasattr(self.llm, 'start'):
            startup.append(self.llm.start())
        if startup:
            await asyncio.gather(*startup)
        if getattr(self.engine, 'supports_multiplex', False):
            self._configure_pools(multiplex=True)
        self._register_models()
        self.tasks = [asyncio.create_task(self.worker(kinds)) for kinds, count in self.pools for _ in range(count)]
        self.tasks.append(asyncio.create_task(self.cleanup()))

    async def drain(self, timeout=None):
        """T12 graceful drain: refuse new jobs and claims, let running jobs finish (bounded). Returns the
        ids still running when the timeout expired (they are then stopped by stop())."""
        self.draining = self.resources.draining = True
        timeout = self.settings.resource_drain_timeout_sec if timeout is None else timeout
        deadline = time.monotonic() + timeout
        # Live sessions are client-driven streams that never end on their own during shutdown: they are not
        # waited for, but interrupted by stop() and reported 'lost' (recoverable from the backend recording).
        batch = lambda: [e for e in self.running.values() if e.kind != 'live']
        while batch() and time.monotonic() < deadline:
            waits = [asyncio.ensure_future(e.ended.wait()) for e in batch()]
            try:
                await asyncio.wait(waits, timeout=max(0.01, deadline - time.monotonic()),
                                   return_when=asyncio.FIRST_COMPLETED)
            finally:
                for w in waits:
                    w.cancel()
        return [e.job_id for e in batch()]

    async def stop(self):
        # Graceful waiting is drain()'s job (the app lifespan calls it first); stop() only refuses new
        # claims and then cancels, so tests and forced shutdowns are never delayed by the drain timeout.
        self.draining = self.resources.draining = True
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for hold in list(self._holds):
            hold.cancel()
        await asyncio.gather(*self._holds, return_exceptions=True)
        if hasattr(self.engine, 'stop'):
            await self.engine.stop()

    async def _run_transcription(self, job, folder, session):
        options = {}
        if getattr(self.engine, 'supports_progress', False):
            options['on_progress'] = lambda event: self.report_progress(job['id'], event)
        payload = job['payload']
        if isinstance(payload, dict) and payload.get('artifact_id'):
            # Hardlinked, not copied: the job folder keeps the audio for later stages without a second copy.
            source = self.blobs.committed_path(job['owner'], payload['artifact_id'])
            await asyncio.to_thread(_link_or_copy, source, folder / 'audio', *self._copy_quota(job, folder / 'audio'))
            payload = {k: v for k, v in payload.items() if k != 'artifact_id'}
        return await self.engine.transcribe(folder, payload, **options)

    def _copy_quota(self, job, target):
        """Reserve/release callbacks charging a hardlink-fallback copy to the job owner's storage quota."""
        def reserve(size):
            self.blobs.reserve_copy(job['owner'], job['id'], str(target), size)

        def release():
            self.blobs.release_copy(job['id'], str(target))
        return reserve, release

    def stage_source(self, owner, job_id, kind):
        """A completed job of this owner and kind whose result a later stage reads, or None."""
        source = self.store.get(job_id, owner) if job_id else None
        if source is None or source['kind'] != kind or source['status'] != 'completed' or not source.get('result'):
            return None
        return source

    def source_audio(self, owner, source):
        """The recording a transcription job read: its job folder copy, else its still-committed artifact, else None."""
        audio = self.folder(source['id']) / 'audio'
        if audio.is_file():
            return audio
        artifact_id = isinstance(source.get('payload'), dict) and source['payload'].get('artifact_id')
        if artifact_id:
            try:
                audio = self.blobs.committed_path(owner, artifact_id)
            except BlobError:
                return None
            return audio if audio.is_file() else None
        return None

    async def _run_diarization(self, job, folder, session):
        # Runs only diarization on a finished transcription: its words and audio are reused, so
        # nothing is transcribed again (with the persistent worker). Merge is never started from here.
        source = self.stage_source(job['owner'], job['payload'].get('source_job_id'), 'transcription')
        if source is None:
            raise StageInputError('source_not_found', 'Source transcription is not available')
        audio = self.source_audio(job['owner'], source)
        if audio is None:
            raise StageInputError('source_audio_expired', 'Source audio is no longer available')
        await asyncio.to_thread(_link_or_copy, audio, folder / 'audio', *self._copy_quota(job, folder / 'audio'))
        payload = {k: v for k, v in job['payload'].items() if k != 'source_job_id'}
        payload['diarize'] = True
        options = {}
        if getattr(self.engine, 'supports_progress', False):
            options['on_progress'] = lambda event: self.report_progress(job['id'], event)
        return await self.engine.diarize(folder, payload, source['result'], **options)

    async def _run_merge(self, job, folder, session):
        owner, payload = job['owner'], job['payload']
        diarized = self.stage_source(owner, payload.get('diarization_job_id'), 'diarization')
        if diarized is None:
            raise RuntimeError('Diarization result is not available')
        transcript = self.stage_source(owner, payload.get('transcription_job_id'), 'transcription')
        if transcript is None:
            raise RuntimeError('Transcription result is not available')
        return stages.merge(transcript['result'], diarized['result'])

    async def _run_chat(self, job, folder, session):
        return await self._call_llm(self.llm.chat, job)

    async def _run_notes(self, job, folder, session):
        return await self._call_llm(self.llm.notes, job)

    async def _call_llm(self, method, job):
        """T10: passes a bounded text stream to providers that really stream.
        T11: passes a progress callback to providers that report real phases/counts; others get one
        indeterminate 'processing' phase. Providers without either run unchanged."""
        entry = self.running.get(job['id'])
        if entry is None:
            return await method(job['payload'])
        s, loop = self.settings, asyncio.get_running_loop()
        identity = {k: job.get(k) for k in IDENTITY_FIELDS}
        kwargs, tracker = {}, None
        if s.llm_progress:
            tracker = LLMProgress(self, entry, identity, loop, interval=s.llm_progress_interval_ms / 1000)
            self.llm_progress[job['id']] = tracker
            tracker.set_phase('preparing')
        if s.llm_stream and getattr(self.llm, 'supports_streaming', False):
            stream = TextStream(self, entry, identity, loop,
                                batch_chars=s.llm_stream_batch_chars, interval=s.llm_stream_interval_ms / 1000,
                                max_chars=s.llm_stream_max_chars)
            self.streams[job['id']] = stream
            kwargs['stream'] = stream
            if tracker is not None:
                tracker.stream = stream
        if tracker is not None:
            if getattr(self.llm, 'supports_llm_progress', False):
                kwargs['progress'] = tracker.apply
            else:
                tracker.set_phase('processing')
        return await method(job['payload'], **kwargs)

    @staticmethod
    def _final_text(kind, result):
        """The user-facing text a streamed job's result must match."""
        if not isinstance(result, dict):
            return None
        if kind == 'notes':
            return result.get('markdown')
        message = result.get('message')
        return message.get('content') if isinstance(message, dict) else None

    def _end_stream(self, job_id, kind, result=None, ok=False):
        """Flushes and closes a job's stream; returns the 'stream' summary for the done/error event."""
        stream = self.streams.get(job_id)
        if stream is None or not stream.current():
            return None
        stream.flush()
        info = {'chars': stream.chars, 'truncated': stream.truncated}
        if ok:
            info['consistent'] = stream.matches(self._final_text(kind, result))
            if not info['consistent']:
                stream.reset('final_mismatch')   # done.result is authoritative
        else:
            info['partial'] = True               # partial text is never a result
        stream.close()
        return info

    async def _run_live(self, job, folder, session):
        if session is None:
            raise RuntimeError('Live client no longer connected')
        return await session.process(self.engine, folder, job['payload'])

    async def worker(self, kinds=None):
        while True:
            try:
                # Clear before claiming so a submit that lands after the claim still wakes us.
                self._wakeup.clear()
                job = self._admit(kinds)
                if job is None:
                    await self._wait_for_work()
                    continue
                # No await between claim and registration, so a cancel always finds the claimed job here.
                entry = RunningJob(job['id'], job['owner'], job['kind'], time.time())
                self.running[job['id']] = entry
                if job['kind'] in WHISPER_KINDS:
                    self.models.hold('whisper')   # an active model is never evicted
                await self._execute(job, entry)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception('Worker iteration failed; retrying')
                await asyncio.sleep(WORKER_RETRY_SEC)

    def _admit(self, kinds):
        """T12: resource-aware claim. Filters kinds by budget/pressure/limits and reserves atomically."""
        kinds = list(kinds) if kinds else list(self.handlers)
        if not self.resources.enabled and not self.resources.draining:
            job = self.store.claim(kinds)
            if job is not None:
                self.resources.admit([job['kind']], lambda _k: job)   # still accounted for the status view
            return job
        return self.resources.admit(kinds, self.store.claim, queued=self.store.queued_since())

    def _release(self, job_id, entry=None):
        """Frees a job's reservation once its handler really ended, and wakes workers deferred by it."""
        if self.resources.release(job_id):
            self._wakeup.set()
        if entry is not None:
            self._release_model(entry)

    def _release_model(self, entry):
        if entry.kind in WHISPER_KINDS:
            self.models.release('whisper')
            if getattr(self.engine, '_worker_proc', None) is not None:
                self.models.reloaded('whisper')   # the engine restarted its worker lazily after an eviction

    async def _hold_until_stopped(self, job_id, entry):
        """Keeps an unconfirmed-cancel job's reservation until the provider proves the work ended."""
        confirmed = False
        try:
            await entry.wait_stopped()
            confirmed = True
        except asyncio.CancelledError:
            raise   # service shutdown: the process is going away with the reservation table
        except Exception:
            log.exception('Job %s: waiting for confirmed termination failed; reservation stays held', job_id)
            return
        finally:
            if confirmed:
                self.running.pop(job_id, None)
                if self.resources.release(job_id):
                    self._wakeup.set()
                entry.execution = EXECUTION_STOPPED
                entry.ended.set()
                self.publish_execution(job_id, entry.owner, EXECUTION_STOPPED)

    async def _execute(self, job, entry):
        """Runs one claimed job. The worker slot is held until the handler task has really ended."""
        job_id, session, cancelled_publish = job['id'], self.sessions.get(job['id']), False
        stream_info = llm_metrics = None
        try:
            folder = self.folder(job_id)
            folder.mkdir(parents=True, exist_ok=True)
            if entry.cancel_reason is not None:
                # Cancelled between claim and start: never launch the handler.
                cancelled_publish = True
                entry.execution = EXECUTION_STOPPED
                self.publish_execution(job_id, job['owner'], entry.execution)
                return
            self.publish_state(job_id, job['owner'])
            entry.task = asyncio.create_task(self.handlers[job['kind']](job, folder, session))
            timed_out = False
            try:
                done, _ = await asyncio.wait({entry.task}, timeout=self.settings.job_timeout)
            except asyncio.CancelledError:
                # Service shutdown: stop the handler, but leave the row running so recover() requeues it.
                entry.task.cancel()
                await asyncio.wait({entry.task}, timeout=SHUTDOWN_GRACE_SEC)
                raise
            if not done:
                timed_out = True
                entry.task.cancel()
                await asyncio.wait({entry.task})  # the slot stays held until the handler really ends
            task = entry.task
            error = None if task.cancelled() else task.exception()
            if entry.cancel_reason is not None:
                # Cancelled or superseded: the row is already cancelled and its snapshot published.
                cancelled_publish = True
                entry.execution = EXECUTION_UNCONFIRMED if isinstance(error, CancellationUnconfirmed) \
                    else EXECUTION_STOPPED
                if entry.execution == EXECUTION_UNCONFIRMED:
                    log.warning('Job %s cancelled; engine did not confirm it stopped', job_id)
                    entry.wait_stopped = getattr(error, 'wait_stopped', None)
                self.publish_execution(job_id, job['owner'], entry.execution)
                return
            entry.execution = EXECUTION_FINISHED
            if job_id in self.streams:
                ok = not timed_out and not task.cancelled() and error is None
                stream_info = self._end_stream(job_id, job['kind'], task.result() if ok else None, ok)
            if timed_out:
                log.error('Job %s exceeded job_timeout', job_id)
                self.store.finish(job_id, 'failed', error='Processing failed; consult server logs with job ID')
                await self._emit_error(session, job_id)
            elif task.cancelled():
                self.store.finish(job_id, 'failed', error='Processing failed; consult server logs with job ID')
            elif error is None:
                result = task.result()
                tracker = self.llm_progress.get(job_id)
                if tracker is not None:
                    tracker.finalize(self._final_text(job['kind'], result))
                # finish() only changes an active row, so a result that lost a race to a cancel is dropped.
                if self.store.finish(job_id, 'completed', result=result):
                    if tracker is not None:
                        llm_metrics = tracker.summary()   # T11: only after the result is persisted
                    if session:
                        await session.emit({'type': 'done', 'job_id': job_id, 'result': result})
            elif isinstance(error, ConnectionError):
                self.store.finish(job_id, 'cancelled', error='Client disconnected')
            elif isinstance(error, (StageInputError, LLMError)):
                # A coded, actionable failure: an input vanished after admission (e.g. artifact expired), or
                # Ollama failed in a known way (unavailable, model missing, timeout, interrupted, ...). T13A.
                log.warning('Job %s failed: %s', job_id, error)
                self.store.finish(job_id, 'failed', error=str(error))
                await self._emit_error(session, job_id)
            else:
                log.error('Job %s failed', job_id, exc_info=error)
                self.store.finish(job_id, 'failed', error='Processing failed; consult server logs with job ID')
                await self._emit_error(session, job_id)
        finally:
            if entry.wait_stopped is not None and entry.task is not None and entry.task.done():
                # T13C: the handler returned but the engine may still be computing; memory stays reserved until
                # the provider proves it stopped (e.g. its worker process exited). The model is no longer in use
                # by this job, so idle eviction may stop that worker, which is itself a confirmed termination.
                self._release_model(entry)
                hold = asyncio.create_task(self._hold_until_stopped(job_id, entry))
                self._holds.add(hold)
                hold.add_done_callback(self._holds.discard)
            elif entry.task is None or entry.task.done():
                self.running.pop(job_id, None)
                self._release(job_id, entry)
                entry.ended.set()
            else:
                # Shutdown grace expired with the handler still running: keep it registered (bounded by the
                # pool size) so nothing claims its resources as free.
                entry.task.add_done_callback(lambda _t: (self.running.pop(job_id, None), self._release(job_id, entry), entry.ended.set(),
                                                         self._unpin_quietly(job_id)))
            if entry.task is None or entry.task.done():
                self._unpin_quietly(job_id)
            tracker = self.llm_progress.pop(job_id, None)
            if tracker is not None:
                tracker.close()
            stream = self.streams.pop(job_id, None)
            if stream is not None:
                stream.close()
            if not cancelled_publish:
                extra = {}
                if stream_info:
                    extra['stream'] = stream_info
                if llm_metrics:
                    extra['metrics'] = llm_metrics
                self.publish_state(job_id, job['owner'], extra or None)
            self.progress.pop(job_id, None)
            if session:
                session.finished.set()

    def _register_models(self):
        """T12: records models the providers keep resident, so their memory is charged once and they are reused.
        The persistent Whisper worker is unloadable (stop() waits for the process to exit = confirmed) and is
        restarted lazily by the engine on the next job. Ollama manages its own residency (keep_alive) and gives
        no unload confirmation, so it is reported provider_managed and never evicted here: closing a stream does
        not prove inference stopped or memory was freed."""
        engine, llm = self.engine, self.llm
        if getattr(engine, '_worker_proc', None) is not None and hasattr(engine, 'stop'):
            async def unload_whisper():
                await engine.stop()
                return getattr(engine, '_worker_proc', None) is None
            self.models.mark('whisper', 'loaded', unload_whisper)
        if getattr(llm, 'provider_managed', False) or hasattr(llm, 'keep_alive'):
            self.models.mark('llm', 'provider_managed')

    def model_status(self):
        engine = self.engine
        return {'models': self.models.snapshot(),
                'whisper_worker': getattr(engine, '_worker_proc', None) is not None,
                # Without the persistent worker, diarization re-runs transcription in-process (documented, T12).
                'diarize_reuses_transcript': getattr(engine, '_worker_proc', None) is not None}

    def resource_status(self):
        snap = self.resources.snapshot()
        counts = self.store.counts()
        snap['queue'] = {'queued': counts.get('queued', 0), 'running': counts.get('running', 0),
                         'limit': self.settings.resource_max_queued,
                         'active_by_kind': self.store.active_by_kind()}
        snap['running'] = {'jobs': len(self.running),
                           'cancel_pending': sum(1 for e in self.running.values() if e.cancel_reason is not None)}
        snap.update(self.model_status())
        return snap

    def _unpin_quietly(self, job_id):
        """Releases a job's pins once its handler has ended, unless it was requeued (service shutdown)."""
        try:
            if job_id not in self.running and self.store.status(job_id) not in ('queued', 'running'):
                self.blobs.unpin(job_id)
        except Exception:
            log.exception('Releasing artifact pins failed for job %s', job_id)

    @staticmethod
    async def _emit_error(session, job_id):
        if session:
            try:
                await session.emit({'type': 'error', 'job_id': job_id, 'message': 'Processing failed'})
            except Exception:
                pass

    async def cleanup(self):
        while True:
            try:
                cutoff = time.time() - self.settings.retention_hours * 3600
                for job_id in self.store.expired(cutoff):
                    folder = self.folder(job_id)
                    if folder.exists():
                        await asyncio.to_thread(shutil.rmtree, folder)
                    if not folder.exists():
                        self.blobs.release_copies(job_id)   # T13C: the copy left disk, so its quota charge goes too
                    self.store.delete(job_id)
                    self.events.drop_stream(job_id)
                self.events.prune()
                self.release_pins()
                await asyncio.to_thread(self.blobs.cleanup)
                await self.models.evict_idle()   # T12: only idle, unused models; release needs confirmation
            except Exception:
                log.exception('Retention cleanup failed')
            await asyncio.sleep(CLEANUP_INTERVAL_SEC)
