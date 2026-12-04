"""T09: live audio sessions multiplexed over the authenticated /v1/ai connection.

One MuxSession per (owner, session_id) backs one 'live' job and reuses the legacy LiveSession bridge
(engine.process(..., live=True): the same VAD, resampling, chunking and live scheduling as /v1/live). Only the
transport differs: PCM arrives as sequenced binary packets, events go out through the EventHub, and a dropped
connection detaches the session for a bounded grace period instead of cancelling it.

Guarantees: accepted packets are contiguous by seq and are never dropped silently (a full buffer refuses the
packet with live_overloaded and the seq does not advance); duplicates are acknowledged without being re-fed; gaps
are refused with the expected seq. Audio is held in memory only (durable is always False): a server restart loses
the session, which is reported as state 'lost' with recovery from the backend's original recording. The worker
runs with _live_only, so stopping never starts final transcription; AdonisJS submits it from its own artifact.
"""
import asyncio
import json
import time
from collections import OrderedDict

from .live import BYTES_PER_SEC, MAX_BURST_SEC, MAX_FRAME_BYTES, LiveSession
from .resources import Overloaded
from .store import CapacityError

FORMAT = 's16le/16000/1'
LOST_ERROR = 'Live connection lost during restart'
CLOSED_KEEP = 256            # finished sessions remembered for idempotent stop/cancel/status repeats
FINAL_SOURCE = 'original_audio_artifact'


class LiveError(Exception):
    """Transport-neutral refusal: status, machine code, message and extra fields."""
    def __init__(self, status, code, message, **extra):
        super().__init__(message)
        self.status, self.code, self.message, self.extra = status, code, message, extra

    def detail(self):
        return {'error': self.code, 'message': self.message, **self.extra}


class MuxSession(LiveSession):
    def __init__(self, mux, owner, session_id, job_id, meeting_id):
        super().__init__(None, mux.settings)
        self.mux, self.owner, self.session_id, self.job_id, self.meeting_id = \
            mux, owner, session_id, job_id, meeting_id
        self.audio = asyncio.Queue(maxsize=mux.buffer_frames)
        self.state = 'starting'
        self.received_seq = 0        # highest contiguous seq accepted into the buffer
        self.processed_seq = 0       # highest seq written to the engine and drained
        self.bytes = 0
        self.connection = None
        self.grace = None
        self.stopping = False
        self.events = 0
        self.created = time.time()

    @property
    def identity(self):
        return {'meeting_id': self.meeting_id, 'session_id': self.session_id}

    async def emit(self, event):
        kind = event.get('type')
        if kind == 'ready':
            self.ready = True
            self.started = time.monotonic()
            if self.state == 'starting':
                self.state = 'ready'
        if kind in ('done', 'error'):
            return   # the durable done/error comes from the job state (publish_state), exactly once
        name = {'partial': 'live.partial', 'live': 'live.final'}.get(kind, 'live.' + str(kind))
        self.events += 1
        payload = {k: v for k, v in event.items() if k not in ('type', 'job_id')}
        payload.update(session_id=self.session_id, index=self.events, processed_seq=self.processed_seq)
        self.mux.service.events.publish(self.job_id, self.owner, name, payload, identity=self.identity)

    async def process(self, engine, folder, payload):
        # Same bridge as LiveSession.process; the queue carries (seq, pcm) so processed_seq can be confirmed.
        async with engine.process(folder, payload, live=True) as proc:
            async def feed():
                while True:
                    item = await self.audio.get()
                    if item is None:
                        proc.stdin.close()
                        return
                    seq, chunk = item
                    proc.stdin.write(chunk)
                    await proc.stdin.drain()
                    self.processed_seq = seq

            async def output():
                while line := await proc.stdout.readline():
                    await self.emit(json.loads(line))
                code = await proc.wait()
                if code:
                    raise RuntimeError(f'Engine exited with code {code}; inspect engine.log')
                return json.loads((folder / 'recording.json').read_text(encoding='utf-8'))

            tasks = [asyncio.create_task(feed()), asyncio.create_task(output()),
                     asyncio.create_task(self.disconnected.wait())]
            try:
                pending = set(tasks)
                while True:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    if tasks[2] in done:
                        raise ConnectionError('Live session abandoned')
                    for task in done:
                        task.result()
                    if tasks[1] in done:
                        return tasks[1].result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    def seqs(self):
        return {'received_seq': self.received_seq, 'buffered_frames': self.audio.qsize(),
                'processed_seq': self.processed_seq, 'durable': False}

    def view(self):
        return {'session_id': self.session_id, 'job_id': self.job_id, 'meeting_id': self.meeting_id,
                'state': self.state, 'attached': self.connection is not None, 'format': FORMAT,
                'bytes': self.bytes, **self.seqs()}


class LiveMux:
    def __init__(self, service, settings):
        self.service, self.settings = service, settings
        self.buffer_frames = settings.live_buffer_frames
        self.active = {}               # (owner, session_id) -> MuxSession
        self.closed = OrderedDict()    # (owner, session_id) -> final view (bounded)
        self.tasks = set()             # reaper tasks (strong references)

    def limits(self):
        s = self.settings
        return {'live_format': FORMAT, 'live_max_frame_bytes': MAX_FRAME_BYTES,
                'live_buffer_frames': self.buffer_frames, 'live_max_burst_sec': MAX_BURST_SEC,
                'live_max_seconds': s.live_seconds, 'live_reconnect_grace_sec': s.live_reconnect_grace_sec,
                'live_max_sessions': min(s.max_live_connections,    # effective: socket cap and global resource cap
                                         getattr(s, 'resource_max_live_sessions', None) or s.live_sessions), 'live_durable': False}

    # ---- lifecycle ---------------------------------------------------------------------------------------------
    def start(self, conn, owner, session_id, meeting_id, options):
        key = (owner, session_id)
        session = self.active.get(key)
        if session is not None:
            # Idempotent start / reconnect: attach to this connection and report what was confirmed.
            if meeting_id is not None and meeting_id != session.meeting_id:
                raise LiveError(409, 'session_conflict', 'session_id is in use for another meeting')
            self.attach(session, conn)
            return {**session.view(), 'resumed': True, 'resume_from_seq': session.received_seq + 1}
        if key in self.closed:
            raise LiveError(409, 'session_closed', 'This session has ended; start a new session_id',
                            session=self.closed[key])
        if not getattr(self.service.engine, 'supports_multiplex', False):
            raise LiveError(503, 'live_unavailable', 'This engine has no multiplexed live pool')
        if len(self.service.sessions) >= self.settings.max_live_connections:
            raise LiveError(429, 'live_capacity', 'Too many live sessions', retry_after=5)
        import uuid
        job_id = uuid.uuid4().hex
        session = MuxSession(self, owner, session_id, job_id, meeting_id)
        self.service.sessions[job_id] = session   # registered before the job can be claimed
        try:
            self.service.submit_job(owner, 'live', {**options, '_live_only': True}, job_id=job_id,
                                    meeting_id=meeting_id, session_id=session_id)
        except Overloaded as exc:
            self.service.sessions.pop(job_id, None)
            raise LiveError(exc.status, exc.code, str(exc), retry_after=exc.retry_after) from exc
        except CapacityError as exc:
            self.service.sessions.pop(job_id, None)
            raise LiveError(429, 'busy', 'Server is at capacity', retry_after=5) from exc
        except BaseException:
            self.service.sessions.pop(job_id, None)
            raise
        self.active[key] = session
        self.attach(session, conn)
        task = asyncio.get_running_loop().create_task(self._reap(session))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {**session.view(), 'resumed': False, 'resume_from_seq': 1}

    def attach(self, session, conn):
        session.connection = conn
        if session.grace is not None:
            session.grace.cancel()
            session.grace = None

    def detach(self, conn):
        """A closed connection is not a cancel: each of its sessions waits out the reconnect grace."""
        for session in list(self.active.values()):
            if session.connection is conn:
                session.connection = None
                if session.grace is None:
                    session.grace = asyncio.get_running_loop().create_task(self._expire(session))

    async def _expire(self, session):
        await asyncio.sleep(self.settings.live_reconnect_grace_sec)
        if session.connection is None and not session.finished.is_set():
            session.grace = None
            await self._cancel(session, 'abandoned', 'Live client did not reconnect')

    async def _reap(self, session):
        await session.finished.wait()
        job = self.service.store.get(session.job_id, session.owner) or {}
        if session.state not in ('cancelled', 'abandoned'):
            session.state = {'completed': 'stopped', 'cancelled': 'cancelled'}.get(job.get('status'), 'failed')
        self.closed[(session.owner, session.session_id)] = self._final(session, job)
        while len(self.closed) > CLOSED_KEEP:
            self.closed.popitem(last=False)
        self.active.pop((session.owner, session.session_id), None)
        self.service.sessions.pop(session.job_id, None)
        if session.grace is not None:
            session.grace.cancel()

    def _final(self, session, job):
        result = job.get('result') or {}
        return {'session_id': session.session_id, 'job_id': session.job_id, 'meeting_id': session.meeting_id,
                'state': session.state, 'status': job.get('status'), 'final_seq': session.received_seq,
                'processed_seq': session.processed_seq, 'bytes': session.bytes,
                'duration_sec': round(session.bytes / BYTES_PER_SEC, 3),
                'segments': len(result.get('segments') or []), 'durable': False,
                'final_transcription': {'submitted': False, 'source': FINAL_SOURCE,
                                        'next': 'submit kind=transcription with the backend artifact_id'}}

    def get(self, owner, session_id):
        session = self.active.get((owner, session_id))
        if session is None:
            raise LiveError(404, 'session_not_found', 'Live session not found')
        return session

    async def stop(self, owner, session_id, timeout):
        key = (owner, session_id)
        if key in self.closed:
            return {**self.closed[key], 'duplicate': True}
        session = self.get(owner, session_id)
        if self.service.store.status(session.job_id) == 'queued':
            await self._cancel(session, 'cancelled', 'Stopped before the session started')
        elif not session.stopping:
            session.stopping = True
            session.state = 'stopping'
            # Accepted audio is flushed first: the end marker queues behind every buffered packet.
            try:
                await asyncio.wait_for(session.audio.put(None), timeout)
            except TimeoutError as exc:
                raise LiveError(504, 'stop_timeout', 'Buffered audio did not drain in time; retry stop') from exc
        try:
            await asyncio.wait_for(asyncio.shield(session.finished.wait()), timeout)
        except TimeoutError as exc:
            raise LiveError(504, 'stop_timeout', 'Session is still flushing; retry stop') from exc
        for _ in range(100):   # _reap records the final view right after finished is set
            if key in self.closed:
                break
            await asyncio.sleep(0.01)
        return {**self.closed.get(key, session.view()), 'duplicate': False}

    async def cancel(self, owner, session_id):
        key = (owner, session_id)
        if key in self.closed:
            return {**self.closed[key], 'duplicate': True}
        session = self.get(owner, session_id)
        await self._cancel(session, 'cancelled', 'Cancelled by client')
        return {**session.view(), 'duplicate': False}

    async def _cancel(self, session, state, reason):
        session.state = state
        outcome = await self.service.cancel_job(session.owner, session.job_id, reason, wait=1.0)
        session.disconnected.set()
        if outcome is None or outcome['previous_status'] == 'queued':
            session.finished.set()   # never claimed, so _execute will not release it

    def status(self, owner, session_id):
        session = self.active.get((owner, session_id))
        if session is not None:
            return session.view()
        if (owner, session_id) in self.closed:
            return self.closed[(owner, session_id)]
        # Not in memory: a restart lost it, or it never existed. The store tells which, honestly.
        jobs = [j for j in self.service.store.list_jobs(owner, limit=500)
                if j.get('kind') == 'live' and j.get('session_id') == session_id]
        if not jobs:
            raise LiveError(404, 'session_not_found', 'Live session not found')
        job = jobs[0]
        lost = job.get('error') == LOST_ERROR or job['status'] in ('queued', 'running')
        return {'session_id': session_id, 'job_id': job['id'], 'meeting_id': job.get('meeting_id'),
                'state': 'lost' if lost else {'completed': 'stopped'}.get(job['status'], job['status']),
                'status': job['status'], 'durable': False,
                'recoverable_from': 'backend_artifact' if lost else None,
                'final_transcription': {'submitted': False, 'source': FINAL_SOURCE}}

    # ---- audio -------------------------------------------------------------------------------------------------
    def audio(self, conn, owner, session_id, seq, fmt, pcm):
        """Validates and buffers one packet synchronously (keeps arrival order). Returns the ack body."""
        session = self.get(owner, session_id)
        if session.connection is not conn:
            raise LiveError(409, 'session_detached', 'Session is not attached here; resume with live.start',
                            **session.seqs())
        if fmt != FORMAT:
            raise LiveError(422, 'invalid_format', f'format must be {FORMAT}')
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
            raise LiveError(422, 'invalid_seq', 'seq must be a positive integer')
        if seq <= session.received_seq:
            return {**session.view(), 'seq': seq, 'duplicate': True, 'accepted': False}
        if session.stopping or session.state not in ('ready',):
            code = 'not_ready' if session.state == 'starting' else 'session_ended'
            raise LiveError(409, code, f'Session is {session.state}', **session.seqs())
        if seq != session.received_seq + 1:
            raise LiveError(409, 'sequence_gap', 'Packets must be contiguous', expected_seq=session.received_seq + 1,
                            **session.seqs())
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_FRAME_BYTES:
            raise LiveError(413 if len(pcm) > MAX_FRAME_BYTES else 422, 'invalid_frame',
                            f'PCM packets must contain 2..{MAX_FRAME_BYTES} bytes of whole s16le samples')
        size = session.bytes + len(pcm)
        if size > self.settings.live_seconds * BYTES_PER_SEC or \
                time.monotonic() - session.started > self.settings.live_seconds:
            raise LiveError(409, 'duration_limit', 'Live duration limit reached; stop and start a new session')
        if size > (time.monotonic() - session.started + MAX_BURST_SEC) * BYTES_PER_SEC:
            raise LiveError(429, 'rate_exceeded', 'Send audio at real-time speed', retry_after=0.1,
                            **session.seqs())
        try:
            session.audio.put_nowait((seq, pcm))
        except asyncio.QueueFull as exc:
            raise LiveError(429, 'live_overloaded', 'Live buffer is full; resend this seq later',
                            retry_after=0.1, **session.seqs()) from exc
        session.received_seq, session.bytes = seq, size
        return {**session.view(), 'seq': seq, 'duplicate': False, 'accepted': True}
