"""/v1/ai: one persistent, multiplexed WebSocket for a trusted backend (for example AdonisJS).

The backend authenticates once with the service key; every command then names the delegated owner it acts for,
so one connection carries many users, meetings, jobs and artifact uploads while owner isolation stays per command.
Control messages are JSON text frames. Artifact chunks are binary frames:

    [4-byte big-endian header length][UTF-8 JSON header {id, owner, artifact_id, offset}][raw chunk bytes]

All writes go through one byte-bounded outbox with two lanes: control/events always go before bulk replies
(chunk acks, result pages), so uploads never starve job events. Durable jobs keep running after a disconnect;
clients reconnect and resubscribe with their per-job (seq, epoch) cursor, or get a snapshot when replay is gone.
"""
import asyncio
import hashlib
import json
import logging
import re
import uuid
from collections import deque

from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from ..jobs.events import REPLAY_OK, TERMINAL_TYPES, SubscriptionLimit
from ..jobs.live_mux import LiveError, LiveMux
from .schemas import (ArtifactUpload, ChatRequest, DiarizationRequest, JobIdentity, MergeRequest, NotesRequest,
                      TranscriptionOptions)

log = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
HELLO_TIMEOUT_SEC = 10
HELLO_MAX_BYTES = 4096
MAX_HEADER_BYTES = 4096
MAX_CHUNK_INFLIGHT = 4          # binary chunks written concurrently per connection
OVERFLOW_FACTOR = 2             # small direct replies may exceed the outbox budget up to this factor
REQUEST_ID = re.compile(r'^[A-Za-z0-9._:-]{1,64}$')
JOB_ID = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
SESSION_ID = re.compile(r'^[A-Za-z0-9._:-]{1,64}$')
LIVE_STOP_TIMEOUT_SEC = 30
SUBMIT_MODELS = {'transcription': TranscriptionOptions, 'diarization': DiarizationRequest,
                 'merge': MergeRequest, 'llm': ChatRequest, 'notes': NotesRequest}
BINARY_OPS = ('live.audio', 'artifact.chunk')
CODES = {400: 'bad_request', 401: 'unauthorized', 403: 'forbidden', 404: 'not_found', 409: 'conflict',
         410: 'gone',
         413: 'too_large', 422: 'invalid', 429: 'busy', 500: 'internal', 503: 'unavailable', 504: 'timeout',
         507: 'storage_full'}
BULK_OPS = {'result'}


class Overloaded(Exception):
    """The peer is not reading: the outbox cannot take even small replies any more."""


class Closed(Exception):
    pass


def _dumps(message):
    return json.dumps(message, separators=(',', ':'), ensure_ascii=False)


class Outbox:
    """The only path to the socket. Byte-bounded; control lane strictly before bulk; bulk may use half."""

    def __init__(self, limit):
        self.limit = limit
        self.used = self.bulk_used = 0
        self.lanes = (deque(), deque())
        self.closed = False
        self.cond = asyncio.Condition()

    def _fits(self, size, bulk):
        if self.closed:
            return True
        if bulk and self.bulk_used and self.bulk_used + size > self.limit // 2:
            return False
        return not self.used or self.used + size <= self.limit

    def _append(self, text, size, bulk):
        self.lanes[bulk].append((text, size))
        self.used += size
        if bulk:
            self.bulk_used += size
        self.cond.notify_all()

    async def put(self, message, bulk=False):
        """Waits for room: a slow reader backpressures event pumps, whose subscriptions then overflow and resync."""
        text = _dumps(message)
        size = len(text.encode())
        async with self.cond:
            await self.cond.wait_for(lambda: self._fits(size, bulk))
            if self.closed:
                raise Closed()
            self._append(text, size, bulk)

    async def offer(self, message):
        """Never waits (used by the receive loop); fails the connection if the peer stopped reading."""
        text = _dumps(message)
        size = len(text.encode())
        async with self.cond:
            if self.closed:
                raise Closed()
            if self.used + size > self.limit * OVERFLOW_FACTOR:
                raise Overloaded()
            self._append(text, size, False)

    async def take(self, timeout):
        async with self.cond:
            try:
                await asyncio.wait_for(self.cond.wait_for(lambda: self.closed or any(self.lanes)), timeout)
            except TimeoutError:
                return None
            if self.closed:
                raise Closed()
            bulk = not self.lanes[0]
            text, size = self.lanes[bulk].popleft()
            self.used -= size
            if bulk:
                self.bulk_used -= size
            self.cond.notify_all()
            return text

    async def close(self):
        async with self.cond:
            self.closed = True
            self.cond.notify_all()

    @property
    def queued(self):
        return sum(len(lane) for lane in self.lanes)


def _error(req_id, op, status, detail):
    extra = {}
    if isinstance(detail, dict):
        code = detail.get('error') or CODES.get(status, 'error')
        message = detail.get('message') or code
        extra = {k: v for k, v in detail.items() if k not in ('error', 'message')}
    else:
        code, message = CODES.get(status, 'error'), str(detail)
    return {'v': PROTOCOL_VERSION, 'type': 'error', 'id': req_id, 'op': op,
            'error': {'code': code, 'message': message, 'status': status, **extra}}


def _validation(exc):
    # Locations and messages only: input values could be transcripts or other sensitive text.
    return HTTPException(422, {'error': 'invalid', 'message': 'Validation failed',
                               'fields': [{'loc': list(e['loc']), 'msg': e['msg']} for e in exc.errors()[:10]]})


def _int(req, name, default, low, high):
    value = req.get(name, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise HTTPException(422, f'{name} must be an integer')
    value = int(value)
    if not low <= value <= high:
        raise HTTPException(422, f'{name} must be between {low} and {high}')
    return value


def _job_id(req, name='job_id'):
    value = req.get(name)
    if not isinstance(value, str) or not JOB_ID.match(value):
        raise HTTPException(422, f'{name} is required and must match {JOB_ID.pattern}')
    return value


class Connection:
    def __init__(self, app, ws, check_owner, start_job, blob_call, first_completed):
        self.app, self.ws = app, ws
        self.settings = app.state.settings
        self.service = app.state.service
        self.check_owner, self.start_job, self.blob_call = check_owner, start_job, blob_call
        self.first_completed = first_completed
        self.id = 'aic_' + uuid.uuid4().hex[:16]
        self.outbox = Outbox(self.settings.ai_queue_bytes)
        self.commands = set()
        self.chunks = 0
        self.subs = {}               # (owner, job_id) -> (subscription, pump task)
        self.result_cache = None     # (owner, job_id, updated, text, sha256)
        mux = getattr(app.state, 'live_mux', None)
        if mux is None or mux.service is not self.service:
            mux = app.state.live_mux = LiveMux(self.service, self.settings)
        self.mux = mux
        self.handlers = {
            'submit': self.op_submit, 'status': self.op_status, 'resources': self.op_resources, 'cancel': self.op_cancel,
            'subscribe': self.op_subscribe, 'unsubscribe': self.op_unsubscribe, 'sync': self.op_sync,
            'result': self.op_result, 'artifact.create': self.op_artifact_create,
            'artifact.status': self.op_artifact_status, 'artifact.commit': self.op_artifact_commit,
            'artifact.abort': self.op_artifact_abort,
            'live.start': self.op_live_start, 'live.status': self.op_live_status,
            'live.stop': self.op_live_stop, 'live.cancel': self.op_live_cancel,
        }

    def limits(self):
        s = self.settings
        return {'max_message_bytes': s.ai_max_message_bytes, 'max_inflight': s.ai_max_inflight,
                'max_subscriptions': s.ai_max_subscriptions, 'max_chunk_bytes': s.blob_chunk_bytes,
                'max_header_bytes': MAX_HEADER_BYTES, 'result_chunk_bytes': s.ai_result_chunk_bytes,
                'queue_bytes': s.ai_queue_bytes, **self.mux.limits()}

    # ---- loops -------------------------------------------------------------------------------------------------
    async def run(self, heartbeat_sec, send_timeout_sec):
        tasks = [asyncio.create_task(self.writer(heartbeat_sec, send_timeout_sec)),
                 asyncio.create_task(self.receiver())]
        try:
            await self.first_completed(tasks)
            return 1000
        except Overloaded:
            return 1013
        finally:
            self.mux.detach(self)    # a disconnect is not a cancel: sessions wait out the reconnect grace
            await self.outbox.close()
            pending = tasks + list(self.commands) + [task for _, task in self.subs.values()]
            for subscription, _ in list(self.subs.values()):
                subscription.close()
            self.subs.clear()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def writer(self, heartbeat_sec, send_timeout_sec):
        while True:
            text = await self.outbox.take(heartbeat_sec)
            if text is None:
                text = _dumps({'v': PROTOCOL_VERSION, 'type': 'heartbeat'})
            async with asyncio.timeout(send_timeout_sec):
                await self.ws.send_text(text)

    async def receiver(self):
        while True:
            message = await self.ws.receive()
            if message['type'] == 'websocket.disconnect':
                return
            if message.get('text') is not None:
                await self.on_text(message['text'])
            elif message.get('bytes') is not None:
                await self.on_binary(message['bytes'])

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.commands.add(task)
        task.add_done_callback(self.commands.discard)
        return task

    # ---- framing -----------------------------------------------------------------------------------------------
    async def on_text(self, text):
        limit = self.settings.ai_max_message_bytes
        if len(text) > limit or len(text.encode()) > limit:
            await self.outbox.offer(_error(None, None, 413, f'Message exceeds {limit} bytes'))
            return
        try:
            req = json.loads(text)
        except ValueError:
            await self.outbox.offer(_error(None, None, 400, 'Message is not valid JSON'))
            return
        if not isinstance(req, dict):
            await self.outbox.offer(_error(None, None, 400, 'Message must be a JSON object'))
            return
        req_id, op = req.get('id'), req.get('op')
        if not isinstance(req_id, str) or not REQUEST_ID.match(req_id):
            await self.outbox.offer(_error(None, op if isinstance(op, str) and len(op) <= 32 else None, 400,
                                           f'id is required and must match {REQUEST_ID.pattern}'))
            return
        if req.get('v') != PROTOCOL_VERSION:
            await self.outbox.offer(_error(req_id, None, 400, f'Unsupported protocol version; use v={PROTOCOL_VERSION}'))
            return
        if op == 'ping':
            await self.outbox.offer({'v': PROTOCOL_VERSION, 'type': 'pong', 'id': req_id, 'op': 'ping',
                                     'connection_id': self.id, 'inflight': len(self.commands),
                                     'subscriptions': len(self.subs), 'queued_bytes': self.outbox.used})
            return
        if op not in self.handlers:
            await self.outbox.offer(_error(req_id, None, 400, 'Unknown op'))
            return
        if len(self.commands) - self.chunks >= self.settings.ai_max_inflight:
            await self.outbox.offer(_error(req_id, op, 429, 'Too many commands in flight'))
            return
        self.spawn(self.command(req_id, op, req))

    async def on_binary(self, data):
        try:
            if len(data) < 4:
                raise HTTPException(400, 'Binary frame too short')
            size = int.from_bytes(data[:4], 'big')
            if not 0 < size <= MAX_HEADER_BYTES or 4 + size > len(data):
                raise HTTPException(400, 'Invalid binary header length')
            try:
                header = json.loads(bytes(data[4:4 + size]))
            except ValueError as exc:
                raise HTTPException(400, 'Binary header is not valid JSON') from exc
            if not isinstance(header, dict):
                raise HTTPException(400, 'Binary header must be a JSON object')
        except HTTPException as exc:    # unparseable header: no id/op can be recovered, so none is invented
            await self.outbox.offer(_error(None, None, exc.status_code, exc.detail))
            return
        op = header.get('op') if header.get('op') in BINARY_OPS else None
        req_id = header.get('id')
        if not isinstance(req_id, str) or not REQUEST_ID.match(req_id):    # invalid id is never echoed
            await self.outbox.offer(_error(None, op, 400, 'Binary header needs a valid id'))
            return
        payload = data[4 + size:]
        if header.get('op') == 'live.audio':
            await self.live_audio(req_id, header, bytes(payload))
            return
        if len(payload) > self.settings.blob_chunk_bytes:
            await self.outbox.offer(_error(req_id, 'artifact.chunk', 413,
                                           f'Chunk exceeds {self.settings.blob_chunk_bytes} bytes'))
            return
        if self.chunks >= MAX_CHUNK_INFLIGHT:
            await self.outbox.offer(_error(req_id, 'artifact.chunk', 429, 'Too many chunks in flight'))
            return
        self.chunks += 1
        self.spawn(self.chunk(req_id, header, bytes(payload)))

    async def live_audio(self, req_id, header, pcm):
        """Handled inline in the receive loop: packets of one session keep arrival order, never wait on a bulk
        transfer, and are acked on the control lane. 'buffered' means held in memory only, never durable."""
        try:
            owner = self.check_owner(header.get('owner'))
            body = self.mux.audio(self, owner, _session_id(header), header.get('seq'), header.get('format'), pcm)
        except LiveError as exc:
            await self.outbox.offer(_error(req_id, 'live.audio', exc.status, exc.detail()))
            return
        except HTTPException as exc:
            await self.outbox.offer(_error(req_id, 'live.audio', exc.status_code, exc.detail))
            return
        await self.outbox.offer({'v': PROTOCOL_VERSION, 'type': 'ack', 'id': req_id, 'op': 'live.audio',
                                 'owner': owner, 'received': True,
                                 'status': 'duplicate' if body['duplicate'] else 'buffered', **body})

    async def reply(self, req_id, op, body, bulk=False):
        await self.outbox.put({'v': PROTOCOL_VERSION, 'type': 'ack', 'id': req_id, 'op': op, **body}, bulk=bulk)

    async def failed(self, req_id, op, exc):
        if isinstance(exc, ValidationError):
            exc = _validation(exc)
        if isinstance(exc, HTTPException):
            message = _error(req_id, op, exc.status_code, exc.detail)
        else:
            log.exception('ai socket command %s failed', op)
            message = _error(req_id, op, 500, 'Internal error')
            message['error']['code'] = 'internal'
        await self.outbox.put(message)

    async def command(self, req_id, op, req):
        try:
            owner = self.check_owner(req.get('owner'))
            body = await self.handlers[op](owner, req, req_id)
            if body is not None:
                await self.reply(req_id, op, body, bulk=op in BULK_OPS)
        except (Closed, asyncio.CancelledError):
            raise
        except Exception as exc:  # noqa: BLE001 - every failure becomes a structured error reply
            await self.failed(req_id, op, exc)

    async def chunk(self, req_id, header, payload):
        try:
            owner = self.check_owner(header.get('owner'))
            artifact_id = header.get('artifact_id')
            if not isinstance(artifact_id, str) or not artifact_id or len(artifact_id) > 64:
                raise HTTPException(422, 'artifact_id is required')
            offset = _int(header, 'offset', None, 0, 2 ** 62)
            if offset is None:
                raise HTTPException(422, 'offset is required')
            if not payload:
                raise HTTPException(400, 'Chunk is empty')
            out = await self.blob_call(self.service.blobs.write_chunk, owner, artifact_id, offset, payload)
            await self.reply(req_id, 'artifact.chunk', {'owner': owner, 'artifact_id': artifact_id,
                                                        'offset': offset, **out}, bulk=True)
        except (Closed, asyncio.CancelledError):
            raise
        except Exception as exc:  # noqa: BLE001
            await self.failed(req_id, 'artifact.chunk', exc)
        finally:
            self.chunks -= 1

    # ---- results that are too large to inline ---------------------------------------------------------------
    def shrink(self, message):
        """Results larger than one result page are omitted from events/snapshots; fetch them with op 'result'."""
        result = message.get('result')
        if result is None:
            return message
        size = len(json.dumps(result, separators=(',', ':'), ensure_ascii=True))
        if size <= self.settings.ai_result_chunk_bytes:
            return message
        return {**{k: v for k, v in message.items() if k != 'result'}, 'result_omitted': True, 'result_bytes': size}

    # ---- jobs --------------------------------------------------------------------------------------------------
    async def op_submit(self, owner, req, _):
        kind = req.get('kind')
        if kind not in SUBMIT_MODELS:
            raise HTTPException(422, f'kind must be one of {sorted(SUBMIT_MODELS)}')
        params, identity = req.get('params') or {}, req.get('identity') or {}
        if not isinstance(params, dict) or not isinstance(identity, dict):
            raise HTTPException(422, 'params and identity must be objects')
        identity = JobIdentity.model_validate(identity)
        body = SUBMIT_MODELS[kind].model_validate(params)
        artifact_id = req.get('artifact_id')
        if kind == 'transcription':
            if not isinstance(artifact_id, str) or not artifact_id or len(artifact_id) > 64:
                raise HTTPException(422, 'transcription needs the artifact_id of a committed artifact')
        elif artifact_id is not None:
            raise HTTPException(422, 'artifact_id is only used by transcription')
        out = await self.start_job(owner, kind, body, identity, artifact_id=artifact_id)
        return {'owner': owner, 'job_id': out['job_id'], 'status': out['status'], 'duplicate': out['duplicate'],
                'superseded': out['superseded'], 'epoch': self.service.events.epoch}

    async def op_resources(self, owner, req, _):
        """T12: admission, memory budget, reservations, queue and model lifecycle (no per-owner data)."""
        return {'resources': self.service.resource_status()}

    async def op_status(self, owner, req, _):
        from .app import _snapshot_message
        job_id = _job_id(req)
        snapshot = _snapshot_message(self.service, job_id, owner)
        if snapshot is None:
            raise HTTPException(404, 'Job not found')
        return {'owner': owner, 'job_id': job_id, 'snapshot': self.shrink(snapshot)}

    async def op_cancel(self, owner, req, _):
        job_id = _job_id(req)
        wait = req.get('wait', 0)
        if isinstance(wait, bool) or not isinstance(wait, (int, float)):
            raise HTTPException(422, 'wait must be a number of seconds')
        outcome = await self.service.cancel_job(owner, job_id, wait=max(0.0, min(float(wait), 30.0)))
        if outcome is None:
            raise HTTPException(404, 'Job not found')
        return {'owner': owner, **outcome}

    async def op_sync(self, owner, req, _):
        scope = JobIdentity.model_validate({'meeting_id': req.get('meeting_id'),
                                            'workflow_id': req.get('workflow_id')})
        limit = _int(req, 'limit', 100, 1, 200)
        active_only = req.get('active_only', False)
        if not isinstance(active_only, bool):
            raise HTTPException(422, 'active_only must be a boolean')
        hub = self.service.events
        rows = self.service.store.list_jobs(owner, meeting_id=scope.meeting_id, workflow_id=scope.workflow_id,
                                            active_only=active_only, limit=limit)
        jobs = [{'job_id': r['id'], 'kind': r['kind'], 'status': r['status'],
                 'queue_position': r.get('queue_position'), 'meeting_id': r.get('meeting_id'),
                 'session_id': r.get('session_id'), 'workflow_id': r.get('workflow_id'), 'stage': r.get('stage'),
                 'attempt': r.get('attempt'), 'created': r['created'], 'updated': r['updated'],
                 'has_result': r.get('result') is not None, 'error': r.get('error'),
                 'seq': hub.last_seq(r['id'])} for r in rows]
        return {'owner': owner, 'jobs': jobs, 'epoch': hub.epoch}

    async def op_result(self, owner, req, _):
        job_id = _job_id(req)
        job = self.service.store.get(job_id, owner)
        if job is None:
            raise HTTPException(404, 'Job not found')
        if job['status'] != 'completed':
            raise HTTPException(409, {'error': 'not_completed', 'message': 'Job has no result',
                                      'status': job['status']})
        offset = _int(req, 'offset', 0, 0, 2 ** 62)
        page = self.settings.ai_result_chunk_bytes
        limit = _int(req, 'limit', page, 1, page)
        key = (owner, job_id, job['updated'])
        if not self.result_cache or self.result_cache[0] != key:
            # ASCII-only JSON: byte offsets equal character offsets, so any slice is safe to reassemble.
            text = json.dumps(job['result'], separators=(',', ':'), ensure_ascii=True)
            self.result_cache = (key, text, hashlib.sha256(text.encode()).hexdigest())
        _, text, digest = self.result_cache
        if offset > len(text):
            raise HTTPException(400, 'offset is beyond the end of the result')
        end = min(len(text), offset + limit)
        return {'owner': owner, 'job_id': job_id, 'offset': offset, 'next_offset': end, 'total_bytes': len(text),
                'sha256': digest, 'done': end >= len(text), 'data': text[offset:end]}

    # ---- subscriptions -----------------------------------------------------------------------------------------
    def drop(self, key):
        entry = self.subs.pop(key, None)
        if entry:
            entry[0].close()
            if entry[1] is not None and entry[1] is not asyncio.current_task():
                entry[1].cancel()
        return entry is not None

    async def op_subscribe(self, owner, req, req_id):
        from .app import _initial_messages
        job_id = _job_id(req)
        after_seq = _int(req, 'after_seq', None, 0, 2 ** 62)
        epoch = req.get('epoch')
        if epoch is not None and (not isinstance(epoch, str) or len(epoch) > 64):
            raise HTTPException(422, 'epoch must be a string')
        key = (owner, job_id)
        self.drop(key)   # resubscribing replaces the old stream (new cursor)
        if len(self.subs) >= self.settings.ai_max_subscriptions:
            raise HTTPException(429, {'error': 'subscription_limit', 'message': 'Too many subscriptions'})
        if self.service.store.get(job_id, owner) is None:
            raise HTTPException(404, 'Job not found')
        try:
            # Subscribe and build the replay in one synchronous step: nothing published in between is missed.
            subscription = self.service.events.subscribe(job_id, owner, after_seq=after_seq, epoch=epoch)
        except PermissionError as exc:
            raise HTTPException(404, 'Job not found') from exc
        except SubscriptionLimit as exc:
            raise HTTPException(429, {'error': 'subscription_limit', 'message': 'Event capacity reached'}) from exc
        initial = _initial_messages(self.service, subscription, job_id, owner, after_seq)
        self.subs[key] = (subscription, None)
        try:
            await self.reply(req_id, 'subscribe', {'owner': owner, 'job_id': job_id,
                                                   'replay_status': subscription.replay_status,
                                                   'epoch': self.service.events.epoch})
        except BaseException:
            self.drop(key)
            raise
        if self.subs.get(key, (None,))[0] is subscription:
            task = asyncio.create_task(self.pump(key, subscription, initial, after_seq))
            self.subs[key] = (subscription, task)
        return None

    async def op_unsubscribe(self, owner, req, _):
        job_id = _job_id(req)
        return {'owner': owner, 'job_id': job_id, 'removed': self.drop((owner, job_id))}

    async def pump(self, key, subscription, initial, after_seq):
        from .app import HEARTBEAT_SEC, _resync
        owner, job_id = key
        hub = self.service.events
        reason = 'stream_closed'

        async def emit(message):
            await self.outbox.put({'v': PROTOCOL_VERSION, 'type': 'event', 'owner': owner, 'job_id': job_id,
                                   'event': self.shrink(message)})

        try:
            sent = max([m.get('seq') or 0 for m in initial]
                       + [after_seq if subscription.replay_status == REPLAY_OK else 0])
            queue = list(initial)
            while True:
                for message in queue:
                    await emit(message)
                    sent = max(sent, message.get('seq') or 0)
                    if message['type'] in TERMINAL_TYPES:
                        reason = 'terminal'
                        return
                item = await subscription.get(timeout=HEARTBEAT_SEC)
                if item is None:
                    if subscription.closed:
                        return
                    queue = []
                elif isinstance(item, tuple):   # overflow while we were backpressured: resync from the store
                    queue = _resync(self.service, job_id, owner, item[1], None)
                elif item.seq <= sent:
                    queue = []
                else:
                    queue = [item.wire(hub.epoch)]
        except (Closed, asyncio.CancelledError):
            reason = None
            raise
        finally:
            subscription.close()
            if self.subs.get(key, (None,))[0] is subscription:
                del self.subs[key]
                if reason:
                    try:
                        await self.outbox.put({'v': PROTOCOL_VERSION, 'type': 'unsubscribed', 'owner': owner,
                                               'job_id': job_id, 'reason': reason})
                    except Closed:
                        pass

    # ---- artifacts ---------------------------------------------------------------------------------------------
    def _artifact_id(self, req):
        value = req.get('artifact_id')
        if not isinstance(value, str) or not value or len(value) > 64:
            raise HTTPException(422, 'artifact_id is required')
        return value

    async def op_artifact_create(self, owner, req, _):
        body = ArtifactUpload.model_validate({k: req.get(k) for k in ('size', 'sha256', 'meeting_id')})
        out = await self.blob_call(self.service.blobs.init_upload, owner, body.size, body.sha256, body.meeting_id)
        return {'owner': owner, **(out if isinstance(out, dict) else {'artifact_id': out})}

    async def op_artifact_status(self, owner, req, _):
        out = await self.blob_call(self.service.blobs.status, owner, self._artifact_id(req))
        return {'owner': owner, **out}

    async def op_artifact_commit(self, owner, req, _):
        out = await self.blob_call(self.service.blobs.commit, owner, self._artifact_id(req))
        return {'owner': owner, **out}

    async def op_artifact_abort(self, owner, req, _):
        artifact_id = self._artifact_id(req)
        out = await self.blob_call(self.service.blobs.abort, owner, artifact_id)
        return {'owner': owner, **out}

    # ---- T09 multiplexed live sessions (in-memory, never durable; no DB job per packet) -------------------------
    async def op_live_start(self, owner, req, _):
        session_id = _session_id(req)
        meeting_id = req.get('meeting_id')
        if meeting_id is not None and (not isinstance(meeting_id, str) or not SESSION_ID.match(meeting_id)):
            raise HTTPException(422, f'meeting_id must match {SESSION_ID.pattern}')
        options = req.get('options') or {}
        if not isinstance(options, dict):
            raise HTTPException(422, 'options must be an object')
        options = TranscriptionOptions.model_validate(options).model_dump()
        try:
            body = self.mux.start(self, owner, session_id, meeting_id, options)
        except LiveError as exc:
            raise _live(exc) from exc
        return {'owner': owner, **body}

    async def op_live_status(self, owner, req, _):
        try:
            return {'owner': owner, **self.mux.status(owner, _session_id(req))}
        except LiveError as exc:
            raise _live(exc) from exc

    async def op_live_stop(self, owner, req, _):
        session_id = _session_id(req)
        timeout = req.get('timeout', LIVE_STOP_TIMEOUT_SEC)
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 0 < timeout <= 600:
            raise HTTPException(422, 'timeout must be a number in (0, 600]')
        try:
            return {'owner': owner, **await self.mux.stop(owner, session_id, timeout)}
        except LiveError as exc:
            raise _live(exc) from exc

    async def op_live_cancel(self, owner, req, _):
        try:
            return {'owner': owner, **await self.mux.cancel(owner, _session_id(req))}
        except LiveError as exc:
            raise _live(exc) from exc


def _session_id(req):
    value = req.get('session_id')
    if not isinstance(value, str) or not SESSION_ID.match(value):
        raise HTTPException(422, f'session_id is required and must match {SESSION_ID.pattern}')
    return value


def _live(exc):
    return HTTPException(exc.status, exc.detail())


def register_ai_socket(app, *, check_key, check_owner, start_job, blob_call):
    app.state.ai_connections = 0

    async def handshake(ws):
        """Accepts, then requires {v:1, id, op:'hello', api_key?} first; the key may also be the X-API-Key header."""
        await ws.accept()
        try:
            first = await asyncio.wait_for(ws.receive(), HELLO_TIMEOUT_SEC)
        except TimeoutError:
            await ws.close(code=1008)
            return None
        if first['type'] == 'websocket.disconnect':
            return None
        text = first.get('text')
        req = None
        if isinstance(text, str) and len(text) <= HELLO_MAX_BYTES:
            try:
                req = json.loads(text)
            except ValueError:
                req = None
        if not (isinstance(req, dict) and req.get('v') == PROTOCOL_VERSION and req.get('op') == 'hello'
                and isinstance(req.get('id'), str) and REQUEST_ID.match(req['id'])):
            await ws.send_json(_error(None, 'hello', 400, 'First message must be a v1 hello'))
            await ws.close(code=1008)
            return None
        try:
            check_key(req.get('api_key') or ws.headers.get('x-api-key'))
        except HTTPException as exc:
            await ws.send_json(_error(req['id'], 'hello', exc.status_code, exc.detail))
            await ws.close(code=1008)
            return None
        if app.state.ai_connections >= app.state.settings.ai_max_connections:
            await ws.send_json(_error(req['id'], 'hello', 429, 'Too many AI connections'))
            await ws.close(code=1013)
            return None
        return req['id']

    @app.websocket('/v1/ai')
    async def ai_socket(ws: WebSocket):
        from .app import HEARTBEAT_SEC, WS_SEND_TIMEOUT_SEC, _first_completed
        try:
            hello_id = await handshake(ws)
        except (WebSocketDisconnect, OSError, RuntimeError):
            return
        if hello_id is None:
            return
        app.state.ai_connections += 1
        code = 1000
        try:
            connection = Connection(app, ws, check_owner, start_job, blob_call, _first_completed)
            await ws.send_json({'v': PROTOCOL_VERSION, 'type': 'ack', 'id': hello_id, 'op': 'hello',
                                'protocol': PROTOCOL_VERSION, 'connection_id': connection.id,
                                'epoch': app.state.service.events.epoch, 'limits': connection.limits()})
            code = await connection.run(HEARTBEAT_SEC, WS_SEND_TIMEOUT_SEC)
        except (WebSocketDisconnect, OSError, RuntimeError, TimeoutError, Closed):
            pass
        finally:
            app.state.ai_connections -= 1
            try:
                await ws.close(code=code)
            except (RuntimeError, OSError, WebSocketDisconnect):
                pass
