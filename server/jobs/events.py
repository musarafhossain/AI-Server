"""In-process EventHub: per-job event streams with sequencing, bounded replay and bounded subscribers.

Scope and guarantees (see IMPLEMENTATION_PROGRESS.md, T05):

* A *stream* is one job. `seq` is assigned by the hub, starts at 1 and strictly increases within that job's
  stream. It is not a global or per-connection order: a future multiplexed socket carries (job_id, seq) pairs
  and keeps one cursor per job.
* `seq` is monotonic, not dense: consecutive progress events are coalesced in history and in subscriber
  queues, so a client can see seq jump. Loss is never inferred from jumps; the hub reports it explicitly with
  a `resync` event (cursor expired, overflow, unknown stream, restart).
* Cursor semantics: `after_seq=N` means "I have processed every event with seq <= N"; replay returns the
  retained events with seq > N, in order. Replay and live registration happen in one synchronous call (no
  await between them, single event loop), so nothing published after the replay is missed and nothing is
  delivered twice. Clients still drop any event with seq <= their cursor (duplicate-safe consumption).
* `epoch` identifies this process's hub. History lives only in memory: after a restart every stream is gone,
  seq numbering restarts and old cursors are answered with `resync` + a durable snapshot from the JobStore,
  never with a pretended successful replay.
* Producers never wait: publish() is synchronous and never blocks; a slow subscriber only loses its own
  queue (marked overflowed and resynced from a snapshot), never the job, the history or other subscribers.
* Terminal consistency: after a stream's terminal event (done/error) the hub drops any further lifecycle,
  progress or terminal events for it; one `execution` event (confirmed termination status) is still allowed.

All methods must be called from the event loop thread.
"""
import asyncio
import json
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field

TERMINAL_TYPES = frozenset({'done', 'error'})
COALESCE_TYPES = frozenset({'progress'})
IDENTITY_FIELDS = ('meeting_id', 'session_id', 'workflow_id', 'stage', 'attempt')

HISTORY_PER_STREAM = 128         # retained events per job (after progress coalescing)
MAX_STREAMS = 2048               # streams kept in memory; terminal ones are evicted first
STREAM_TTL_SEC = 3600            # terminal streams without subscribers are pruned after this long
SUBSCRIBER_QUEUE = 64            # pending events per subscriber before it is marked overflowed
MAX_SUBSCRIBERS_PER_STREAM = 16
SUBSCRIBER_IDLE_SEC = 300        # a subscription not read for this long is closed by prune()
MAX_EVENT_BYTES = 256 * 1024     # larger payloads are kept compacted in history (state stays in the store)
MAX_HUB_BYTES = 64 * 1024 * 1024  # approximate bytes of retained history across all streams
MAX_SCOPED_PER_OWNER = 8         # owner/meeting (scoped) subscriptions per owner

# Replay outcomes. Only REPLAY_OK means the returned events are the complete continuation of the cursor.
REPLAY_OK = 'ok'
REPLAY_NONE = 'none'             # no cursor given: caller starts from a snapshot
REPLAY_EXPIRED = 'expired'       # cursor older than the retained history
REPLAY_INVALID = 'invalid'       # cursor ahead of the stream (e.g. from before a restart) or malformed
REPLAY_RESET = 'reset'           # cursor from another hub epoch (server restarted)
REPLAY_UNAVAILABLE = 'unavailable'  # this process has no complete history for the job


class SubscriptionLimit(Exception):
    """Too many subscribers (global or per stream)."""


@dataclass(eq=False)
class Event:
    type: str
    seq: int
    timestamp: float
    job_id: str
    owner: str
    payload: dict
    identity: dict = field(default_factory=dict)   # only the identity fields that apply
    compact: bool = False                          # payload trimmed in history; read state from the store
    size: int = 0                                  # approximate retained bytes (set by the hub)

    def wire(self, epoch=None):
        """The client message: legacy flat fields (type, job_id, status, ...) plus seq, timestamp, identity."""
        message = {**self.payload, 'type': self.type, 'job_id': self.job_id, 'seq': self.seq,
                   'timestamp': self.timestamp}
        if self.identity:
            message['identity'] = dict(self.identity)
        if self.compact:
            message['compact'] = True
        if epoch:
            message['epoch'] = epoch
        return message


def _compact(event):
    """A history copy of an oversized event: lifecycle fields kept, bulky ones (result) dropped."""
    try:
        size = len(json.dumps(event.payload, default=str))
    except (TypeError, ValueError):
        size = MAX_EVENT_BYTES + 1
    if size <= MAX_EVENT_BYTES:
        event.size = size + 128
        return event
    small = {k: v for k, v in event.payload.items() if k in ('status', 'queue_position', 'error', 'progress',
                                                           'execution', 'confirmed', 'stage', 'value')}
    if len(json.dumps(small.get('error'), default=str)) > 4096:
        small['error'] = 'Error too large for an event; read the job status'
    return Event(event.type, event.seq, event.timestamp, event.job_id, event.owner, small,
                 event.identity, compact=True, size=len(json.dumps(small, default=str)) + 128)


class Subscription:
    """One consumer. Bounded queue; progress coalesced; overflow marks it for resync instead of blocking."""

    def __init__(self, hub, owner, job_id=None, meeting_id=None, maxsize=SUBSCRIBER_QUEUE):
        self.hub, self.owner, self.job_id, self.meeting_id = hub, owner, job_id, meeting_id
        self.maxsize = maxsize
        self.queue = deque()
        self.replay = []                 # events to deliver before live ones (job subscriptions only)
        self.replay_status = REPLAY_NONE
        self.overflowed = False
        self.closed = False
        self.dropped = 0
        self.last_read = time.monotonic()
        self._ready = asyncio.Event()

    def matches(self, event):
        if event.owner != self.owner:
            return False
        if self.job_id is not None:
            return event.job_id == self.job_id
        return self.meeting_id is None or event.identity.get('meeting_id') == self.meeting_id

    def offer(self, event):
        """Called by the hub; never blocks."""
        if self.closed or self.overflowed:
            return
        if event.type in COALESCE_TYPES and self.queue and self.queue[-1].type in COALESCE_TYPES \
                and self.queue[-1].job_id == event.job_id:
            self.queue[-1] = event
        elif len(self.queue) >= self.maxsize:
            # Explicit overflow: drop the backlog and make the consumer resync from a durable snapshot.
            self.dropped += len(self.queue) + 1
            self.queue.clear()
            self.overflowed = True
        else:
            self.queue.append(event)
        self._ready.set()

    def get_nowait(self):
        """The next item: an Event, a ('resync', reason) tuple, or None when nothing is pending."""
        self.last_read = time.monotonic()
        if self.overflowed:
            self.overflowed = False
            self.queue.clear()
            return ('resync', 'overflow')
        if self.queue:
            return self.queue.popleft()
        self._ready.clear()
        return None

    async def get(self, timeout=None):
        """Waits for the next item (see get_nowait). Returns None on timeout or once closed."""
        while not self.closed:
            item = self.get_nowait()
            if item is not None:
                return item
            try:
                await asyncio.wait_for(self._ready.wait(), timeout)
            except TimeoutError:
                self.last_read = time.monotonic()
                return None
        return None

    def close(self):
        if not self.closed:
            self.closed = True
            self._ready.set()
            self.hub._remove(self)


class _Stream:
    def __init__(self, job_id, owner, identity, complete):
        self.job_id, self.owner = job_id, owner
        self.identity = identity
        self.complete = complete           # history starts at the job's first event in this process
        self.last_seq = 0
        self.history = deque()
        self.horizon = 0                   # every event with seq > horizon is still retained
        self.terminal_seq = None
        self.execution_sent = False
        self.updated = time.monotonic()
        self.subscribers = set()
        self.bytes = 0


class EventHub:
    def __init__(self, max_subscribers=200, history=HISTORY_PER_STREAM, max_streams=MAX_STREAMS,
                 queue_size=SUBSCRIBER_QUEUE, per_stream=MAX_SUBSCRIBERS_PER_STREAM, max_bytes=MAX_HUB_BYTES,
                 per_owner_scoped=MAX_SCOPED_PER_OWNER):
        self.max_bytes, self.per_owner_scoped = max_bytes, per_owner_scoped
        self.total_bytes = 0
        self.epoch = uuid.uuid4().hex[:12]
        self.max_subscribers, self.history_size, self.max_streams = max_subscribers, history, max_streams
        self.queue_size, self.per_stream = queue_size, per_stream
        self.streams: OrderedDict[str, _Stream] = OrderedDict()
        self.scoped: set[Subscription] = set()   # owner/meeting subscriptions (multiplexing groundwork)

    # ---- publishing ----
    def publish(self, job_id, owner, event_type, payload=None, identity=None, first=False):
        """Records and fans out one event. Returns the Event, or None when dropped (after terminal)."""
        stream = self.streams.get(job_id)
        if stream is not None and stream.owner != owner:
            return None   # never mix owners in one stream
        if stream is None:
            stream = self._create(job_id, owner, identity, complete=first)
        elif identity:
            stream.identity = self._identity(identity)
        if stream.terminal_seq is not None:
            if event_type != 'execution' or stream.execution_sent:
                return None   # stale progress/state or a repeated terminal event
        if event_type == 'execution':
            stream.execution_sent = True
        stream.last_seq += 1
        event = Event(event_type, stream.last_seq, time.time(), job_id, owner, dict(payload or {}),
                      dict(stream.identity))
        if event_type in TERMINAL_TYPES:
            stream.terminal_seq = event.seq
        self._record(stream, event)
        stream.updated = time.monotonic()
        self.streams.move_to_end(job_id)
        for subscription in tuple(stream.subscribers):
            subscription.offer(event)
        for subscription in tuple(self.scoped):
            if subscription.matches(event):
                subscription.offer(event)
        return event

    def _record(self, stream, event):
        history = stream.history
        if event.type in COALESCE_TYPES and history and history[-1].type in COALESCE_TYPES:
            self._account(stream, -history[-1].size)
            history[-1] = _compact(event)   # coalesced progress: replay delivers only the newest value
        else:
            history.append(_compact(event))
        self._account(stream, history[-1].size)
        while len(history) > self.history_size:
            self._trim(stream)
        self._enforce_bytes()

    def _account(self, stream, delta):
        stream.bytes += delta
        self.total_bytes += delta

    def _trim(self, stream):
        # Advancing the horizon makes older cursors answer REPLAY_EXPIRED (snapshot), never a partial replay.
        old = stream.history.popleft()
        stream.horizon = old.seq
        self._account(stream, -old.size)

    def _enforce_bytes(self):
        """Global history budget: trims the oldest retained events, idle terminal streams first."""
        if self.total_bytes <= self.max_bytes:
            return
        for idle_only in (True, False):
            for stream in tuple(self.streams.values()):   # least recently updated first
                if idle_only and (stream.terminal_seq is None or stream.subscribers):
                    continue
                while stream.history and self.total_bytes > self.max_bytes:
                    self._trim(stream)
                if self.total_bytes <= self.max_bytes:
                    return

    def _forget(self, job_id):
        stream = self.streams.pop(job_id, None)
        if stream is not None:
            self.total_bytes -= stream.bytes
        return stream

    @staticmethod
    def _identity(identity):
        return {k: identity[k] for k in IDENTITY_FIELDS if identity and identity.get(k) not in (None, '')
                and not (k == 'attempt' and identity.get(k) == 0 and not identity.get('stage'))}

    def _create(self, job_id, owner, identity, complete):
        stream = _Stream(job_id, owner, self._identity(identity), complete)
        self.streams[job_id] = stream
        self._evict()
        return stream

    def _evict(self):
        while len(self.streams) > self.max_streams:
            victim = next((s for s in self.streams.values() if s.terminal_seq is not None and not s.subscribers),
                          None) or next((s for s in self.streams.values() if not s.subscribers), None)
            if victim is None:
                return
            self._forget(victim.job_id)

    # ---- subscribing ----
    def subscriber_count(self):
        return sum(len(s.subscribers) for s in self.streams.values()) + len(self.scoped)

    def subscribe(self, job_id, owner, after_seq=None, epoch=None, maxsize=None):
        """Registers a job subscription and computes its replay in the same synchronous step.

        The returned Subscription carries `replay` (events with seq > after_seq) and `replay_status`; on any
        status other than ok/none the caller must resync from a durable snapshot. Raises PermissionError for
        another owner's stream and SubscriptionLimit when full.
        """
        stream = self.streams.get(job_id)
        if stream is not None and stream.owner != owner:
            raise PermissionError(job_id)
        if self.subscriber_count() >= self.max_subscribers:
            raise SubscriptionLimit('subscriber limit reached')
        if stream is not None and len(stream.subscribers) >= self.per_stream:
            raise SubscriptionLimit('per-job subscriber limit reached')
        subscription = Subscription(self, owner, job_id=job_id, maxsize=maxsize or self.queue_size)
        if stream is None:
            stream = self._create(job_id, owner, None, complete=False)
        subscription.replay_status, subscription.replay = self._replay(stream, after_seq, epoch)
        stream.subscribers.add(subscription)
        return subscription

    def subscribe_scope(self, owner, meeting_id=None, maxsize=None):
        """Live-only subscription to every job of one owner (optionally one meeting). No replay: cursors are
        per job. Groundwork for a multiplexed socket; isolation is by owner and meeting."""
        if self.subscriber_count() >= self.max_subscribers:
            raise SubscriptionLimit('subscriber limit reached')
        if sum(1 for s in self.scoped if s.owner == owner) >= self.per_owner_scoped:
            raise SubscriptionLimit('per-owner scoped subscription limit reached')
        subscription = Subscription(self, owner, meeting_id=meeting_id, maxsize=maxsize or self.queue_size)
        self.scoped.add(subscription)
        return subscription

    def _replay(self, stream, after_seq, epoch):
        if after_seq is None:
            return REPLAY_NONE, []
        if epoch is not None and epoch != self.epoch:
            return REPLAY_RESET, []
        if not isinstance(after_seq, int) or after_seq < 0:
            return REPLAY_INVALID, []
        if not stream.complete and epoch is None:
            # Created after the job began (restart/recovery or an evicted stream): a cursor without our epoch
            # may come from an earlier process (even past our last_seq), so a replay could silently skip events.
            return REPLAY_UNAVAILABLE, []
        if after_seq > stream.last_seq:
            return REPLAY_INVALID, []
        if after_seq < stream.horizon:
            return REPLAY_EXPIRED, []
        return REPLAY_OK, [e for e in stream.history if e.seq > after_seq]

    def _remove(self, subscription):
        if subscription.job_id is None:
            self.scoped.discard(subscription)
            return
        stream = self.streams.get(subscription.job_id)
        if stream is not None:
            stream.subscribers.discard(subscription)

    # ---- inspection and retention ----
    def last_seq(self, job_id):
        stream = self.streams.get(job_id)
        return stream.last_seq if stream else 0

    def stream_info(self, job_id):
        stream = self.streams.get(job_id)
        if stream is None:
            return None
        return {'last_seq': stream.last_seq, 'horizon': stream.horizon, 'retained': len(stream.history),
                'terminal_seq': stream.terminal_seq, 'complete': stream.complete,
                'subscribers': len(stream.subscribers), 'bytes': stream.bytes}

    def history(self, job_id):
        stream = self.streams.get(job_id)
        return list(stream.history) if stream else []

    def drop_stream(self, job_id):
        """Forgets a job (its row was deleted by retention). Its subscribers are closed."""
        stream = self._forget(job_id)
        if stream is not None:
            for subscription in tuple(stream.subscribers):
                subscription.closed = True
                subscription._ready.set()

    def prune(self, now=None):
        """Closes idle subscriptions and drops expired terminal streams. Called from the cleanup loop."""
        now = time.monotonic() if now is None else now
        everyone = [s for stream in self.streams.values() for s in stream.subscribers] + list(self.scoped)
        for subscription in everyone:
            if now - subscription.last_read > SUBSCRIBER_IDLE_SEC:
                subscription.close()
        for job_id in [j for j, s in self.streams.items() if s.terminal_seq is not None and not s.subscribers
                       and now - s.updated > STREAM_TTL_SEC]:
            self._forget(job_id)
