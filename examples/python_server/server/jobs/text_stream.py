"""T10 real-time LLM token streaming: one bounded, batched text stream per running LLM job.

The provider adapter calls `write(text)` with each real incremental piece of the final user-facing
output (never prompts, intermediate NotesFlow steps or reasoning). Pieces are batched and published as
ordered `text_delta` events on the job's EventHub stream:

    {type: 'text_delta', seq, epoch, job_id, <identity>, offset, text, chars[, truncated]}

`offset` is the number of characters (Unicode code points) streamed before this delta, `chars` the total
after it. `text_reset {reason, chars: 0}` tells clients to discard the streamed text (a provider retry, or
the final result differing from what was streamed). The completed `done.result` is always authoritative.

All methods run on the event-loop thread. Every publish is guarded: once the job is cancelled, superseded,
finished or no longer the registered attempt, writes are dropped (no late or stale deltas).
"""

DELTA_MAX_CHARS = 16384   # one text_delta never exceeds this (keeps events far below EventHub's size cap)


class TextStream:
    def __init__(self, service, entry, identity, loop, *, batch_chars, interval, max_chars):
        self.service, self.entry, self.identity, self.loop = service, entry, identity, loop
        self.batch_chars, self.interval, self.max_chars = batch_chars, interval, max_chars
        self.parts = []           # flushed (published) text
        self.chars = 0            # flushed characters
        self.pending = []
        self.pending_chars = 0
        self.truncated = False
        self.closed = False
        self.timer = None

    def current(self):
        entry = self.entry
        return (not self.closed and entry.cancel_reason is None
                and self.service.running.get(entry.job_id) is entry)

    def write(self, text):
        """Accepts one real incremental piece of output. Never blocks; drops writes on a stale stream."""
        if not text or not isinstance(text, str) or self.truncated or not self.current():
            return
        self.pending.append(text)
        self.pending_chars += len(text)
        if self.pending_chars >= self.batch_chars:
            self.flush()
        elif self.timer is None:
            self.timer = self.loop.call_later(self.interval, self._on_timer)

    def _on_timer(self):
        self.timer = None
        self.flush()

    def _cancel_timer(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def flush(self):
        """Publishes all pending text as ordered text_delta events (split to bounded sizes)."""
        self._cancel_timer()
        if not self.pending:
            return
        text = ''.join(self.pending)
        self.pending.clear()
        self.pending_chars = 0
        if self.truncated or not self.current():
            return
        room = self.max_chars - self.chars
        truncated = len(text) > room
        if truncated:
            text = text[:room]
        for start in range(0, len(text), DELTA_MAX_CHARS):
            piece = text[start:start + DELTA_MAX_CHARS]
            last = start + DELTA_MAX_CHARS >= len(text)
            self._publish(piece, truncated and last)
        if truncated:
            if not text:
                self._publish('', True)
            self.truncated = True

    def _publish(self, piece, truncated):
        offset = self.chars
        self.parts.append(piece)
        self.chars += len(piece)
        payload = {'status': 'running', 'offset': offset, 'text': piece, 'chars': self.chars}
        if truncated:
            payload['truncated'] = True
        self.service.events.publish(self.entry.job_id, self.entry.owner, 'text_delta', payload,
                                    identity=self.identity)

    def reset(self, reason):
        """Discards streamed text (e.g. before a provider retry) and tells subscribers to do the same."""
        self._cancel_timer()
        self.pending.clear()
        self.pending_chars = 0
        had_text = bool(self.chars or self.truncated)
        self.parts, self.chars, self.truncated = [], 0, False
        if had_text and self.current():
            self.service.events.publish(self.entry.job_id, self.entry.owner, 'text_reset',
                                        {'status': 'running', 'reason': reason, 'chars': 0},
                                        identity=self.identity)

    def close(self):
        """Stops the stream for good; later writes are dropped."""
        self._cancel_timer()
        self.pending.clear()
        self.pending_chars = 0
        self.closed = True

    @property
    def text(self):
        return ''.join(self.parts)

    def snapshot(self):
        """Authoritative accumulated text: exactly what all text_delta events up to the last seq carried."""
        return {'text': self.text, 'chars': self.chars, 'truncated': self.truncated}

    def matches(self, final):
        """True when the streamed text equals the final text (or is its exact prefix when truncated)."""
        if not isinstance(final, str):
            return False
        text = self.text
        return final.startswith(text) if self.truncated else final == text
