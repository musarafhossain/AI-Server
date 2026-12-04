"""T11 accurate LLM processing progress: one throttled tracker per running AI Notes / chat job.

Providers report only what really happened through `apply(event)`; nothing here is timer-driven or guessed.
Published as ordered `progress` events on the job's EventHub stream (separate from text_delta/text_reset):

    {type: 'progress', status: 'running', stage, mode, value?, chunks?, round?, groups?, calls?, overall?,
     metrics: {elapsed_ms, phase_elapsed_ms, generated_chars?, generated_tokens?, tokens_per_sec?, load_ms?},
     attempt, fallback?}

* stage: preparing | model_loading | analyzing_chunks | combining | generating | processing | finalizing
* mode 'determinate': `value` (0..100) is the share of the current phase's known units (chunks or groups)
  completed. 'indeterminate': no value (model loading, final generation, providers without progress).
* overall {mode: 'estimated', value <= 99, basis: 'calls_planned'}: calls completed / calls planned so far in
  hierarchical notes; the plan can grow when a consolidation round is needed, so it is only an estimate.
* metrics are omitted when unavailable: generated_tokens only when every completed call reported a provider
  token count; tokens_per_sec only from provider-measured eval time (Ollama); never from max_tokens.

All methods run on the event-loop thread. Every publish is guarded like TextStream: once the job is
cancelled, superseded, finished or no longer the registered attempt, events are dropped.
"""
import time

DETERMINATE_UNITS = {'analyzing_chunks': 'chunks', 'combining': 'groups'}


def _count(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


class LLMProgress:
    def __init__(self, service, entry, identity, loop, *, interval, clock=time.monotonic):
        self.service, self.entry, self.identity, self.loop = service, entry, identity, loop
        self.interval, self.clock = interval, clock
        self.started = self.phase_started = clock()
        self.phase = None
        self.attempt, self.fallback = 1, None
        self.stream = None          # the job's TextStream, for generated_chars during final generation
        self.final_chars = None
        self.closed = False
        self.timer = None
        self.last_publish = None
        self._reset_counts()

    def _reset_counts(self):
        self.units = {}             # 'chunks' / 'groups' -> {completed, total}
        self.round = None
        self.calls = None           # {completed, total}
        self.tokens = self.token_calls = 0
        self.eval_tokens, self.eval_ms = 0, 0.0
        self.load_ms = None

    def current(self):
        entry = self.entry
        return (not self.closed and entry.cancel_reason is None
                and self.service.running.get(entry.job_id) is entry)

    def set_phase(self, name):
        self.apply({'phase': name})

    def apply(self, event):
        """Applies one real provider/flow event; phase changes publish at once, other changes are throttled."""
        if not isinstance(event, dict) or not self.current():
            return
        force = False
        attempt = event.get('attempt')
        if isinstance(attempt, int) and attempt != self.attempt:
            self.attempt, self.fallback = attempt, event.get('fallback')
            self._reset_counts()    # a failed attempt's counts never leak into the retry
            force = True
        phase = event.get('phase')
        if phase and phase != self.phase:
            self.phase, self.phase_started = phase, self.clock()
            force = True
        for unit in ('chunks', 'groups'):
            value = event.get(unit)
            if isinstance(value, dict) and _count(value.get('completed')) and _count(value.get('total')):
                self.units[unit] = {'completed': value['completed'], 'total': value['total']}
        if isinstance(event.get('round'), int):
            self.round = event['round']
        calls = event.get('calls')
        if isinstance(calls, dict) and _count(calls.get('completed')) and _count(calls.get('total')):
            self.calls = {'completed': calls['completed'], 'total': calls['total']}
        usage = event.get('usage')
        if isinstance(usage, dict):
            tokens = usage.get('completion_tokens')
            if _count(tokens):
                self.tokens += int(tokens)
                self.token_calls += 1
                if _count(usage.get('eval_ms')) and usage['eval_ms'] > 0:
                    self.eval_tokens += int(tokens)
                    self.eval_ms += usage['eval_ms']
            if _count(usage.get('load_ms')):
                self.load_ms = (self.load_ms or 0) + usage['load_ms']
        if _count(event.get('load_ms')):
            self.load_ms = (self.load_ms or 0) + event['load_ms']
        self._changed(force)

    def finalize(self, final_text):
        """Called after the provider returned and before the result is persisted."""
        if isinstance(final_text, str):
            self.final_chars = len(final_text)
        self.set_phase('finalizing')

    def _changed(self, force):
        self.service.progress[self.entry.job_id] = self.state()   # reconnect snapshots see the latest
        now = self.clock()
        if force or self.last_publish is None or now - self.last_publish >= self.interval:
            self._publish()
        elif self.timer is None:
            self.timer = self.loop.call_later(self.interval - (now - self.last_publish), self._on_timer)

    def _on_timer(self):
        self.timer = None
        if self.current():
            self._publish()

    def _cancel_timer(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def _publish(self):
        self._cancel_timer()
        self.last_publish = self.clock()
        state = self.state()
        self.service.progress[self.entry.job_id] = state
        self.service.publish(self.entry.job_id, self.entry.owner,
                             {'type': 'progress', 'job_id': self.entry.job_id, 'status': 'running', **state},
                             identity=self.identity)

    def _generated_tokens(self):
        done = (self.calls or {}).get('completed', 0)
        return self.tokens if done and self.token_calls == done else None

    def _metrics(self, now):
        metrics = {'elapsed_ms': round((now - self.started) * 1000),
                   'phase_elapsed_ms': round((now - self.phase_started) * 1000)}
        if self.final_chars is not None:
            metrics['generated_chars'] = self.final_chars
        elif self.stream is not None and self.phase == 'generating':
            metrics['generated_chars'] = self.stream.chars
        tokens = self._generated_tokens()
        if tokens is not None:
            metrics['generated_tokens'] = tokens
        if self.eval_ms > 0 and self.eval_tokens:
            metrics['tokens_per_sec'] = round(self.eval_tokens / (self.eval_ms / 1000), 2)
        if self.load_ms is not None:
            metrics['load_ms'] = round(self.load_ms)
        return metrics

    def state(self):
        now = self.clock()
        state = {'stage': self.phase or 'preparing', 'mode': 'indeterminate'}
        unit = DETERMINATE_UNITS.get(self.phase)
        counts = self.units.get(unit) if unit else None
        if counts and counts['total'] > 0:
            state['mode'] = 'determinate'
            state['value'] = min(100, counts['completed'] * 100 // counts['total'])
            state[unit] = dict(counts)
        if self.phase == 'combining' and self.round is not None:
            state['round'] = self.round
        if self.calls:
            state['calls'] = dict(self.calls)
            if self.calls['total'] > 1:
                state['overall'] = {'mode': 'estimated', 'basis': 'calls_planned',
                                    'value': min(99, self.calls['completed'] * 100 // self.calls['total'])}
        state['metrics'] = self._metrics(now)
        state['attempt'] = self.attempt
        if self.fallback:
            state['fallback'] = self.fallback
        return state

    def summary(self):
        """Final measured metrics for the done event (after the result is persisted)."""
        metrics = self._metrics(self.clock())
        metrics.pop('phase_elapsed_ms', None)
        if self.calls:
            metrics['calls'] = self.calls['completed']
        metrics['attempt'] = self.attempt
        if self.fallback:
            metrics['fallback'] = self.fallback
        return metrics

    def close(self):
        self._cancel_timer()
        self.closed = True
