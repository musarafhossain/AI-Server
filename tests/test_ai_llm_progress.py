"""T11: accurate LLM processing progress (phases, real counts, provider metrics; never fabricated)."""
import asyncio
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx

from server.adapters.llm import model as llm_model
from server.adapters.llm.model import Ollama
from server.adapters.llm.notes import NotesFlow
from server.jobs.llm_progress import LLMProgress
import test_ai_llm_stream as stream_tests
from test_ai_llm_stream import FakeModel, chat, \
    ollama_settings
from test_ai_socket import GateLLM


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeLoop:
    def __init__(self):
        self.timers = []

    def call_later(self, delay, callback):
        handle = SimpleNamespace(delay=delay, callback=callback, cancelled=False)
        handle.cancel = lambda: setattr(handle, 'cancelled', True)
        self.timers.append(handle)
        return handle


def tracker(interval=.5):
    events = []
    entry = SimpleNamespace(job_id='j1', owner='o', cancel_reason=None)
    service = SimpleNamespace(running={'j1': entry}, progress={},
                              publish=lambda job, owner, event, identity=None: events.append(event))
    clock, loop = FakeClock(), FakeLoop()
    return LLMProgress(service, entry, {'attempt': 'a'}, loop, interval=interval, clock=clock), events, clock, loop


class TrackerTests(unittest.TestCase):
    def test_phase_transitions_publish_immediately_with_modes(self):
        t, events, clock, _ = tracker()
        t.set_phase('preparing')
        t.apply({'phase': 'analyzing_chunks', 'chunks': {'completed': 0, 'total': 4},
                 'calls': {'completed': 0, 'total': 5}})
        t.apply({'phase': 'generating'})
        self.assertEqual([e['stage'] for e in events], ['preparing', 'analyzing_chunks', 'generating'])
        self.assertEqual(events[0]['mode'], 'indeterminate')
        self.assertNotIn('value', events[0])
        self.assertEqual(events[1]['mode'], 'determinate')
        self.assertEqual((events[1]['value'], events[1]['chunks']), (0, {'completed': 0, 'total': 4}))
        self.assertEqual(events[1]['overall'], {'mode': 'estimated', 'basis': 'calls_planned', 'value': 0})
        self.assertEqual(events[2]['mode'], 'indeterminate')   # final generation length is unknown
        self.assertNotIn('value', events[2])
        self.assertTrue(all(e['type'] == 'progress' and e['status'] == 'running' for e in events))

    def test_chunk_progress_is_throttled_with_one_trailing_publish(self):
        t, events, clock, loop = tracker()
        t.apply({'phase': 'analyzing_chunks', 'chunks': {'completed': 0, 'total': 4}})
        t.apply({'chunks': {'completed': 1, 'total': 4}})
        t.apply({'chunks': {'completed': 2, 'total': 4}})
        self.assertEqual(len(events), 1)
        self.assertEqual(len(loop.timers), 1)                 # a single trailing timer, not one per change
        self.assertEqual(t.service.progress['j1']['value'], 50)   # snapshots always see the latest state
        clock.now += .5
        loop.timers[0].callback()
        self.assertEqual(events[-1]['value'], 50)
        clock.now += .6
        t.apply({'chunks': {'completed': 3, 'total': 4}})
        self.assertEqual(events[-1]['value'], 75)              # interval elapsed: published at once

    def test_unavailable_metrics_are_omitted_never_estimated(self):
        t, events, _, _ = tracker()
        t.apply({'phase': 'generating', 'calls': {'completed': 0, 'total': 1}})
        t.apply({'phase': 'x', 'calls': {'completed': 1, 'total': 1}})
        metrics = events[-1]['metrics']
        for key in ('generated_tokens', 'tokens_per_sec', 'load_ms', 'generated_chars'):
            self.assertNotIn(key, metrics)
        self.assertNotIn('overall', events[-1])                # a single call has no estimate

    def test_partial_token_usage_is_not_reported(self):
        t, _, _, _ = tracker()
        t.apply({'calls': {'completed': 1, 'total': 3}, 'usage': {'completion_tokens': 10}})
        t.apply({'calls': {'completed': 2, 'total': 3}})       # second call reported no tokens
        self.assertNotIn('generated_tokens', t.state()['metrics'])

    def test_provider_tokens_and_speed(self):
        t, _, _, _ = tracker()
        t.apply({'calls': {'completed': 1, 'total': 2}, 'usage': {'completion_tokens': 40, 'eval_ms': 2000}})
        t.apply({'calls': {'completed': 2, 'total': 2}, 'usage': {'completion_tokens': 60, 'eval_ms': 3000,
                                                                     'load_ms': 1500}})
        metrics = t.state()['metrics']
        self.assertEqual((metrics['generated_tokens'], metrics['tokens_per_sec'], metrics['load_ms']),
                         (100, 20.0, 1500))

    def test_fallback_attempt_resets_counts(self):
        t, events, _, _ = tracker()
        t.apply({'phase': 'model_loading'})
        t.apply({'phase': 'analyzing_chunks', 'chunks': {'completed': 2, 'total': 4},
                 'calls': {'completed': 2, 'total': 5}, 'usage': {'completion_tokens': 9}})
        t.apply({'phase': 'model_loading', 'attempt': 2, 'fallback': 'cpu'})
        last = events[-1]
        self.assertEqual((last['stage'], last['attempt'], last['fallback']), ('model_loading', 2, 'cpu'))
        self.assertNotIn('calls', last)
        self.assertNotIn('generated_tokens', last['metrics'])
        t.apply({'phase': 'analyzing_chunks', 'chunks': {'completed': 0, 'total': 4}})
        self.assertEqual(events[-1]['value'], 0)

    def test_cancelled_or_closed_tracker_publishes_nothing(self):
        t, events, clock, loop = tracker()
        t.set_phase('generating')
        t.apply({'phase': 'analyzing_chunks', 'chunks': {'completed': 0, 'total': 2}})
        t.apply({'chunks': {'completed': 1, 'total': 2}})      # throttled -> trailing timer pending
        t.entry.cancel_reason = 'cancelled'
        loop.timers[0].callback()
        t.apply({'phase': 'combining'})
        self.assertEqual(len(events), 2)
        t.entry.cancel_reason = None
        t.close()
        t.apply({'phase': 'generating'})
        self.assertEqual(len(events), 2)

    def test_superseded_attempt_publishes_nothing(self):
        t, events, _, _ = tracker()
        t.service.running['j1'] = SimpleNamespace(job_id='j1')
        t.set_phase('generating')
        self.assertEqual(events, [])

    def test_finalize_and_summary(self):
        t, events, _, _ = tracker()
        t.apply({'phase': 'generating', 'calls': {'completed': 1, 'total': 1},
                 'usage': {'completion_tokens': 5}})
        t.finalize('héllo')
        self.assertEqual(events[-1]['stage'], 'finalizing')
        summary = t.summary()
        self.assertEqual((summary['generated_chars'], summary['generated_tokens'], summary['calls']), (5, 5, 1))
        self.assertNotIn('phase_elapsed_ms', summary)


class NotesFlowProgressTests(unittest.TestCase):
    def test_single_mode_sequence(self):
        events = []
        asyncio.run(NotesFlow(FakeModel(), 6000, 0, progress=events.append).arun({'transcript': 'short meeting'}))
        self.assertEqual(events, [{'phase': 'generating', 'calls': {'completed': 0, 'total': 1}},
                                  {'calls': {'completed': 1, 'total': 1}}])

    def check_hierarchical(self, events):
        phases = [e['phase'] for e in events if 'phase' in e]
        self.assertEqual(phases[0], 'analyzing_chunks')
        self.assertEqual(phases[-1], 'generating')
        total = events[0]['chunks']['total']
        self.assertGreater(total, 1)
        chunk_steps = [e['chunks']['completed'] for e in events[1:] if 'chunks' in e]
        self.assertEqual(chunk_steps, list(range(1, total + 1)))
        calls = [e['calls'] for e in events if 'calls' in e and 'phase' not in e]
        self.assertEqual([c['completed'] for c in calls], list(range(1, len(calls) + 1)))
        self.assertEqual(calls[-1]['completed'], calls[-1]['total'])

    def test_hierarchical_sequence(self):
        transcript = stream_tests.NotesFlowStreamTests.TRANSCRIPT
        events = []
        asyncio.run(NotesFlow(FakeModel(), 6000, 0, progress=events.append).arun({'transcript': transcript}))
        self.check_hierarchical(events)


class ProviderProgressTests(unittest.TestCase):
    def test_ollama_reports_eval_count_and_duration(self):
        lines = [{'message': {'content': 'hi'}},
                 {'message': {'content': ''}, 'done': True, 'eval_count': 30, 'eval_duration': 1_500_000_000,
                  'load_duration': 2_000_000}]

        def handler(request):
            return httpx.Response(200, content=''.join(json.dumps(l) + '\n' for l in lines).encode())

        real = httpx.AsyncClient
        events = []
        payload = {'messages': [{'role': 'user', 'content': 'q'}], 'max_tokens': 5, 'temperature': .1}
        with mock.patch.object(llm_model.httpx, 'AsyncClient',
                               lambda **kw: real(transport=httpx.MockTransport(handler), **kw)):
            asyncio.run(Ollama(ollama_settings()).chat(payload, stream=SimpleNamespace(write=lambda t: None),
                                                       progress=events.append))
        self.assertEqual(events[0], {'phase': 'generating', 'calls': {'completed': 0, 'total': 1}})
        self.assertEqual(events[1], {'calls': {'completed': 1, 'total': 1},
                                     'usage': {'completion_tokens': 30, 'eval_ms': 1500.0, 'load_ms': 2.0}})
        self.assertIsNone(Ollama.usage({'done': True}))


class ProgressLLM:
    """Progress-capable fixture: reports real-looking chunk events, then waits for `hold`."""
    supports_llm_progress = True

    def __init__(self):
        self.hold = threading.Event()
        self.hold.set()
        self.late = []

    async def chat(self, payload, progress=None):
        progress({'phase': 'analyzing_chunks', 'chunks': {'completed': 0, 'total': 2},
                  'calls': {'completed': 0, 'total': 3}})
        progress({'chunks': {'completed': 1, 'total': 2}, 'calls': {'completed': 1, 'total': 3}})
        try:
            while not self.hold.is_set():
                await asyncio.sleep(.01)
        except asyncio.CancelledError:
            progress({'chunks': {'completed': 2, 'total': 2}})   # a late event after cancel must be dropped
            raise
        progress({'phase': 'generating', 'chunks': {'completed': 2, 'total': 2}})
        progress({'calls': {'completed': 3, 'total': 3}, 'usage': {'completion_tokens': 7}})
        return {'message': {'role': 'assistant', 'content': 'final answer'}}

    async def notes(self, payload, progress=None):
        raise NotImplementedError


class ProgressSocketTests(stream_tests.StreamSocketTests):
    """Reuses the stream socket fixture; only the T11 tests below run here."""

    def make(self, llm=None, **kw):
        super().make(llm or ProgressLLM(), **kw)

    def submit(self, peer, text='q'):
        return peer.call('s', 'submit', owner='user-a', kind='llm', params=chat(text))['job_id']

    def test_progress_events_snapshot_and_done_metrics(self):
        self.llm.hold.clear()
        peer, hello = self.connect()
        job = self.submit(peer)
        self.subscribe(peer, hello, 'user-a', job)
        live, ev = [], None     # the hub coalesces progress in replay history, so collect it live
        while ev is None or ev.get('chunks', {}).get('completed') != 1:
            ev = self.next_event(peer, 'user-a', job, 'progress')
            live.append(ev)
        snap = peer.call('st', 'status', owner='user-a', job_id=job)['snapshot']
        self.assertEqual(snap['progress']['stage'], 'analyzing_chunks')    # reconnect snapshot carries it
        self.assertEqual(snap['progress']['value'], 50)
        self.llm.hold.set()
        done = self.wait_job(peer, 'user-a', job)
        self.assertEqual(done['type'], 'done')
        events, _ = peer.events('user-a', job)
        progress = live + [e for e in events if e['type'] == 'progress']
        stages = [e['stage'] for e in progress]
        order = ['preparing', 'analyzing_chunks', 'generating', 'finalizing']    # 'preparing' may precede subscribe
        ranks = [order.index(x) for x in stages]
        self.assertEqual(ranks, sorted(ranks))
        # 'generating' is forced out live but wait_job consumes it; history keeps only the latest progress.
        self.assertEqual(stages[-1], 'finalizing')
        seqs = [e['seq'] for e in events]
        self.assertEqual(seqs, sorted(seqs))
        done = next(e for e in events if e['type'] == 'done')   # the live done event carries measured metrics
        self.assertEqual(done['metrics']['generated_chars'], len('final answer'))
        self.assertNotIn('generated_tokens', done['metrics'])   # 1 of 3 calls reported usage: never partial
        self.assertEqual(done['metrics']['calls'], 3)
        self.assertNotIn(job, self.service.progress)
        self.assertNotIn(job, self.service.llm_progress)

    def test_cancel_drops_late_progress(self):
        self.llm.hold.clear()
        peer, hello = self.connect()
        job = self.submit(peer)
        self.subscribe(peer, hello, 'user-a', job)
        self.next_event(peer, 'user-a', job, 'progress')
        peer.call('c', 'cancel', owner='user-a', job_id=job, wait=5)
        snap = self.wait_job(peer, 'user-a', job)
        self.assertEqual(snap['type'], 'error')
        events, _ = peer.events('user-a', job)
        last = max(i for i, e in enumerate(events) if e['type'] in ('done', 'error'))
        self.assertFalse(any(e['type'] == 'progress' for e in events[last:]))
        self.assertFalse(any(e['type'] == 'progress' and e.get('chunks', {}).get('completed') == 2
                             for e in events))
        self.assertNotIn(job, self.service.llm_progress)

    def test_provider_without_progress_is_indeterminate(self):
        gate = GateLLM()
        gate.gate.clear()
        self.remake(gate)
        peer, hello = self.connect()
        job = self.submit(peer)
        self.subscribe(peer, hello, 'user-a', job)
        ev = self.next_event(peer, 'user-a', job, 'progress')
        live = [ev]
        while ev['stage'] != 'processing':
            ev = self.next_event(peer, 'user-a', job, 'progress')
            live.append(ev)
        gate.gate.set()
        self.wait_job(peer, 'user-a', job)
        events, _ = peer.events('user-a', job)
        progress = live + [e for e in events if e['type'] == 'progress']
        self.assertEqual(progress[-1]['stage'], 'finalizing')
        self.assertTrue(all('value' not in e for e in progress))
        self.assertTrue(all(e['mode'] == 'indeterminate' for e in progress))


# Do not re-run the inherited T10 stream tests under this class.
for _name in [n for n in dir(stream_tests.StreamSocketTests) if n.startswith('test_')]:
    setattr(ProgressSocketTests, _name, None)


if __name__ == '__main__':
    unittest.main()
