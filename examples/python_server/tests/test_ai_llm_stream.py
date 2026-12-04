"""T10: real-time LLM token streaming (text_delta events). Mocked streams only; no real models run."""
import asyncio
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from server.adapters.llm import model as llm_model
from server.adapters.llm.errors import LLMError
from server.adapters.llm.model import Ollama
from server.adapters.llm.reasoning import ReasoningFilter, strip_reasoning
from server.adapters.llm.notes import NotesFlow
from server.api.app import create_app
from server.jobs.text_stream import DELTA_MAX_CHARS, TextStream
from test_ai_socket import CHAT, GateLLM, Peer
from test_server import KEY, configuration
from test_stages import StageEngine


class StreamLLM:
    """Streaming fixture: content pieces are split on '|'. After the first piece it waits for `hold`.
    Content starting with '!' fails after writing every piece. On cancellation it attempts a late write."""
    supports_streaming = True

    def __init__(self):
        self.hold = threading.Event()
        self.hold.set()
        self.mismatch = False
        self.streams = []

    async def _emit(self, content, stream):
        self.streams.append(stream)
        failing = content.startswith('!')
        pieces = (content[1:] if failing else content).split('|')
        try:
            for i, piece in enumerate(pieces):
                if stream is not None:
                    stream.write(piece)
                if i == 0:
                    while not self.hold.is_set():
                        await asyncio.sleep(.01)
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            if stream is not None:
                stream.write('LATE')
            raise
        if failing:
            raise RuntimeError('provider failed mid-stream')
        return ''.join(pieces)

    async def chat(self, payload, stream=None):
        full = await self._emit(payload['messages'][-1]['content'], stream)
        return {'message': {'role': 'assistant', 'content': full + ('X' if self.mismatch else '')}}

    async def notes(self, payload, stream=None):
        full = await self._emit(payload['transcript'], stream)
        return {'markdown': full, 'summary': 'x'}


def chat(text):
    return {'messages': [{'role': 'user', 'content': text}]}


def rebuild(test, events):
    """Applies text_delta/text_reset in order, asserting contiguous offsets."""
    text = ''
    for e in events:
        if e['type'] == 'text_delta':
            test.assertEqual(e['offset'], len(text))
            text += e['text']
            test.assertEqual(e['chars'], len(text))
        elif e['type'] == 'text_reset':
            text = ''
    return text


class StreamSocketTests(unittest.TestCase):
    def make(self, llm=None, **kw):
        self.temp = tempfile.TemporaryDirectory()
        self.llm = llm or StreamLLM()
        self.app = create_app(configuration(Path(self.temp.name), **kw), StageEngine(), self.llm)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.sockets = []

    def setUp(self):
        self.make()

    def tearDown(self):
        for attr in ('hold', 'gate'):
            if hasattr(self.llm, attr):
                getattr(self.llm, attr).set()
        for ws in self.sockets:
            try:
                ws.__exit__(None, None, None)
            except Exception:
                pass
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def remake(self, llm=None, **kw):
        self.tearDown()
        self.make(llm, **kw)

    def connect(self):
        ws = self.client.websocket_connect('/v1/ai')
        ws.__enter__()
        self.sockets.append(ws)
        ws.send_json({'v': 1, 'id': 'h1', 'op': 'hello', 'api_key': KEY})
        ack = ws.receive_json()
        self.assertEqual(ack['type'], 'ack')
        return Peer(ws), ack

    def subscribe(self, peer, hello, owner, job, after=0, rid='sub'):
        ack = peer.call(rid + job[:6], 'subscribe', owner=owner, job_id=job, after_seq=after, epoch=hello['epoch'])
        self.assertEqual(ack['type'], 'ack', ack)
        return ack

    def next_event(self, peer, owner, job, etype):
        m = peer.next(lambda m: m.get('type') == 'event' and m.get('job_id') == job and m.get('owner') == owner
                      and m['event']['type'] == etype)
        return m['event']

    def wait_job(self, peer, owner, job):
        for _ in range(300):
            snap = peer.call('st-' + job[:8], 'status', owner=owner, job_id=job)['snapshot']
            if snap['type'] in ('done', 'error'):
                return snap
            time.sleep(.02)
        raise AssertionError('job did not finish')

    @property
    def service(self):
        return self.app.state.service

    # ---- incremental delivery and final consistency ----------------------------------------------------------
    def test_deltas_arrive_before_completion_and_join_to_final_result(self):
        peer, hello = self.connect()
        self.llm.hold.clear()
        content = 'Hello| wörld 🌍|\n\n**bold**  `x`\t'
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=chat(content),
                        identity={'meeting_id': 'm1', 'workflow_id': 'wf1'})['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        first = self.next_event(peer, 'user-a', job, 'text_delta')
        self.assertEqual((first['text'], first['offset'], first['status']), ('Hello', 0, 'running'))
        self.assertEqual(first['identity']['meeting_id'], 'm1')
        snap = peer.call('st', 'status', owner='user-a', job_id=job)['snapshot']
        self.assertNotIn(snap['type'], ('done', 'error'))
        self.assertEqual(snap['stream']['text'], 'Hello')
        self.llm.hold.set()
        events, end = peer.events('user-a', job)
        events = [first] + events
        kinds = [e['type'] for e in events]
        self.assertEqual(kinds[-1], 'done')
        self.assertLess(max(i for i, k in enumerate(kinds) if k == 'text_delta'), kinds.index('done'))
        final = self.wait_job(peer, 'user-a', job)['result']['message']['content']
        self.assertEqual(final, content.replace('|', ''))
        self.assertEqual(rebuild(self, events), final)
        done = events[-1]
        self.assertEqual(done['stream'], {'chars': len(final), 'truncated': False, 'consistent': True})
        self.assertNotIn(job, self.service.streams)

    def test_concurrent_jobs_are_isolated(self):
        self.remake(llm_slots=2)
        peer, hello = self.connect()
        jobs = {}
        for owner, text in (('user-a', 'alpha|-one|-a'), ('user-b', 'ব|াংলা|-b')):
            jobs[owner] = peer.call('s' + owner, 'submit', owner=owner, kind='llm', params=chat(text),
                                    identity={'meeting_id': 'm-' + owner})['job_id']
        for owner, job in jobs.items():
            self.subscribe(peer, hello, owner, job)
        for owner, job in jobs.items():
            events, _ = peer.events(owner, job)
            self.assertTrue(all(e['job_id'] == job for e in events))
            self.assertTrue(all(e['identity']['meeting_id'] == 'm-' + owner
                                for e in events if e['type'] == 'text_delta'))
            final = self.wait_job(peer, owner, job)['result']['message']['content']
            self.assertEqual(rebuild(self, events), final)
        self.assertEqual(rebuild(self, []), '')

    def test_notes_stream_only_final_markdown(self):
        peer, hello = self.connect()
        job = peer.call('s', 'submit', owner='user-a', kind='notes',
                        params={'transcript': '# T|itle\n- ü|nicode 😀', 'language': 'en'})['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        events, _ = peer.events('user-a', job)
        result = self.wait_job(peer, 'user-a', job)['result']
        self.assertEqual(rebuild(self, events), result['markdown'])
        self.assertTrue(events[-1]['stream']['consistent'])

    # ---- reconnect / replay ------------------------------------------------------------------------------------
    def test_reconnect_replays_without_duplicates(self):
        peer, hello = self.connect()
        self.llm.hold.clear()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=chat('a|b|c|d'))['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        first = self.next_event(peer, 'user-a', job, 'text_delta')
        self.llm.hold.set()
        peer.events('user-a', job)
        final = self.wait_job(peer, 'user-a', job)['result']['message']['content']
        # A new connection resumes after the first delta: the rest arrives once, in order.
        peer2, hello2 = self.connect()
        self.subscribe(peer2, hello2, 'user-a', job, after=first['seq'])
        rest, _ = peer2.events('user-a', job)
        seqs = [e['seq'] for e in rest]
        self.assertEqual(seqs, sorted(set(seqs)))
        self.assertTrue(all(s > first['seq'] for s in seqs))
        self.assertEqual(first['text'] + ''.join(e['text'] for e in rest if e['type'] == 'text_delta'), final)
        # A full replay rebuilds exactly the final text.
        peer3, hello3 = self.connect()
        self.subscribe(peer3, hello3, 'user-a', job, after=0)
        full, _ = peer3.events('user-a', job)
        self.assertEqual(rebuild(self, full), final)

    # ---- cancel, supersede, stale writes -------------------------------------------------------------------
    def test_cancel_mid_stream_rejects_late_deltas(self):
        peer, hello = self.connect()
        self.llm.hold.clear()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=chat('start|never'))['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        self.next_event(peer, 'user-a', job, 'text_delta')
        self.assertEqual(peer.call('c', 'cancel', owner='user-a', job_id=job, wait=5)['type'], 'ack')
        events, end = peer.events('user-a', job)
        self.assertEqual(end['reason'], 'terminal')
        err = [i for i, e in enumerate(events) if e['type'] == 'error'][0]
        self.assertFalse(any(e['type'] == 'text_delta' for e in events[err:]))
        self.assertFalse(any('LATE' in e.get('text', '') for e in events))
        self.assertEqual(self.wait_job(peer, 'user-a', job)['status'], 'cancelled')
        self.assertNotIn(job, self.service.streams)

    def test_superseded_attempt_gets_no_more_deltas(self):
        peer, hello = self.connect()
        self.llm.hold.clear()
        scope = {'meeting_id': 'm', 'stage': 'final'}
        old = peer.call('s1', 'submit', owner='user-a', kind='llm', params=chat('old|stale'),
                        identity={**scope, 'attempt': 1})['job_id']
        self.subscribe(peer, hello, 'user-a', old)
        self.next_event(peer, 'user-a', old, 'text_delta')
        new = peer.call('s2', 'submit', owner='user-a', kind='llm', params=chat('new|fresh'),
                        identity={**scope, 'attempt': 2})['job_id']
        self.subscribe(peer, hello, 'user-a', new, rid='sub2')
        old_events, _ = peer.events('user-a', old)
        err = [i for i, e in enumerate(old_events) if e['type'] == 'error'][0]
        self.assertFalse(any(e['type'] == 'text_delta' for e in old_events[err:]))
        self.assertFalse(any('stale' in e.get('text', '') or 'LATE' in e.get('text', '') for e in old_events))
        self.llm.hold.set()
        new_events, _ = peer.events('user-a', new)
        self.assertEqual(rebuild(self, new_events), 'newfresh')
        self.assertTrue(all(e['identity']['attempt'] == 2 for e in new_events if e['type'] == 'text_delta'))
        self.assertEqual(self.wait_job(peer, 'user-a', old)['status'], 'cancelled')

    # ---- partial failure and mismatch ----------------------------------------------------------------------
    def test_partial_failure_is_explicit(self):
        peer, hello = self.connect()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=chat('!ab|c'))['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        events, _ = peer.events('user-a', job)
        self.assertEqual(rebuild(self, events), 'abc')
        self.assertEqual(events[-1]['type'], 'error')
        self.assertEqual(events[-1]['stream'], {'chars': 3, 'truncated': False, 'partial': True})

    def test_final_mismatch_resets_stream(self):
        self.llm.mismatch = True
        peer, hello = self.connect()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=chat('a|b'))['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        events, _ = peer.events('user-a', job)
        resets = [e for e in events if e['type'] == 'text_reset']
        self.assertEqual(resets[0]['reason'], 'final_mismatch')
        self.assertEqual(rebuild(self, events), '')
        self.assertFalse(events[-1]['stream']['consistent'])
        self.assertEqual(self.wait_job(peer, 'user-a', job)['result']['message']['content'], 'abX')

    # ---- compatibility -------------------------------------------------------------------------------------
    def test_non_streaming_provider_unchanged(self):
        self.remake(GateLLM())
        peer, hello = self.connect()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=CHAT)['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        events, _ = peer.events('user-a', job)
        self.assertFalse(any(e['type'] in ('text_delta', 'text_reset') for e in events))
        self.assertNotIn('stream', events[-1])
        self.assertEqual(self.wait_job(peer, 'user-a', job)['result']['message']['content'], 'local fixture')

    def test_streaming_disabled_by_config(self):
        self.remake(llm_stream=False)
        peer, hello = self.connect()
        job = peer.call('s', 'submit', owner='user-a', kind='llm', params=chat('a|b'))['job_id']
        self.subscribe(peer, hello, 'user-a', job)
        events, _ = peer.events('user-a', job)
        self.assertFalse(any(e['type'] == 'text_delta' for e in events))
        self.assertEqual(self.llm.streams, [None])


# ---- TextStream unit tests ---------------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.events = []

    def publish(self, job_id, owner, etype, payload, identity=None):
        self.events.append((etype, dict(payload), identity))


class TextStreamTests(unittest.TestCase):
    def build(self, **kw):
        entry = SimpleNamespace(job_id='j', owner='o', cancel_reason=None)
        service = SimpleNamespace(running={'j': entry}, events=Recorder())
        opts = dict(batch_chars=8, interval=.02, max_chars=1024)
        opts.update(kw)
        stream = TextStream(service, entry, {'meeting_id': 'm'}, asyncio.get_running_loop(), **opts)
        return stream, service, entry

    def texts(self, service):
        return [p for t, p, _ in service.events.events if t == 'text_delta']

    def test_coalescing_keeps_every_character(self):
        async def go():
            stream, service, _ = self.build()
            pieces = ['a', 'é', '🌍', ' ', '\n', 'b' * 3, 'c', 'd', 'e', 'f']
            for p in pieces:
                stream.write(p)
            stream.flush()
            deltas = self.texts(service)
            self.assertLess(len(deltas), len(pieces))
            self.assertEqual(''.join(d['text'] for d in deltas), ''.join(pieces))
            offset = 0
            for d in deltas:
                self.assertEqual(d['offset'], offset)
                offset += len(d['text'])
            self.assertEqual(service.events.events[0][2], {'meeting_id': 'm'})
            self.assertTrue(stream.matches(''.join(pieces)))
        asyncio.run(go())

    def test_timer_flushes_small_batches(self):
        async def go():
            stream, service, _ = self.build(batch_chars=1000)
            stream.write('hi')
            self.assertEqual(self.texts(service), [])
            await asyncio.sleep(.08)
            self.assertEqual([d['text'] for d in self.texts(service)], ['hi'])
        asyncio.run(go())

    def test_large_batches_split_and_cap_truncates(self):
        async def go():
            stream, service, _ = self.build(batch_chars=65536, max_chars=DELTA_MAX_CHARS + 10)
            stream.write('x' * (DELTA_MAX_CHARS + 5))
            stream.flush()
            sizes = [len(d['text']) for d in self.texts(service)]
            self.assertEqual(sizes, [DELTA_MAX_CHARS, 5])
            stream.write('y' * 20)
            stream.flush()
            stream.write('ignored')
            stream.flush()
            last = self.texts(service)[-1]
            self.assertEqual((len(last['text']), last.get('truncated')), (5, True))
            self.assertEqual(stream.chars, DELTA_MAX_CHARS + 10)
            self.assertTrue(stream.matches(stream.text + 'more'))
            self.assertFalse(stream.matches('other'))
        asyncio.run(go())

    def test_stale_writes_are_dropped(self):
        async def go():
            stream, service, entry = self.build(batch_chars=1)
            entry.cancel_reason = 'cancelled'
            stream.write('a')
            entry.cancel_reason = None
            service.running['j'] = SimpleNamespace()   # a different attempt now owns the slot
            stream.write('b')
            service.running['j'] = entry
            stream.close()
            stream.write('c')
            self.assertEqual(service.events.events, [])
        asyncio.run(go())

    def test_reset_publishes_only_when_text_was_streamed(self):
        async def go():
            stream, service, _ = self.build(batch_chars=1)
            stream.reset('retry')
            self.assertEqual(service.events.events, [])
            stream.write('ab')
            stream.reset('retry')
            self.assertEqual(service.events.events[-1][0], 'text_reset')
            self.assertEqual(service.events.events[-1][1]['reason'], 'retry')
            self.assertEqual(stream.snapshot(), {'text': '', 'chars': 0, 'truncated': False})
        asyncio.run(go())


# ---- provider unit tests -----------------------------------------------------------------------------------
class Sink:
    def __init__(self):
        self.parts = []

    def write(self, text):
        self.parts.append(text)

    def reset(self, reason):
        self.parts.append(('reset', reason))


def ollama_settings():
    return SimpleNamespace(ollama_url='http://ollama', llm_model='m', llm_keep_alive=-1, llm_context=4096,
                           job_timeout=30)


class OllamaStreamTests(unittest.TestCase):
    def run_chat(self, lines):
        seen = {}

        def handler(request):
            seen['body'] = json.loads(request.content)
            return httpx.Response(200, content=''.join(json.dumps(l) + '\n' for l in lines).encode())

        real = httpx.AsyncClient

        def factory(**kw):
            return real(transport=httpx.MockTransport(handler), **kw)

        sink = Sink()
        payload = {'messages': [{'role': 'user', 'content': 'q'}], 'max_tokens': 5, 'temperature': .1}
        with mock.patch.object(llm_model.httpx, 'AsyncClient', factory):
            result = asyncio.run(Ollama(ollama_settings()).chat(payload, stream=sink))
        return result, sink, seen

    def test_streams_content_but_never_thinking(self):
        result, sink, seen = self.run_chat([
            {'message': {'role': 'assistant', 'content': '', 'thinking': 'secret'}},
            {'message': {'role': 'assistant', 'content': 'Hé '}},
            {'message': {'role': 'assistant', 'content': '🌍\n'}},
            {'message': {'role': 'assistant', 'content': ''}, 'done': True, 'done_reason': 'stop'},
        ])
        self.assertTrue(seen['body']['stream'])
        self.assertEqual(sink.parts, ['Hé ', '🌍\n'])
        self.assertEqual(result['message']['content'], 'Hé 🌍\n')
        self.assertNotIn('thinking', result['message'])
        self.assertEqual(result['done_reason'], 'stop')

    def test_incomplete_or_error_stream_raises(self):
        with self.assertRaises(RuntimeError):
            self.run_chat([{'message': {'content': 'a'}}])
        with self.assertRaises(LLMError) as raised:
            self.run_chat([{'message': {'content': 'a'}}, {'error': 'boom'}])
        self.assertEqual(raised.exception.code, 'llm_provider_error')

    # T13A: every provider failure surfaces as a structured, stable error code.
    def run_failure(self, handler, stream=True):
        real = httpx.AsyncClient

        def factory(**kw):
            return real(transport=httpx.MockTransport(handler), **kw)

        payload = {'messages': [{'role': 'user', 'content': 'q'}], 'max_tokens': 5, 'temperature': .1}
        with mock.patch.object(llm_model.httpx, 'AsyncClient', factory), \
                self.assertRaises(LLMError) as raised:
            asyncio.run(Ollama(ollama_settings()).chat(payload, stream=Sink() if stream else None))
        return raised.exception.code

    def test_structured_error_codes(self):
        def raises(exc):
            def handler(request):
                raise exc('x', request=request)
            return handler

        def lines(body, status=200):
            return lambda request: httpx.Response(status, content=body.encode())

        cases = {
            'llm_unavailable': raises(httpx.ConnectError),
            'llm_timeout': raises(httpx.ReadTimeout),
            'llm_interrupted': raises(httpx.RemoteProtocolError),
            'llm_model_missing': lines('{"error":"model \'m\' not found"}', 404),
            'llm_provider_error': lines('{"error":"internal"}', 500),
        }
        for code, handler in cases.items():
            for stream in (True, False):
                with self.subTest(code=code, stream=stream):
                    self.assertEqual(self.run_failure(handler, stream), code)
        malformed = lines('{"message": {"content": "a"}}\nnot json\n')
        self.assertEqual(self.run_failure(malformed), 'llm_malformed_stream')
        self.assertEqual(self.run_failure(lines('[1]\n')), 'llm_malformed_stream')
        self.assertEqual(self.run_failure(lines('not json'), stream=False), 'llm_malformed_stream')
        missing = lines(json.dumps({'error': "model 'm' not found, try pulling it first"}) + '\n')
        self.assertEqual(self.run_failure(missing), 'llm_model_missing')
        # A stream that ends without done is never treated as a completed generation.
        self.assertEqual(self.run_failure(lines('{"message": {"content": "a"}}\n')), 'llm_interrupted')

    def test_think_tags_split_across_chunks_never_reach_stream_or_result(self):
        pieces = ['<th', 'ink>plan', ' secret</thi', 'nk>\n\nVis', 'ible <b>ok</b>']
        result, sink, _ = self.run_chat(
            [{'message': {'content': p}} for p in pieces] + [{'message': {'content': ''}, 'done': True}])
        streamed = ''.join(sink.parts)
        self.assertEqual(streamed, 'Visible <b>ok</b>')
        self.assertEqual(result['message']['content'], streamed)
        self.assertNotIn('secret', streamed)

    def test_non_streaming_reply_strips_reasoning_and_thinking(self):
        def handler(request):
            return httpx.Response(200, json={'message': {'role': 'assistant', 'thinking': 'secret',
                                                         'content': '<think>secret</think>\nAnswer'},
                                             'done': True})
        real = httpx.AsyncClient

        def factory(**kw):
            return real(transport=httpx.MockTransport(handler), **kw)

        with mock.patch.object(llm_model.httpx, 'AsyncClient', factory):
            result = asyncio.run(Ollama(ollama_settings()).chat({'messages': [], 'max_tokens': 5, 'temperature': .1}))
        self.assertEqual(result['message']['content'], 'Answer')
        self.assertNotIn('thinking', result['message'])


class ReasoningFilterTests(unittest.TestCase):
    def test_every_chunking_hides_reasoning(self):
        text = '<THINKING>a <think> b</thinking>  Hello <i>world</i> <think>x</think> <thin done'
        for size in range(1, 9):
            with self.subTest(size=size):
                f = ReasoningFilter()
                out = ''.join(f.feed(text[i:i + size]) for i in range(0, len(text), size)) + f.finish()
                self.assertEqual(out, 'Hello <i>world</i>  <thin done')
                self.assertEqual(strip_reasoning(text), out)

    def test_unterminated_block_is_dropped(self):
        f = ReasoningFilter()
        self.assertEqual(f.feed('Hi <think>never closed') + f.finish(), 'Hi ')


class FakeModel:
    """Tokenizes by bytes; mimics the Ollama-backed model NotesFlow.arun drives."""

    def __init__(self):
        self.calls = []

    def tokenize(self, text, add_bos=False):
        return range(len(text))

    def reset(self):
        pass

    async def create_chat_completion(self, text_stream=None, **request):
        self.calls.append(text_stream is not None)
        text = f'out{len(self.calls)}'
        if text_stream is not None:
            text_stream.write(text[:2])
            text_stream.write(text[2:])
        return {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}


class NotesFlowStreamTests(unittest.TestCase):
    TRANSCRIPT = ' '.join(f'word{i}' for i in range(2600))   # > one block at context 4096 + 2048 reserve

    def check(self, model, run):
        sink = Sink()
        result = run(NotesFlow(model, 6000, 0, stream=sink))
        self.assertEqual(result['mode'], 'hierarchical')
        self.assertGreater(len(model.calls), 2)
        self.assertEqual(model.calls[:-1], [False] * (len(model.calls) - 1))
        self.assertTrue(model.calls[-1])
        self.assertEqual(''.join(sink.parts), result['markdown'])

    def test_async_flow_streams_only_final_call(self):
        self.check(FakeModel(),
                   lambda flow: asyncio.run(flow.arun({'transcript': self.TRANSCRIPT, 'language': 'en'})))

    def test_single_mode_streams_its_only_call(self):
        model, sink = FakeModel(), Sink()
        result = asyncio.run(NotesFlow(model, 32768, 0, stream=sink).arun({'transcript': 'short', 'language': 'en'}))
        self.assertEqual((result['mode'], model.calls), ('single', [True]))
        self.assertEqual(''.join(sink.parts), result['markdown'])


if __name__ == '__main__':
    unittest.main()
