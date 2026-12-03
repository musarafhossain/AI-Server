import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from server.adapters import LocalLlama, Ollama, WhisperEngine, create_language_model
from server.config import Settings
from server.notes import NotesFlow, pack_text


class FakeModel:
    def __init__(self, truncated=False):
        self.requests = []
        self.truncated = truncated

    def tokenize(self, text, add_bos=False):
        return list(text)  # Conservative byte-level fixture, including Unicode.

    def reset(self):
        pass

    def create_chat_completion(self, **kwargs):
        self.requests.append(kwargs)
        return {'choices': [{'message': {'role': 'assistant', 'content': 'Evidence. ' * 20},
                             'finish_reason': 'length' if self.truncated else 'stop'}]}


class NotesTests(unittest.TestCase):
    def test_missing_final_model_falls_back_to_installed_mlx_live_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(data_dir=root, api_key='a'*32, engine=root / 'whisperx', models=root)
            model = root / settings.live_model
            model.mkdir()
            (model / 'config.json').write_text('{}')
            (model / 'weights.safetensors').write_bytes(b'fixture')
            engine = WhisperEngine(settings)
            self.assertEqual(engine.resolve_model(), settings.live_model)
            self.assertEqual(engine.resolve_model(live=True), settings.live_model)

    def test_split_preserves_unicode_and_oversized_lines(self):
        text = 'বাংলা\n' * 30 + 'x' * 1000
        parts = pack_text(text, lambda value: len(value.encode('utf-8')) <= 80)
        self.assertEqual(''.join(parts), text)
        self.assertTrue(all(len(p.encode('utf-8')) <= 80 for p in parts))

    def test_single_pass_and_cutoff_notice(self):
        result = NotesFlow(FakeModel(truncated=True), 4096, 0).run(
            {'transcript': 'SPEAKER_00: Hallo', 'language': 'nl', 'max_tokens': 128})
        self.assertEqual(result['mode'], 'single')
        self.assertEqual(result['calls'], 1)
        self.assertTrue(result['cutOff'])
        self.assertNotIn('Let op:', result['markdown'])
        self.assertEqual(result['language'], 'nl')

    def test_language_names_codes_and_auto_reach_all_prompts(self):
        for language in ('bn', 'বাংলা', 'Hindi', 'ar', 'zh-Hant', 'pt-BR', 'auto'):
            with self.subTest(language=language):
                model = FakeModel()
                result = NotesFlow(model, 4096, 0).run({
                    'transcript': 'SPEAKER_00: Hello.\n' * 400,
                    'language': language, 'max_tokens': 128, 'template': '## Notes',
                })
                self.assertEqual(result['language'], language)
                for call in model.requests:
                    text = '\n'.join(m['content'] for m in call['messages'])
                    self.assertIn('predominant language' if language == 'auto' else language, text)
                    self.assertNotIn('in English only', text)
                    self.assertNotIn('Niet vermeld', text)

    def test_hierarchical_reduction_respects_context_and_fresh_history(self):
        model = FakeModel()
        result = NotesFlow(model, 4096, 0).run(
            {'transcript': '[00:01] SPEAKER_00: A decision.\n' * 2500,
             'language': 'en', 'max_tokens': 256, 'template': '## Decisions'})
        self.assertEqual(result['mode'], 'hierarchical')
        self.assertGreater(result['blocks'], 1)
        self.assertGreater(result['consolidationRounds'], 0)
        for request in model.requests:
            self.assertEqual(len(request['messages']), 2)
            size = sum(len(m['content'].encode()) for m in request['messages'])
            self.assertLessEqual(size + 256 + 1024, 4096)


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_ollama_default_and_legacy_gguf_selection(self):
        settings = Settings(api_key='a'*32, engine=Path('engine'), models=Path('models'))
        self.assertIsInstance(create_language_model(settings), Ollama)
        self.assertEqual(settings.llm_model, 'gemma3:4b')
        legacy = Settings(api_key='a'*32, engine=Path('engine'), models=Path('models'),
                          llm_path=Path('model.gguf'), llm_model='gemma-3-4b')
        self.assertIsInstance(create_language_model(legacy), LocalLlama)

    async def test_ollama_chat_and_hierarchical_notes(self):
        settings = Settings(api_key='a'*32, engine=Path('engine'), models=Path('models'), llm_context=4096)
        requests = []

        def handle(request):
            self.assertEqual(request.url.path, '/api/chat')
            body = json.loads(request.content)
            requests.append(body)
            return httpx.Response(200, json={'message': {'role': 'assistant', 'content': 'Evidence.'},
                                              'done_reason': 'stop'})

        original = httpx.AsyncClient
        def client(**kwargs):
            return original(**kwargs, transport=httpx.MockTransport(handle))

        with patch('server.adapters.httpx.AsyncClient', side_effect=client):
            adapter = Ollama(settings)
            result = await adapter.chat({'messages': [{'role': 'user', 'content': 'hello'}],
                                         'max_tokens': 128, 'temperature': .3, 'use_gpu': False})
            self.assertEqual(result['message']['content'], 'Evidence.')
            self.assertEqual(requests[0]['options']['num_gpu'], 0)
            notes = await adapter.notes({'transcript': 'SPEAKER_00: Hello.\n' * 500,
                                         'language': 'en', 'max_tokens': 128, 'temperature': .3})
        self.assertEqual(notes['mode'], 'hierarchical')
        self.assertEqual(notes['runtime'], 'ollama')
        self.assertTrue(all(r['keep_alive'] == settings.llm_keep_alive and not r['stream'] for r in requests))
        self.assertTrue(all(r['model'] == 'gemma3:4b' for r in requests))

    async def test_ollama_preload_warms_model_on_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(data_dir=root, api_key='a'*32, engine=root / 'engine', models=root)
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'done': True})

        original = httpx.AsyncClient
        def client(**kwargs):
            return original(**kwargs, transport=httpx.MockTransport(handle))

        with patch('server.adapters.httpx.AsyncClient', side_effect=client):
            await Ollama(settings).start()
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]['model'], 'gemma3:4b')
        self.assertEqual(requests[0]['messages'], [])
        self.assertEqual(requests[0]['keep_alive'], -1)
        self.assertFalse(requests[0]['stream'])

    async def test_native_abort_retries_cpu_and_cleans_temporary_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'model.gguf'
            model.write_bytes(b'GGUF')
            settings = Settings(data_dir=root, api_key='a'*32, engine=model, models=root, llm_path=model)
            attempts = []

            async def spawn(*args, **kwargs):
                request = json.loads(Path(args[-2]).read_text())
                attempts.append(request['gpu_layers'])
                code = -6 if len(attempts) == 1 else 0
                if code == 0:
                    Path(args[-1]).write_text(json.dumps({'message': {'content': 'ok'}}))

                class Process:
                    returncode = code

                    async def wait(self):
                        return code
                return Process()

            with patch('server.adapters.asyncio.create_subprocess_exec', side_effect=spawn):
                result = await LocalLlama(settings).chat({'messages': []})
            self.assertEqual(attempts, [-1, 0])
            self.assertEqual(result['message']['content'], 'ok')
            self.assertEqual(list(root.glob('llm-*')), [])

    async def test_cancellation_terminates_native_process(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'model.gguf'
            model.write_bytes(b'GGUF')
            settings = Settings(data_dir=root, api_key='a'*32, engine=model, models=root, llm_path=model)
            started, stopped = asyncio.Event(), asyncio.Event()

            class Process:
                returncode = None

                async def wait(self):
                    started.set()
                    await stopped.wait()
                    return self.returncode

                def terminate(self):
                    self.returncode = -15
                    stopped.set()

            async def spawn(*args, **kwargs):
                return Process()

            with patch('server.adapters.asyncio.create_subprocess_exec', side_effect=spawn):
                task = asyncio.create_task(LocalLlama(settings).chat({}))
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertTrue(stopped.is_set())
            self.assertEqual(list(root.glob('llm-*')), [])
