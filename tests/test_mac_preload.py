"""Exercise MLX model ownership without requiring Apple hardware."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from server.adapters.whisper import WhisperEngine
from server.config import Settings
from setup import prepare_worker


class MacPreloadTests(unittest.TestCase):
    def setUp(self):
        source = next(p / 'src/whisperx_cli.py' for p in Path(__file__).resolve().parents if (p / 'src/whisperx_cli.py').is_file())
        spec = importlib.util.spec_from_file_location('preload_test_cli', source)
        self.cli = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ):
            spec.loader.exec_module(self.cli)
        self.core = ModuleType('mlx.core')
        self.core.float16 = 'float16'
        self.core.eval = Mock()
        self.core.set_default_device = Mock()
        self.core.cpu = 'cpu'
        mlx = ModuleType('mlx')
        mlx.core = self.core
        self.holder = SimpleNamespace(model=None, model_path=None)
        transcribe_module = ModuleType('mlx_whisper.transcribe')
        transcribe_module.ModelHolder = self.holder
        loader = ModuleType('mlx_whisper.load_models')
        self.loaded = []

        def load(path, dtype):
            model = SimpleNamespace(path=path, parameters=lambda: [path])
            self.loaded.append(model)
            return model

        loader.load_model = Mock(side_effect=load)
        self.loader = loader
        self.seen = []

        def transcribe(audio, **kwargs):
            self.assertEqual(self.holder.model.path, kwargs['path_or_hf_repo'])
            self.assertEqual(self.holder.model_path, kwargs['path_or_hf_repo'])
            self.seen.append(self.holder.model)
            return {'language': 'en', 'segments': []}

        self.whisper = ModuleType('mlx_whisper')
        self.whisper.transcribe = Mock(side_effect=transcribe)
        numpy = ModuleType('numpy')
        numpy.float32 = 'float32'
        numpy.asarray = lambda audio, dtype: audio
        self.modules = patch.dict(sys.modules, {
            'mlx': mlx, 'mlx.core': self.core, 'mlx_whisper': self.whisper,
            'mlx_whisper.load_models': loader, 'mlx_whisper.transcribe': transcribe_module,
            'numpy': numpy,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_weights_loaded_before_first_request_and_reused_across_switches(self):
        final = self.cli.MlxWhisper('final', 'mps')
        live = self.cli.MlxWhisper('live', 'mps')
        self.assertEqual(self.loader.load_model.call_count, 2)
        self.assertEqual(self.core.eval.call_count, 2)
        self.whisper.transcribe.assert_not_called()
        for model in (final, live, final, live):
            model.transcribe([0.1], language='en')
        self.assertEqual(self.seen, [final.model, live.model, final.model, live.model])
        self.assertEqual(self.loader.load_model.call_count, 2)
        self.assertIsNone(self.holder.model)

    def test_inference_failure_restores_holder_and_allows_next_request(self):
        model = self.cli.MlxWhisper('final', 'mps')
        previous = object()
        self.holder.model, self.holder.model_path = previous, 'previous'
        self.whisper.transcribe.side_effect = RuntimeError('decode failed')
        with self.assertRaisesRegex(RuntimeError, 'decode failed'):
            model.transcribe([0.1])
        self.assertIs(self.holder.model, previous)
        self.assertEqual(self.holder.model_path, 'previous')
        self.whisper.transcribe.side_effect = None
        self.whisper.transcribe.return_value = {'segments': [], 'language': 'en'}
        model.transcribe([0.1])

    def test_weight_failure_is_reported_during_construction(self):
        self.loader.load_model.side_effect = RuntimeError('bad weights')
        with self.assertRaisesRegex(RuntimeError, 'bad weights'):
            self.cli.MlxWhisper('final', 'mps')
        self.whisper.transcribe.assert_not_called()


class WorkerSetupTests(unittest.TestCase):
    @patch('setup.subprocess.run')
    def test_mac_setup_installs_and_validates_worker(self, run):
        self.assertEqual(prepare_worker('macos-arm64'), Path(sys.executable))
        self.assertEqual(run.call_count, 2)
        self.assertIn('pip', run.call_args_list[0].args[0])
        self.assertIn('ModelHolder', run.call_args_list[1].args[0][-1])

    @patch('setup.subprocess.run')
    def test_other_platforms_keep_existing_setup(self, run):
        self.assertIsNone(prepare_worker('windows-x64'))
        run.assert_not_called()

    def test_missing_explicit_worker_does_not_silently_disable_preloading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = Settings(api_key='x' * 32, engine=root / 'whisperx',
                                models=root, worker_python=root / 'missing-python')
            with self.assertRaisesRegex(RuntimeError, 'rerun setup.py'):
                WhisperEngine(settings)._find_worker_python()


if __name__ == '__main__':
    unittest.main()
