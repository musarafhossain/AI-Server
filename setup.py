"""Python 3.11+: isolated environment, platform build, cached models and local LLM."""
import argparse
import hashlib
import json
import os
import platform
import secrets
import shutil
import stat
import subprocess
import sys
import urllib.request
import venv
import zipfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from server.catalog import LLM_MODELS


def platform_name():
    machine = platform.machine().lower()
    system = platform.system()
    if system == 'Darwin' and machine in ('arm64', 'aarch64'):
        return 'macos-arm64'
    if machine in ('amd64', 'x86_64') and system in ('Linux', 'Windows'):
        return ('linux' if system == 'Linux' else 'windows') + '-x64'
    raise RuntimeError(f'No supplied engine build for {system}/{machine}')


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def download(url, destination, expected=None, force=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not force and destination.exists() and (not expected or digest(destination) == expected):
        return
    partial = destination.with_suffix(destination.suffix + '.part')
    try:
        with urllib.request.urlopen(url, timeout=120) as response, partial.open('wb') as target:
            total = 0
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
                total += len(chunk)
            expected_size = response.headers.get('Content-Length')
            if expected_size and total != int(expected_size):
                raise RuntimeError('Incomplete download')
        if expected and digest(partial) != expected.lower():
            raise RuntimeError('SHA-256 mismatch')
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def extract_zip(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            path = (root / item.filename).resolve()
            mode = item.external_attr >> 16
            if not path.is_relative_to(root) or stat.S_ISLNK(mode) or ':' in item.filename:
                raise ValueError('Unsafe ZIP entry: ' + item.filename)
            if item.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(item) as source, path.open('wb') as output:
                shutil.copyfileobj(source, output)
            if os.name != 'nt' and mode:
                path.chmod(mode & 0o777)


def prepare_engine(data, name, expected):
    destination = data / 'engine'
    marker = destination / '.installed.json'
    if marker.exists():
        manifest = json.loads(marker.read_text())
        exe = destination / manifest['executable']
        if manifest['platform'] != name:
            raise RuntimeError('Runtime belongs to another platform; use a new --data-dir')
        if exe.exists() and (not expected or manifest['sha256'] == expected.lower()):
            return exe
    url = f'https://app.ilvi.ai/downloads/whisperx-engine/{name}'
    archive = data / 'downloads' / f'{name}.zip'
    print(f'Downloading engine: {url}', flush=True)
    download(url, archive, expected)
    stage = data / 'engine.staging'
    if stage.exists():
        shutil.rmtree(stage)
    extract_zip(archive, stage)
    executable = 'whisperx.exe' if name.startswith('windows') else 'whisperx'
    found = [p for p in stage.rglob(executable) if p.is_file()]
    if len(found) != 1:
        raise RuntimeError(f'Expected one {executable} in build; found {len(found)}')
    exe = found[0]
    if os.name != 'nt':
        exe.chmod(exe.stat().st_mode | 0o111)
    manifest = {'platform': name, 'url': url, 'sha256': digest(archive),
                'executable': str(exe.relative_to(stage))}
    (stage / '.installed.json').write_text(json.dumps(manifest, indent=2))
    if destination.exists():
        raise RuntimeError('Engine already exists but verification failed; use a new --data-dir')
    stage.rename(destination)
    return destination / manifest['executable']


def snapshot(repo, destination, required):
    from huggingface_hub import HfApi, snapshot_download
    marker = destination / '.complete.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved.get('repo') == repo and saved.get('files') and all(
            (destination / name).is_file() and (destination / name).stat().st_size == size
            for name, size in saved['files'].items()
        ):
            return
    revision = HfApi().model_info(repo).sha
    print(f'Downloading {repo}@{revision}', flush=True)
    snapshot_download(repo_id=repo, revision=revision, local_dir=destination,
                      allow_patterns=['*.json', '*.txt', '*.bin', '*.safetensors', '*.npz'])
    if not all((destination / f).is_file() for f in required):
        raise RuntimeError(f'Model {repo} is incomplete')
    if not any(destination.glob('*.bin')) and not any(destination.glob('*.safetensors')) and not any(destination.glob('*.npz')):
        raise RuntimeError(f'Model {repo} has no weights')
    files = {str(f.relative_to(destination)): f.stat().st_size for f in destination.rglob('*')
             if f.is_file() and not any(part.startswith('.') for part in f.relative_to(destination).parts)}
    marker.write_text(json.dumps({'repo': repo, 'revision': revision, 'files': files}))


def update_engine(args):
    from filelock import FileLock
    data = args.data_dir.resolve()
    with FileLock(str(data / 'setup.lock'), timeout=0), FileLock(str(data / 'server.lock'), timeout=0):
        config_path = data / 'config.json'
        config = json.loads(config_path.read_text(encoding='utf-8'))
        engine_dir = data / 'engine'
        old_exe = Path(config['engine']).resolve()
        relative = old_exe.relative_to(engine_dir.resolve())
        name = platform_name()
        stage = data / ('engine-update-' + uuid.uuid4().hex)
        stage.mkdir()
        backup = data / ('engine-backup-' + uuid.uuid4().hex)
        try:
            archive = stage / 'downloads' / f'{name}.zip'
            download(f'https://app.ilvi.ai/downloads/whisperx-engine/{name}', archive,
                     args.engine_sha256, force=True)
            exe = prepare_engine(stage, name, args.engine_sha256)
            if exe.relative_to(stage / 'engine') != relative:
                raise RuntimeError('New build changed executable layout; update cancelled')
            if not (exe.parent / 'pyannote/config.yaml').is_file():
                raise RuntimeError('New build lacks bundled pyannote model')
            subprocess.run([str(exe), '--model_dir', config['models'], '--list_models'],
                           check=True, timeout=120)
            engine_dir.rename(backup)
            try:
                (stage / 'engine').rename(engine_dir)
            except BaseException:
                backup.rename(engine_dir)
                raise
            print(f'Engine updated. Previous engine backup: {backup}')
        finally:
            shutil.rmtree(stage)


def update_llm(args):
    """Refresh only the currently configured LLM model, preserving server configuration."""
    from filelock import FileLock
    from server.config import Settings
    data = args.data_dir.resolve()
    with FileLock(str(data / 'setup.lock'), timeout=0), FileLock(str(data / 'server.lock'), timeout=0):
        settings = Settings.model_validate_json((data / 'config.json').read_text(encoding='utf-8'))
        if settings.llm_provider == 'ollama':
            import httpx
            with httpx.Client(base_url=settings.ollama_url, timeout=7200, trust_env=False) as client:
                response = client.post('/api/pull', json={'model': settings.llm_model, 'stream': False})
                response.raise_for_status()
                if response.json().get('error'):
                    raise RuntimeError(response.json()['error'])
            print(f'Ollama model refreshed: {settings.llm_model}')
            return
        model = LLM_MODELS.get(settings.llm_model)
        if model is None:
            raise ValueError('Updating GGUF requires a model from the configured catalog')
        target = settings.llm_path or data / 'llm' / model.filename
        candidate = target.with_name(target.name + '.update-' + uuid.uuid4().hex)
        try:
            download(model.url, candidate, force=True)
            with candidate.open('rb') as source:
                if source.read(4) != b'GGUF' or candidate.stat().st_size != model.size:
                    raise RuntimeError('Downloaded GGUF does not match catalog size/header; original model preserved')
            backup = target.with_name(target.name + '.backup-' + uuid.uuid4().hex)
            if target.exists():
                target.rename(backup)
            try:
                candidate.rename(target)
            except BaseException:
                if backup.exists():
                    backup.rename(target)
                raise
            print(f'GGUF model refreshed: {target}')
            if backup.exists():
                print(f'Previous model backup: {backup}')
        finally:
            candidate.unlink(missing_ok=True)


def prepare_worker(name):
    """Provision the source worker on Apple Silicon instead of silently using per-job processes."""
    if name != 'macos-arm64':
        return None
    candidates = [
        (ROOT / 'requirements-engine.txt', ROOT / 'src/whisperx_cli.py'),
        (ROOT.parents[1] / 'requirements.txt', ROOT.parents[1] / 'src/whisperx_cli.py'),
    ]
    requirements = next((req for req, cli in candidates if req.is_file() and cli.is_file()), None)
    if requirements is None:
        raise RuntimeError('Mac model preloading requires the complete Transcription Engine repository')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(requirements)], check=True)
    subprocess.run([sys.executable, '-c',
                    'import mlx.core, whisperx, scipy.linalg, av, faster_whisper; '
                    'from mlx_whisper.load_models import load_model; '
                    'from importlib import import_module; '
                    'assert hasattr(import_module("mlx_whisper.transcribe"), "ModelHolder")'], check=True)
    return Path(sys.executable)


def provision(args):
    from filelock import FileLock
    from server.config import Settings

    data = args.data_dir.resolve()
    data.mkdir(parents=True, exist_ok=True)
    with FileLock(str(data / 'setup.lock'), timeout=0), FileLock(str(data / 'server.lock'), timeout=0):
        name = platform_name()
        worker_python = prepare_worker(name)
        backend = args.llm_backend
        if backend == 'auto':
            backend = 'metal' if name == 'macos-arm64' else 'cpu'
        if args.llm_provider == 'llama_cpp' and backend == 'metal' and name != 'macos-arm64':
            raise ValueError('Metal requires an Apple Silicon Mac')
        if not args.skip_llm and args.llm_provider == 'llama_cpp':
            install_llama(backend)
        exe = prepare_engine(data, name, args.engine_sha256)
        models = data / 'models'
        for model in {args.final_model, args.live_model}:
            if name == 'macos-arm64':
                repo = 'mlx-community/whisper-large-v3-turbo' if model == 'large-v3-turbo' else f'mlx-community/whisper-{model}-mlx'
                required = ['config.json']
            else:
                repo = 'dropbox-dash/faster-whisper-large-v3-turbo' if model == 'large-v3-turbo' else f'Systran/faster-whisper-{model}'
                required = ['config.json', 'model.bin', 'tokenizer.json']
            snapshot(repo, models / f'whisper-{model}', required)
        download('https://download.pytorch.org/torchaudio/models/wav2vec2_fairseq_base_ls960_asr_ls960.pth',
                 models / 'align-en/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960.pth')
        for mapping in ['nl=jonatasgrosman/wav2vec2-large-xlsr-53-dutch', *args.align_repo]:
            language, repo = mapping.split('=', 1)
            if not language.isalpha() or len(language) not in (2, 3):
                raise ValueError('Alignment language must be a 2 or 3 letter code')
            snapshot(repo, models / f'align-{language}', ['config.json'])
        if not (exe.parent / 'pyannote/config.yaml').exists() and not (models / 'pyannote/config.yaml').exists():
            raise RuntimeError('Build lacks bundled pyannote/config.yaml; supply the complete engine build')
        subprocess.run([str(exe), '--model_dir', str(models), '--list_models'], check=True, timeout=120)
        config_path = data / 'config.json'
        previous = json.loads(config_path.read_text()) if config_path.exists() else {}
        settings = Settings(**{**previous, 'data_dir': data, 'engine': exe, 'models': models,
                               **({'worker_python': worker_python, 'preload_models': True} if worker_python else {}),
                               'api_key': previous.get('api_key', secrets.token_urlsafe(48)),
                               'final_model': f'whisper-{args.final_model}', 'live_model': f'whisper-{args.live_model}',
                               'llm_model': args.llm_model,
                               'llm_provider': args.llm_provider,
                               'ollama_url': args.ollama_url or previous.get('ollama_url', 'http://127.0.0.1:11434'),
                               'llm_path': (data / 'llm' / LLM_MODELS[args.llm_model].filename
                                            if args.llm_provider == 'llama_cpp' else None),
                               'llm_gpu_layers': 0 if backend == 'cpu' else -1})
        if not args.skip_llm and args.llm_provider == 'ollama':
            import httpx
            print(f'Preparing Ollama model {settings.llm_model}; Ollama must be running', flush=True)
            with httpx.Client(base_url=settings.ollama_url, timeout=7200, trust_env=False) as client:
                response = client.post('/api/pull', json={'model': settings.llm_model, 'stream': False})
                response.raise_for_status()
                if response.json().get('error'):
                    raise RuntimeError(response.json()['error'])
        elif not args.skip_llm:
            model = LLM_MODELS[args.llm_model]
            print(f'Preparing local GGUF model {model.filename}', flush=True)
            download(model.url, settings.llm_path)
            with settings.llm_path.open('rb') as source:
                if source.read(4) != b'GGUF' or settings.llm_path.stat().st_size != model.size:
                    raise RuntimeError('GGUF size/header mismatch; remove the incomplete file and retry setup')
        temporary = config_path.with_suffix('.tmp')
        temporary.write_text(settings.model_dump_json(indent=2), encoding='utf-8')
        if os.name != 'nt':
            temporary.chmod(0o600)
        temporary.replace(config_path)
        print(f'Ready. Private API key and settings: {config_path}')
        print('Run: .venv Python -> run.py (see PYTHON_SERVER.md in repository root)')


def install_llama(backend):
    """Build the Python llama.cpp binding for the explicitly selected hardware backend."""
    from importlib.metadata import PackageNotFoundError, version
    marker = Path(sys.prefix) / '.llama-backend'
    try:
        version('llama-cpp-python')
        if marker.exists() and marker.read_text() == backend:
            return
    except PackageNotFoundError:
        pass
    flags = {'metal': '-DGGML_METAL=ON -DGGML_CUDA=OFF',
             'cuda': '-DGGML_CUDA=ON -DGGML_METAL=OFF',
             'cpu': '-DGGML_CUDA=OFF -DGGML_METAL=OFF'}
    environment = {**os.environ, 'CMAKE_ARGS': flags[backend]}
    print(f'Installing llama-cpp-python ({backend}); a native C/C++ compiler is required', flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', '--force-reinstall',
                    '--no-cache-dir', '--no-binary=llama-cpp-python', '-r', str(ROOT / 'requirements-llm.txt')],
                   env=environment, check=True)
    marker.write_text(backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'runtime')
    parser.add_argument('--engine-sha256', help='Optional trusted publisher SHA-256')
    parser.add_argument('--update-engine', action='store_true', help='Download and replace only the engine; stop the server first')
    parser.add_argument('--update-llm', action='store_true', help='Refresh only the configured LLM model; stop the server first')
    parser.add_argument('--final-model', choices=['tiny', 'base', 'small', 'medium', 'large-v3', 'large-v3-turbo'], default='large-v3')
    parser.add_argument('--live-model', choices=['tiny', 'base', 'small', 'medium', 'large-v3', 'large-v3-turbo'], default='large-v3-turbo')
    parser.add_argument('--llm-provider', choices=['ollama', 'llama_cpp'], default='ollama')
    parser.add_argument('--llm-model', help='Ollama model tag, or GGUF catalog ID for llama_cpp')
    parser.add_argument('--ollama-url', help='Local Ollama URL; default http://127.0.0.1:11434')
    parser.add_argument('--llm-backend', choices=['auto', 'metal', 'cuda', 'cpu'], default='auto',
                        help='auto: Metal on Apple Silicon, CPU elsewhere; CUDA requires CUDA Toolkit')
    parser.add_argument('--align-repo', action='append', default=[], metavar='LANG=HF_REPO')
    parser.add_argument('--skip-llm', action='store_true', help='Skip LLM provisioning; requires an already prepared provider/model')
    parser.add_argument('--in-venv', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.update_engine and args.update_llm:
        parser.error('Run --update-engine and --update-llm separately')
    args.llm_model = args.llm_model or ('gemma3:4b' if args.llm_provider == 'ollama' else 'gemma-3-4b')
    if args.llm_provider == 'llama_cpp' and args.llm_model not in LLM_MODELS:
        parser.error('llama_cpp model must be one of: ' + ', '.join(LLM_MODELS))
    if sys.version_info < (3, 11):
        parser.error('Python 3.11 or newer is required')
    if not args.in_venv:
        env = ROOT / '.venv'
        py = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not py.exists():
            venv.create(env, with_pip=True)
        subprocess.run([str(py), '-m', 'pip', 'install', '-r', str(ROOT / 'requirements.txt')], check=True)
        subprocess.run([str(py), str(Path(__file__).resolve()), *sys.argv[1:], '--in-venv'], check=True)
    else:
        if args.update_engine:
            update_engine(args)
        elif args.update_llm:
            update_llm(args)
        else:
            provision(args)


if __name__ == '__main__':
    main()
