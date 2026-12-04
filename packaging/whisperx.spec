# PyInstaller spec for whisperx.exe: transcription + word alignment + speakers in one program.
# Build: python scripts/build.py
#   (or from the project root: pyinstaller --noconfirm --distpath dist --workpath build packaging/whisperx.spec)
# Result: Windows dist/whisperx/whisperx.exe + _internal/, Linux/macOS dist/whisperx-bin/whisperx + _internal/
import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

HERE = Path(SPECPATH)      # packaging/
ROOT = HERE.parent         # project root
SRC = ROOT / 'src'
ASSETS = ROOT / 'assets'
IS_WINDOWS = sys.platform == 'win32'
IS_MACOS = sys.platform == 'darwin'
IS_LINUX = sys.platform.startswith('linux')

import lightning_fabric
import pytorch_lightning

datas = []
for pkg in ('faster_whisper',  # assets/silero_vad_v6.onnx (voice activity detection)
            'tokenizers', 'pyannote.audio', 'pyannote.pipeline', 'pyannote.core', 'lightning_fabric',
            'pytorch_lightning', 'lightning', 'asteroid_filterbanks', 'whisperx'):
    datas += collect_data_files(pkg)
# PortAudio library for --mic: in the sounddevice wheel on Windows/macOS; Linux uses the system's libportaudio2
if importlib.util.find_spec('_sounddevice_data') is not None:
    datas += collect_data_files('_sounddevice_data')
# nltk punkt_tab (sentence splitter for the word alignment): build.py downloads it and passes the folder in
# WHISPERX_NLTK_DATA. It lands in _internal/nltk_data, where nltk looks in the frozen program, so it is never
# downloaded at run time (that fails offline and on Macs without certificates)
NLTK_DATA = Path(os.environ.get('WHISPERX_NLTK_DATA') or ROOT / 'build' / 'nltk_data')
PUNKT = NLTK_DATA / 'tokenizers' / 'punkt_tab'
if PUNKT.is_dir():
    datas += [(str(PUNKT), 'nltk_data/tokenizers/punkt_tab')]
else:
    print(f'WARNING: no nltk punkt_tab in {NLTK_DATA}: word alignment will try to download it at run time')
# transformers finds its model classes by reading the .py files on disk (define_import_structure), which PyInstaller
# does not leave there: without them the word alignment fails ("Could not import module 'Wav2Vec2ForCTC'")
for pkg in ('transformers.models.wav2vec2', 'transformers.models.auto'):
    datas += collect_data_files(pkg, include_py_files=True)
# lightning reads these at import time
datas += [(os.path.join(os.path.dirname(lightning_fabric.__file__), 'version.info'), 'lightning_fabric')]
datas += [(os.path.join(os.path.dirname(pytorch_lightning.__file__), 'version.info'), 'pytorch_lightning')]

binaries = []
for pkg in ('ctranslate2', 'onnxruntime', 'av'):
    binaries += collect_dynamic_libs(pkg)
# CTranslate2's cuBLAS on CUDA: not bundled twice. whisperx_cli.py puts _internal/torch/lib (PyTorch's own
# cublas64_12.dll / cublasLt64_12.dll, CUDA 12) on PATH before importing CTranslate2. Tested with the CUDA Toolkit
# hidden: Whisper runs on the GPU that way.
# Linux: cuBLAS is in the nvidia-cublas-cu12 wheel; bundled to _internal/nvidia/cublas/lib, where whisperx_cli.py
# loads it before importing CTranslate2 (PyTorch's hooks usually collect it too; duplicates are merged).
if IS_LINUX:
    try:
        binaries += collect_dynamic_libs('nvidia.cublas')
    except Exception as e:  # wheel not installed: Whisper then needs the system's CUDA 12 cuBLAS
        print(f'WARNING: nvidia.cublas not collected ({e})')

hiddenimports = []
hiddenimports += collect_submodules('pyannote.audio.models')
hiddenimports += collect_submodules('pyannote.audio.pipelines')
hiddenimports += collect_submodules('transformers.models.wav2vec2')  # loaded lazily: PyInstaller cannot see it
hiddenimports += [
    'ctranslate2', 'faster_whisper', 'onnxruntime', 'av', 'tokenizers',
    'pyannote.audio.core.inference', 'pyannote.pipeline', 'asteroid_filterbanks', 'pytorch_metric_learning',
    'whisperx.alignment', 'transformers.models.wav2vec2', 'torchaudio.pipelines',
    'scipy.special.cython_special', 'sklearn.utils._typedefs', 'sklearn.metrics._pairwise_distances_reduction',
    'sklearn.metrics', 'sentence_clustering', 'streaming', 'sounddevice',
    'wx_runtime', 'wx_models', 'wx_audio', 'wx_recovery', 'wx_speakers', 'wx_outputs',
]

# macOS (Apple Silicon): mlx-whisper runs Whisper on the Apple GPU; MLX ships a Metal library (mlx.metallib) and
# native extensions that must be bundled as they are, and mlx_whisper has data files (mel filters, tokenizer assets).
if IS_MACOS:
    from PyInstaller.utils.hooks import collect_all
    for pkg in ('mlx', 'mlx_whisper'):
        if importlib.util.find_spec(pkg) is None:
            print(f'WARNING: {pkg} not installed: the macOS build runs Whisper on the CPU only')
            continue
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
        # libmlx looks for mlx.metallib in its own folder. PyInstaller puts the libmlx.dylib that mlx/core*.so
        # actually loads at the top of _internal (its @rpath), not in mlx/lib, so the metallib goes there too;
        # otherwise Metal init fails and 'import mlx.core' dies with a trace trap.
        pkg_datas = [(src, '.' if os.path.basename(src) == 'mlx.metallib' else dest) for src, dest in pkg_datas]
        datas += pkg_datas
        binaries += pkg_binaries
        hiddenimports += pkg_hidden

# Windows-only: version info resource and manifest. Icon: .ico on Windows, .png on macOS (Pillow converts it)
exe_version = str(HERE / 'version_info.txt') if IS_WINDOWS and (HERE / 'version_info.txt').exists() else None
exe_manifest = str(HERE / 'whisperx.manifest') if IS_WINDOWS and (HERE / 'whisperx.manifest').exists() else None
if IS_WINDOWS and (ASSETS / 'ilvi_logo.ico').exists():
    exe_icon = str(ASSETS / 'ilvi_logo.ico')
elif IS_MACOS and (ASSETS / 'ilvi_logo.png').exists():
    exe_icon = str(ASSETS / 'ilvi_logo.png')
else:
    exe_icon = None

a = Analysis(
    [str(SRC / 'whisperx_cli.py')],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # not used; torchvision and matplotlib must stay (pyannote's dependencies import them).
    # torchcodec: audio is passed in memory, so it is never used; bundled, transformers finds the module but not its
    # package metadata and then cannot load Wav2Vec2ForCTC ("No package metadata was found for torchcodec")
    excludes=['tkinter', 'IPython', 'notebook', 'tensorflow', 'jax', 'tensorboard', 'yt_dlp', 'torchcodec'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='whisperx', debug=False, bootloader_ignore_signals=False,
          strip=False, upx=False, console=True, disable_windowed_traceback=False, argv_emulation=False,
          target_arch=None, codesign_identity=None, entitlements_file=None, version=exe_version,
          manifest=exe_manifest, icon=exe_icon)
# On macOS/Linux the executable 'whisperx' has no extension; the folder gets a suffix to avoid a name clash
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, upx_exclude=[],
               name='whisperx' if IS_WINDOWS else 'whisperx-bin')
