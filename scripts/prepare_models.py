"""Build the models/ folder for whisperx.exe (run on the build machine, not by end users).

Copies models from this computer's Hugging Face / torch caches into plain folders (no long cache paths, so no
Windows 260-character path problems), and writes models.json (name, kind, language, size, SHA-256 per file) that
an app can use to download and verify models one by one. --zip also makes one zip per model, e.g. for a CDN.

  models/
    whisper-large-v3/            CTranslate2 Whisper model: model.bin, config.json, tokenizer.json, ...
    whisper-large-v3-turbo/      (any number of Whisper models; whisperx.exe --model <folder name>)
                                 macOS: MLX Whisper models instead (config.json, weights.safetensors/npz) for the
                                 Apple GPU (mlx-whisper); same folder names, so --model whisper-large-v3 still works
    align-en/checkpoints/*.pth   word alignment, torchaudio bundle (en, fr, de, es, it)
    align-nl/                    word alignment, Hugging Face wav2vec2 model (config.json, pytorch_model.bin, ...)
    pyannote/                    speaker diarization community-1: config.yaml, segmentation/, embedding/, plda/
    models.json

Usage (WhisperX environment):
  python scripts/prepare_models.py --out models --whisper large-v3 large-v3-turbo --align en nl
  python scripts/prepare_models.py --out models --whisper small medium --align en nl --zip zips
  python scripts/prepare_models.py ... --download       # fetch what is not cached yet (pyannote needs HF_TOKEN, it is gated)
  python scripts/prepare_models.py ... --mlx            # MLX Whisper models (default on Apple Silicon); --no_mlx: CTranslate2

Check the licence of every model before redistributing it (pyannote community-1 is a gated model).
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import zipfile
from pathlib import Path

PYANNOTE_REPO = "pyannote/speaker-diarization-community-1"


def mlx_repo(name):
    """mlx-community repo of an MLX Whisper model (turbo has no -mlx suffix there)."""
    return "mlx-community/whisper-large-v3-turbo" if name == "large-v3-turbo" else f"mlx-community/whisper-{name}-mlx"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hf_snapshot(repo, download, required):
    """Local folder of a Hugging Face repo snapshot that contains all `required` files (or None)."""
    from huggingface_hub import snapshot_download

    try:
        folder = Path(snapshot_download(repo, local_files_only=not download))
    except Exception as e:
        print(f"  not available: {repo} ({type(e).__name__}){'' if download else '; pass --download'}")
        return None
    if all((folder / r).exists() for r in required):
        return folder
    # Older caches can split one model over two snapshots (weights in one, config in the other): merge them
    snapshots = folder.parent
    merged = {}
    for snap in sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime):
        for f in snap.rglob("*"):
            if f.is_file():
                merged[f.relative_to(snap).as_posix()] = f
    if all(r in merged for r in required):
        return merged
    print(f"  incomplete in cache: {repo} (missing {[r for r in required if r not in merged]})")
    return None


def copy_tree(source, dest, skip=()):
    dest.mkdir(parents=True, exist_ok=True)
    items = source.items() if isinstance(source, dict) else (
        (f.relative_to(source).as_posix(), f) for f in source.rglob("*") if f.is_file())
    for rel, f in items:
        if Path(rel).name in skip or rel.startswith("."):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)  # follows symlinks: the cache's blobs become real files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="models", help="models folder to create or update")
    parser.add_argument("--whisper", nargs="*", default=["large-v3"],
                        help="faster-whisper model names: tiny base small medium large-v3 large-v3-turbo ...")
    parser.add_argument("--align", nargs="*", default=["en", "nl"], help="languages for word alignment")
    parser.add_argument("--no_pyannote", action="store_true", help="leave out the diarization model")
    parser.add_argument("--download", action="store_true", help="download models that are not cached yet")
    parser.add_argument("--zip", default=None, help="also write one <name>.zip per model into this folder")
    mlx = parser.add_mutually_exclusive_group()
    mlx.add_argument("--mlx", dest="mlx", action="store_true", default=sys.platform == "darwin" and platform.machine() == "arm64",
                     help="MLX Whisper models for the Apple GPU (mlx-whisper; default on Apple Silicon Macs)")
    mlx.add_argument("--no_mlx", dest="mlx", action="store_false", help="CTranslate2 Whisper models (default elsewhere)")
    args = parser.parse_args()
    if not args.download:
        os.environ["HF_HUB_OFFLINE"] = "1"

    from faster_whisper.utils import _MODELS as WHISPER_REPOS
    from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = []

    for name in args.whisper:
        print(f"whisper {name}{' (MLX)' if args.mlx else ''}")
        if args.mlx:
            repo = mlx_repo(name)
            src = hf_snapshot(repo, args.download, ["config.json"])
            if src:
                files = src.keys() if isinstance(src, dict) else [f.name for f in Path(src).iterdir()]
                if not any(Path(f).name in ("weights.safetensors", "weights.npz") for f in files):
                    print(f"  no weights in cache for {repo}")
                    continue
                dest = out / f"whisper-{name}"
                if dest.exists():
                    shutil.rmtree(dest)  # never mix a CTranslate2 model.bin with MLX weights in one folder
                copy_tree(src, dest)
                done.append({"name": f"whisper-{name}", "kind": "whisper", "format": "mlx", "source": repo})
            continue
        repo = WHISPER_REPOS.get(name)
        if not repo:
            print(f"  unknown model {name}; known: {', '.join(WHISPER_REPOS)}")
            continue
        src = hf_snapshot(repo, args.download, ["model.bin", "config.json", "tokenizer.json"])
        if src:
            dest = out / f"whisper-{name}"
            if dest.exists():
                shutil.rmtree(dest)  # never mix MLX weights with a CTranslate2 model.bin in one folder
            copy_tree(src, dest)
            done.append({"name": f"whisper-{name}", "kind": "whisper", "format": "ctranslate2", "source": repo})

    for lang in args.align:
        print(f"align {lang}")
        if lang in DEFAULT_ALIGN_MODELS_TORCH:
            import torch
            import torchaudio

            bundle = torchaudio.pipelines.__dict__[DEFAULT_ALIGN_MODELS_TORCH[lang]]
            file = Path(torch.hub.get_dir()) / "checkpoints" / Path(bundle._path).name
            if not file.exists() and args.download:
                bundle.get_model()  # downloads into the torch hub cache
            if not file.exists():
                print(f"  not available: {file.name}{'' if args.download else '; pass --download'}")
                continue
            (out / f"align-{lang}" / "checkpoints").mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, out / f"align-{lang}" / "checkpoints" / file.name)
            done.append({"name": f"align-{lang}", "kind": "align", "language": lang,
                         "source": DEFAULT_ALIGN_MODELS_TORCH[lang]})
        elif lang in DEFAULT_ALIGN_MODELS_HF:
            repo = DEFAULT_ALIGN_MODELS_HF[lang]
            src = hf_snapshot(repo, args.download, ["config.json"])
            if src:
                weights = [k for k in (src if isinstance(src, dict) else
                                       {f.name: f for f in Path(src).iterdir()}) if k.endswith((".bin", ".safetensors"))]
                if not weights:
                    print(f"  no weights in cache for {repo}")
                    continue
                # keep only one copy of the weights (some caches hold both .bin and .safetensors)
                skip = {"pytorch_model.bin"} if "model.safetensors" in weights else set()
                copy_tree(src, out / f"align-{lang}", skip=skip)
                done.append({"name": f"align-{lang}", "kind": "align", "language": lang, "source": repo})
        else:
            print(f"  WhisperX has no default alignment model for '{lang}'")

    if not args.no_pyannote:
        print("pyannote")
        src = hf_snapshot(PYANNOTE_REPO, args.download, ["config.yaml"])
        if src:
            copy_tree(src, out / "pyannote")
            done.append({"name": "pyannote", "kind": "diarization", "source": PYANNOTE_REPO})

    manifest = []
    for m in done:
        folder = out / m["name"]
        files = [{"path": f.relative_to(folder).as_posix(), "size": f.stat().st_size, "sha256": sha256(f)}
                 for f in sorted(folder.rglob("*")) if f.is_file()]
        manifest.append({**m, "size": sum(f["size"] for f in files), "files": files})
        print(f"  {m['name']}: {manifest[-1]['size'] / 1e9:.2f} GB")
        if args.zip:
            Path(args.zip).mkdir(parents=True, exist_ok=True)
            zip_path = Path(args.zip) / f"{m['name']}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # model weights barely compress
                for f in sorted(folder.rglob("*")):
                    if f.is_file():
                        z.write(f, f"{m['name']}/{f.relative_to(folder).as_posix()}")
            manifest[-1]["zip"] = {"file": zip_path.name, "size": zip_path.stat().st_size, "sha256": sha256(zip_path)}
    # Keep the entries of models added in earlier runs (adding one model must not drop the others from the list),
    # as long as their folder is still there
    manifest_path = out / "models.json"
    if manifest_path.exists():
        updated = {m["name"] for m in manifest}
        try:
            earlier = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError:
            earlier = []
        manifest += [m for m in earlier if m.get("name") not in updated and (out / m.get("name", "")).is_dir()]
    manifest.sort(key=lambda m: (m["kind"], m["name"]))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n{len(manifest)} models in {manifest_path}, {sum(m['size'] for m in manifest) / 1e9:.2f} GB")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
