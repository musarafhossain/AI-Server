"""Word timing (wav2vec2 alignment) and speaker labels (pyannote + WeSpeaker), with background preloading."""
import gc
import os
import sys
import threading
from pathlib import Path

from wx_runtime import SR, EXIT_MISSING_MODEL, fail, info, progress


def load_align_model(language, model_dir, device):
    """(model, metadata) of models/align-<language>, or None when that folder is missing."""
    import torch
    import whisperx

    folder = Path(model_dir) / f"align-{language}"
    if (folder / "config.json").is_file():  # Hugging Face wav2vec2 model (e.g. Dutch)
        return whisperx.load_align_model(language_code=language, device=device, model_name=str(folder))
    if (folder / "checkpoints").is_dir():  # torchaudio bundle (English, French, German, Spanish, Italian)
        torch.hub.set_dir(str(folder))
        return whisperx.load_align_model(language_code=language, device=device)
    return None


def load_speaker_model(model_dir):
    """pyannote pipeline (on the CPU); only its WeSpeaker embedding model is used."""
    from pyannote.audio import Pipeline

    return Pipeline.from_pretrained(str(pyannote_folder(model_dir)))


class Preloader:
    """Loads the alignment and speaker models on the CPU in a background thread while Whisper transcribes (CTranslate2
    and MLX release the GIL), so they are ready when the transcription ends. They move to the GPU only after Whisper has
    been unloaded, so a 4 GB card never holds them together."""

    def __init__(self, model_dir, diarize):
        self.model_dir, self.diarize, self.thread, self.loaded = model_dir, diarize, None, {}

    def start(self, language):
        if self.diarize and self.thread is None:
            self.thread = threading.Thread(target=self._load, args=(language,), daemon=True)
            self.thread.start()

    def _load(self, language):
        for key, load in (("align", lambda: load_align_model(language, self.model_dir, "cpu")),
                          ("speaker", lambda: load_speaker_model(self.model_dir))):
            try:
                self.loaded[key] = load()
            except BaseException as e:  # reported (and loading retried) in the main thread
                self.loaded[key + "_error"] = e

    def get(self, key):
        """The preloaded model, or None when it was not preloaded (the caller then loads it itself). Handed over,
        not kept: the GPU memory must be freed once the caller is done with it."""
        if self.thread is not None:
            self.thread.join()
        return self.loaded.pop(key, None)


def align_words(segments, audio, language, model_dir, device, preloaded=None):
    """Word timing from the audio (wav2vec2). Falls back to Whisper's own word timing when no model is there.
    Speaker units need it: Whisper's own timing glues words together exactly where it leaves out punctuation.
    preloaded: (model, metadata) loaded on the CPU by Preloader."""
    import torch
    import whisperx

    whisper_words = [w for s in segments for w in s["words"]]
    folder = Path(model_dir) / f"align-{language}"
    try:
        loaded = preloaded or load_align_model(language, model_dir, device)
        if loaded is None:
            print(f"WARNING: no word-alignment model for '{language}' ({folder}); using Whisper's word timing, "
                  "so speaker changes without punctuation may be missed", file=sys.stderr, flush=True)
            return whisper_words
        model, metadata = loaded
        model = model.to(device)
        result = whisperx.align([{k: s[k] for k in ("text", "start", "end")} for s in segments],
                                model, metadata, audio, device)
        del model, loaded, preloaded
    except Exception as e:
        cause = f"; cause: {type(e.__cause__).__name__}: {e.__cause__}" if e.__cause__ else ""  # transformers wraps it
        print(f"WARNING: word alignment failed ({type(e).__name__}: {e}{cause}); using Whisper's word timing",
              file=sys.stderr, flush=True)
        return whisper_words
    finally:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()
    words, last = [], 0.0
    for seg in result["segments"]:
        for w in seg.get("words", []):
            start = w.get("start", last)  # numbers/symbols can lack alignment timestamps
            words.append({"word": w["word"], "start": start, "end": w.get("end", start)})
            last = words[-1]["end"]
    return words


def program_dir():
    """Folder of whisperx.exe (or of this script when it runs from source)."""
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


def pyannote_folder(model_dir):
    """The speaker model: <model_dir>/pyannote when present (e.g. a newer copy), else the copy shipped next to
    whisperx.exe (<exe folder>/pyannote, put there by scripts/build.py). From source, also the built program's copy."""
    candidates = [Path(model_dir) / "pyannote", program_dir() / "pyannote"]
    if not getattr(sys, "frozen", False):
        build = program_dir().parent / "dist" / ("whisperx" if os.name == "nt" else "whisperx-bin")
        candidates.append(build / "pyannote")
    for folder in candidates:
        if (folder / "config.yaml").is_file():
            return folder
    fail(EXIT_MISSING_MODEL, "missing model: pyannote (looked in " + ", ".join(str(c) for c in candidates) + ")")


def label_speakers(audio, words, model_dir, device, num_speakers, method, preloaded=None):
    """Speaker units -> WeSpeaker embeddings -> clustering. Sets "speaker" on every word.
    preloaded: the pyannote pipeline loaded on the CPU by Preloader."""
    import numpy as np
    import torch

    from sentence_clustering import WESPEAKER_THRESHOLD, cluster_sentences, split_units, widen

    embedding = (preloaded or load_speaker_model(model_dir)).to(torch.device(device))._embedding
    units = split_units(words)
    total = len(audio) / SR
    vectors = []
    for i, u in enumerate(units):
        a, b = widen(u[0]["start"], u[-1]["end"], total)
        e = np.asarray(embedding(torch.from_numpy(audio[int(a * SR):int(b * SR)])[None, None])[0], dtype=np.float64)
        vectors.append(e / np.linalg.norm(e))
        progress(80 + 18 * (i + 1) / len(units), "speakers")
    labels = cluster_sentences(np.stack(vectors), [u[-1]["end"] - u[0]["start"] for u in units],
                               WESPEAKER_THRESHOLD, num_speakers, method=method)
    for u, lab in zip(units, labels):
        for w in u:
            w["speaker"] = f"SPEAKER_{lab:02d}"


def torch_device(device, low_vram=False):
    """PyTorch device for alignment and speakers: the Whisper device when PyTorch can use it, else the CPU."""
    if low_vram:  # the GPU is kept for Whisper
        return "cpu"
    import torch  # imported after CTranslate2 so the cuBLAS search above stays first
    if device == "mps":  # Apple GPU: alignment and speakers on PyTorch MPS
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"


def speaker_words(segments, audio, language, model_dir, device, *, diarize=True, low_vram=False, num_speakers=None,
                  speaker_method="silhouette", get_align=None, get_speaker=None, log=None, report=None):
    """Transcribed segments -> flat word list, aligned and labelled with speakers when `diarize`.
    get_align(torch_device) / get_speaker(): preloaded models or None; log(msg) / report(pct, stage): progress."""
    log, report = log or info, report or progress
    if not diarize:
        return [w for s in segments for w in s["words"]]
    tdev = torch_device(device, low_vram)
    log(f"Aligning words on {tdev}")
    report(62, "align")
    words = align_words(segments, audio, language, model_dir, tdev, get_align(tdev) if get_align else None)
    report(80, "align")
    if words:
        log(f"Finding speakers on {tdev}")
        label_speakers(audio, words, model_dir, tdev, num_speakers, speaker_method,
                       get_speaker() if get_speaker else None)
    return words
