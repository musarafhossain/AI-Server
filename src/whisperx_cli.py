"""whisperx.exe: speech to text with a speaker per word, in one run (like the WhisperX command line), for files and live.

Steps (file mode, and at the end of live mode):
  1. Transcribe: faster-whisper (Whisper on CTranslate2) with voice activity detection; on macOS with Apple Silicon
     mlx-whisper (Whisper on the Apple GPU) when the model folder holds an MLX model (scripts/prepare_models.py)
  2. Word timing: aligned to the audio with wav2vec2 (models/align-<language>); without that model Whisper's own
     word timing is used and a warning is printed
  3. Speakers: words cut into units at punctuation and pauses, one WeSpeaker voice embedding per unit (pyannote),
     units clustered; the silhouette method picks the number of speakers unless --num_speakers is given

Live mode (--stream: raw PCM on stdin, sent by an app; --mic: the microphone):
  * the live model transcribes every utterance as soon as it ends (an utterance ends after a 0.5 s pause)
  * stdout carries one JSON object per line:
      {"type": "ready"}                                            models loaded, send audio now
      {"type": "live", "start": 12.4, "end": 15.1, "text": "..."}  live text, no speakers
      {"type": "progress", "stage": "final"|"align"|"speakers", "value": 0-100}
      {"type": "done", "files": [...], "speakers": [...], "duration": 95.2}
  * closing stdin (--stream) or Ctrl+C (--mic) ends the recording; then the whole recording is transcribed again
    with --model (more accurate, full context) and the speakers are added, as in file mode

Models are loaded only from --model_dir; nothing is ever downloaded (no Hugging Face token needed).

Usage:
  whisperx.exe meeting.wav --model_dir models
  whisperx.exe meeting.wav --model_dir models --model whisper-large-v3-turbo --language nl --num_speakers 3
  whisperx.exe meeting.wav --model_dir models --output_dir out --output_format all     # json, srt, vtt, txt
  whisperx.exe meeting.wav --model_dir models --no_diarize                             # text only
  ffmpeg -i in.wav -f s16le -ac 1 -ar 16000 - | whisperx.exe --stream --model_dir models --live_model whisper-small
  whisperx.exe --mic --model_dir models --live_model whisper-large-v3-turbo --save_audio recording.wav
  whisperx.exe --list_models --model_dir models

Output <output_dir>/<name>.json (name = audio file name, or --name in live mode):
  {"language": "nl", "model": "whisper-large-v3", "duration": 90.0, "speakers": ["SPEAKER_00", "SPEAKER_01"],
   "segments": [{"speaker": "SPEAKER_00", "start": 0.3, "end": 5.8, "text": "...",
                 "words": [{"word": "Welkom", "start": 0.3, "end": 0.6, "speaker": "SPEAKER_00"}, ...]}, ...]}
File mode prints progress as "PROGRESS <0-100>". Errors on stderr: "ERROR: ...". Exit codes: see EXIT_* below.
"""
import argparse
import gc
import json
import multiprocessing
import queue
import sys
import time
from collections import deque
from pathlib import Path

# the wx_* modules sit next to this file; the service worker and tests load it by path
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import wx_runtime  # noqa: E402  first: sets the environment before any heavy import
from wx_runtime import (  # noqa: E402,F401
    IS_MACOS, EXIT_OK, EXIT_ARGS, EXIT_MISSING_MODEL, EXIT_AUDIO, EXIT_RUNTIME, SR,
    _package_root, cuda_dll_path, fail, emit, info, progress, _progress_context)
from wx_models import (  # noqa: E402,F401
    is_mlx_model, is_whisper_model, PROBE_MLX, probe_mlx, mlx_available, whisper_models, model_path,
    MlxWhisper, load_whisper)
from wx_audio import decode_audio, save_wav  # noqa: E402,F401
from wx_recovery import (  # noqa: E402,F401
    RECOVER_VAD_THRESHOLD, RECOVER_MIN_SEC, VAD_PAD_SEC, RECOVER_EDGE_SEC, RECOVER_MAX_WIDEN_SEC,
    RECOVER_PAUSE_SEC, UNCOVERED_MIN_SEC, UNCOVERED_MIN_RMS, _segment_dict, missed_speech, recovery_windows,
    snap_windows, cut_windows, _has_audio_energy, uncovered_audio_gaps, transcribe)
from wx_speakers import (  # noqa: E402,F401
    load_align_model, load_speaker_model, Preloader, align_words, program_dir, pyannote_folder, label_speakers,
    torch_device, speaker_words)
from wx_outputs import to_segments, timestamp, write_outputs, build_result  # noqa: E402,F401


def final_pipeline(audio, models, args, device, final_model_name):
    """Whole recording: transcribe, align, speakers. Returns the result dict.
    models: a list holding the Whisper model, so it can be released here (the caller keeps no reference)."""
    model = models.pop()
    preloader = Preloader(args.model_dir, not args.no_diarize)
    segments, info_ = transcribe(model, audio, args.language, args.beam_size, not args.no_vad, preloader.start)
    language = args.language or info_.language
    if args.language:
        detected = ""
    elif info_.language_probability is None:  # mlx-whisper does not report it
        detected = " (detected)"
    else:
        detected = f" (detected, {info_.language_probability:.0%})"
    info(f"Language: {language}{detected}")
    del model  # free the GPU before the alignment and speaker models are loaded
    gc.collect()
    words = speaker_words(segments, audio, language, args.model_dir, device, diarize=not args.no_diarize,
                          num_speakers=args.num_speakers, speaker_method=args.speaker_method,
                          get_align=lambda _tdev: preloader.get("align"),
                          get_speaker=lambda: preloader.get("speaker"))
    return build_result(language, final_model_name, device, audio, words)


def live(args, device, compute_type):
    """--stream / --mic: live text while recording, then the final pipeline on the whole recording."""
    import streaming

    final_path = model_path(args.model, args.model_dir)
    live_path = model_path(args.live_model or args.model, args.model_dir)
    info(f"Loading live model {live_path.name} on {device} ({compute_type})")
    live_model = load_whisper(live_path, device, compute_type)
    blocks, stop = streaming.start_source("stdin" if args.stream else "mic", args.stream_rate, args.stream_format)
    emit({"type": "ready", "live_model": live_path.name, "model": final_path.name, "device": device})

    history, segmenter = streaming.AudioHistory(), streaming.Segmenter()

    def transcribe_utterance(start, end):
        start, end = streaming.padded(start, end)
        clip = history.get(start, end)
        if len(clip) < SR * streaming.MIN_CLIP_SEC:
            return
        segments, _ = streaming.decode_clip(live_model, clip, args.language, args.live_beam_size)
        for s in segments:
            emit({"type": "live", "start": round(start + s.start, 2), "end": round(start + s.end, 2),
                  "text": s.text.strip()})

    pending = deque()  # utterances not transcribed yet

    def transcribe_pending():
        while pending:
            transcribe_utterance(*streaming.take_pending(pending))

    finished = False
    try:
        while not finished:
            block = blocks.get()
            while True:  # take every block that arrived meanwhile before transcribing
                if block is None:
                    finished = True
                    break
                history.append(block)
                pending.extend(segmenter.feed(block))
                try:
                    block = blocks.get_nowait()
                except queue.Empty:
                    break
            transcribe_pending()
    except KeyboardInterrupt:  # --mic: Ctrl+C ends the recording
        stop.set()
        # audio that was recorded but not yet transcribed live is kept for the final pass (not lost)
        while (block := blocks.get()) is not None:
            history.append(block)
    pending.extend(segmenter.flush())
    transcribe_pending()

    audio = history.get()
    if args.save_audio:
        save_wav(args.save_audio, audio)
        info(f"Recording saved to {args.save_audio}")
    if len(audio) < SR * streaming.MIN_CLIP_SEC:
        fail(EXIT_AUDIO, "no audio was received")

    progress(0)
    models = [live_model]
    del live_model  # only `models` holds it now, so final_pipeline can free the GPU
    if final_path != live_path:
        models.clear()  # one Whisper model on the GPU at a time (4 GB cards)
        gc.collect()
        info(f"Loading final model {final_path.name}")
        models.append(load_whisper(final_path, device, compute_type))
    result = final_pipeline(audio, models, args, device, final_path.name)
    formats = ["json", "srt", "vtt", "txt"] if args.output_format == "all" else [args.output_format]
    written = write_outputs(result, Path(args.output_dir), args.name, formats)
    emit({"type": "done", "files": [str(p) for p in written], "speakers": result["speakers"],
          "duration": result["duration"], "language": result["language"]})


def main():
    # Piped stdout/stderr use the ANSI code page on Windows (cp1252), which cannot encode every transcribed character
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if PROBE_MLX in sys.argv[1:]:
        return probe_mlx()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="?", help="input audio (wav, mp3, m4a, ...); not with --stream / --mic")
    parser.add_argument("--audio_path", dest="audio_opt", help="same as the positional audio argument")
    parser.add_argument("--model_dir", required=True, help="folder with the models (see README.md)")
    parser.add_argument("--model", default="whisper-large-v3",
                        help="Whisper model for the (final) transcription: folder name in --model_dir, or a path")
    parser.add_argument("--language", default=None, help="e.g. nl, en; omit to detect it")
    parser.add_argument("--num_speakers", type=int, default=None, help="number of speakers, if known")
    parser.add_argument("--no_diarize", action="store_true", help="text only, no speakers")
    parser.add_argument("--diarize", action="store_true", help="accepted for WhisperX compatibility (on by default)")
    parser.add_argument("--speaker_method", default="silhouette", choices=["silhouette", "threshold"],
                        help="how the number of speakers is estimated (sentence_clustering.py)")
    parser.add_argument("--output_dir", default=".", help="where to write the result files")
    parser.add_argument("--output_format", default="json", choices=["json", "srt", "vtt", "txt", "all"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                        help="auto: cuda (NVIDIA) or mps (Apple GPU, macOS) when available, else cpu")
    parser.add_argument("--compute_type", default="int8", help="Whisper: int8 (default, fits 4 GB GPUs), float16, float32")
    parser.add_argument("--beam_size", type=int, default=5, help="Whisper beam size (final transcription)")
    parser.add_argument("--no_vad", action="store_true", help="do not skip non-speech with voice activity detection")
    parser.add_argument("--list_models", action="store_true", help="print the Whisper models in --model_dir as JSON")
    live_opts = parser.add_argument_group("live mode")
    live_opts.add_argument("--stream", action="store_true", help="live: raw PCM audio on stdin; close stdin to finish")
    live_opts.add_argument("--mic", action="store_true", help="live: record from the microphone; Ctrl+C to finish")
    live_opts.add_argument("--live_model", default=None, help="Whisper model for the live text (default: --model)")
    live_opts.add_argument("--live_beam_size", type=int, default=5, help="live text: smaller = less delay")
    live_opts.add_argument("--stream_rate", type=int, default=16000, help="--stream: sample rate of the PCM on stdin")
    live_opts.add_argument("--stream_format", default="s16le", choices=["s16le", "f32le"],
                           help="--stream: 16-bit integer or 32-bit float samples, little-endian, mono")
    live_opts.add_argument("--name", default="recording", help="live: base name of the result files")
    live_opts.add_argument("--save_audio", default=None, help="live: also save the recording to this .wav file")
    args = parser.parse_args()

    if args.list_models:
        print(json.dumps(whisper_models(args.model_dir)))
        return EXIT_OK
    live_mode = wx_runtime.LIVE = args.stream or args.mic
    if args.stream and args.mic:
        fail(EXIT_ARGS, "use either --stream or --mic")
    audio_path = args.audio or args.audio_opt
    if not live_mode:
        if not audio_path:
            fail(EXIT_ARGS, "no audio file given (or use --stream / --mic)")
        if not Path(audio_path).is_file():
            fail(EXIT_AUDIO, f"audio file not found: {audio_path}")
    final_path = model_path(args.model, args.model_dir)
    if args.live_model:
        model_path(args.live_model, args.model_dir)
    if not args.no_diarize:
        pyannote_folder(args.model_dir)  # fail now, not after minutes of transcription

    device = args.device
    if IS_MACOS:  # no CUDA on a Mac: the Apple GPU through mlx-whisper (Whisper) and PyTorch MPS (the rest)
        if device == "cuda":
            fail(EXIT_ARGS, "CUDA is not available on macOS: use --device mps (Apple GPU) or cpu")
        if device == "auto":
            # Not mlx_available(): importing mlx can kill the process (SIGTRAP, no exception to catch). mlx is only
            # imported for an MLX model folder; PyTorch falls back to the CPU itself where MPS is missing (Intel).
            device = "mps"
    else:
        if device == "mps":
            fail(EXIT_ARGS, "--device mps is only for macOS (Apple GPU): use cuda or cpu")
        cuda_dll_path()
        import ctranslate2

        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute_type = "int8" if device == "cpu" and args.compute_type == "float16" else args.compute_type

    started = time.time()
    try:
        if live_mode:
            live(args, device, compute_type)
            return EXIT_OK
        try:
            audio = decode_audio(audio_path)
        except Exception as e:
            fail(EXIT_AUDIO, f"could not read audio: {e}")
        if len(audio) < SR * 0.1:
            fail(EXIT_AUDIO, "audio is empty")
        progress(2)
        info(f"Transcribing with {final_path.name} on {device} ({compute_type})")
        result = final_pipeline(audio, [load_whisper(final_path, device, compute_type)], args, device, final_path.name)
    except SystemExit:
        raise
    except Exception as e:
        fail(EXIT_RUNTIME, f"failed on {device}: {type(e).__name__}: {e}")

    formats = ["json", "srt", "vtt", "txt"] if args.output_format == "all" else [args.output_format]
    written = write_outputs(result, Path(args.output_dir), Path(audio_path).stem, formats)
    progress(100)
    info(f"Done in {time.time() - started:.0f} s: {len(result['speakers']) or 'no'} speakers, "
         f"{len(result['segments'])} segments -> {', '.join(str(w) for w in written)}")
    return EXIT_OK


if __name__ == "__main__":
    # Frozen build: a multiprocessing child (spawn, e.g. from torch/pyannote) re-runs this program; without this it
    # runs main() without arguments and prints the argparse usage after "Done"
    multiprocessing.freeze_support()
    sys.exit(main())
