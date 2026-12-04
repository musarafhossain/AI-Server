"""Result shaping and output files: speaker segments, timestamps, json/txt/srt/vtt, the result dict."""
import json

from wx_runtime import SR


def to_segments(words):
    """Consecutive words of the same speaker -> one segment (one segment per sentence without diarization)."""
    out = []
    for w in words:
        word = {k: (round(w[k], 3) if k in ("start", "end") else w[k])
                for k in ("word", "start", "end", "speaker", "probability") if k in w}
        new = not out or (w.get("speaker") != out[-1].get("speaker")) or (
            "speaker" not in w and out[-1]["text"].rstrip().endswith((".", "?", "!")))
        if new:
            out.append({**({"speaker": w["speaker"]} if "speaker" in w else {}), "start": word["start"],
                        "end": word["end"], "text": w["word"], "words": [word]})
        else:
            out[-1]["end"], out[-1]["text"] = word["end"], out[-1]["text"] + " " + w["word"]
            out[-1]["words"].append(word)
    return out


def timestamp(sec, sep):
    h, rest = divmod(sec, 3600)
    m, s = divmod(rest, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int(round((s - int(s)) * 1000)):03d}"


def write_outputs(result, out_dir, name, formats):
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    line = lambda s: (f"[{s['speaker']}]: " if "speaker" in s else "") + s["text"]  # noqa: E731
    if "json" in formats:
        (out_dir / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(out_dir / f"{name}.json")
    if "txt" in formats:
        (out_dir / f"{name}.txt").write_text("\n".join(line(s) for s in result["segments"]) + "\n", encoding="utf-8")
        written.append(out_dir / f"{name}.txt")
    if "srt" in formats:
        blocks = [f"{i}\n{timestamp(s['start'], ',')} --> {timestamp(s['end'], ',')}\n{line(s)}\n"
                  for i, s in enumerate(result["segments"], 1)]
        (out_dir / f"{name}.srt").write_text("\n".join(blocks), encoding="utf-8")
        written.append(out_dir / f"{name}.srt")
    if "vtt" in formats:
        blocks = [f"{timestamp(s['start'], '.')} --> {timestamp(s['end'], '.')}\n{line(s)}\n" for s in result["segments"]]
        (out_dir / f"{name}.vtt").write_text("WEBVTT\n\n" + "\n".join(blocks), encoding="utf-8")
        written.append(out_dir / f"{name}.vtt")
    return written


def build_result(language, model_name, device, audio, words):
    """The result dict of a whole-recording transcription."""
    out_segments = to_segments(words)
    return {"language": language, "model": model_name, "device": device, "duration": round(len(audio) / SR, 3),
            "speakers": sorted({s["speaker"] for s in out_segments if "speaker" in s}), "segments": out_segments}
