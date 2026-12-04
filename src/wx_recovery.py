"""Whisper transcription with recovery of speech the first pass missed."""
from wx_runtime import SR, info, progress


RECOVER_VAD_THRESHOLD = 0.25  # second look: speech the default VAD (0.5) dropped
RECOVER_MIN_SEC = 1.0  # shorter missed regions are not transcribed again
VAD_PAD_SEC = 0.4  # faster-whisper pads each VAD region by this much (speech_pad_ms)


def _segment_dict(s, offset=0.0):
    return {"start": offset + s.start, "end": offset + s.end, "text": s.text.strip(),
            "words": [{"word": w.word.strip(), "start": offset + w.start, "end": offset + w.end,
                       "probability": round(w.probability, 3)} for w in (s.words or []) if w.word.strip()]}


def missed_speech(audio):
    """Regions (seconds) where a lower VAD threshold hears speech that the default one does not cover.

    silero's default (0.5) dropped 11 s of clear speech over intro music in a test podcast. Lowering the threshold
    for the whole recording kept that, but then one long region made Whisper skip another sentence, so the default
    pass stays as it is and only these missed regions are transcribed on their own.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    strict = [(r["start"] / SR - VAD_PAD_SEC, r["end"] / SR + VAD_PAD_SEC)
              for r in get_speech_timestamps(audio, VadOptions())]
    loose = [(r["start"] / SR, r["end"] / SR)
             for r in get_speech_timestamps(audio, VadOptions(threshold=RECOVER_VAD_THRESHOLD))]
    gaps = []
    for start, end in loose:
        cursor = start
        for s_start, s_end in strict:
            if s_end <= cursor or s_start >= end:
                continue
            if s_start > cursor:
                gaps.append((cursor, s_start))
            cursor = max(cursor, s_end)
        if cursor < end:
            gaps.append((cursor, end))
    return [(a, b) for a, b in gaps if b - a >= RECOVER_MIN_SEC]


RECOVER_EDGE_SEC = 1.0  # first-pass words this close to a missed region are transcribed again with it
RECOVER_MAX_WIDEN_SEC = 8.0  # how far a piece may grow to start and end at a pause
RECOVER_PAUSE_SEC = 0.3  # a pause between words this long is a place to cut


def recovery_windows(gaps):
    """The missed regions widened by RECOVER_EDGE_SEC on both sides, overlapping ones merged. Only these short
    pieces are transcribed again: a long piece without VAD comes back without punctuation and with short replies of
    another speaker left out, and the speakers are found per sentence."""
    windows = []
    for a, b in gaps:
        start, end = max(0.0, a - RECOVER_EDGE_SEC), b + RECOVER_EDGE_SEC
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(end, windows[-1][1]))
        else:
            windows.append((start, end))
    return windows


def snap_windows(segments, windows):
    """Moves each window edge out to the nearest natural break of the first pass (a sentence end or a pause), at
    most RECOVER_MAX_WIDEN_SEC: a piece cut in the middle of a sentence loses its first and last words."""
    words = [w for seg in segments for w in seg["words"]]
    breaks = [0.0]  # times between words where the speech pauses or a sentence ends
    for a, b in zip(words, words[1:]):
        if b["start"] - a["end"] >= RECOVER_PAUSE_SEC or a["word"].rstrip().endswith((".", "?", "!")):
            breaks.append((a["end"] + b["start"]) / 2)
    snapped = []
    for start, end in windows:
        left = [t for t in breaks if start - RECOVER_MAX_WIDEN_SEC <= t <= start]
        right = [t for t in breaks if end <= t <= end + RECOVER_MAX_WIDEN_SEC]
        start = max(left) if left else start
        end = min(right) if right else end
        if snapped and start <= snapped[-1][1]:
            snapped[-1] = (snapped[-1][0], max(end, snapped[-1][1]))
        else:
            snapped.append((start, end))
    return snapped


def cut_windows(segments, windows):
    """The first pass without its words inside the windows (the VAD joins the speech on both sides of a dropped
    region, so the word times next to it are unreliable). A segment is split around a window; a window grows to
    cover any word it cuts. Returns (remaining segments, windows)."""
    windows = [list(w) for w in windows]
    inside = lambda w: next((win for win in windows if w["start"] < win[1] and w["end"] > win[0]), None)
    changed = True
    while changed:  # a word that sticks out widens its window, which can reach the next word
        changed = False
        for seg in segments:
            for w in seg["words"]:
                win = inside(w)
                if win and (w["start"] < win[0] or w["end"] > win[1]):
                    win[0], win[1] = min(win[0], w["start"]), max(win[1], w["end"])
                    changed = True
    kept = []
    for seg in segments:
        if not seg["words"]:
            if not any(seg["start"] < b and seg["end"] > a for a, b in windows):
                kept.append(seg)
            continue
        part = []
        for w in seg["words"] + [None]:
            if w is not None and not inside(w):
                part.append(w)
                continue
            if part:
                kept.append({"start": part[0]["start"], "end": part[-1]["end"],
                             "text": " ".join(x["word"] for x in part), "words": part})
                part = []
    return kept, [tuple(w) for w in windows]


UNCOVERED_MIN_SEC = 10.0  # long gaps left empty by VAD with non-silent audio are retried without VAD
UNCOVERED_MIN_RMS = 0.003


def _has_audio_energy(chunk):
    import numpy as np

    if len(chunk) == 0:
        return False
    return float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) >= UNCOVERED_MIN_RMS


def uncovered_audio_gaps(segments, audio):
    """Long regions (>= UNCOVERED_MIN_SEC) with audio energy that neither VAD nor missed_speech transcribed."""
    duration = len(audio) / SR
    ordered = sorted(segments, key=lambda s: s["start"])
    gaps = []
    cursor = 0.0
    for seg in ordered:
        if seg["start"] - cursor >= UNCOVERED_MIN_SEC:
            if _has_audio_energy(audio[int(cursor * SR):int(seg["start"] * SR)]):
                gaps.append((cursor, seg["start"]))
        cursor = max(cursor, seg["end"])
    if duration - cursor >= UNCOVERED_MIN_SEC:
        if _has_audio_energy(audio[int(cursor * SR):]):
            gaps.append((cursor, duration))
    return gaps


def transcribe(model, audio, language, beam_size, vad, on_language=None):
    """on_language(language) is called as soon as the language is known, before the (long) decoding starts."""
    duration = len(audio) / SR
    # Sequential, not faster-whisper's BatchedInferencePipeline: on the test meetings that dropped whole
    # sentences (10 % WER on one meeting), sequential + VAD was complete (1.6 % mean WER)
    segments, info_ = model.transcribe(audio, language=language, beam_size=beam_size, word_timestamps=True,
                                       vad_filter=vad, condition_on_previous_text=False)
    if on_language:
        on_language(info_.language)  # segments is a generator: nothing is decoded yet
    out = []
    for s in segments:
        out.append(_segment_dict(s))
        progress(5 + 55 * min(1.0, s.end / duration))
    gaps = missed_speech(audio) if vad else []
    if gaps:
        out, windows = cut_windows(out, snap_windows(out, recovery_windows(gaps)))
        found = []
        for start, end in windows:
            # the text just before this piece as the prompt: without it Whisper often leaves out the punctuation
            before = " ".join(seg["text"] for seg in out if seg["end"] <= start)
            extra, _ = model.transcribe(audio[int(start * SR):int(end * SR)],
                                        language=language or info_.language, beam_size=beam_size,
                                        word_timestamps=True, vad_filter=False, condition_on_previous_text=False,
                                        initial_prompt=before[-200:].strip() or None)
            piece = [_segment_dict(s, start) for s in extra]
            info(f"Missed speech: {start:.1f}-{end:.1f} s transcribed again "
                 f"({sum(len(p['text'].split()) for p in piece)} words)")
            found += piece
        out = sorted(out + found, key=lambda seg: seg["start"])
    if vad:
        extra_gaps = uncovered_audio_gaps(out, audio)
        if extra_gaps:
            from streaming import is_hallucination
            recovered = []
            for start, end in extra_gaps:
                before = " ".join(seg["text"] for seg in out if seg["end"] <= start)
                extra, _ = model.transcribe(audio[int(start * SR):int(end * SR)],
                                            language=language or getattr(info_, "language", None),
                                            beam_size=beam_size, word_timestamps=True, vad_filter=False,
                                            condition_on_previous_text=False,
                                            initial_prompt=before[-200:].strip() or None)
                piece = [_segment_dict(s, start) for s in extra if not is_hallucination(s)]
                info(f"Uncovered audio: {start:.1f}-{end:.1f} s transcribed without VAD "
                     f"({sum(len(p['text'].split()) for p in piece)} words)")
                recovered += piece
            out = sorted(out + recovered, key=lambda seg: seg["start"])
    # segments without a letter or digit ("***" on a noise) are not text
    return [seg for seg in out if any(ch.isalnum() for ch in seg["text"])], info_
