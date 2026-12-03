"""Live audio for whisperx.exe --stream / --mic.

Audio arrives in blocks, from stdin (raw PCM sent by an app) or from the microphone. An energy-based voice activity
detector cuts it into utterances: an utterance ends after PAUSE_SEC of silence, or is cut at its quietest point
once it reaches MAX_UTT_SEC. All audio is kept, so the whole recording can be transcribed again at the end.
"""
import queue
import sys
import threading

import numpy as np

SR = 16000
BLOCK_SEC = 0.5  # audio is processed in blocks of this length
FRAME_SEC = 0.03  # voice activity is decided per frame of this length
SPEECH_DB = 8.0  # a frame is speech when this many dB above the noise floor
PAUSE_SEC = 0.5  # this much silence ends an utterance
MAX_UTT_SEC = 10.0  # longer speech is cut at the quietest frame of its last 2 s
PAD_SEC = 0.2  # audio kept before and after each utterance


class AudioHistory:
    """All audio so far in one growing array."""

    def __init__(self):
        self.buf = np.zeros(SR * 60, dtype=np.float32)
        self.n = 0

    def append(self, block):
        while self.n + len(block) > len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros_like(self.buf)])
        self.buf[self.n:self.n + len(block)] = block
        self.n += len(block)

    def get(self, start_sec=0.0, end_sec=None):
        end = self.n if end_sec is None else min(self.n, int(end_sec * SR))
        return self.buf[max(0, int(start_sec * SR)):end]


class Segmenter:
    """Energy voice activity detection with an adaptive noise floor; yields (start_sec, end_sec) utterances."""

    def __init__(self, pause_sec=PAUSE_SEC, max_utt_sec=MAX_UTT_SEC):
        self.pause_sec = pause_sec
        self.max_utt_sec = max_utt_sec
        self.frame = int(FRAME_SEC * SR)
        self.levels = []  # dB per frame, all frames so far
        self.pending = np.zeros(0, dtype=np.float32)
        self.utt_start = None  # frame index where the current utterance started
        self.last_speech = None  # last speech frame of the current utterance

    def feed(self, block):
        self.pending = np.concatenate([self.pending, block])
        done = []
        while len(self.pending) >= self.frame:
            f, self.pending = self.pending[:self.frame], self.pending[self.frame:]
            self.levels.append(20 * np.log10(np.sqrt(np.mean(f ** 2)) + 1e-8))
            i = len(self.levels) - 1
            floor = np.percentile(self.levels[-int(10 / FRAME_SEC):], 10)
            if self.levels[i] > floor + SPEECH_DB:
                if self.utt_start is None:
                    self.utt_start = i
                self.last_speech = i
            if self.utt_start is None:
                continue
            if (i - self.last_speech) * FRAME_SEC >= self.pause_sec:
                done.append(self._close(self.last_speech + 1))
            elif (i - self.utt_start) * FRAME_SEC >= self.max_utt_sec:
                window = range(i - int(2 / FRAME_SEC), i)
                cut = min(window, key=lambda j: self.levels[j])
                done.append(self._close(cut, keep_going=True))
        return done

    def flush(self):
        return [self._close(self.last_speech + 1)] if self.utt_start is not None else []

    def _close(self, end_frame, keep_going=False):
        span = (self.utt_start * FRAME_SEC, end_frame * FRAME_SEC)
        if keep_going:  # the speech continues after the cut: the next utterance starts there
            self.utt_start = end_frame
        else:
            self.utt_start = self.last_speech = None
        return span


class Resampler:
    """Raw PCM at any sample rate -> 16 kHz mono float32 (PyAV), chunk by chunk."""

    def __init__(self, rate, fmt):
        self.rate, self.fmt = rate, fmt
        self.av = None
        if rate != SR:
            import av
            self.av = av.AudioResampler(format="flt", layout="mono", rate=SR)

    def __call__(self, data):
        x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0 if self.fmt == "s16le" \
            else np.frombuffer(data, dtype=np.float32).copy()
        if self.av is None or len(x) == 0:
            return x
        import av
        frame = av.AudioFrame.from_ndarray(x.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = self.rate
        return np.concatenate([f.to_ndarray().reshape(-1) for f in self.av.resample(frame)] or
                              [np.zeros(0, dtype=np.float32)])


def stdin_source(out_q, rate, fmt):
    """Raw PCM from stdin until it is closed (the app ends the recording by closing stdin)."""
    resample = Resampler(rate, fmt)
    width = 2 if fmt == "s16le" else 4
    chunk = int(BLOCK_SEC * rate) * width
    read = sys.stdin.buffer.read
    rest = b""
    while True:
        data = read(chunk)
        if not data:
            break
        data = rest + data
        usable = len(data) - len(data) % width
        data, rest = data[:usable], data[usable:]
        out_q.put(resample(data))
    out_q.put(None)


def mic_source(out_q, stop):
    import sounddevice as sd

    rate = SR
    try:
        sd.check_input_settings(samplerate=SR, channels=1)
    except Exception:
        rate = int(sd.query_devices(kind="input")["default_samplerate"])
    resample = Resampler(rate, "f32le")

    def callback(indata, frames, t, status):
        out_q.put(resample(indata[:, 0].astype(np.float32).tobytes()))

    with sd.InputStream(samplerate=rate, channels=1, dtype="float32", blocksize=int(BLOCK_SEC * rate),
                        callback=callback):
        stop.wait()
    out_q.put(None)


def start_source(mode, rate=SR, fmt="s16le"):
    """Returns (queue of 16 kHz float32 blocks ending with None, stop event)."""
    blocks, stop = queue.Queue(), threading.Event()
    target = (lambda: stdin_source(blocks, rate, fmt)) if mode == "stdin" else (lambda: mic_source(blocks, stop))
    threading.Thread(target=target, daemon=True).start()
    return blocks, stop
