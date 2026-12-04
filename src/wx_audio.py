"""Audio files in and out: decode any file to 16 kHz mono float32, save a recording as .wav."""
import wave
from pathlib import Path

from wx_runtime import SR


def decode_audio(path):
    """Any audio/video file -> 16 kHz mono float32 (PyAV). Not faster_whisper.decode_audio: with PyAV >= 14 that
    fails ("open() got an unexpected keyword argument 'metadata_errors'")."""
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks = []
    with av.open(path, mode="r") as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def save_wav(path, audio):
    import numpy as np

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
