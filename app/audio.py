"""PCM helpers. Internally all audio is 16-bit little-endian mono PCM at settings.sample_rate."""

import io
import wave

import numpy as np


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return np.clip(np.round(clipped * 32768.0), -32768, 32767).astype("<i2").tobytes()


def rms(pcm: bytes) -> float:
    x = pcm16_to_float(pcm)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def duration_ms(pcm: bytes, sample_rate: int) -> float:
    return len(pcm) / 2 / sample_rate * 1000.0


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resampler. Good enough for speech going into ASR/TTS paths."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32)
    n_out = int(round(samples.size * dst_rate / src_rate))
    src_t = np.arange(samples.size, dtype=np.float64) / src_rate
    dst_t = np.arange(n_out, dtype=np.float64) / dst_rate
    return np.interp(dst_t, src_t, samples).astype(np.float32)


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm(wav_bytes: bytes, target_rate: int) -> bytes:
    """Decode a 16-bit PCM WAV (any rate, mono or stereo) to mono PCM16 at target_rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"only 16-bit WAV is supported, got {w.getsampwidth() * 8}-bit")
        channels, rate = w.getnchannels(), w.getframerate()
        frames = w.readframes(w.getnframes())
    x = pcm16_to_float(frames)
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return float_to_pcm16(resample(x, rate, target_rate))
