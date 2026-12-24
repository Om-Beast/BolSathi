import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import float_to_pcm16
from app.config import Settings
from app.main import create_app

SR = 16_000


def speech(ms: int, amp: float = 0.3, freq: float = 180.0) -> bytes:
    """Voiced-looking audio: a harmonic tone with light noise."""
    t = np.arange(int(SR * ms / 1000)) / SR
    rng = np.random.default_rng(0)
    x = amp * (np.sin(2 * math.pi * freq * t) + 0.3 * np.sin(2 * math.pi * 2 * freq * t))
    return float_to_pcm16(x + 0.01 * rng.standard_normal(t.size))


def silence(ms: int) -> bytes:
    return b"\x00\x00" * int(SR * ms / 1000)


def frames(pcm: bytes, frame_ms: int = 20) -> list[bytes]:
    step = int(SR * frame_ms / 1000) * 2
    return [pcm[i : i + step] for i in range(0, len(pcm), step)]


def fast_settings(tmp_path, **overrides) -> Settings:
    base = dict(
        provider_mode="fake", database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        fake_stt_ms=5, fake_llm_ttft_ms=5, fake_llm_token_ms=1, fake_tts_ms=5, fake_feedback_ms=15,
        vad_end_silence_ms=200,
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return fast_settings(tmp_path)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c
