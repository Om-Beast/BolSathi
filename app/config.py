"""Runtime configuration. Every value can be set with a BOLSATHI_* environment variable or in .env."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="BOLSATHI_", extra="ignore")

    # "fake" runs the whole product offline with simulated providers (tests, CI, demos without keys).
    # "real" wires Sarvam / Gemini / a local vLLM model.
    provider_mode: Literal["fake", "real"] = "fake"
    database_url: str = "sqlite+aiosqlite:///./bolsathi.db"
    sample_rate: int = 16_000

    # Voice activity detection / turn taking
    vad_frame_ms: int = 20
    vad_start_frames: int = 3  # 60 ms of speech before we call it speech
    vad_end_silence_ms: int = 600  # silence that ends a user turn
    vad_energy_threshold: float = 0.012  # RMS floor on [-1, 1] audio; adapts upward with noise
    vad_preroll_ms: int = 200  # audio kept from before speech start so the first syllable is not cut
    max_utterance_s: float = 15.0
    min_utterance_ms: int = 250

    # Speech-to-text
    stt_provider: Literal["sarvam", "whisper"] = "sarvam"
    sarvam_api_key: SecretStr | None = None
    sarvam_base_url: str = "https://api.sarvam.ai"
    sarvam_stt_model: str = "saaras:v3"
    sarvam_stt_mode: str = "codemix"  # keeps Hinglish as Hinglish instead of translating it away
    sarvam_stt_language: str | None = None
    whisper_model: str = "small"
    whisper_device: str = "cpu"

    # Text-to-speech
    sarvam_tts_model: str = "bulbul:v3"
    sarvam_tts_speaker: str = "shubh"
    sarvam_tts_language: str = "en-IN"

    # LLMs
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_feedback_model: str = "gemini-3.5-flash-lite"
    # Used only when no Sarvam key is set: the whole app then runs on one Gemini key.
    gemini_stt_model: str = "gemini-3.5-flash-lite"
    gemini_tts_model: str = "gemini-3.1-flash-tts-preview"
    gemini_tts_voice: str = "Kore"
    gemini_tts_enabled: bool = False  # free-tier quota is tiny; default to browser speech without Sarvam
    gemini_thinking_level: str | None = "minimal"  # empty to let the model decide
    llm_timeout_s: float = 10.0
    stt_timeout_s: float = 8.0
    tts_timeout_s: float = 8.0

    # Confidence router: small fine-tuned model first, frontier model only when needed
    local_slm_url: str | None = None  # OpenAI-compatible base URL, e.g. http://localhost:8001/v1 (vLLM)
    local_slm_model: str = "bolsathi-qwen2.5-1.5b-gec"
    router_confidence_threshold: float = 0.80
    router_local_timeout_s: float = 1.5
    # USD per 1M tokens. Update from the providers' current price pages before quoting cost numbers.
    frontier_cost_in_per_m: float = 0.30
    frontier_cost_out_per_m: float = 2.50
    local_cost_per_m: float = 0.02

    # Pronunciation scoring (needs the [pronunciation] extra)
    pronunciation_enabled: bool = False
    pronunciation_model: str = "facebook/wav2vec2-lv-60-espeak-cv-ft"

    # Capacity
    max_sessions: int = 200
    max_audio_chunk_bytes: int = 64_000
    history_turns: int = 12
    shutdown_drain_s: float = 10.0

    # Abuse / quota protection (per client IP)
    max_sessions_per_ip: int = 3
    turns_per_ip_per_minute: int = 20
    turns_per_ip_per_day: int = 400
    api_requests_per_ip_per_minute: int = 60
    max_text_input_chars: int = 400

    # Simulated provider latencies (fake mode only)
    fake_stt_ms: int = 150
    fake_llm_ttft_ms: int = 250
    fake_llm_token_ms: int = 12
    fake_tts_ms: int = 120
    fake_feedback_ms: int = 300


    @field_validator("database_url")
    @classmethod
    def _async_driver(cls, v: str) -> str:
        """Accept the plain URLs hosting providers hand out (postgres://...) and select the async driver."""
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+asyncpg://" + v[len(prefix):]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
