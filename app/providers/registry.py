"""Builds the provider graph from settings. The only place that knows which vendor is behind what."""

import logging
from dataclasses import dataclass, field

import httpx

from app.config import Settings
from app.metrics import Metrics
from app.providers.base import ChatLLM, PhonemeRecognizer, STTProvider, ToolCallingLLM, TTSProvider
from app.providers.fakes import BrowserTTS, FakeChatLLM, FakeFeedbackModel, FakeSTT, FakeToolLLM, FakeTTS
from app.tutor.router import ConfidenceRouter, Pricing

log = logging.getLogger(__name__)


@dataclass
class Providers:
    stt: STTProvider
    chat: ChatLLM
    router: ConfidenceRouter
    tts: TTSProvider
    planner: ToolCallingLLM
    phonemes: PhonemeRecognizer | None = None
    http: httpx.AsyncClient | None = None
    info: dict = field(default_factory=dict)

    async def aclose(self) -> None:
        if self.http:
            await self.http.aclose()


def _secret(value) -> str | None:
    return value.get_secret_value() if value else None


def build_providers(settings: Settings, metrics: Metrics) -> Providers:
    pricing = Pricing(settings.frontier_cost_in_per_m, settings.frontier_cost_out_per_m, settings.local_cost_per_m)
    phonemes = _build_phonemes(settings)

    if settings.provider_mode == "fake":
        primary = FakeFeedbackModel(name="fake-local-slm", latency_ms=settings.fake_feedback_ms // 3,
                                    input_tokens=180, output_tokens=110)
        fallback = FakeFeedbackModel(name="fake-frontier", latency_ms=settings.fake_feedback_ms, confidence=1.0)
        router = ConfidenceRouter(fallback=fallback, primary=primary, threshold=settings.router_confidence_threshold,
                                  primary_timeout_s=settings.router_local_timeout_s, pricing=pricing, metrics=metrics)
        return Providers(
            stt=FakeSTT(settings.fake_stt_ms),
            chat=FakeChatLLM(settings.fake_llm_ttft_ms, settings.fake_llm_token_ms),
            router=router,
            tts=FakeTTS(settings.fake_tts_ms),
            planner=FakeToolLLM(),
            phonemes=phonemes,
            info={"mode": "fake"},
        )

    from app.providers.gemini import GeminiChat, GeminiFeedback, GeminiSTT, GeminiToolLLM, GeminiTTS
    from app.providers.local_slm import LocalSLMFeedback
    from app.providers.sarvam import SarvamSTT, SarvamTTS

    gemini_key, sarvam_key = _secret(settings.gemini_api_key), _secret(settings.sarvam_api_key)
    if not gemini_key:
        raise RuntimeError("provider_mode=real needs BOLSATHI_GEMINI_API_KEY (see .env.example)")

    http = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
                             http2=False)
    think = settings.gemini_thinking_level or None
    g = dict(api_key=gemini_key, base_url=settings.gemini_base_url, client=http, timeout_s=settings.llm_timeout_s,
             thinking_level=think)
    s = dict(api_key=sarvam_key, base_url=settings.sarvam_base_url, client=http)
    gs = dict(api_key=gemini_key, base_url=settings.gemini_base_url, client=http)

    tts: TTSProvider
    if settings.stt_provider == "whisper":
        from app.providers.whisper_local import WhisperSTT
        stt: STTProvider = WhisperSTT(settings.whisper_model, settings.whisper_device)
    elif sarvam_key:
        stt = SarvamSTT(**s, timeout_s=settings.stt_timeout_s, model=settings.sarvam_stt_model,
                        mode=settings.sarvam_stt_mode, language_code=settings.sarvam_stt_language)
    else:
        log.warning("no Sarvam key: using Gemini for speech-to-text and text-to-speech")
        stt = GeminiSTT(model=settings.gemini_stt_model, timeout_s=settings.stt_timeout_s, thinking_level=think, **gs)
    if sarvam_key:
        tts = SarvamTTS(**s, timeout_s=settings.tts_timeout_s, model=settings.sarvam_tts_model,
                        speaker=settings.sarvam_tts_speaker, language_code=settings.sarvam_tts_language)
    elif settings.gemini_tts_enabled:
        tts = GeminiTTS(model=settings.gemini_tts_model, timeout_s=settings.tts_timeout_s,
                        voice=settings.gemini_tts_voice, **gs)
    else:
        tts = BrowserTTS()

    primary = (LocalSLMFeedback(settings.local_slm_url, settings.local_slm_model, http, settings.router_local_timeout_s)
               if settings.local_slm_url else None)
    router = ConfidenceRouter(
        fallback=GeminiFeedback(model=settings.gemini_feedback_model, **g),
        primary=primary, threshold=settings.router_confidence_threshold,
        primary_timeout_s=settings.router_local_timeout_s, pricing=pricing, metrics=metrics,
    )
    return Providers(
        stt=stt,
        chat=GeminiChat(model=settings.gemini_chat_model, **g),
        router=router,
        tts=tts,
        planner=GeminiToolLLM(model=settings.gemini_chat_model, **g),
        phonemes=phonemes,
        http=http,
        info={"mode": "real", "stt": stt.name, "tts": tts.name, "local_slm": bool(primary)},
    )


def _build_phonemes(settings: Settings) -> PhonemeRecognizer | None:
    if not settings.pronunciation_enabled:
        return None
    try:
        from app.pronunciation.model import Wav2Vec2PhonemeRecognizer
        return Wav2Vec2PhonemeRecognizer(settings.pronunciation_model)
    except ImportError:
        log.warning("pronunciation_enabled but torch/transformers are missing: pip install '.[pronunciation]'")
        return None
