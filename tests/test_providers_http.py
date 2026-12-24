"""Real adapters tested against recorded/handwritten payloads with httpx.MockTransport (no network)."""

import base64
import json
import math

import httpx
import pytest

from app.audio import pcm_to_wav
from app.providers.base import AgentMessage, ChatTurn, ProviderError, ToolCall, ToolSpec
from app.providers.gemini import GeminiChat, GeminiFeedback, GeminiToolLLM
from app.providers.local_slm import LocalSLMFeedback, confidence_from_logprobs
from app.providers.sarvam import SarvamSTT, SarvamTTS
from tests.conftest import speech

FEEDBACK_JSON = json.dumps({
    "is_correct": False,
    "corrections": [{"original": "I am agree", "corrected": "I agree", "category": "vocabulary",
                     "explanation_hi": "Agree khud verb hai."}],
    "hindi_to_english": [],
    "better_phrasing": "I agree with you.",
    "cefr_estimate": "A2",
})


def client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_gemini_chat_parses_sse_stream():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith("/models/gemini-x:streamGenerateContent")
        assert req.url.params["alt"] == "sse" and req.headers["x-goog-api-key"] == "k"
        body = json.loads(req.content)
        assert body["contents"][-1] == {"role": "user", "parts": [{"text": "hello"}]}
        assert body["contents"][0]["role"] == "model"
        events = [{"candidates": [{"content": {"parts": [{"text": t}]}}]} for t in ["Hi ", "there!"]]
        sse = "".join(f"data: {json.dumps(e)}\r\n\r\n" for e in events)
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    chat = GeminiChat(api_key="k", model="gemini-x", base_url="https://g/v1beta", client=client(handler), timeout_s=5)
    out = [t async for t in chat.stream_reply("sys", [ChatTurn("assistant", "Hey"), ChatTurn("user", "hello")])]
    assert "".join(out) == "Hi there!"


async def test_gemini_feedback_uses_schema_and_reports_usage():
    def handler(req):
        body = json.loads(req.content)
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        assert body["generationConfig"]["responseSchema"]["type"] == "OBJECT"
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": FEEDBACK_JSON}]}}],
            "usageMetadata": {"promptTokenCount": 210, "candidatesTokenCount": 90},
        })

    fb = GeminiFeedback(api_key="k", model="m", base_url="https://g", client=client(handler), timeout_s=5)
    res = await fb.analyze("I am agree", "A2")
    assert res.feedback.corrections[0].corrected == "I agree"
    assert res.usage.input_tokens == 210 and res.confidence == 1.0


async def test_gemini_errors_become_provider_errors():
    fb = GeminiFeedback(api_key="k", model="m", base_url="https://g",
                        client=client(lambda r: httpx.Response(503, text="overloaded")), timeout_s=5)
    with pytest.raises(ProviderError):
        await fb.analyze("x", "B1")


async def test_gemini_tool_calling_roundtrip_format():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "make_drill", "args": {"category": "tense"}}}]}}]})

    llm = GeminiToolLLM(api_key="k", model="m", base_url="https://g", client=client(handler), timeout_s=5)
    msgs = [AgentMessage("user", "plan"),
            AgentMessage("assistant", tool_calls=[ToolCall("get_weak_areas", {"top_k": 2})]),
            AgentMessage("tool", tool_name="get_weak_areas", tool_result={"areas": []})]
    step = await llm.step("sys", msgs, [ToolSpec("make_drill", "d", {"type": "object", "properties": {}})])
    assert step.tool_calls[0].name == "make_drill" and step.text is None
    contents = seen["body"]["contents"]
    assert contents[1]["parts"][0]["functionCall"]["name"] == "get_weak_areas"
    assert contents[2]["parts"][0]["functionResponse"]["response"] == {"areas": []}
    assert seen["body"]["tools"][0]["functionDeclarations"][0]["name"] == "make_drill"


async def test_sarvam_stt_sends_wav_multipart_and_retries_once():
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(429, text="slow down")
        assert req.headers["api-subscription-key"] == "s"
        body = req.content
        assert b'name="model"' in body and b"saaras:v3" in body and b"codemix" in body
        assert b"RIFF" in body  # a real WAV container, not raw PCM
        return httpx.Response(200, json={"transcript": "mujhe coffee chahiye", "language_code": "hi-IN"})

    stt = SarvamSTT(api_key="s", base_url="https://api.sarvam.ai", client=client(handler), timeout_s=5)
    t = await stt.transcribe(speech(300), 16_000)
    assert t.text == "mujhe coffee chahiye" and t.language == "hi-IN" and len(calls) == 2


async def test_sarvam_tts_decodes_base64_wav_to_pcm():
    pcm_in = speech(200)
    wav_b64 = base64.b64encode(pcm_to_wav(pcm_in, 16_000)).decode()

    def handler(req):
        body = json.loads(req.content)
        assert body["model"] == "bulbul:v3" and body["speaker"] == "shubh"
        assert body["speech_sample_rate"] == 16_000 and body["target_language_code"] == "en-IN"
        return httpx.Response(200, json={"request_id": "r", "audios": [wav_b64]})

    tts = SarvamTTS(api_key="s", base_url="https://api.sarvam.ai", client=client(handler), timeout_s=5)
    assert await tts.synthesize("Hello!", 16_000) == pcm_in


async def test_local_slm_confidence_and_validation():
    def handler(req):
        body = json.loads(req.content)
        assert body["logprobs"] is True and body["response_format"]["type"] == "json_schema"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": FEEDBACK_JSON}, "logprobs": {"content": [
                {"token": '{"', "logprob": 0.0}, {"token": "I agree", "logprob": math.log(0.9)},
                {"token": '",', "logprob": 0.0}, {"token": "vocabulary", "logprob": math.log(0.8)},
            ]}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 80},
        })

    slm = LocalSLMFeedback("http://vllm/v1", "qwen", client(handler))
    res = await slm.analyze("I am agree", "A2")
    assert abs(res.confidence - math.sqrt(0.9 * 0.8)) < 1e-6  # punctuation tokens ignored
    assert res.usage.output_tokens == 80


async def test_local_slm_invalid_json_raises_for_router():
    bad = lambda r: httpx.Response(200, json={"choices": [{"message": {"content": '{"is_correct": "maybe"}'}}]})  # noqa: E731
    with pytest.raises(ValueError):  # pydantic ValidationError is a ValueError
        await LocalSLMFeedback("http://vllm/v1", "qwen", client(bad)).analyze("x", "B1")


def test_confidence_from_logprobs_edge_cases():
    assert confidence_from_logprobs([]) == 0.0
    assert confidence_from_logprobs([("{", -5.0)]) == 0.0


async def test_gemini_stt_sends_inline_wav():
    def handler(req):
        body = json.loads(req.content)
        parts = body["contents"][0]["parts"]
        assert parts[1]["inlineData"]["mimeType"] == "audio/wav"
        assert base64.b64decode(parts[1]["inlineData"]["data"])[:4] == b"RIFF"
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "I go market, phir"}]}}]})

    from app.providers.gemini import GeminiSTT
    stt = GeminiSTT(api_key="k", model="m", base_url="https://g", client=client(handler), timeout_s=5)
    assert (await stt.transcribe(speech(300), 16_000)).text == "I go market, phir"


async def test_gemini_tts_resamples_24k_to_16k():
    import numpy as np

    from app.audio import float_to_pcm16
    from app.providers.gemini import GeminiTTS

    pcm24 = float_to_pcm16(np.zeros(24_000, dtype=np.float32))  # 1 s at 24 kHz

    def handler(req):
        body = json.loads(req.content)
        assert body["generationConfig"]["responseModalities"] == ["AUDIO"]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [
            {"inlineData": {"mimeType": "audio/L16;rate=24000", "data": base64.b64encode(pcm24).decode()}}]}}]})

    tts = GeminiTTS(api_key="k", model="m", base_url="https://g", client=client(handler), timeout_s=5)
    assert len(await tts.synthesize("Hello", 16_000)) == 16_000 * 2


def test_real_mode_with_only_gemini_key_builds_gemini_speech():
    from app.config import Settings
    from app.metrics import Metrics
    from app.providers.registry import build_providers

    p = build_providers(Settings(provider_mode="real", gemini_api_key="k", sarvam_api_key=None), Metrics())
    assert p.stt.name == "gemini-stt" and p.tts.name == "browser-tts"


async def test_gemini_drops_thinking_config_if_model_rejects_it():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append("thinkingConfig" in body["generationConfig"])
        if body["generationConfig"].get("thinkingConfig"):
            return httpx.Response(400, text='{"error": "Unknown name thinkingLevel"}')
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": FEEDBACK_JSON}]}}]})

    fb = GeminiFeedback(api_key="k", model="m", base_url="https://g", client=client(handler), timeout_s=5,
                        thinking_level="minimal")
    assert (await fb.analyze("I am agree", "B1")).feedback.corrections
    assert seen == [True, False] and fb.thinking_level is None
