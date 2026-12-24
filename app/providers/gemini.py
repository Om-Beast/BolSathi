"""Gemini adapters over the public REST API (no SDK, so request/response handling is explicit and testable).

- GeminiChat: streamed conversational reply (SSE), so TTS can start on the first sentence.
- GeminiFeedback: structured JSON feedback constrained by responseSchema, validated again with Pydantic.
- GeminiToolLLM: function calling for the planner agent.
"""

import json
import logging
from collections.abc import AsyncIterator

import httpx

from app.providers.base import (
    AgentMessage,
    AgentStep,
    ChatTurn,
    ProviderError,
    ToolCall,
    ToolSpec,
    Transcript,
)
from app.tutor.prompts import FEEDBACK_SYSTEM_PROMPT, feedback_user_prompt
from app.tutor.schemas import GEMINI_FEEDBACK_SCHEMA, Feedback, ModelAnalysis, Usage

log = logging.getLogger(__name__)


class _GeminiBase:
    def __init__(self, api_key: str, model: str, base_url: str, client: httpx.AsyncClient, timeout_s: float,
                 thinking_level: str | None = None) -> None:
        self.model = model
        # Voice turns cannot wait for long reasoning; "minimal" keeps first-token latency low.
        self.thinking_level = thinking_level
        self._url = f"{base_url.rstrip('/')}/models/{model}"
        self._headers = {"x-goog-api-key": api_key, "content-type": "application/json"}
        self._client = client
        self._timeout = timeout_s

    def _with_thinking(self, body: dict) -> dict:
        if self.thinking_level:
            body.setdefault("generationConfig", {})["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        return body

    def _thinking_rejected(self, status: int, text: str) -> bool:
        if status == 400 and self.thinking_level and "thinking" in text.lower():
            log.warning("model %s rejected thinkingLevel=%s; sending without it", self.model, self.thinking_level)
            self.thinking_level = None
            return True
        return False

    async def _post(self, method: str, body: dict) -> dict:
        body = self._with_thinking(body)
        try:
            resp = await self._client.post(f"{self._url}:{method}", headers=self._headers, json=body,
                                           timeout=self._timeout)
        except httpx.HTTPError as e:
            raise ProviderError(f"gemini {method} transport error: {e}") from e
        if resp.status_code >= 400:
            if self._thinking_rejected(resp.status_code, resp.text):
                body["generationConfig"].pop("thinkingConfig", None)
                return await self._post(method, body)
            raise ProviderError(f"gemini {method} HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()


class _ThinkingRejected(Exception):
    pass


def _text_of(candidate: dict) -> str:
    parts = candidate.get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts)


class GeminiChat(_GeminiBase):
    name = "gemini-chat"

    async def stream_reply(self, system: str, history: list[ChatTurn]) -> AsyncIterator[str]:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [
                {"role": "user" if t.role == "user" else "model", "parts": [{"text": t.text}]} for t in history
            ],
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 120},
        }
        for attempt in range(2):
            try:
                async for text in self._stream(self._with_thinking(body)):
                    yield text
                return
            except _ThinkingRejected:
                body["generationConfig"].pop("thinkingConfig", None)
                if attempt:
                    raise ProviderError("gemini stream rejected request") from None

    async def _stream(self, body: dict) -> AsyncIterator[str]:
        try:
            async with self._client.stream(
                "POST", f"{self._url}:streamGenerateContent", params={"alt": "sse"},
                headers=self._headers, json=body, timeout=self._timeout,
            ) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode(errors="replace")[:300]
                    if self._thinking_rejected(resp.status_code, detail):
                        raise _ThinkingRejected()
                    raise ProviderError(f"gemini stream HTTP {resp.status_code}: {detail}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload:
                        continue
                    chunk = json.loads(payload)
                    for cand in chunk.get("candidates", [])[:1]:
                        text = _text_of(cand)
                        if text:
                            yield text
        except httpx.HTTPError as e:
            raise ProviderError(f"gemini stream transport error: {e}") from e


class GeminiFeedback(_GeminiBase):
    name = "gemini-feedback"

    async def analyze(self, utterance: str, level: str) -> ModelAnalysis:
        body = {
            "systemInstruction": {"parts": [{"text": FEEDBACK_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": feedback_user_prompt(utterance, level)}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_FEEDBACK_SCHEMA,
            },
        }
        data = await self._post("generateContent", body)
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(f"gemini returned no candidates: {json.dumps(data)[:300]}")
        feedback = Feedback.model_validate_json(_text_of(candidates[0]))
        meta = data.get("usageMetadata", {})
        usage = Usage(input_tokens=meta.get("promptTokenCount", 0), output_tokens=meta.get("candidatesTokenCount", 0))
        # The frontier model is the last line of the router: its answer is accepted as final.
        return ModelAnalysis(feedback=feedback, confidence=1.0, model=f"{self.model}", usage=usage)


class GeminiToolLLM(_GeminiBase):
    name = "gemini-tools"

    @staticmethod
    def _to_contents(messages: list[AgentMessage]) -> list[dict]:
        contents: list[dict] = []
        for m in messages:
            if m.role == "user":
                contents.append({"role": "user", "parts": [{"text": m.text or ""}]})
            elif m.role == "assistant":
                parts: list[dict] = [{"text": m.text}] if m.text else []
                parts += [{"functionCall": {"name": c.name, "args": c.args}} for c in m.tool_calls]
                contents.append({"role": "model", "parts": parts})
            else:
                contents.append({"role": "user", "parts": [
                    {"functionResponse": {"name": m.tool_name, "response": m.tool_result or {}}}
                ]})
        return contents

    async def step(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentStep:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": self._to_contents(messages),
            "tools": [{"functionDeclarations": [
                {"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools
            ]}],
            "generationConfig": {"temperature": 0.2},
        }
        data = await self._post("generateContent", body)
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError("gemini planner returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        calls = [
            ToolCall(name=p["functionCall"]["name"], args=p["functionCall"].get("args", {}) or {}, id=str(i))
            for i, p in enumerate(parts) if "functionCall" in p
        ]
        text = "".join(p.get("text", "") for p in parts) or None
        return AgentStep(text=None if calls else text, tool_calls=calls)


class GeminiSTT(_GeminiBase):
    """Speech-to-text through Gemini audio understanding (used when no Sarvam key is configured)."""

    name = "gemini-stt"
    PROMPT = ("Transcribe this audio exactly as spoken. The speaker is an Indian learner practising English and "
              "may mix in Hindi: write Hindi words in Roman script as heard (e.g. 'matlab', 'pata nahi'). "
              "Do not correct grammar, do not translate, do not add anything. Return only the transcript; "
              "return an empty string if there is no speech.")

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript:
        import base64

        from app.audio import pcm_to_wav

        body = {
            "contents": [{"role": "user", "parts": [
                {"text": self.PROMPT},
                {"inlineData": {"mimeType": "audio/wav",
                                "data": base64.b64encode(pcm_to_wav(pcm, sample_rate)).decode()}},
            ]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 300},
        }
        data = await self._post("generateContent", body)
        candidates = data.get("candidates") or []
        text = _text_of(candidates[0]).strip() if candidates else ""
        return Transcript(text=text.strip('"'), provider=f"gemini:{self.model}")


class GeminiTTS(_GeminiBase):
    """Text-to-speech with a Gemini TTS model; returns PCM16 at the requested rate."""

    name = "gemini-tts"
    SOURCE_RATE = 24_000  # Gemini TTS returns 24 kHz 16-bit mono PCM

    def __init__(self, *args, voice: str = "Kore", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.voice = voice

    async def synthesize(self, text: str, sample_rate: int) -> bytes:
        import base64

        from app.audio import float_to_pcm16, pcm16_to_float, resample

        body = {
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.voice}}},
            },
        }
        saved, self.thinking_level = self.thinking_level, None
        try:
            data = await self._post("generateContent", body)
        finally:
            self.thinking_level = saved
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        audio = next((p["inlineData"]["data"] for p in parts if "inlineData" in p), None)
        if not audio:
            raise ProviderError("gemini tts returned no audio")
        pcm = base64.b64decode(audio)
        return float_to_pcm16(resample(pcm16_to_float(pcm), self.SOURCE_RATE, sample_rate))
