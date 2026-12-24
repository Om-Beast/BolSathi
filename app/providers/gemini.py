"""Gemini adapters over the public REST API (no SDK, so request/response handling is explicit and testable).

- GeminiChat: streamed conversational reply (SSE), so TTS can start on the first sentence.
- GeminiFeedback: structured JSON feedback constrained by responseSchema, validated again with Pydantic.
- GeminiToolLLM: function calling for the planner agent.
"""

import json
import logging
from collections.abc import AsyncIterator

import httpx

from app.providers.base import AgentMessage, AgentStep, ChatTurn, ProviderError, ToolCall, ToolSpec
from app.tutor.prompts import FEEDBACK_SYSTEM_PROMPT, feedback_user_prompt
from app.tutor.schemas import GEMINI_FEEDBACK_SCHEMA, Feedback, ModelAnalysis, Usage

log = logging.getLogger(__name__)


class _GeminiBase:
    def __init__(self, api_key: str, model: str, base_url: str, client: httpx.AsyncClient, timeout_s: float) -> None:
        self.model = model
        self._url = f"{base_url.rstrip('/')}/models/{model}"
        self._headers = {"x-goog-api-key": api_key, "content-type": "application/json"}
        self._client = client
        self._timeout = timeout_s

    async def _post(self, method: str, body: dict) -> dict:
        try:
            resp = await self._client.post(f"{self._url}:{method}", headers=self._headers, json=body,
                                           timeout=self._timeout)
        except httpx.HTTPError as e:
            raise ProviderError(f"gemini {method} transport error: {e}") from e
        if resp.status_code >= 400:
            raise ProviderError(f"gemini {method} HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()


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
        try:
            async with self._client.stream(
                "POST", f"{self._url}:streamGenerateContent", params={"alt": "sse"},
                headers=self._headers, json=body, timeout=self._timeout,
            ) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode(errors="replace")[:300]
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
