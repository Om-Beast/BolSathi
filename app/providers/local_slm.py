"""Local fine-tuned small model (e.g. LoRA Qwen2.5-1.5B) served by vLLM's OpenAI-compatible API.

Output is constrained to the Feedback JSON schema (guided decoding), and confidence comes from token
log-probabilities so the router can decide whether to trust it.
"""

import math
import re

import httpx

from app.providers.base import ProviderError
from app.tutor.prompts import FEEDBACK_SYSTEM_PROMPT, feedback_user_prompt
from app.tutor.schemas import Feedback, ModelAnalysis, Usage

_STRUCTURAL = re.compile(r'^[\s{}\[\]",:]*$')


def confidence_from_logprobs(token_logprobs: list[tuple[str, float]]) -> float:
    """Geometric-mean probability of the content tokens.

    JSON punctuation is near-deterministic under guided decoding and would inflate the score, so it is
    skipped. The raw number is not calibrated; the router threshold is tuned on a labelled set.
    """
    vals = [lp for tok, lp in token_logprobs if not _STRUCTURAL.match(tok)]
    if not vals:
        return 0.0
    return float(math.exp(sum(vals) / len(vals)))


class LocalSLMFeedback:
    def __init__(self, base_url: str, model: str, client: httpx.AsyncClient, timeout_s: float = 2.0) -> None:
        self.name = f"local:{model}"
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._client = client
        self._timeout = timeout_s

    async def analyze(self, utterance: str, level: str) -> ModelAnalysis:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": FEEDBACK_SYSTEM_PROMPT},
                {"role": "user", "content": feedback_user_prompt(utterance, level)},
            ],
            "temperature": 0.0,
            "max_tokens": 400,
            "logprobs": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "feedback", "schema": Feedback.model_json_schema()},
            },
        }
        try:
            resp = await self._client.post(self._url, json=body, timeout=self._timeout)
        except httpx.HTTPError as e:
            raise ProviderError(f"local slm transport error: {e}") from e
        if resp.status_code >= 400:
            raise ProviderError(f"local slm HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        if not content.strip():
            raise ValueError("local slm returned empty content")
        feedback = Feedback.model_validate_json(content)  # ValidationError -> router escalates
        lp = [(t.get("token", ""), t.get("logprob", 0.0)) for t in (choice.get("logprobs") or {}).get("content") or []]
        usage_raw = data.get("usage", {})
        return ModelAnalysis(
            feedback=feedback,
            confidence=confidence_from_logprobs(lp) if lp else 0.0,
            model=self.name,
            usage=Usage(input_tokens=usage_raw.get("prompt_tokens", 0),
                        output_tokens=usage_raw.get("completion_tokens", 0)),
        )
