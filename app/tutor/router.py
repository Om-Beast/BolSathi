"""Confidence-based routing between a cheap local model and a frontier API.

At 10M users, feedback runs on every utterance, so cost per 1k utterances matters more than for
almost any other call. The local fine-tuned SLM handles the easy majority; we escalate only when it is
slow, malformed or unsure. The threshold is chosen with evals/router_eval.py, not by guessing.
"""

import asyncio
import logging
import time
from dataclasses import dataclass

from pydantic import ValidationError

from app.metrics import Metrics
from app.providers.base import FeedbackModel
from app.tutor.schemas import ModelAnalysis, Usage

log = logging.getLogger(__name__)


@dataclass
class Pricing:
    frontier_in_per_m: float
    frontier_out_per_m: float
    local_per_m: float

    def cost(self, usage: Usage, local: bool) -> float:
        if local:
            return (usage.input_tokens + usage.output_tokens) * self.local_per_m / 1e6
        return (usage.input_tokens * self.frontier_in_per_m + usage.output_tokens * self.frontier_out_per_m) / 1e6


@dataclass
class RoutedAnalysis:
    analysis: ModelAnalysis
    escalated: bool
    reason: str
    latency_ms: float
    cost_usd: float

    def to_event(self) -> dict:
        return {
            "model": self.analysis.model,
            "confidence": round(self.analysis.confidence, 3),
            "escalated": self.escalated,
            "route_reason": self.reason,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": round(self.cost_usd, 7),
        }


class ConfidenceRouter:
    def __init__(
        self,
        fallback: FeedbackModel,
        primary: FeedbackModel | None = None,
        threshold: float = 0.8,
        primary_timeout_s: float = 1.5,
        pricing: Pricing | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.threshold = threshold
        self.primary_timeout_s = primary_timeout_s
        self.pricing = pricing or Pricing(0.0, 0.0, 0.0)
        self.metrics = metrics or Metrics()

    async def analyze(self, utterance: str, level: str) -> RoutedAnalysis:
        start = time.perf_counter()
        primary_cost = 0.0
        if self.primary is None:
            reason = "no_primary"
        else:
            try:
                result = await asyncio.wait_for(self.primary.analyze(utterance, level), self.primary_timeout_s)
            except TimeoutError:
                reason = "primary_timeout"
            except (ValidationError, ValueError):
                reason = "primary_invalid_output"
            except Exception:  # noqa: BLE001 - any primary failure is routed around, never surfaced
                log.exception("primary feedback model failed")
                reason = "primary_error"
            else:
                primary_cost = self.pricing.cost(result.usage, local=True)
                if result.confidence >= self.threshold:
                    return self._done(result, False, "primary_confident", start, primary_cost)
                reason = "primary_low_confidence"

        result = await self.fallback.analyze(utterance, level)
        cost = primary_cost + self.pricing.cost(result.usage, local=False)
        return self._done(result, self.primary is not None, reason, start, cost)

    def _done(self, result: ModelAnalysis, escalated: bool, reason: str, start: float, cost: float) -> RoutedAnalysis:
        latency = (time.perf_counter() - start) * 1000
        self.metrics.observe("feedback_ms", latency)
        self.metrics.inc(f"router.{reason}")
        if escalated:
            self.metrics.inc("router.escalated")
        return RoutedAnalysis(result, escalated, reason, latency, cost)
