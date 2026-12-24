"""Deterministic, latency-simulating providers.

They let the full product (VAD, barge-in, routing, agent, UI) run with no keys and no network, make
CI fast and repeatable, and drive the load test that measures orchestration overhead.
"""

import asyncio
import hashlib
import json
import math
from collections import deque
from collections.abc import AsyncIterator

import numpy as np

from app.audio import float_to_pcm16
from app.providers.base import (
    AgentMessage,
    AgentStep,
    ChatTurn,
    ToolCall,
    ToolSpec,
    Transcript,
)
from app.tutor.heuristic import HeuristicFeedbackModel
from app.tutor.schemas import ModelAnalysis, Usage

DEFAULT_SCRIPT = [
    "Yesterday I go to the market with my friend.",
    "I am agree with you, but matlab it is difficult.",
    "She work in a office near my house.",
    "I am living in Bengaluru since two years.",
    "I didn't went to college today because I was sick.",
    "We should discuss about the project tomorrow.",
]

_REPLIES = [
    "Oh nice, that sounds like a fun day. What did you buy there?",
    "I see what you mean. Why do you think it feels difficult?",
    "That is close to home, which is great. What does she do at the office?",
    "Two years is a good time to know a city. What do you like most about living here?",
    "I'm sorry you were sick. Are you feeling better now?",
    "Good idea, planning helps a lot. Which part of the project worries you the most?",
]


class FakeSTT:
    name = "fake-stt"

    def __init__(self, latency_ms: int = 150, script: list[str] | None = None) -> None:
        self.latency_ms = latency_ms
        self._script = list(script or DEFAULT_SCRIPT)
        self._i = 0
        self.queue: deque[str] = deque()  # tests push exact transcripts here

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript:
        await asyncio.sleep(self.latency_ms / 1000)
        if self.queue:
            text = self.queue.popleft()
        else:
            text = self._script[self._i % len(self._script)]
            self._i += 1
        return Transcript(text=text, language="en-IN", confidence=0.95, provider=self.name)


class FakeChatLLM:
    name = "fake-chat"

    def __init__(self, ttft_ms: int = 250, token_ms: int = 12) -> None:
        self.ttft_ms = ttft_ms
        self.token_ms = token_ms

    async def stream_reply(self, system: str, history: list[ChatTurn]) -> AsyncIterator[str]:
        last = next((t.text for t in reversed(history) if t.role == "user"), "")
        if last in DEFAULT_SCRIPT:
            reply = _REPLIES[DEFAULT_SCRIPT.index(last)]
        else:
            idx = int(hashlib.sha1(last.encode()).hexdigest(), 16) % len(_REPLIES)
            reply = _REPLIES[idx]
        await asyncio.sleep(self.ttft_ms / 1000)
        words = reply.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(self.token_ms / 1000)


class FakeTTS:
    name = "fake-tts"

    def __init__(self, latency_ms: int = 120, ms_per_char: float = 55.0) -> None:
        self.latency_ms = latency_ms
        self.ms_per_char = ms_per_char

    async def synthesize(self, text: str, sample_rate: int) -> bytes:
        await asyncio.sleep(self.latency_ms / 1000)
        seconds = max(0.3, len(text) * self.ms_per_char / 1000)
        t = np.arange(int(seconds * sample_rate)) / sample_rate
        fade = np.minimum(1.0, np.minimum(t, seconds - t) * 20)  # avoid clicks
        tone = 0.05 * np.sin(2 * math.pi * 220 * t) * fade
        return float_to_pcm16(tone)


class BrowserTTS:
    """No server-side synthesis: the client speaks the text (Web Speech API).

    Zero latency and no quota, at the cost of device-dependent voice quality. Used when no server TTS
    key is configured, and as the automatic fallback when a server TTS call fails mid-conversation.
    """

    name = "browser-tts"

    async def synthesize(self, text: str, sample_rate: int) -> bytes:
        return b""


class FakeFeedbackModel:
    """Wraps the heuristic rules with a configurable latency/confidence/failure for router tests."""

    def __init__(self, name: str = "fake-feedback", latency_ms: int = 300, confidence: float | None = None,
                 fail: Exception | None = None, input_tokens: int = 180, output_tokens: int = 120) -> None:
        self.name = name
        self.latency_ms = latency_ms
        self.confidence = confidence
        self.fail = fail
        self.usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
        self._rules = HeuristicFeedbackModel()
        self.calls = 0

    async def analyze(self, utterance: str, level: str) -> ModelAnalysis:
        self.calls += 1
        await asyncio.sleep(self.latency_ms / 1000)
        if self.fail:
            raise self.fail
        base = self._rules.analyze_sync(utterance)
        return ModelAnalysis(
            feedback=base.feedback,
            confidence=self.confidence if self.confidence is not None else base.confidence,
            model=self.name,
            usage=self.usage,
        )


class FakeToolLLM:
    """Scripted planner: weak areas -> drills for the top area -> final JSON plan."""

    name = "fake-planner"

    async def step(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentStep:
        tool_results = [m for m in messages if m.role == "tool"]
        if not tool_results:
            return AgentStep(tool_calls=[ToolCall(name="get_weak_areas", args={"top_k": 2}, id="c1")])
        weak = next((m.tool_result for m in tool_results if m.tool_name == "get_weak_areas"), None) or {}
        areas = [a["category"] for a in weak.get("areas", [])]
        if len(tool_results) == 1:
            category = areas[0] if areas else "tense"
            return AgentStep(tool_calls=[ToolCall(name="make_drill", args={"category": category, "count": 3}, id="c2")])
        drills = next((m.tool_result for m in tool_results if m.tool_name == "make_drill"), None) or {}
        focus = areas or [drills.get("category", "tense")]
        plan = {
            "goal": f"Practice {focus[0].replace('_', ' ')} while talking about your day",
            "focus_categories": focus,
            "drills": drills.get("drills", []),
            "opening_line": "Hi! Let's talk about your day. What did you do yesterday evening?",
        }
        return AgentStep(text=json.dumps(plan))
