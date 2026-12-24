"""Provider contracts. The voice pipeline only depends on these, never on a vendor SDK."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from app.tutor.schemas import ModelAnalysis


class ProviderError(RuntimeError):
    """A provider failed in a way the caller may retry or route around."""


@dataclass
class Transcript:
    text: str
    language: str | None = None
    confidence: float | None = None
    provider: str = ""


@dataclass
class ChatTurn:
    role: Literal["user", "assistant"]
    text: str


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str = ""


@dataclass
class AgentMessage:
    role: Literal["user", "assistant", "tool"]
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str | None = None
    tool_result: dict[str, Any] | None = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the arguments


@dataclass
class AgentStep:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@runtime_checkable
class STTProvider(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript: ...


@runtime_checkable
class ChatLLM(Protocol):
    name: str

    def stream_reply(self, system: str, history: list[ChatTurn]) -> AsyncIterator[str]: ...


@runtime_checkable
class FeedbackModel(Protocol):
    name: str

    async def analyze(self, utterance: str, level: str) -> ModelAnalysis: ...


@runtime_checkable
class TTSProvider(Protocol):
    name: str

    async def synthesize(self, text: str, sample_rate: int) -> bytes:
        """Return mono PCM16 at sample_rate."""
        ...


@runtime_checkable
class ToolCallingLLM(Protocol):
    name: str

    async def step(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentStep: ...


@runtime_checkable
class PhonemeRecognizer(Protocol):
    name: str

    async def recognize(self, pcm: bytes, sample_rate: int) -> list[str]: ...
