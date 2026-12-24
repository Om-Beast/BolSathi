"""Tools the planner agent may call.

Guardrails live in code, not in the prompt:
- the learner id is bound server-side, so the model cannot read another learner's data;
- every argument is validated with Pydantic before execution;
- unknown tools and bad arguments return an error result to the model instead of raising.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.learner.repo import LearnerRepo
from app.providers.base import ToolSpec
from app.tutor.schemas import ErrorCategory

DRILL_BANK: dict[str, list[str]] = {
    "subject_verb_agreement": [
        "Describe your best friend's daily routine: 'She wakes up at..., she goes...'.",
        "Say three things your father does every weekend.",
        "Talk about what your city has and does not have.",
    ],
    "tense": [
        "Tell me what you did last Sunday, from morning to night.",
        "Say two things you didn't do yesterday and why.",
        "Describe your first day at college in the past tense.",
    ],
    "article": [
        "Describe five things in your room using 'a' or 'an'.",
        "Talk about an interesting app on your phone.",
        "Describe an object you use every day and what it is for.",
    ],
    "preposition": [
        "How long have you lived in your city? Answer with 'for' and 'since'.",
        "Describe where things are in your kitchen: on, in, under, next to.",
        "Tell me when you usually wake up on weekdays and on weekends.",
    ],
    "word_order": [
        "Ask me three questions about my weekend.",
        "Tell me what you always, often and never do in the morning.",
        "Describe your favourite food using two adjectives before the noun.",
    ],
    "vocabulary": [
        "Agree or disagree: 'Online classes are better than offline classes.'",
        "Explain how you cope with stress before an exam.",
        "Describe a trip out of town you enjoyed.",
    ],
    "redundancy": [
        "What will you discuss with your team tomorrow?",
        "When did you return from your last trip?",
        "Is tea better or worse than coffee? Why?",
    ],
    "hinglish_mix": [
        "Tell me about your favourite festival without using any Hindi words.",
        "Explain a recipe your family makes, fully in English.",
        "When you don't know a word, try 'I mean...' or 'what do you call it...' and describe it.",
    ],
    "other": [
        "Introduce yourself in four sentences.",
        "Describe your dream job and why you want it.",
        "Tell me about a movie you watched recently.",
    ],
}


class WeakAreasArgs(BaseModel):
    top_k: int = Field(default=3, ge=1, le=5)


class RecentMistakesArgs(BaseModel):
    category: ErrorCategory
    limit: int = Field(default=5, ge=1, le=10)


class MakeDrillArgs(BaseModel):
    category: ErrorCategory
    count: int = Field(default=3, ge=1, le=3)


@dataclass
class Tool:
    spec: ToolSpec
    args_model: type[BaseModel]
    fn: Callable[[Any], Awaitable[dict]]


class ToolRegistry:
    def __init__(self, repo: LearnerRepo, learner_id: str) -> None:
        self._learner_id = learner_id  # bound by the server, never taken from model output
        self._repo = repo
        self.tools: dict[str, Tool] = {
            "get_weak_areas": Tool(
                ToolSpec("get_weak_areas", "Top recency-weighted error categories for this learner.",
                         _schema(WeakAreasArgs)), WeakAreasArgs, self._weak_areas),
            "get_recent_mistakes": Tool(
                ToolSpec("get_recent_mistakes", "Latest mistakes this learner made in one category.",
                         _schema(RecentMistakesArgs)), RecentMistakesArgs, self._recent),
            "make_drill": Tool(
                ToolSpec("make_drill", "Speaking prompts that make the learner practice one category.",
                         _schema(MakeDrillArgs)), MakeDrillArgs, self._drill),
        }

    @property
    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self.tools.values()]

    async def execute(self, name: str, raw_args: dict) -> dict:
        tool = self.tools.get(name)
        if tool is None:
            return {"error": f"unknown tool '{name}'", "available": list(self.tools)}
        try:
            args = tool.args_model.model_validate(raw_args or {})
        except ValidationError as e:
            return {"error": "invalid arguments", "details": e.errors(include_url=False)[:3]}
        return await tool.fn(args)

    async def _weak_areas(self, a: WeakAreasArgs) -> dict:
        return {"areas": await self._repo.weak_areas(self._learner_id, a.top_k)}

    async def _recent(self, a: RecentMistakesArgs) -> dict:
        return {"category": a.category.value,
                "mistakes": await self._repo.recent_mistakes(self._learner_id, a.category.value, a.limit)}

    async def _drill(self, a: MakeDrillArgs) -> dict:
        return {"category": a.category.value, "drills": DRILL_BANK[a.category.value][: a.count]}


def _schema(model: type[BaseModel]) -> dict:
    """Flatten a Pydantic schema into the subset function-calling APIs accept (no $defs/$ref)."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})
    props = {}
    for key, prop in schema.get("properties", {}).items():
        if "$ref" in prop:
            prop = dict(defs[prop["$ref"].split("/")[-1]])
        prop = {k: v for k, v in prop.items() if k in ("type", "enum", "description", "minimum", "maximum")}
        prop.setdefault("type", "string")
        props[key] = prop
    out: dict = {"type": "object", "properties": props}
    if schema.get("required"):
        out["required"] = schema["required"]
    return out
