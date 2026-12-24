"""Structured feedback contract shared by every feedback model (heuristic, local SLM, frontier API)."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ErrorCategory(StrEnum):
    SUBJECT_VERB = "subject_verb_agreement"
    TENSE = "tense"
    ARTICLE = "article"
    PREPOSITION = "preposition"
    WORD_ORDER = "word_order"
    VOCABULARY = "vocabulary"
    REDUNDANCY = "redundancy"
    HINGLISH = "hinglish_mix"
    OTHER = "other"


CEFR = Literal["A1", "A2", "B1", "B2", "C1", "C2"]


class Correction(BaseModel):
    original: str = Field(min_length=1, max_length=300)
    corrected: str = Field(max_length=300)  # may be empty: a deletion ("return back" -> "return")
    category: ErrorCategory
    explanation_hi: str = Field(max_length=400, description="One short, friendly line in simple Hinglish")


class PhraseSuggestion(BaseModel):
    hindi: str = Field(min_length=1, max_length=120)
    english: str = Field(min_length=1, max_length=160)


class Feedback(BaseModel):
    is_correct: bool
    corrections: list[Correction] = Field(default_factory=list, max_length=5)
    better_phrasing: str | None = Field(default=None, max_length=400)
    hindi_to_english: list[PhraseSuggestion] = Field(default_factory=list, max_length=5)
    cefr_estimate: CEFR | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "Feedback":
        # A model that says "correct" but lists corrections is contradicting itself; trust the evidence.
        if self.corrections:
            self.is_correct = False
        return self

    def corrected_sentence(self, original: str) -> str:
        """Apply the span corrections to the learner's sentence (used by the router eval)."""
        out = original
        for c in self.corrections:
            idx = out.lower().find(c.original.lower())
            if idx >= 0:
                out = out[:idx] + c.corrected + out[idx + len(c.original) :]
        return out


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class ModelAnalysis(BaseModel):
    feedback: Feedback
    confidence: float = Field(ge=0.0, le=1.0)
    model: str
    usage: Usage = Field(default_factory=Usage)


# Gemini responseSchema (OpenAPI subset). Kept explicit rather than generated: Gemini rejects $defs.
GEMINI_FEEDBACK_SCHEMA: dict = {
    "type": "OBJECT",
    "properties": {
        "is_correct": {"type": "BOOLEAN"},
        "corrections": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "original": {"type": "STRING"},
                    "corrected": {"type": "STRING"},
                    "category": {"type": "STRING", "enum": [c.value for c in ErrorCategory]},
                    "explanation_hi": {"type": "STRING"},
                },
                "required": ["original", "corrected", "category", "explanation_hi"],
            },
        },
        "better_phrasing": {"type": "STRING", "nullable": True},
        "hindi_to_english": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {"hindi": {"type": "STRING"}, "english": {"type": "STRING"}},
                "required": ["hindi", "english"],
            },
        },
        "cefr_estimate": {"type": "STRING", "enum": ["A1", "A2", "B1", "B2", "C1", "C2"], "nullable": True},
    },
    "required": ["is_correct", "corrections", "hindi_to_english"],
}
