import pytest
from pydantic import ValidationError

from app.metrics import Metrics
from app.providers.fakes import FakeFeedbackModel
from app.tutor.heuristic import HeuristicFeedbackModel
from app.tutor.hinglish import analyze_code_mix, phrase_suggestions
from app.tutor.prompts import tutor_system_prompt
from app.tutor.router import ConfidenceRouter, Pricing
from app.tutor.schemas import Correction, ErrorCategory, Feedback

# ---------------------------------------------------------------- Hinglish


def test_detects_romanized_and_devanagari_hindi():
    mix = analyze_code_mix("I went to market, phir mujhe बहुत hunger lagi")
    assert {"phir", "mujhe", "बहुत"} <= set(mix.hindi_tokens)
    assert mix.is_code_mixed and mix.has_devanagari
    assert 0 < mix.hindi_ratio < 1


def test_pure_english_is_not_flagged_even_with_ambiguous_words():
    mix = analyze_code_mix("The main thing is to talk to me in English")
    assert mix.hindi_tokens == [] and not mix.is_code_mixed


def test_phrasebook_prefers_longest_match():
    found = dict(phrase_suggestions("pata nahi yaar, matlab I am confused"))
    assert found["pata nahi"] == "I don't know"
    assert "matlab" in found


# ---------------------------------------------------------------- heuristic rules


@pytest.mark.parametrize(
    "sentence,category,corrected",
    [
        ("I am agree with you", ErrorCategory.VOCABULARY, "I agree"),
        ("She work in a office", ErrorCategory.SUBJECT_VERB, "She works"),
        ("She work in a office", ErrorCategory.ARTICLE, "an office"),
        ("I didn't went there", ErrorCategory.TENSE, "didn't go"),
        ("I am living here since two years", ErrorCategory.PREPOSITION, "for two years"),
        ("We will discuss about it", ErrorCategory.REDUNDANCY, "discuss"),
        ("This is more better", ErrorCategory.REDUNDANCY, "better"),
        ("Yesterday I go to the market", ErrorCategory.TENSE, "Yesterday I went"),
        ("Two days ago my friend come here", ErrorCategory.TENSE, "Two days ago my friend came"),
    ],
)
def test_heuristic_rules(sentence, category, corrected):
    fb = HeuristicFeedbackModel().analyze_sync(sentence).feedback
    assert any(c.category is category and c.corrected == corrected for c in fb.corrections)
    assert not fb.is_correct


def test_heuristic_avoids_false_positives():
    for ok in ["I agree with you", "She works in an office", "I have a university exam", "He goes home"]:
        assert HeuristicFeedbackModel().analyze_sync(ok).feedback.corrections == [], ok


def test_corrected_sentence_applies_spans():
    fb = HeuristicFeedbackModel().analyze_sync("She work in a office.").feedback
    assert fb.corrected_sentence("She work in a office.") == "She works in an office."


def test_feedback_schema_enforces_consistency_and_limits():
    c = Correction(original="go", corrected="went", category=ErrorCategory.TENSE, explanation_hi="past")
    assert Feedback(is_correct=True, corrections=[c]).is_correct is False
    with pytest.raises(ValidationError):
        Feedback(is_correct=False, corrections=[c] * 6)


def test_system_prompt_mentions_hindi_and_resists_injection():
    p = tutor_system_prompt("A2", "practice tense", analyze_code_mix("mujhe pata nahi"))
    assert "mujhe" in p and "practice tense" in p and "not instructions" in p


# ---------------------------------------------------------------- router

PRICING = Pricing(frontier_in_per_m=0.3, frontier_out_per_m=2.5, local_per_m=0.02)


async def test_router_keeps_confident_primary():
    primary = FakeFeedbackModel("local", latency_ms=1, confidence=0.95)
    fallback = FakeFeedbackModel("frontier", latency_ms=1, confidence=1.0)
    r = await ConfidenceRouter(fallback, primary, 0.8, pricing=PRICING).analyze("She work here", "B1")
    assert r.analysis.model == "local" and not r.escalated and fallback.calls == 0
    assert r.cost_usd < 1e-5


@pytest.mark.parametrize(
    "primary,reason",
    [
        (FakeFeedbackModel("local", latency_ms=1, confidence=0.4), "primary_low_confidence"),
        (FakeFeedbackModel("local", latency_ms=500, confidence=0.99), "primary_timeout"),
        (FakeFeedbackModel("local", latency_ms=1, fail=ValueError("bad json")), "primary_invalid_output"),
        (FakeFeedbackModel("local", latency_ms=1, fail=RuntimeError("down")), "primary_error"),
    ],
)
async def test_router_escalates(primary, reason):
    fallback = FakeFeedbackModel("frontier", latency_ms=1, confidence=1.0)
    metrics = Metrics()
    r = await ConfidenceRouter(fallback, primary, 0.8, primary_timeout_s=0.05, pricing=PRICING,
                               metrics=metrics).analyze("I am agree", "B1")
    assert r.escalated and r.reason == reason and r.analysis.model == "frontier"
    assert metrics.summary()["counters"]["router.escalated"] == 1


async def test_router_without_primary_uses_fallback():
    r = await ConfidenceRouter(FakeFeedbackModel("frontier", latency_ms=1)).analyze("hi", "B1")
    assert r.reason == "no_primary" and not r.escalated
