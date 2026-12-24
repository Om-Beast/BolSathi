"""Rule-based feedback for the most common Indian-English learner errors.

Used as the offline/fake-mode feedback model, as a zero-cost baseline in the router eval, and as a
last-resort fallback when every LLM is down. Precision over recall: every rule targets a pattern that
is almost always wrong.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.tutor.hinglish import analyze_code_mix, phrase_suggestions
from app.tutor.schemas import Correction, ErrorCategory, Feedback, ModelAnalysis, PhraseSuggestion

_THIRD_PERSON_VERBS = {
    "go": "goes", "do": "does", "have": "has", "want": "wants", "like": "likes", "come": "comes",
    "say": "says", "make": "makes", "work": "works", "live": "lives", "know": "knows", "play": "plays",
    "watch": "watches", "study": "studies", "eat": "eats", "need": "needs", "think": "thinks",
}
_IRREGULAR_PAST_TO_BASE = {
    "went": "go", "came": "come", "ate": "eat", "saw": "see", "did": "do", "took": "take", "gave": "give",
    "told": "tell", "bought": "buy", "got": "get", "made": "make", "said": "say", "wrote": "write",
}
_BASE_TO_PAST = {base: past for past, base in _IRREGULAR_PAST_TO_BASE.items()}
_PAST_MARKER = r"(yesterday|last (?:night|week|month|year|sunday|monday|weekend)|(?:\w+ )?days? ago)"
_AN_EXCEPTIONS = ("uni", "use", "usu", "one", "once", "eu", "ur", "ufo")
_STATIVE_OBJECTS = r"(car|bike|phone|laptop|brother|sister|house|dog|cat|doubt|question)"


@dataclass
class Rule:
    pattern: re.Pattern[str]
    category: ErrorCategory
    explanation_hi: str
    replace: Callable[[re.Match[str]], str]


def _keep_case(src: str, dst: str) -> str:
    return dst[0].upper() + dst[1:] if src[:1].isupper() else dst


RULES: list[Rule] = [
    Rule(re.compile(r"\b(I|we|they|you) (am|are) agree\b", re.I), ErrorCategory.VOCABULARY,
         "'Agree' khud verb hai, iske saath 'am/are' nahi lagta.",
         lambda m: f"{m.group(1)} agree"),
    Rule(re.compile(r"\b(he|she|it) (" + "|".join(_THIRD_PERSON_VERBS) + r")\b", re.I),
         ErrorCategory.SUBJECT_VERB,
         "He/she/it ke saath present tense mein verb pe -s/-es lagta hai.",
         lambda m: f"{m.group(1)} {_THIRD_PERSON_VERBS[m.group(2).lower()]}"),
    Rule(re.compile(r"\b(didn't|did not) (" + "|".join(_IRREGULAR_PAST_TO_BASE) + r")\b", re.I),
         ErrorCategory.TENSE,
         "'Did/didn't' ke baad verb ki base form aati hai (go, not went).",
         lambda m: f"{m.group(1)} {_IRREGULAR_PAST_TO_BASE[m.group(2).lower()]}"),
    Rule(re.compile(r"\b" + _PAST_MARKER + r",? (I|we|they|he|she|my \w+) (" + "|".join(_BASE_TO_PAST) + r")\b", re.I),
         ErrorCategory.TENSE,
         "'Yesterday/last week' past ki baat hai, isliye verb past tense mein: go -> went.",
         lambda m: f"{m.group(1)} {m.group(2)} {_BASE_TO_PAST[m.group(3).lower()]}"),
    Rule(re.compile(r"\bI am having (a|an|one) " + _STATIVE_OBJECTS + r"\b", re.I), ErrorCategory.TENSE,
         "Possession ke liye 'I have' bolte hain, 'I am having' nahi.",
         lambda m: f"I have {m.group(1)} {m.group(2)}"),
    Rule(re.compile(r"\bsince (\d+|two|three|four|five|six|ten) (years|months|weeks|days|hours)\b", re.I),
         ErrorCategory.PREPOSITION,
         "Duration (kitne time se) ke liye 'for', starting point ke liye 'since'.",
         lambda m: f"for {m.group(1)} {m.group(2)}"),
    Rule(re.compile(r"\bdiscuss about\b", re.I), ErrorCategory.REDUNDANCY,
         "'Discuss' ke baad 'about' nahi lagta.", lambda m: _keep_case(m.group(0), "discuss")),
    Rule(re.compile(r"\breturn back\b", re.I), ErrorCategory.REDUNDANCY,
         "'Return' ka matlab hi wapas aana hai, 'back' extra hai.", lambda m: _keep_case(m.group(0), "return")),
    Rule(re.compile(r"\bcope up with\b", re.I), ErrorCategory.VOCABULARY,
         "Sahi phrase 'cope with' hai.", lambda m: _keep_case(m.group(0), "cope with")),
    Rule(re.compile(r"\bmore (better|worse|bigger|smaller|easier|harder)\b", re.I), ErrorCategory.REDUNDANCY,
         "'Better' already comparative hai, 'more' mat lagao.", lambda m: m.group(1)),
    Rule(re.compile(r"\b(I|we|you|they|he|she) can able to\b", re.I), ErrorCategory.REDUNDANCY,
         "'Can' aur 'able to' ka matlab same hai; ek hi use karo.", lambda m: f"{m.group(1)} can"),
    Rule(re.compile(r"\bout of station\b", re.I), ErrorCategory.VOCABULARY,
         "Native speakers 'out of town' bolte hain.", lambda m: _keep_case(m.group(0), "out of town")),
    Rule(re.compile(r"\bwhat is your good name\b", re.I), ErrorCategory.VOCABULARY,
         "'Good name' Hindi 'shubh naam' se aata hai; simply 'What is your name?' bolo.",
         lambda m: _keep_case(m.group(0), "what is your name")),
    Rule(re.compile(r"\b(a) ([aeiou][a-z]+)\b", re.I), ErrorCategory.ARTICLE,
         "Vowel sound se shuru hone wale word se pehle 'an' lagta hai.",
         lambda m: f"{_keep_case(m.group(1), 'an')} {m.group(2)}"),
]


def _rule_applies(rule: Rule, m: re.Match[str]) -> bool:
    if rule.category is ErrorCategory.ARTICLE:
        return not m.group(2).lower().startswith(_AN_EXCEPTIONS)
    return True


class HeuristicFeedbackModel:
    name = "heuristic-rules-v1"

    async def analyze(self, utterance: str, level: str) -> ModelAnalysis:
        return self.analyze_sync(utterance)

    def analyze_sync(self, utterance: str) -> ModelAnalysis:
        corrections: list[Correction] = []
        for rule in RULES:
            for m in rule.pattern.finditer(utterance):
                if not _rule_applies(rule, m):
                    continue
                corrections.append(
                    Correction(original=m.group(0), corrected=rule.replace(m), category=rule.category,
                               explanation_hi=rule.explanation_hi)
                )
                if len(corrections) >= 5:
                    break

        mix = analyze_code_mix(utterance)
        hindi = [PhraseSuggestion(hindi=h, english=e) for h, e in phrase_suggestions(utterance)]
        if mix.is_code_mixed and not hindi and len(corrections) < 5:
            span = " ".join(mix.hindi_tokens[:4])
            corrections.append(
                Correction(original=span, corrected=span, category=ErrorCategory.HINGLISH,
                           explanation_hi="Is part ko English mein bolne ki koshish karo.")
            )
        feedback = Feedback(is_correct=not corrections and not hindi, corrections=corrections[:5],
                            hindi_to_english=hindi)
        # Rules are precise but low-recall: "no rule fired" is weak evidence the sentence is correct.
        confidence = 0.9 if corrections else 0.5
        return ModelAnalysis(feedback=feedback, confidence=confidence, model=self.name)
