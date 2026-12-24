"""Detects Hindi inside an English-practice utterance (Devanagari or romanized Hindi).

Indian learners code-switch when they get stuck ("I went to the market, phir mujhe..."). Detecting
the Hindi span lets the tutor model the English version instead of ignoring it or failing on it.
The lexicon avoids words that are also common English ("main", "to", "me", "the", "hi").
"""

import re
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[\u0900-\u097F]+|[A-Za-z']+")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")

ROMAN_HINDI: frozenset[str] = frozenset(
    """
    hai hain tha thi bhi hoga hogi ho hua hui nahi nahin mat kya kyu kyun kyon kaise kaisa kaisi kahan kab kaun
    mujhe mera meri mere tum tumhe tumhara tera teri aap aapka aapki hum humein hamara unka uska uski unki
    yeh ye woh wo aur lekin toh matlab accha acha achha haan han bas yaar bhai didi karna karo karta karti
    karte kiya kiye raha rahi rahe gaya gayi gaye jana jaana jata jaata jati aana aaya aayi dena diya lena
    liya bolna bolo bola samajh samjha samjhi pata sab kuch kuchh bahut bohot bohat thoda thodi abhi aaj
    phir fir waise kyunki isliye agar jab tab wala wali wale chahiye sakta sakti sakte mein ka ke ki ko se
    ne par pe jaise vaise yahan wahan idhar udhar bilkul zyada jyada kam kaam ghar khana paani dost log
    """.split()
)

PHRASEBOOK: dict[str, str] = {
    "pata nahi": "I don't know",
    "pata nahin": "I don't know",
    "kya bolte hain": "what do you call it",
    "kya kehte hain": "what do you call it",
    "matlab": "I mean",
    "accha": "I see / okay",
    "acha": "I see / okay",
    "achha": "I see / okay",
    "bas": "that's it",
    "phir": "then",
    "fir": "then",
    "lekin": "but",
    "kyunki": "because",
    "isliye": "so / that's why",
    "thoda": "a little",
    "bahut": "very / a lot",
    "bohot": "very / a lot",
    "abhi": "right now",
    "chahiye": "I need / I want",
    "samajh nahi aaya": "I didn't understand",
    "koi baat nahi": "no problem",
}


@dataclass
class CodeMix:
    hindi_tokens: list[str] = field(default_factory=list)
    english_tokens: list[str] = field(default_factory=list)
    has_devanagari: bool = False

    @property
    def hindi_ratio(self) -> float:
        total = len(self.hindi_tokens) + len(self.english_tokens)
        return len(self.hindi_tokens) / total if total else 0.0

    @property
    def is_code_mixed(self) -> bool:
        return bool(self.hindi_tokens) and bool(self.english_tokens)

    def to_dict(self) -> dict:
        return {
            "hindi_tokens": self.hindi_tokens,
            "hindi_ratio": round(self.hindi_ratio, 3),
            "is_code_mixed": self.is_code_mixed,
            "has_devanagari": self.has_devanagari,
        }


def analyze_code_mix(text: str) -> CodeMix:
    mix = CodeMix(has_devanagari=bool(_DEVANAGARI.search(text)))
    for tok in _TOKEN.findall(text):
        if _DEVANAGARI.search(tok) or tok.lower() in ROMAN_HINDI:
            mix.hindi_tokens.append(tok)
        else:
            mix.english_tokens.append(tok)
    return mix


def phrase_suggestions(text: str, limit: int = 3) -> list[tuple[str, str]]:
    """Longest-match lookup of common Hindi fillers/connectors the learner can swap for English."""
    lowered = " " + re.sub(r"\s+", " ", text.lower()) + " "
    found: list[tuple[str, str]] = []
    for hindi in sorted(PHRASEBOOK, key=len, reverse=True):
        needle = f" {hindi} "
        if needle in lowered:
            found.append((hindi, PHRASEBOOK[hindi]))
            lowered = lowered.replace(needle, " ")  # do not also match "nahi" inside "pata nahi"
        if len(found) >= limit:
            break
    return found
