"""Phoneme inventory and lexicon.

Expected pronunciations come from CMUdict (ARPAbet) and are mapped to IPA, because the wav2vec2
espeak model outputs IPA. Both sides are normalised to a shared, coarser inventory (no stress or
length marks, merged near-identical symbols) so we score meaningful differences, not notation.
"""

import re
from functools import lru_cache

ARPABET_TO_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d",
    "DH": "ð", "EH": "ɛ", "ER": "ɝ", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}

# Variants espeak produces for the same English phoneme -> one canonical symbol.
_MERGE = {
    "ɚ": "ɝ", "ɜ": "ɝ", "ɜɹ": "ɝ", "əɹ": "ɝ", "ɐ": "ʌ", "ə": "ʌ", "ɒ": "ɑ", "a": "ɑ", "r": "ɹ", "ɾ": "t",
    "g": "ɡ", "əʊ": "oʊ", "o": "oʊ", "e": "eɪ", "ɪɹ": "ɪ", "ɛɹ": "ɛ", "ʊɹ": "ʊ", "ᵻ": "ɪ", "ɨ": "ɪ",
    "ɫ": "l", "ɬ": "l", "x": "k", "ʔ": "t",
}
_MARKS = re.compile(r"[ˈˌːˑ̃.]")

# Near-miss groups: substituting inside a group is a smaller error than across groups
# (e.g. Indian-English speakers often merge /v/ and /w/, or /ɪ/ and /i/).
SIMILAR_GROUPS = [
    {"v", "w"}, {"i", "ɪ"}, {"u", "ʊ"}, {"ɛ", "æ", "eɪ"}, {"ɑ", "ʌ", "ɔ"}, {"θ", "t"}, {"ð", "d"},
    {"s", "ʃ"}, {"z", "ʒ"}, {"tʃ", "ʃ"}, {"dʒ", "ʒ", "z"}, {"oʊ", "ɔ"}, {"ɝ", "ʌ"},
]


def normalize(phone: str) -> str:
    p = _MARKS.sub("", phone.strip())
    return _MERGE.get(p, p)


def normalize_seq(phones: list[str]) -> list[str]:
    return [n for n in (normalize(p) for p in phones) if n]


def similar(a: str, b: str) -> bool:
    return any(a in g and b in g for g in SIMILAR_GROUPS)


def arpabet_to_ipa(arpa: list[str]) -> list[str]:
    return [ARPABET_TO_IPA[re.sub(r"\d", "", p)] for p in arpa if re.sub(r"\d", "", p) in ARPABET_TO_IPA]


# Small built-in lexicon so tests and demos run without the cmudict package.
BUILTIN_LEXICON: dict[str, list[str]] = {
    "i": ["AY1"], "very": ["V", "EH1", "R", "IY0"], "well": ["W", "EH1", "L"], "think": ["TH", "IH1", "NG", "K"],
    "this": ["DH", "IH1", "S"], "the": ["DH", "AH0"], "water": ["W", "AO1", "T", "ER0"],
    "is": ["IH1", "Z"], "cold": ["K", "OW1", "L", "D"], "we": ["W", "IY1"], "will": ["W", "IH1", "L"],
    "visit": ["V", "IH1", "Z", "AH0", "T"], "village": ["V", "IH1", "L", "IH0", "JH"],
    "three": ["TH", "R", "IY1"], "thank": ["TH", "AE1", "NG", "K"], "you": ["Y", "UW1"],
    "school": ["S", "K", "UW1", "L"], "go": ["G", "OW1"], "to": ["T", "UW1"], "hello": ["HH", "AH0", "L", "OW1"],
    "world": ["W", "ER1", "L", "D"], "my": ["M", "AY1"], "name": ["N", "EY1", "M"],
}


@lru_cache(maxsize=1)
def _cmudict() -> dict[str, list[list[str]]] | None:
    try:
        import cmudict  # optional dependency
    except ImportError:
        return None
    return cmudict.dict()


def word_phonemes(word: str) -> list[str] | None:
    """Canonical IPA phonemes for a word, or None if the word is out of vocabulary."""
    w = re.sub(r"[^a-z']", "", word.lower())
    if not w:
        return None
    cmu = _cmudict()
    if cmu and w in cmu:
        return normalize_seq(arpabet_to_ipa(cmu[w][0]))
    if w in BUILTIN_LEXICON:
        return normalize_seq(arpabet_to_ipa(BUILTIN_LEXICON[w]))
    return None
