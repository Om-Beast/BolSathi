"""Alignment-based pronunciation scoring.

1. Expected phonemes: reference words -> lexicon -> IPA (each phoneme tagged with its word).
2. Heard phonemes: a CTC phoneme recogniser run directly on the audio (no language model that could
   "fix" the learner's mistakes).
3. Weighted Levenshtein alignment; near-miss substitutions (v/w, i/ɪ) cost 0.5.
4. Per-word accuracy and an overall 0-100 score; words below threshold come back with what was
   expected vs heard so the UI can say "you said /w/ instead of /v/ in 'very'".
"""

from dataclasses import asdict, dataclass, field

from app.pronunciation.phonemes import normalize_seq, similar, word_phonemes

SUB_COST, NEAR_COST, INDEL_COST = 1.0, 0.5, 1.0


@dataclass
class WordScore:
    word: str
    expected: list[str]
    heard: list[str]
    accuracy: float  # 0-1
    status: str  # good | needs_work | missed | oov


@dataclass
class PronunciationReport:
    overall: float  # 0-100
    phoneme_error_rate: float
    words: list[WordScore] = field(default_factory=list)
    heard_phonemes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def align(expected: list[str], heard: list[str]) -> tuple[float, list[tuple[str, int | None, int | None]]]:
    """Weighted edit distance with backtrace. Ops: match, near, sub, del (expected not said), ins."""
    n, m = len(expected), len(heard)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * INDEL_COST
    for j in range(1, m + 1):
        dp[0][j] = j * INDEL_COST
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            e, h = expected[i - 1], heard[j - 1]
            sub = 0.0 if e == h else (NEAR_COST if similar(e, h) else SUB_COST)
            dp[i][j] = min(dp[i - 1][j - 1] + sub, dp[i - 1][j] + INDEL_COST, dp[i][j - 1] + INDEL_COST)

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            e, h = expected[i - 1], heard[j - 1]
            sub = 0.0 if e == h else (NEAR_COST if similar(e, h) else SUB_COST)
            if abs(dp[i][j] - (dp[i - 1][j - 1] + sub)) < 1e-9:
                ops.append(("match" if sub == 0 else "near" if sub == NEAR_COST else "sub", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i > 0 and abs(dp[i][j] - (dp[i - 1][j] + INDEL_COST)) < 1e-9:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return dp[n][m], ops


def score(reference_text: str, heard_phonemes: list[str], good_threshold: float = 0.8) -> PronunciationReport:
    heard = normalize_seq(heard_phonemes)
    words = [w for w in reference_text.split() if any(ch.isalpha() for ch in w)]

    expected: list[str] = []
    owner: list[int] = []
    per_word: list[list[str] | None] = []
    for wi, w in enumerate(words):
        ph = word_phonemes(w)
        per_word.append(ph)
        for p in ph or []:
            expected.append(p)
            owner.append(wi)

    if not expected:
        return PronunciationReport(overall=0.0, phoneme_error_rate=1.0, heard_phonemes=heard,
                                   words=[WordScore(w, [], [], 0.0, "oov") for w in words])

    cost, ops = align(expected, heard)
    credit = [0.0] * len(words)
    heard_by_word: list[list[str]] = [[] for _ in words]
    last_word = 0
    for op, ei, hi in ops:
        if ei is not None:
            last_word = owner[ei]
            if op == "match":
                credit[last_word] += 1.0
            elif op == "near":
                credit[last_word] += 0.5
        if hi is not None:
            heard_by_word[last_word].append(heard[hi])

    results: list[WordScore] = []
    for wi, w in enumerate(words):
        ph = per_word[wi]
        if ph is None:
            results.append(WordScore(w, [], heard_by_word[wi], 0.0, "oov"))
            continue
        acc = credit[wi] / len(ph) if ph else 0.0
        status = "good" if acc >= good_threshold else ("missed" if not heard_by_word[wi] else "needs_work")
        results.append(WordScore(w, ph, heard_by_word[wi], round(acc, 3), status))

    per = min(1.0, cost / len(expected))
    scored = [r for r in results if r.status != "oov"]
    overall = 100.0 * sum(r.accuracy for r in scored) / len(scored) if scored else 0.0
    return PronunciationReport(overall=round(overall, 1), phoneme_error_rate=round(per, 3),
                               words=results, heard_phonemes=heard)
