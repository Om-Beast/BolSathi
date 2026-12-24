"""Turn an M2 grammatical-error-correction corpus into chat-format SFT data for the feedback SLM.

M2 (used by BEA-2019 / W&I+LOCNESS and others) stores a tokenised sentence plus span edits with ERRANT
error types. Each edit becomes a Correction with our category and a short Hinglish explanation, so the
small model learns exactly the JSON contract the app consumes.

  python training/prepare_gec.py --m2 data/wi_locness/ABC.train.gold.bea19.m2 --out data/sft_train.jsonl

Check the dataset's licence before training or redistributing.
"""

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.tutor.prompts import FEEDBACK_SYSTEM_PROMPT, feedback_user_prompt  # noqa: E402
from app.tutor.schemas import Correction, ErrorCategory, Feedback  # noqa: E402

EXPLAIN = {
    ErrorCategory.SUBJECT_VERB: "Subject ke hisaab se verb badalta hai (he goes, they go).",
    ErrorCategory.TENSE: "Yahan time ke hisaab se sahi tense lagega.",
    ErrorCategory.ARTICLE: "Yahan article (a/an/the) ka use sahi karo.",
    ErrorCategory.PREPOSITION: "Is jagah sahi preposition lagega.",
    ErrorCategory.WORD_ORDER: "Words ka order English mein alag hota hai.",
    ErrorCategory.VOCABULARY: "Yahan ye word zyada natural lagta hai.",
    ErrorCategory.REDUNDANCY: "Ye word extra hai, isko hata do.",
    ErrorCategory.OTHER: "Is part ko thoda sudharna hai.",
}


def errant_to_category(etype: str) -> ErrorCategory:
    op, _, kind = etype.partition(":")
    if kind == "VERB:SVA":
        return ErrorCategory.SUBJECT_VERB
    if kind.startswith("VERB:TENSE") or kind == "VERB:FORM":
        return ErrorCategory.TENSE
    if kind == "DET":
        return ErrorCategory.ARTICLE
    if kind == "PREP":
        return ErrorCategory.PREPOSITION
    if kind == "WO":
        return ErrorCategory.WORD_ORDER
    if op == "U":
        return ErrorCategory.REDUNDANCY
    if kind in {"NOUN", "VERB", "ADJ", "ADV"}:
        return ErrorCategory.VOCABULARY
    return ErrorCategory.OTHER


@dataclass
class Edit:
    start: int
    end: int
    etype: str
    correction: str


def parse_m2(text: str, annotator: int = 0) -> list[tuple[list[str], list[Edit]]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().splitlines()
        if not lines or not lines[0].startswith("S "):
            continue
        tokens = lines[0][2:].split()
        edits = []
        for line in lines[1:]:
            span, etype, corr, *_rest, ann = line[2:].split("|||")
            if etype == "noop" or int(ann) != annotator:
                continue
            s, e = map(int, span.split())
            edits.append(Edit(s, e, etype, corr))
        out.append((tokens, edits))
    return out


def to_example(tokens: list[str], edits: list[Edit]) -> dict | None:
    sentence = " ".join(tokens)
    corrections = []
    for ed in edits[:5]:
        # Use a little context so "original" is a findable, meaningful span even for insertions.
        lo, hi = max(0, ed.start - (1 if ed.start == ed.end else 0)), max(ed.end, ed.start + 1)
        original = " ".join(tokens[lo:hi])
        replacement = " ".join(tokens[lo:ed.start] + ([ed.correction] if ed.correction else []) + tokens[ed.end:hi])
        if not original or original == replacement:
            continue
        cat = errant_to_category(ed.etype)
        corrections.append(Correction(original=original, corrected=replacement or original, category=cat,
                                      explanation_hi=EXPLAIN[cat]))
    fb = Feedback(is_correct=not corrections, corrections=corrections)
    return {"messages": [
        {"role": "system", "content": FEEDBACK_SYSTEM_PROMPT},
        {"role": "user", "content": feedback_user_prompt(sentence, "B1")},
        {"role": "assistant", "content": fb.model_dump_json(exclude_none=True)},
    ]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--correct-ratio", type=float, default=0.3, help="share of error-free examples to keep")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)
    rows = []
    for tokens, edits in parse_m2(Path(args.m2).read_text(encoding="utf-8")):
        if not edits and random.random() > args.correct_ratio:
            continue
        ex = to_example(tokens, edits)
        if ex:
            rows.append(ex)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} examples to {args.out}")


if __name__ == "__main__":
    main()
