import json

from app.tutor.schemas import ErrorCategory, Feedback
from training.prepare_gec import errant_to_category, parse_m2, to_example

M2 = """S She go to a office every day .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0
A 3 4|||R:DET|||an|||REQUIRED|||-NONE-|||0
A 3 4|||R:DET|||the|||REQUIRED|||-NONE-|||1

S This is fine .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""


def test_parse_m2_uses_one_annotator_and_skips_noop():
    parsed = parse_m2(M2)
    assert len(parsed) == 2
    tokens, edits = parsed[0]
    assert [e.correction for e in edits] == ["goes", "an"]
    assert parsed[1][1] == []


def test_example_matches_app_contract():
    tokens, edits = parse_m2(M2)[0]
    ex = to_example(tokens, edits)
    assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
    fb = Feedback.model_validate(json.loads(ex["messages"][-1]["content"]))
    assert fb.corrected_sentence(" ".join(tokens)) == "She goes to an office every day ."
    assert fb.corrections[0].category is ErrorCategory.SUBJECT_VERB


def test_errant_mapping():
    assert errant_to_category("M:DET") is ErrorCategory.ARTICLE
    assert errant_to_category("U:NOUN") is ErrorCategory.REDUNDANCY
    assert errant_to_category("R:PREP") is ErrorCategory.PREPOSITION
    assert errant_to_category("R:ORTH") is ErrorCategory.OTHER
