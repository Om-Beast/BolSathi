from app.pronunciation.phonemes import normalize, word_phonemes
from app.pronunciation.scorer import align, score


def test_lexicon_and_normalisation():
    assert word_phonemes("Very,") == ["v", "ɛ", "ɹ", "i"]
    assert normalize("ˈɚ") == "ɝ" and normalize("iː") == "i"
    assert word_phonemes("zxqv") is None


def test_perfect_pronunciation_scores_100():
    heard = word_phonemes("very") + word_phonemes("well")
    report = score("Very well", heard)
    assert report.overall == 100.0 and report.phoneme_error_rate == 0.0
    assert all(w.status == "good" for w in report.words)


def test_v_w_confusion_is_a_near_miss_on_the_right_word():
    # Common Indian-English pattern: "very" said with /w/.
    heard = ["w", "ɛ", "ɹ", "i"] + word_phonemes("well")
    report = score("very well", heard)
    very, well = report.words
    assert very.accuracy == 0.875 and well.accuracy == 1.0
    assert very.heard[0] == "w"


def test_missed_word_and_espeak_style_input():
    heard = ["θ", "ˈæ", "ŋ", "k"]  # "thank" only, with a stress mark as espeak emits it
    report = score("thank you", heard)
    thank, you = report.words
    assert thank.status == "good"
    assert you.status == "missed" and you.accuracy == 0.0
    assert 0 < report.overall < 100


def test_alignment_ops():
    cost, ops = align(["a", "b", "c"], ["a", "c"])
    assert cost == 1.0
    assert [o[0] for o in ops] == ["match", "del", "match"]
