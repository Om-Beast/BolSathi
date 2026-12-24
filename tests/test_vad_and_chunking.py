import pytest

from app.vad import EnergyVAD, VADEvent
from app.voice.session import sentence_chunks
from tests.conftest import SR, frames, silence, speech


def run(vad: EnergyVAD, pcm: bytes, chunk_ms: int = 20):
    events = []
    for f in frames(pcm, chunk_ms):
        events += vad.process(f)
    return events


def test_detects_one_utterance_with_preroll():
    vad = EnergyVAD(sample_rate=SR, end_silence_ms=300, preroll_ms=200)
    events = run(vad, silence(500) + speech(800) + silence(500))
    assert [e.event for e in events] == [VADEvent.SPEECH_START, VADEvent.SPEECH_END]
    utt_ms = len(events[1].utterance) / 2 / SR * 1000
    assert 800 <= utt_ms <= 1100  # speech + pre-roll, trailing silence trimmed


def test_ignores_background_noise_and_short_clicks():
    vad = EnergyVAD(sample_rate=SR, start_frames=3)
    noise = speech(2000, amp=0.004)  # below threshold
    click = speech(40)  # 2 frames < start_frames
    assert run(vad, noise + click + silence(400)) == []


def test_two_utterances_and_unaligned_chunks():
    vad = EnergyVAD(sample_rate=SR, end_silence_ms=300)
    pcm = speech(500) + silence(600) + speech(500) + silence(600)
    events = run(vad, pcm, chunk_ms=37)  # chunk size not a multiple of the frame size
    assert [e.event for e in events] == [VADEvent.SPEECH_START, VADEvent.SPEECH_END] * 2


def test_max_utterance_forces_end():
    vad = EnergyVAD(sample_rate=SR, max_utterance_s=1.0)
    events = run(vad, speech(2500))
    ends = [e for e in events if e.event is VADEvent.SPEECH_END]
    assert ends and ends[0].forced


async def _stream(tokens):
    for t in tokens:
        yield t


@pytest.mark.parametrize(
    "tokens,expected",
    [
        (["Hello ", "there. ", "How ", "are ", "you?"], ["Hello there.", "How are you?"]),
        (["Oh nice, ", "that sounds ", "like a fun day. ", "What did you buy?"],
         ["Oh nice, that sounds like a fun day.", "What did you buy?"]),
        (["That is close to home, which ", "is great and very useful for you. ", "Why?"],
         ["That is close to home,", "which is great and very useful for you.", "Why?"]),
        (["Version 3.5 is out. ", "Try it"], ["Version 3.5 is out.", "Try it"]),
    ],
)
async def test_sentence_chunker(tokens, expected):
    assert [c async for c in sentence_chunks(_stream(tokens))] == expected
