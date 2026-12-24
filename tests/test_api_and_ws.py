import io
import json

from fastapi.testclient import TestClient

from app.audio import pcm_to_wav
from app.main import create_app
from app.pronunciation.phonemes import word_phonemes
from tests.conftest import fast_settings, frames, silence, speech


def collect_turn(ws, until: str = "turn_metrics", limit: int = 200):
    events, audio = [], 0
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("bytes"):
            audio += len(msg["bytes"])
            continue
        ev = json.loads(msg["text"])
        events.append(ev)
        if ev["type"] == until:
            break
    return events, audio


def send_utterance(ws, speech_ms=600, tail_ms=400):
    for f in frames(silence(100) + speech(speech_ms) + silence(tail_ms)):
        ws.send_bytes(f)


def test_health_metrics_and_learner_crud(client):
    assert client.get("/health").json()["mode"] == "fake"
    r = client.post("/api/learners", json={"name": "Om", "level": "B2"})
    assert r.status_code == 201
    lid = r.json()["id"]
    assert client.get(f"/api/learners/{lid}").json()["level"] == "B2"
    assert client.get("/api/learners/nope").status_code == 404
    assert client.post("/api/learners", json={"level": "Z9"}).status_code == 422
    assert "latency_ms" in client.get("/metrics").json()


def test_full_voice_turn(client):
    lid = client.post("/api/learners", json={"name": "Om"}).json()["id"]
    with client.websocket_connect(f"/ws/voice?learner_id={lid}&level=A2") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["sample_rate"] == 16_000
        send_utterance(ws)
        events, audio = collect_turn(ws)
        types = [e["type"] for e in events]
        for needed in ["transcript", "reply_text", "reply_end", "turn_metrics"]:
            assert needed in types, types
        assert audio > 0
        metrics = events[-1]
        assert metrics["voice_to_voice_ms"] > 0 and metrics["stt_ms"] > 0
        # Feedback arrives on its own channel, possibly after the reply.
        if "feedback" not in types:
            events += collect_turn(ws, until="feedback")[0]
        fb = next(e for e in events if e["type"] == "feedback")
        assert fb["feedback"]["corrections"][0]["corrected"] == "Yesterday I went"
        assert fb["routing"]["model"] in {"fake-local-slm", "fake-frontier"}

    areas = client.get(f"/api/learners/{lid}/weak-areas").json()["areas"]
    assert areas, "mistakes from the session must be stored in learner memory"


def test_text_input_and_code_mix_event(client):
    with client.websocket_connect("/ws/voice") as ws:
        ws.receive_json()
        ws.send_json({"type": "text_input", "text": "I am agree, matlab mujhe pata nahi"})
        events, _ = collect_turn(ws)
        transcript = next(e for e in events if e["type"] == "transcript")
        assert transcript["code_mix"]["is_code_mixed"]
        assert {"matlab", "mujhe"} <= set(transcript["code_mix"]["hindi_tokens"])


def test_barge_in_cancels_reply(tmp_path):
    # Slow TTS so the learner can talk over Sathi.
    settings = fast_settings(tmp_path, fake_tts_ms=400)
    with TestClient(create_app(settings)) as c, c.websocket_connect("/ws/voice") as ws:
        ws.receive_json()
        send_utterance(ws)
        while True:  # wait until Sathi starts answering
            msg = ws.receive()
            if msg.get("text") and '"reply_text"' in msg["text"]:
                break
        send_utterance(ws, tail_ms=50)  # learner interrupts
        events, _ = collect_turn(ws, until="interrupted")
        interrupted = events[-1]
        assert interrupted["type"] == "interrupted" and interrupted["reason"] == "barge_in"
        assert interrupted["turn_id"] == 1
        # The learner finishes the sentence; it still gets a full answer.
        for f in frames(silence(400)):
            ws.send_bytes(f)
        events, audio = collect_turn(ws)
        assert any(e["type"] == "transcript" and e["turn_id"] == 2 for e in events)
        assert audio > 0
        assert c.get("/metrics").json()["counters"]["interrupt.barge_in"] == 1


def test_plan_endpoint_and_session_with_opening_line(client):
    lid = client.post("/api/learners", json={}).json()["id"]
    plan = client.post(f"/api/learners/{lid}/plan").json()
    assert plan["opening_line"] and plan["drills"]
    with client.websocket_connect(f"/ws/voice?learner_id={lid}&plan=true") as ws:
        assert ws.receive_json()["type"] == "plan"
        assert ws.receive_json()["type"] == "ready"
        events, audio = collect_turn(ws, until="reply_end")
        assert events[0]["type"] == "reply_text" and audio > 0


def test_capacity_limit_rejects_extra_sessions(tmp_path):
    settings = fast_settings(tmp_path, max_sessions=0)
    with TestClient(create_app(settings)) as c:
        with c.websocket_connect("/ws/voice") as ws:
            msg = ws.receive()
            assert msg["type"] == "websocket.close" and msg["code"] == 1013


class StubRecognizer:
    name = "stub"

    async def recognize(self, pcm, sample_rate):
        return ["w", "ɛ", "ɹ", "i"] + word_phonemes("well")


def test_pronunciation_endpoint(client):
    assert client.post("/api/pronunciation/score", data={"reference_text": "very well"},
                       files={"audio": ("a.wav", b"x", "audio/wav")}).status_code == 503
    client.app.state.providers.phonemes = StubRecognizer()
    wav = pcm_to_wav(speech(500), 16_000)
    r = client.post("/api/pronunciation/score", data={"reference_text": "very well"},
                    files={"audio": ("a.wav", io.BytesIO(wav), "audio/wav")})
    assert r.status_code == 200
    words = r.json()["words"]
    assert words[0]["word"] == "very" and words[0]["heard"][0] == "w"
    bad = client.post("/api/pronunciation/score", data={"reference_text": "x"},
                      files={"audio": ("a.wav", b"not a wav", "audio/wav")})
    assert bad.status_code == 422


def test_mistakes_survive_immediate_disconnect(client):
    lid = client.post("/api/learners", json={}).json()["id"]
    with client.websocket_connect(f"/ws/voice?learner_id={lid}") as ws:
        ws.receive_json()
        ws.send_json({"type": "text_input", "text": "She work in a office"})
        while '"feedback"' not in (ws.receive().get("text") or ""):
            pass
    # Hung up the instant the card arrived; the write must still land.
    areas = client.get(f"/api/learners/{lid}/weak-areas").json()["areas"]
    assert {a["category"] for a in areas} >= {"subject_verb_agreement", "article"}


def test_failed_server_tts_degrades_to_client_speech(tmp_path):
    from app.providers.base import ProviderError

    class BrokenTTS:
        name = "broken"

        async def synthesize(self, text, sample_rate):
            raise ProviderError("429 quota")

    with TestClient(create_app(fast_settings(tmp_path))) as c:
        c.app.state.providers.tts = BrokenTTS()
        with c.websocket_connect("/ws/voice") as ws:
            ws.receive_json()
            ws.send_json({"type": "text_input", "text": "hello there"})
            events, audio = collect_turn(ws)
            assert audio == 0
            assert any(e["type"] == "speak" for e in events)
            assert events[-1]["client_tts"] is True and "error" not in [e["type"] for e in events]
