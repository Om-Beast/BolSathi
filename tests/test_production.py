from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.ratelimit import SlidingWindow
from tests.conftest import fast_settings


def test_sliding_window():
    w = SlidingWindow(limit=2, window_s=60)
    assert w.allow("ip", 0) and w.allow("ip", 1)
    assert not w.allow("ip", 2)
    assert w.allow("other", 2)
    assert w.allow("ip", 61)  # first hit expired
    assert 0 < w.retry_after("ip", 61) <= 60


def test_postgres_url_gets_async_driver():
    s = Settings(database_url="postgresql://u:p@db.internal:5432/railway")
    assert s.database_url == "postgresql+asyncpg://u:p@db.internal:5432/railway"
    assert Settings(database_url="postgres://u:p@h/db").database_url.startswith("postgresql+asyncpg://")
    assert Settings(database_url="sqlite+aiosqlite:///x.db").database_url == "sqlite+aiosqlite:///x.db"


def _turn(ws, text):
    ws.send_json({"type": "text_input", "text": text})
    events = []
    while True:
        msg = ws.receive()
        if msg.get("text") is None:
            continue
        import json
        ev = json.loads(msg["text"])
        events.append(ev)
        if ev["type"] in ("feedback", "error"):
            return events


def test_stats_and_vote_roundtrip(client):
    with client.websocket_connect("/ws/voice") as ws:
        sid = ws.receive_json()["session_id"]
        events = _turn(ws, "She work in a office")
        fb = next(e for e in events if e["type"] == "feedback")
        while True:  # let the turn finish so its analytics row is written
            m = ws.receive()
            if m.get("text") and '"turn_metrics"' in m["text"]:
                break
    assert client.post("/api/feedback", json={"session_id": sid, "turn_id": fb["turn_id"], "helpful": True}).status_code == 204
    assert client.post("/api/feedback", json={"session_id": sid, "turn_id": 999, "helpful": True}).status_code == 404
    from app.api import routes
    routes._stats_cache["at"] = 0
    stats = client.get("/api/stats").json()
    assert stats["turns"] >= 1 and stats["sentences_corrected"] >= 1
    assert stats["feedback_helpful_rate"] == 1.0
    assert stats["top_mistakes"][0]["share"] > 0


def test_turn_rate_limit(tmp_path):
    with TestClient(create_app(fast_settings(tmp_path, turns_per_ip_per_minute=1))) as c:
        with c.websocket_connect("/ws/voice") as ws:
            ws.receive_json()
            _turn(ws, "hello there")
            events = _turn(ws, "hello again")
            err = [e for e in events if e["type"] == "error"]
            assert err and err[0]["code"] == "rate_limited"


def test_sessions_per_ip_and_api_limit(tmp_path):
    with TestClient(create_app(fast_settings(tmp_path, max_sessions_per_ip=1, api_requests_per_ip_per_minute=2))) as c:
        with c.websocket_connect("/ws/voice") as ws1:
            ws1.receive_json()
            with c.websocket_connect("/ws/voice") as ws2:
                msg = ws2.receive()
                assert msg["type"] == "websocket.close" and msg["code"] == 1013
        assert c.get("/api/stats").status_code == 200
        assert c.get("/api/stats").status_code == 200
        assert c.get("/api/stats").status_code == 429
