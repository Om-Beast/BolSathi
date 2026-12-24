"""WebSocket transport for live practice.

Client -> server: binary = PCM16 mono at the advertised sample rate (20 ms frames recommended);
                  text JSON = {"type": "text_input", "text": ...} | {"type": "stop"}.
Server -> client: binary = PCM16 reply audio; text JSON events (ready, vad, transcript, reply_text,
                  reply_end, feedback, pronunciation, interrupted, turn_metrics, error).
"""

import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.learner.agent import PlannerAgent
from app.voice.session import VoiceSession

log = logging.getLogger(__name__)
router = APIRouter()

_LEVELS = {"A1", "A2", "B1", "B2", "C1", "C2"}


@router.websocket("/ws/voice")
async def voice(ws: WebSocket, learner_id: str | None = None, level: str = "B1", plan: bool = False) -> None:
    state = ws.app.state
    await ws.accept()
    if state.active_sessions >= state.settings.max_sessions:
        # Shed load explicitly instead of degrading every live conversation.
        await ws.close(code=1013, reason="server busy, retry shortly")
        state.metrics.inc("ws.rejected_busy")
        return
    ip = ws.client.host if ws.client else "unknown"
    if not state.limits.open_session(ip):
        await ws.close(code=1013, reason="too many open sessions from your network")
        state.metrics.inc("ws.rejected_per_ip")
        return
    level = level.upper() if level.upper() in _LEVELS else "B1"
    state.active_sessions += 1
    session: VoiceSession | None = None
    try:
        learner = await state.repo.get_or_create(learner_id, level)
        goal, opening = None, None
        if plan:
            p = await PlannerAgent(state.providers.planner, state.repo).plan(learner.id, learner.level)
            goal, opening = p.goal, p.opening_line
            await ws.send_json({"type": "plan", "plan": p.model_dump(exclude={"trace"})})
        session = VoiceSession(
            send_json=ws.send_json, send_bytes=ws.send_bytes, providers=state.providers,
            settings=state.settings, metrics=state.metrics, repo=state.repo,
            learner_id=learner.id, level=learner.level, goal=goal, client_ip=ip, limits=state.limits,
        )
        await session.start(opening_line=opening)
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await session.on_audio(msg["bytes"])
            elif msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    await session.emit({"type": "error", "code": "bad_json"})
                    continue
                if data.get("type") == "text_input":
                    await session.on_text(str(data.get("text", "")))
                elif data.get("type") == "stop":
                    await session.interrupt("user_stop")
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        log.exception("voice websocket crashed")
    finally:
        try:
            if session:
                await session.close()
        finally:
            state.active_sessions -= 1
            state.limits.close_session(ip)
