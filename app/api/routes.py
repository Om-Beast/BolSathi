"""REST API: learners, memory, planning, pronunciation scoring, health and metrics."""

import time
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.audio import wav_to_pcm
from app.learner.agent import PlannerAgent, SessionPlan
from app.pronunciation.scorer import score as score_pronunciation

router = APIRouter()

Level = Literal["A1", "A2", "B1", "B2", "C1", "C2"]


class LearnerIn(BaseModel):
    name: str = Field(default="Learner", min_length=1, max_length=80)
    level: Level = "B1"


class LearnerOut(BaseModel):
    id: str
    name: str
    level: str


class VoteIn(BaseModel):
    session_id: str = Field(min_length=8, max_length=36)
    turn_id: int = Field(ge=1, le=10_000)
    helpful: bool


_stats_cache: dict = {"at": 0.0, "data": None}


@router.get("/api/stats")
async def stats(request: Request) -> dict:
    """Anonymous usage numbers (counts and timings only), cached for 30 s."""
    if time.monotonic() - _stats_cache["at"] > 30 or _stats_cache["data"] is None:
        _stats_cache["data"] = await request.app.state.repo.stats()
        _stats_cache["at"] = time.monotonic()
    return _stats_cache["data"]


@router.post("/api/feedback", status_code=204)
async def vote(body: VoteIn, request: Request) -> None:
    if not await request.app.state.repo.record_vote(body.session_id, body.turn_id, body.helpful):
        raise HTTPException(404, "no feedback card for that turn")
    request.app.state.metrics.inc("feedback_vote." + ("up" if body.helpful else "down"))


@router.get("/health")
async def health(request: Request) -> dict:
    return {"status": "ok", "mode": request.app.state.providers.info.get("mode"),
            "active_sessions": request.app.state.active_sessions}


@router.get("/metrics")
async def metrics(request: Request) -> dict:
    return request.app.state.metrics.summary()


@router.post("/api/learners", response_model=LearnerOut, status_code=201)
async def create_learner(body: LearnerIn, request: Request) -> LearnerOut:
    learner = await request.app.state.repo.create_learner(name=body.name, level=body.level)
    return LearnerOut(id=learner.id, name=learner.name, level=learner.level)


@router.get("/api/learners/{learner_id}", response_model=LearnerOut)
async def get_learner(learner_id: str, request: Request) -> LearnerOut:
    learner = await request.app.state.repo.get_learner(learner_id)
    if not learner:
        raise HTTPException(404, "learner not found")
    return LearnerOut(id=learner.id, name=learner.name, level=learner.level)


@router.get("/api/learners/{learner_id}/weak-areas")
async def weak_areas(learner_id: str, request: Request, top_k: int = 3) -> dict:
    if not await request.app.state.repo.get_learner(learner_id):
        raise HTTPException(404, "learner not found")
    return {"learner_id": learner_id, "areas": await request.app.state.repo.weak_areas(learner_id, max(1, min(top_k, 5)))}


@router.post("/api/learners/{learner_id}/plan", response_model=SessionPlan)
async def plan_session(learner_id: str, request: Request) -> SessionPlan:
    learner = await request.app.state.repo.get_learner(learner_id)
    if not learner:
        raise HTTPException(404, "learner not found")
    agent = PlannerAgent(request.app.state.providers.planner, request.app.state.repo)
    return await agent.plan(learner.id, learner.level)


@router.post("/api/pronunciation/score")
async def pronunciation_score(request: Request, reference_text: str = Form(..., max_length=300),
                              audio: UploadFile = File(...)) -> dict:
    recognizer = request.app.state.providers.phonemes
    if recognizer is None:
        raise HTTPException(503, "pronunciation model not loaded: install '.[pronunciation]' and set "
                                 "BOLSATHI_PRONUNCIATION_ENABLED=true")
    raw = await audio.read(2_000_000)
    try:
        pcm = wav_to_pcm(raw, request.app.state.settings.sample_rate)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"expected a 16-bit PCM WAV file: {e}") from e
    heard = await recognizer.recognize(pcm, request.app.state.settings.sample_rate)
    return score_pronunciation(reference_text, heard).to_dict()
