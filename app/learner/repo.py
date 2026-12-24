"""Learner memory queries. Weak areas are recency-weighted: a mistake from today counts more than one
from last month, so the tutor follows the learner's current struggles."""

import asyncio
from collections import defaultdict
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.learner.db import FeedbackEvent, Learner, Mistake, PracticeSession, TurnEvent
from app.tutor.schemas import Correction, ErrorCategory


class LearnerRepo:
    def __init__(self, sessionmaker: async_sessionmaker) -> None:
        self._sm = sessionmaker
        self._inflight: set[asyncio.Task] = set()

    def track(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
        """Run a write that must not be cut off by request cancellation; drained on shutdown."""
        task = asyncio.ensure_future(coro)
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)
        return task

    async def drain(self, timeout_s: float = 5.0) -> None:
        if self._inflight:
            await asyncio.wait(set(self._inflight), timeout=timeout_s)

    async def create_learner(self, name: str = "Learner", level: str = "B1", learner_id: str | None = None) -> Learner:
        async with self._sm() as s:
            learner = Learner(name=name, level=level, **({"id": learner_id} if learner_id else {}))
            s.add(learner)
            await s.commit()
            return learner

    async def get_learner(self, learner_id: str) -> Learner | None:
        async with self._sm() as s:
            return await s.get(Learner, learner_id)

    async def get_or_create(self, learner_id: str | None, level: str) -> Learner:
        if learner_id:
            found = await self.get_learner(learner_id)
            if found:
                return found
        return await self.create_learner(name="Guest", level=level, learner_id=learner_id)

    async def log_mistakes(self, learner_id: str, corrections: list[Correction]) -> int:
        real = [c for c in corrections if c.original.strip().lower() != c.corrected.strip().lower()
                or c.category is ErrorCategory.HINGLISH]
        if not real:
            return 0
        async with self._sm() as s:
            s.add_all(Mistake(learner_id=learner_id, category=c.category.value, original=c.original,
                              corrected=c.corrected) for c in real)
            await s.commit()
        return len(real)

    async def weak_areas(self, learner_id: str, top_k: int = 3, half_life_days: float = 7.0,
                         now: datetime | None = None) -> list[dict]:
        now = now or datetime.now(UTC)
        async with self._sm() as s:
            rows = (await s.execute(
                select(Mistake.category, Mistake.created_at)
                .where(Mistake.learner_id == learner_id)
                .order_by(Mistake.created_at.desc())
                .limit(500)
            )).all()
        scores: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for category, created in rows:
            if created.tzinfo is None:  # SQLite drops tzinfo
                created = created.replace(tzinfo=UTC)
            age_days = max(0.0, (now - created).total_seconds() / 86400)
            scores[category] += 0.5 ** (age_days / half_life_days)
            counts[category] += 1
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [{"category": c, "score": round(v, 3), "count": counts[c]} for c, v in ranked]

    async def recent_mistakes(self, learner_id: str, category: str, limit: int = 5) -> list[dict]:
        async with self._sm() as s:
            rows = (await s.execute(
                select(Mistake.original, Mistake.corrected)
                .where(Mistake.learner_id == learner_id, Mistake.category == category)
                .order_by(Mistake.created_at.desc())
                .limit(limit)
            )).all()
        return [{"original": o, "corrected": c} for o, c in rows]

    async def start_session(self, learner_id: str) -> str:
        async with self._sm() as s:
            ps = PracticeSession(learner_id=learner_id)
            s.add(ps)
            await s.commit()
            return ps.id

    async def end_session(self, session_id: str, turns: int, mistakes: int, barge_ins: int) -> None:
        async with self._sm() as s:
            ps: PracticeSession | None = await s.get(PracticeSession, session_id)
            if ps:
                ps.ended_at = datetime.now(UTC)
                ps.turns, ps.mistakes, ps.barge_ins = turns, mistakes, barge_ins
                await s.commit()

    # ------------------------------------------------------------ anonymous product analytics
    async def record_turn(self, session_id: str, turn_id: int, mode: str, v2v_ms: float | None,
                          code_mixed: bool) -> None:
        async with self._sm() as s:
            s.add(TurnEvent(session_id=session_id, turn_id=turn_id, mode=mode, voice_to_voice_ms=v2v_ms,
                            code_mixed=code_mixed))
            await s.commit()

    async def record_feedback_shown(self, session_id: str, turn_id: int, corrections: int, model: str) -> None:
        async with self._sm() as s:
            s.add(FeedbackEvent(session_id=session_id, turn_id=turn_id, corrections=corrections, model=model[:80]))
            await s.commit()

    async def record_vote(self, session_id: str, turn_id: int, helpful: bool) -> bool:
        async with self._sm() as s:
            res = await s.execute(update(FeedbackEvent)
                                  .where(FeedbackEvent.session_id == session_id, FeedbackEvent.turn_id == turn_id)
                                  .values(helpful=helpful))
            await s.commit()
            return (res.rowcount or 0) > 0

    async def stats(self) -> dict:
        async with self._sm() as s:
            learners = await s.scalar(select(func.count(func.distinct(PracticeSession.learner_id))))
            sessions = await s.scalar(select(func.count()).select_from(PracticeSession))
            turns = await s.scalar(select(func.count()).select_from(TurnEvent))
            voice_turns = await s.scalar(select(func.count()).select_from(TurnEvent).where(TurnEvent.mode == "voice"))
            mixed = await s.scalar(select(func.count()).select_from(TurnEvent).where(TurnEvent.code_mixed.is_(True)))
            corrected = await s.scalar(select(func.count()).select_from(FeedbackEvent)
                                       .where(FeedbackEvent.corrections > 0))
            votes = (await s.execute(select(FeedbackEvent.helpful, func.count()).where(FeedbackEvent.helpful.is_not(None))
                                     .group_by(FeedbackEvent.helpful))).all()
            cats = (await s.execute(select(Mistake.category, func.count()).group_by(Mistake.category)
                                    .order_by(func.count().desc()).limit(5))).all()
            lat = [r[0] for r in (await s.execute(select(TurnEvent.voice_to_voice_ms, TurnEvent.mode)
                                                  .where(TurnEvent.voice_to_voice_ms.is_not(None))
                                                  .order_by(TurnEvent.id.desc()).limit(500))).all()]
        up = sum(n for h, n in votes if h)
        total_votes = sum(n for _, n in votes)
        total_mistakes = sum(n for _, n in cats) or 1
        lat.sort()
        return {
            "learners": learners or 0,
            "sessions": sessions or 0,
            "turns": turns or 0,
            "voice_turns": voice_turns or 0,
            "code_mixed_turns": mixed or 0,
            "sentences_corrected": corrected or 0,
            "feedback_votes": total_votes,
            "feedback_helpful_rate": round(up / total_votes, 3) if total_votes else None,
            "top_mistakes": [{"category": c, "share": round(n / total_mistakes, 3)} for c, n in cats],
            "first_reply_p50_ms": round(lat[len(lat) // 2], 1) if lat else None,
        }
