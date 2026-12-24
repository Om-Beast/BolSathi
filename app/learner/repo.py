"""Learner memory queries. Weak areas are recency-weighted: a mistake from today counts more than one
from last month, so the tutor follows the learner's current struggles."""

import asyncio
from collections import defaultdict
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.learner.db import Learner, Mistake, PracticeSession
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
