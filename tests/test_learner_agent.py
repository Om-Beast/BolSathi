from datetime import UTC, datetime, timedelta

import pytest

from app.learner.agent import PlannerAgent
from app.learner.db import Mistake, init_db, make_engine, make_sessionmaker
from app.learner.repo import LearnerRepo
from app.learner.tools import ToolRegistry
from app.providers.base import AgentStep, ToolCall
from app.providers.fakes import FakeToolLLM
from app.tutor.schemas import Correction, ErrorCategory


@pytest.fixture
async def repo(tmp_path):
    engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/m.db")
    await init_db(engine)
    yield LearnerRepo(make_sessionmaker(engine))
    await engine.dispose()


def corr(cat: ErrorCategory) -> Correction:
    return Correction(original="x y", corrected="x z", category=cat, explanation_hi="...")


async def test_weak_areas_are_recency_weighted(repo):
    learner = await repo.create_learner()
    old = datetime.now(UTC) - timedelta(days=60)
    async with repo._sm() as s:  # five old article mistakes
        s.add_all(Mistake(learner_id=learner.id, category="article", original="a", corrected="an", created_at=old)
                  for _ in range(5))
        await s.commit()
    await repo.log_mistakes(learner.id, [corr(ErrorCategory.TENSE), corr(ErrorCategory.TENSE)])
    areas = await repo.weak_areas(learner.id)
    assert areas[0]["category"] == "tense"  # 2 fresh mistakes outweigh 5 two-month-old ones
    assert {a["category"] for a in areas} == {"tense", "article"}


async def test_tools_validate_args_and_are_scoped_to_learner(repo):
    a, b = await repo.create_learner(), await repo.create_learner()
    await repo.log_mistakes(b.id, [corr(ErrorCategory.TENSE)])
    tools = ToolRegistry(repo, a.id)
    assert (await tools.execute("get_weak_areas", {"top_k": 3}))["areas"] == []  # b's data invisible
    assert "error" in await tools.execute("get_weak_areas", {"top_k": 99})
    assert "error" in await tools.execute("delete_everything", {})
    drill = await tools.execute("make_drill", {"category": "tense", "count": 2})
    assert len(drill["drills"]) == 2


async def test_planner_agent_happy_path(repo):
    learner = await repo.create_learner()
    await repo.log_mistakes(learner.id, [corr(ErrorCategory.PREPOSITION)])
    plan = await PlannerAgent(FakeToolLLM(), repo).plan(learner.id, "B1")
    assert plan.source == "agent"
    assert plan.focus_categories[0] == "preposition"
    assert len(plan.drills) == 3
    assert [t["tool"] for t in plan.trace] == ["get_weak_areas", "make_drill"]


class LoopingLLM:
    name = "looping"

    async def step(self, system, messages, tools):
        return AgentStep(tool_calls=[ToolCall(name="get_weak_areas", args={})])


class GarbageLLM:
    name = "garbage"

    async def step(self, system, messages, tools):
        return AgentStep(text="sure! here is your plan :)")


@pytest.mark.parametrize("llm", [LoopingLLM(), GarbageLLM()])
async def test_planner_is_bounded_and_falls_back(repo, llm):
    learner = await repo.create_learner()
    plan = await PlannerAgent(llm, repo, max_steps=4, max_tool_calls=2).plan(learner.id, "A2")
    assert plan.source == "fallback" and plan.opening_line and plan.drills
    assert sum(1 for t in plan.trace if t.get("tool")) <= 4
