"""Session-planner agent: reads the learner's memory through tools and plans today's practice.

A bounded loop (max steps, max tool calls) with a deterministic fallback, so a misbehaving model can
cost at most a few calls and the learner always gets a usable plan.
"""

import json
import logging
import re
import time

from pydantic import BaseModel, Field, ValidationError

from app.learner.repo import LearnerRepo
from app.learner.tools import DRILL_BANK, ToolRegistry
from app.providers.base import AgentMessage, ToolCallingLLM
from app.tutor.prompts import PLANNER_SYSTEM_PROMPT

log = logging.getLogger(__name__)


class SessionPlan(BaseModel):
    goal: str = Field(max_length=200)
    focus_categories: list[str] = Field(default_factory=list, max_length=3)
    drills: list[str] = Field(default_factory=list, max_length=5)
    opening_line: str = Field(max_length=300)
    source: str = "agent"
    trace: list[dict] = Field(default_factory=list)


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in model output")
    return json.loads(match.group(0))


class PlannerAgent:
    def __init__(self, llm: ToolCallingLLM, repo: LearnerRepo, max_steps: int = 5, max_tool_calls: int = 4) -> None:
        self.llm = llm
        self.repo = repo
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls

    async def plan(self, learner_id: str, level: str) -> SessionPlan:
        tools = ToolRegistry(self.repo, learner_id)
        messages = [AgentMessage(role="user", text=f"Plan today's session. Learner level: {level}.")]
        trace: list[dict] = []
        tool_calls = 0
        for step in range(self.max_steps):
            t0 = time.perf_counter()
            try:
                out = await self.llm.step(PLANNER_SYSTEM_PROMPT, messages, tools.specs)
            except Exception as e:  # noqa: BLE001
                log.warning("planner llm failed: %s", e)
                trace.append({"step": step, "error": str(e)[:200]})
                break
            if out.tool_calls:
                messages.append(AgentMessage(role="assistant", tool_calls=out.tool_calls))
                for call in out.tool_calls:
                    tool_calls += 1
                    if tool_calls > self.max_tool_calls:
                        result = {"error": "tool budget exhausted; answer now with the JSON plan"}
                    else:
                        result = await tools.execute(call.name, call.args)
                    trace.append({"step": step, "tool": call.name, "args": call.args,
                                  "ok": "error" not in result, "ms": round((time.perf_counter() - t0) * 1000, 1)})
                    messages.append(AgentMessage(role="tool", tool_name=call.name, tool_result=result))
                continue
            try:
                plan = SessionPlan.model_validate(_extract_json(out.text or ""))
                plan.source, plan.trace = "agent", trace
                return plan
            except (ValueError, ValidationError) as e:
                trace.append({"step": step, "error": f"bad final answer: {str(e)[:120]}"})
                messages.append(AgentMessage(role="user", text="Answer with only the JSON object described."))
        return await self._fallback(learner_id, trace)

    async def _fallback(self, learner_id: str, trace: list[dict]) -> SessionPlan:
        areas = [a["category"] for a in await self.repo.weak_areas(learner_id, 2)]
        if not areas:  # brand-new learner: a warm-up, not a "weak area" we have no evidence for
            return SessionPlan(
                goal="Warm-up: speak freely so Sathi can learn your level",
                focus_categories=["fluency"],
                drills=DRILL_BANK["other"][:3],
                opening_line="Hi, I'm Sathi! Tell me a little about yourself. What do you do?",
                source="fallback", trace=trace,
            )
        return SessionPlan(
            goal=f"Practice {areas[0].replace('_', ' ')} in everyday conversation",
            focus_categories=areas,
            drills=DRILL_BANK.get(areas[0], DRILL_BANK["other"])[:3],
            opening_line="Hi! Let's practice speaking. Tell me, how was your day today?",
            source="fallback",
            trace=trace,
        )
