"""Two-phase build: a cloud planner splits the work, local Gemma executes it (ADR 0002 C5).

1. The planner (cloud, read-only) reads the goal and the repo digest and returns small,
   ordered steps (each at most ~4k tokens of instructions, a few target files, and a
   verify command when there are tests).
2. Each step runs on the single local model, strictly one at a time (a 24 GB machine
   cannot hold two 12B contexts), followed by its verify command.
3. A step that gets stuck or fails verification goes back to the planner with only a
   compact failure summary for a targeted repair step, up to `max_repair_rounds`. If that
   fails too, only that step is escalated to a cloud executor (when one is configured).
   Finished steps are never thrown away: their files stay on disk.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from pydantic import Field

from atlas.engine.base import EngineModel

MAX_STEP_INSTRUCTION_CHARS = 16_000  # ~4k tokens for the local 12B model


class OrchestratorStep(EngineModel):
    step_id: str
    title: str
    target_files: list[str] = Field(default_factory=list)
    instructions: str  # <= ~4,000 tokens for local 12B Gemma
    verify_command: str | None = None


class OrchestratorPlan(EngineModel):
    goal: str
    steps: list[OrchestratorStep] = Field(min_length=1)


class StepOutcome(EngineModel):
    step_id: str
    ok: bool
    stuck: bool = False
    summary: str = ""
    files_changed: list[str] = Field(default_factory=list)
    verify_exit_code: int | None = None
    verify_output: str = ""
    executor: Literal["local", "cloud"] = "local"
    attempt: int = 1


class OrchestratorResult(EngineModel):
    goal: str
    plan: OrchestratorPlan
    outcomes: list[StepOutcome] = Field(default_factory=list)
    completed: bool = False
    repairs: int = 0
    escalations: int = 0
    failed_step: str | None = None


PlanFn = Callable[[str, str], Awaitable[OrchestratorPlan]]
RepairFn = Callable[[OrchestratorStep, str], Awaitable[OrchestratorStep]]
ExecuteFn = Callable[[OrchestratorStep], Awaitable[StepOutcome]]
VerifyFn = Callable[[str], Awaitable[tuple[int, str]]]
DigestFn = Callable[[Path], str]


def _clip_step(step: OrchestratorStep) -> OrchestratorStep:
    if len(step.instructions) <= MAX_STEP_INSTRUCTION_CHARS:
        return step
    clipped = step.instructions[: MAX_STEP_INSTRUCTION_CHARS - 40].rstrip()
    return step.model_copy(update={"instructions": clipped + "\n[... instructions clipped]"})


def failure_summary(step: OrchestratorStep, outcome: StepOutcome, *, max_chars: int = 3_000) -> str:
    """What went wrong, compactly: no transcripts, just the facts a planner needs."""
    parts = [f"Step {step.step_id} ({step.title}) did not finish."]
    if outcome.stuck:
        parts.append("The local model got stuck in a loop.")
    if outcome.summary:
        parts.append(f"Its last words: {outcome.summary[:600]}")
    if outcome.files_changed:
        parts.append("Files it changed: " + ", ".join(outcome.files_changed[:12]))
    if outcome.verify_exit_code not in (None, 0):
        tail = outcome.verify_output[-1500:]
        parts.append(f"`{step.verify_command}` exited {outcome.verify_exit_code}:\n{tail}")
    text = "\n".join(parts)
    return text[:max_chars]


class TwoPhaseOrchestrator:
    def __init__(
        self,
        *,
        plan_fn: PlanFn,
        execute_fn: ExecuteFn,
        verify_fn: VerifyFn | None = None,
        repair_fn: RepairFn | None = None,
        escalate_fn: ExecuteFn | None = None,
        digest_fn: DigestFn | None = None,
    ) -> None:
        self.plan_fn = plan_fn
        self.execute_fn = execute_fn
        self.verify_fn = verify_fn
        self.repair_fn = repair_fn
        self.escalate_fn = escalate_fn
        self.digest_fn = digest_fn
        self._local_lock = asyncio.Lock()  # one local step at a time, always

    async def _attempt(
        self, step: OrchestratorStep, *, attempt: int, cloud: bool = False
    ) -> StepOutcome:
        runner = self.escalate_fn if cloud and self.escalate_fn else self.execute_fn
        if cloud:
            outcome = await runner(step)
        else:
            async with self._local_lock:
                outcome = await runner(step)
        outcome = outcome.model_copy(
            update={"attempt": attempt, "executor": "cloud" if cloud else outcome.executor}
        )
        if outcome.ok and step.verify_command and self.verify_fn is not None:
            code, output = await self.verify_fn(step.verify_command)
            outcome = outcome.model_copy(
                update={"verify_exit_code": code, "verify_output": output[-4000:], "ok": code == 0}
            )
        return outcome

    async def run(
        self, *, goal: str, workspace_root: Path, max_repair_rounds: int = 2
    ) -> OrchestratorResult:
        digest = self.digest_fn(workspace_root) if self.digest_fn is not None else ""
        plan = await self.plan_fn(goal, digest)
        plan = plan.model_copy(update={"steps": [_clip_step(s) for s in plan.steps]})
        result = OrchestratorResult(goal=goal, plan=plan)
        if not plan.steps:
            result.failed_step = "plan"
            return result
        for step in plan.steps:
            outcome = await self._attempt(step, attempt=1)
            result.outcomes.append(outcome)
            current = step
            rounds = 0
            while not outcome.ok and self.repair_fn is not None and rounds < max_repair_rounds:
                rounds += 1
                result.repairs += 1
                current = _clip_step(
                    await self.repair_fn(current, failure_summary(current, outcome))
                )
                outcome = await self._attempt(current, attempt=rounds + 1)
                result.outcomes.append(outcome)
            if not outcome.ok and self.escalate_fn is not None:
                result.escalations += 1
                outcome = await self._attempt(current, attempt=rounds + 2, cloud=True)
                result.outcomes.append(outcome)
            if not outcome.ok:
                result.failed_step = step.step_id
                return result
        result.completed = True
        return result


__all__ = [
    "MAX_STEP_INSTRUCTION_CHARS",
    "OrchestratorPlan",
    "OrchestratorResult",
    "OrchestratorStep",
    "StepOutcome",
    "TwoPhaseOrchestrator",
    "failure_summary",
]
