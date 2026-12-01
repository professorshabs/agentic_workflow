"""`/goal`: keep working until an objective is really done (ADR 0002 C7).

`GoalController` runs one step at a time through any transport (local Gemma, a cloud
driver, an ACP agent): the caller's `run_step(prompt)` does the work and returns a
`CriticContext`. Structural critics judge it first, at no cost; an optional LLM judge
runs only when they all pass. The controller stops on `done`, on `asked` (the judge needs
the human), or at `max_iterations`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic import Field

from atlas.engine.base import EngineModel
from atlas.engine.critics import (
    CriticBase,
    CriticContext,
    CriticVerdict,
    FailureTaxonomy,
    default_critics,
)


class GoalVerdict(EngineModel):
    decision: Literal["continue", "done", "asked"]
    score: float
    complete: bool
    missing: list[str] = Field(default_factory=list)
    next_prompt: str | None = None
    taxonomy: list[FailureTaxonomy] = Field(default_factory=list)
    question: str | None = None


class GoalRunResult(EngineModel):
    objective: str
    iterations: int
    status: Literal["done", "asked", "max_iterations"]
    verdicts: list[GoalVerdict] = Field(default_factory=list)


JudgeFn = Callable[[str, CriticContext], Awaitable[GoalVerdict]]
StepFn = Callable[[str], Awaitable[CriticContext]]


def _continue_prompt(objective: str, missing: list[str]) -> str:
    items = "\n".join(f"- {m}" for m in missing)
    return (
        f"Keep working on the goal: {objective}\n"
        f"It is not done yet. Still missing:\n{items}\n"
        "Address these, run the relevant checks, then report."
    )


class GoalController:
    def __init__(
        self,
        *,
        critics: list[CriticBase] | None = None,
        judge: JudgeFn | None = None,
    ) -> None:
        self.critics = critics if critics is not None else default_critics()
        self.judge = judge

    async def evaluate(self, objective: str, ctx: CriticContext) -> GoalVerdict:
        verdicts: list[CriticVerdict] = [await c.evaluate(ctx) for c in self.critics]
        failed = [v for v in verdicts if not v.passed]
        if failed:
            missing = [m for v in failed for m in v.missing]
            score = min(v.score for v in verdicts) if verdicts else 0.0
            return GoalVerdict(
                decision="continue",
                score=score,
                complete=False,
                missing=missing,
                next_prompt=_continue_prompt(objective, missing),
                taxonomy=[t for v in failed for t in v.taxonomy],
            )
        if self.judge is None:
            return GoalVerdict(decision="done", score=1.0, complete=True)
        verdict = await self.judge(objective, ctx)
        if verdict.decision == "continue" and verdict.next_prompt is None:
            verdict = verdict.model_copy(
                update={"next_prompt": _continue_prompt(objective, verdict.missing)}
            )
        return verdict

    async def run_until_done(
        self,
        *,
        objective: str,
        max_iterations: int = 5,
        run_step: StepFn,
    ) -> GoalRunResult:
        prompt = objective
        verdicts: list[GoalVerdict] = []
        for iteration in range(1, max(1, max_iterations) + 1):
            ctx = await run_step(prompt)
            if not ctx.objective:
                ctx = ctx.model_copy(update={"objective": objective})
            verdict = await self.evaluate(objective, ctx)
            verdicts.append(verdict)
            if verdict.decision in ("done", "asked"):
                return GoalRunResult(
                    objective=objective, iterations=iteration,
                    status=verdict.decision, verdicts=verdicts,
                )
            prompt = verdict.next_prompt or _continue_prompt(objective, verdict.missing)
        return GoalRunResult(
            objective=objective, iterations=max(1, max_iterations),
            status="max_iterations", verdicts=verdicts,
        )


__all__ = ["GoalController", "GoalRunResult", "GoalVerdict", "JudgeFn", "StepFn"]
