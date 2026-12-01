"""Zero-cost structural critics for "is this task really done?" (ADR 0002 C7).

Each critic looks at plain facts (the diff, the last verification command, the stuck
flag) and returns a typed verdict with failure-taxonomy labels for telemetry. They run in
microseconds and never call a model; an LLM judge only runs after they all pass.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import Field

from atlas.engine.base import EngineModel


class FailureTaxonomy(StrEnum):
    MISUNDERSTOOD_INTENTION = "misunderstood_intention"
    INSUFFICIENT_TESTING = "insufficient_testing"
    LOOP_BEHAVIOR = "loop_behavior"
    EMPTY_PATCH = "empty_patch"
    SCOPE_CREEP = "scope_creep"
    TOOL_ERROR = "tool_error"


class CriticVerdict(EngineModel):
    critic: str = ""
    passed: bool
    score: float = 0.0  # 0.0..1.0
    missing: list[str] = Field(default_factory=list)
    taxonomy: list[FailureTaxonomy] = Field(default_factory=list)


class CriticContext(EngineModel):
    """What one step of work produced."""

    objective: str = ""
    final_text: str = ""
    files_changed: list[str] = Field(default_factory=list)
    diff_text: str = ""
    last_verify_command: str | None = None
    last_verify_exit_code: int | None = None
    last_verify_output: str = ""
    edited_after_verify: bool = False
    stuck: bool = False
    tool_errors: int = 0
    out_of_scope_files: list[str] = Field(default_factory=list)
    expects_changes: bool = True


class CriticBase(Protocol):
    name: str

    async def evaluate(self, ctx: CriticContext) -> CriticVerdict: ...


class EmptyPatchCritic:
    """The task asked for changes; were any files actually changed?"""

    name = "empty_patch"

    async def evaluate(self, ctx: CriticContext) -> CriticVerdict:
        if not ctx.expects_changes or ctx.files_changed or ctx.diff_text.strip():
            return CriticVerdict(critic=self.name, passed=True, score=1.0)
        return CriticVerdict(
            critic=self.name,
            passed=False,
            missing=["No files were changed; make the edits the objective asks for."],
            taxonomy=[FailureTaxonomy.EMPTY_PATCH],
        )


class AgentFinishedCritic:
    """A check ran after the last edit, and the agent did not stop because it was stuck."""

    name = "agent_finished"

    async def evaluate(self, ctx: CriticContext) -> CriticVerdict:
        missing: list[str] = []
        taxonomy: list[FailureTaxonomy] = []
        if ctx.stuck:
            missing.append("The previous attempt stopped in a loop; try a different approach.")
            taxonomy.append(FailureTaxonomy.LOOP_BEHAVIOR)
        if ctx.expects_changes and (ctx.last_verify_command is None or ctx.edited_after_verify):
            missing.append("Run the tests (or the relevant check) after your last edit.")
            taxonomy.append(FailureTaxonomy.INSUFFICIENT_TESTING)
        return CriticVerdict(
            critic=self.name,
            passed=not missing,
            score=1.0 if not missing else 0.3,
            missing=missing,
            taxonomy=taxonomy,
        )


class VerifyExitCritic:
    """The last verification command exited 0."""

    name = "verify_exit"

    async def evaluate(self, ctx: CriticContext) -> CriticVerdict:
        if ctx.last_verify_exit_code in (None, 0):
            return CriticVerdict(critic=self.name, passed=True, score=1.0)
        tail = ctx.last_verify_output.strip()[-1000:]
        detail = f"\nOutput tail:\n{tail}" if tail else ""
        return CriticVerdict(
            critic=self.name,
            passed=False,
            missing=[
                f"`{ctx.last_verify_command}` exited with code {ctx.last_verify_exit_code}; "
                f"fix the failures it reports.{detail}"
            ],
            taxonomy=[FailureTaxonomy.INSUFFICIENT_TESTING],
        )


class ScopeCritic:
    """Files outside the requested scope were changed."""

    name = "scope"

    async def evaluate(self, ctx: CriticContext) -> CriticVerdict:
        if not ctx.out_of_scope_files:
            return CriticVerdict(critic=self.name, passed=True, score=1.0)
        listed = ", ".join(ctx.out_of_scope_files[:8])
        return CriticVerdict(
            critic=self.name,
            passed=False,
            score=0.5,
            missing=[f"Revert changes outside the task's scope: {listed}."],
            taxonomy=[FailureTaxonomy.SCOPE_CREEP],
        )


def default_critics() -> list[CriticBase]:
    return [EmptyPatchCritic(), AgentFinishedCritic(), VerifyExitCritic(), ScopeCritic()]


__all__ = [
    "AgentFinishedCritic",
    "CriticBase",
    "CriticContext",
    "CriticVerdict",
    "EmptyPatchCritic",
    "FailureTaxonomy",
    "ScopeCritic",
    "VerifyExitCritic",
    "default_critics",
]
