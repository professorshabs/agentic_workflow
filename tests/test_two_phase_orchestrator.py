"""Cloud planner → local executor with repair hand-back (C5)."""

from __future__ import annotations

import asyncio

import pytest

from atlas.engine.orchestrator import (
    MAX_STEP_INSTRUCTION_CHARS,
    OrchestratorPlan,
    OrchestratorStep,
    StepOutcome,
    TwoPhaseOrchestrator,
)


def _plan() -> OrchestratorPlan:
    return OrchestratorPlan(
        goal="todo app",
        steps=[
            OrchestratorStep(step_id="1", title="models", target_files=["models.py"],
                             instructions="write models", verify_command="pytest -q t1"),
            OrchestratorStep(step_id="2", title="api", target_files=["api.py"],
                             instructions="write api " + "x" * 30_000,
                             verify_command="pytest -q t2"),
        ],
    )


async def test_stuck_step_is_repaired_and_finished_locally(tmp_path):
    executed: list[str] = []
    repaired: list[str] = []
    running = {"n": 0, "max": 0}

    async def plan_fn(goal, digest):
        assert digest == "DIGEST"
        return _plan()

    async def execute(step):
        running["n"] += 1
        running["max"] = max(running["max"], running["n"])
        await asyncio.sleep(0.01)
        running["n"] -= 1
        executed.append(step.step_id)
        (tmp_path / f"{step.step_id}.txt").write_text("done")
        if step.step_id == "2":
            return StepOutcome(step_id="2", ok=False, stuck=True, summary="looping")
        return StepOutcome(step_id=step.step_id, ok=True, files_changed=[f"{step.step_id}.txt"])

    async def verify(cmd):
        return 0, "exit_code=0"

    async def repair(step, failure):
        repaired.append(failure)
        return step.model_copy(update={"step_id": "2r", "instructions": "smaller api step"})

    result = await TwoPhaseOrchestrator(
        plan_fn=plan_fn, execute_fn=execute, verify_fn=verify, repair_fn=repair,
        digest_fn=lambda ws: "DIGEST",
    ).run(goal="todo app", workspace_root=tmp_path)
    assert result.completed and result.repairs == 1 and result.escalations == 0
    assert executed == ["1", "2", "2r"]
    assert (tmp_path / "1.txt").exists()  # step 1's work was never discarded
    assert "local model got stuck" in repaired[0] and "looping" in repaired[0]
    assert running["max"] == 1  # never two local steps at once
    assert len(result.plan.steps[1].instructions) <= MAX_STEP_INSTRUCTION_CHARS
    assert [o.attempt for o in result.outcomes] == [1, 1, 2]


async def test_failed_verify_then_escalation_to_cloud():
    async def plan_fn(goal, digest):
        return OrchestratorPlan(goal=goal, steps=[OrchestratorStep(
            step_id="1", title="t", instructions="i", verify_command="pytest -q")])

    async def execute(step):
        return StepOutcome(step_id=step.step_id, ok=True)

    codes = iter([1, 1, 1, 0])

    async def verify(cmd):
        code = next(codes)
        return code, f"exit_code={code}\nFAILED test_x"

    async def repair(step, failure):
        assert "exited 1" in failure and "FAILED test_x" in failure
        return step

    async def cloud(step):
        return StepOutcome(step_id=step.step_id, ok=True, summary="cloud fixed it")

    result = await TwoPhaseOrchestrator(
        plan_fn=plan_fn, execute_fn=execute, verify_fn=verify, repair_fn=repair,
        escalate_fn=cloud,
    ).run(goal="g", workspace_root=None, max_repair_rounds=2)  # type: ignore[arg-type]
    assert result.completed and result.repairs == 2 and result.escalations == 1
    assert result.outcomes[-1].executor == "cloud"


async def test_unrecoverable_step_stops_the_run():
    async def plan_fn(goal, digest):
        return _plan()

    async def execute(step):
        return StepOutcome(step_id=step.step_id, ok=step.step_id == "1")

    result = await TwoPhaseOrchestrator(plan_fn=plan_fn, execute_fn=execute).run(
        goal="g", workspace_root=None  # type: ignore[arg-type]
    )
    assert not result.completed and result.failed_step == "2"


async def test_empty_orchestrator_plan_is_rejected_and_cannot_succeed(tmp_path):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        OrchestratorPlan(goal="g", steps=[])

    async def empty_plan(_goal: str, _digest: str) -> OrchestratorPlan:
        return OrchestratorPlan.model_construct(goal="g", steps=[])

    async def never_run(_step: OrchestratorStep):
        raise AssertionError("execute_fn must not run")

    orch = TwoPhaseOrchestrator(plan_fn=empty_plan, execute_fn=never_run)
    res = await orch.run(goal="g", workspace_root=tmp_path)
    assert not res.completed and res.failed_step == "plan"
