"""Structural critics and the `/goal` controller (C7)."""

from __future__ import annotations

import time

from atlas.engine.critics import (
    AgentFinishedCritic,
    CriticContext,
    EmptyPatchCritic,
    FailureTaxonomy,
    ScopeCritic,
    VerifyExitCritic,
)
from atlas.engine.goal import GoalController, GoalVerdict

DONE = CriticContext(
    files_changed=["a.py"], last_verify_command="pytest -q", last_verify_exit_code=0
)


async def test_empty_patch_is_caught_fast_and_without_a_model():
    started = time.perf_counter()
    verdict = await EmptyPatchCritic().evaluate(CriticContext())
    assert (time.perf_counter() - started) < 0.01
    assert not verdict.passed and verdict.taxonomy == [FailureTaxonomy.EMPTY_PATCH]
    assert (await EmptyPatchCritic().evaluate(CriticContext(expects_changes=False))).passed
    assert (await EmptyPatchCritic().evaluate(CriticContext(diff_text="+x"))).passed


async def test_agent_finished_and_verify_exit():
    unverified = await AgentFinishedCritic().evaluate(CriticContext(files_changed=["a.py"]))
    assert not unverified.passed
    assert FailureTaxonomy.INSUFFICIENT_TESTING in unverified.taxonomy
    stale = await AgentFinishedCritic().evaluate(
        DONE.model_copy(update={"edited_after_verify": True})
    )
    assert not stale.passed
    stuck = await AgentFinishedCritic().evaluate(DONE.model_copy(update={"stuck": True}))
    assert FailureTaxonomy.LOOP_BEHAVIOR in stuck.taxonomy
    assert (await AgentFinishedCritic().evaluate(DONE)).passed
    failing = await VerifyExitCritic().evaluate(
        DONE.model_copy(update={"last_verify_exit_code": 1})
    )
    assert not failing.passed and "exited with code 1" in failing.missing[0]
    scope = await ScopeCritic().evaluate(DONE.model_copy(update={"out_of_scope_files": ["x"]}))
    assert scope.taxonomy == [FailureTaxonomy.SCOPE_CREEP]


async def test_goal_controller_iterates_until_done():
    steps = [CriticContext(), CriticContext(files_changed=["a.py"]), DONE]
    prompts: list[str] = []

    async def run_step(prompt: str) -> CriticContext:
        prompts.append(prompt)
        return steps[len(prompts) - 1]

    result = await GoalController().run_until_done(
        objective="add login", max_iterations=5, run_step=run_step
    )
    assert result.status == "done" and result.iterations == 3
    assert prompts[0] == "add login"
    assert "No files were changed" in prompts[1]
    assert "Run the tests" in prompts[2]
    assert [v.decision for v in result.verdicts] == ["continue", "continue", "done"]


async def test_goal_controller_stops_at_max_iterations_and_on_asked():
    async def never(prompt: str) -> CriticContext:
        return CriticContext()

    capped = await GoalController().run_until_done(objective="x", max_iterations=2,
                                                   run_step=never)
    assert capped.status == "max_iterations" and capped.iterations == 2

    judged: list[str] = []

    async def judge(objective, ctx) -> GoalVerdict:
        judged.append(objective)
        return GoalVerdict(decision="asked", score=0.6, complete=False,
                           question="Which database?")

    async def good(prompt: str) -> CriticContext:
        return DONE

    asked = await GoalController(judge=judge).run_until_done(objective="y", run_step=good)
    assert asked.status == "asked" and asked.verdicts[-1].question == "Which database?"
    assert judged == ["y"]


async def test_judge_runs_only_after_structural_critics_pass():
    calls: list[str] = []

    async def judge(objective, ctx) -> GoalVerdict:
        calls.append(objective)
        return GoalVerdict(decision="continue", score=0.4, complete=False,
                           missing=["handle the empty-password case"])

    controller = GoalController(judge=judge)
    early = await controller.evaluate("z", CriticContext())
    assert early.decision == "continue" and calls == []
    later = await controller.evaluate("z", DONE)
    assert calls == ["z"] and "empty-password" in (later.next_prompt or "")
