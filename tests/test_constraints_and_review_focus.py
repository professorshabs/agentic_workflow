"""Global Constraints and Review Focus travel from the judge to the brief and E2E (plan §3.3)."""

from __future__ import annotations

import json
from pathlib import Path

from atlas.pipeline.e2e import generate_e2e_tests
from atlas.pipeline.judge import judge
from atlas.pipeline.render import render_build_brief, render_plan
from atlas.router import ModelRouter
from atlas.schemas import ParsedSpec, Plan, Requirement, ResearchReport, ToolDecision

SPEC = ParsedSpec(
    summary="CSV totals CLI",
    requirements=[
        Requirement(id="R001", title="Read CSV", description="Read a CSV file of amounts."),
        Requirement(id="R002", title="Total", description="Print the total of the amounts."),
    ],
    constraints=["Python 3.11+, standard library only", "Tests must run offline"],
    assumptions=["Amounts use a dot as decimal separator (answered by the user)"],
)


def _router(tmp_path: Path) -> ModelRouter:
    cfg = {
        "roles": {"judge": ["openrouter/test/judge"], "e2e": ["openrouter/test/e2e"]},
        "limits": {"max_tokens": 1000, "timeout_seconds": 30, "max_parallel_calls": 4},
    }
    path = tmp_path / "models.yaml"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return ModelRouter(path)


def _decision(req_id: str) -> dict:
    return {
        "requirement_id": req_id,
        "options": [{"name": "csv module"}, {"name": "pandas"}],
        "pick": "csv module",
        "rationale": "Standard library.",
    }


async def test_judge_collects_edge_cases_round_robin_and_copies_constraints(tmp_path):
    router = _router(tmp_path)
    edge_cases = {
        "R001": ["empty file", "header only", "non-UTF-8 bytes"],
        "R002": ["negative amounts", "empty file", "thousands of rows"],
    }

    async def complete(model, system, user, role=None):
        del model, system, role
        req_id = "R001" if '"id":"R001"' in user.split("TARGET REQUIREMENT:")[1][:40] else "R002"
        return "openrouter/test/judge", json.dumps(
            {"decisions": [_decision(req_id)], "edge_cases": edge_cases[req_id]}
        )

    router.complete = complete  # type: ignore[method-assign]
    plan = await judge(router, SPEC, ResearchReport())

    assert plan.global_constraints == [
        "Python 3.11+, standard library only",
        "Tests must run offline",
        "Amounts use a dot as decimal separator (answered by the user)",
    ]
    # First edge case of each requirement first; duplicates dropped; at most five.
    assert plan.review_focus == [
        "empty file",
        "negative amounts",
        "header only",
        "non-UTF-8 bytes",
        "thousands of rows",
    ]


def _plan() -> Plan:
    return Plan(
        spec=SPEC,
        decisions=[ToolDecision.model_validate(_decision(r.id)) for r in SPEC.requirements],
        tasks=["Write totals.py"],
        global_constraints=["Python 3.11+, standard library only"],
        review_focus=["empty file", "negative amounts"],
    )


def test_brief_and_plan_show_constraints_and_review_focus():
    brief = render_build_brief(_plan())
    assert "## Global constraints" in brief
    assert "- Python 3.11+, standard library only" in brief
    assert "## Review focus" in brief
    assert "- empty file" in brief
    # Review focus comes before the task list, which is what gets trimmed first.
    assert brief.index("## Review focus") < brief.index("## Implementation tasks")

    plan_md = render_plan(_plan())
    assert "## Review focus" in plan_md and "- negative amounts" in plan_md


def test_old_plan_json_without_the_new_fields_still_loads():
    old = _plan().model_dump(mode="json")
    old.pop("global_constraints")
    old.pop("review_focus")
    plan = Plan.model_validate(old)
    assert plan.global_constraints == [] and plan.review_focus == []
    # The brief falls back to the spec's own constraints.
    assert "- Tests must run offline" in render_build_brief(plan)


async def test_e2e_prompt_receives_review_focus_and_constraints(tmp_path):
    router = _router(tmp_path)
    seen: list[str] = []

    async def complete(model, system, user, role=None):
        del model, system, role
        seen.append(user)
        return "openrouter/test/e2e", json.dumps(
            {
                "summary": "s",
                "product_interface": "python -m totals FILE",
                "stack": "python",
                "verifiable": True,
                "scenarios": ["totals"],
                "files": [{"path": "tests/test_e2e_product.py",
                           "content": "def test_r001():\n    assert run() == 3\n"}],
            }
        )

    router.complete = complete  # type: ignore[method-assign]
    await generate_e2e_tests(router, SPEC, plan=_plan())

    (user,) = seen
    assert "REVIEW FOCUS" in user and "negative amounts" in user
    assert "GLOBAL CONSTRAINTS" in user and "standard library only" in user
