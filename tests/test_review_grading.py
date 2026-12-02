"""Graded supervisor findings, scoped re-reviews and the run ledger (plan §3.7–3.8)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from atlas import runner as runner_mod
from atlas.pipeline import build as build_mod
from atlas.pipeline.build import _verdict_from_output, merge_supervisor_reviews
from atlas.pipeline.run_ledger import RunLedger
from atlas.router import ModelRouter
from atlas.runner import run_build
from atlas.schemas import (
    CheckResult,
    GeneratedApp,
    GeneratedFile,
    ParsedSpec,
    PatchResult,
    Plan,
    Requirement,
    SupervisorOutput,
    ToolDecision,
    VerificationRound,
)


def _out(approved: bool, *findings: dict, issues: list[str] | None = None) -> SupervisorOutput:
    return SupervisorOutput(
        approved=approved,
        summary="review",
        issues=issues or [],
        findings=list(findings),
        strengths=["clear CLI"],
        declined_to_judge=["Windows paths — spec targets macOS"],
    )


def test_minor_findings_alone_approve_and_are_deferred():
    verdict = _verdict_from_output(
        "opus", "opus", "claude_code",
        _out(False, {"severity": "minor", "problem": "rename helper", "file": "app.py"}),
    )
    assert verdict.approved is True
    assert verdict.issues == [] and verdict.improvement_plan == []
    assert verdict.deferred_minors == ["MINOR (app.py): rename helper"]


def test_blocking_finding_rejects_even_when_the_reviewer_approved():
    verdict = _verdict_from_output(
        "neon", "neon", "agy",
        _out(True, {"severity": "critical", "problem": "crashes on empty file",
                    "file": "app.py", "line": 3, "fix": "return 0 for no rows"}),
    )
    assert verdict.approved is False
    assert verdict.issues == [
        "CRITICAL (app.py:3): crashes on empty file Fix: return 0 for no rows"
    ]
    assert verdict.improvement_plan == ["return 0 for no rows"]


def test_minor_tied_to_a_requirement_is_regraded_important():
    verdict = _verdict_from_output(
        "opus", "opus", "claude_code",
        _out(True, {"severity": "minor", "problem": "R002 total ignores negatives",
                    "requirement_id": "R002"}),
    )
    assert verdict.approved is False
    assert verdict.issues[0].startswith("IMPORTANT [R002]")


def test_reviewer_without_graded_findings_keeps_its_own_verdict():
    verdict = _verdict_from_output(
        "opus", "opus", "claude_code", _out(False, issues=["missing tests for R001"])
    )
    assert verdict.approved is False and verdict.issues == ["missing tests for R001"]


def test_merge_carries_deferred_minors_and_declined_items():
    a = _verdict_from_output("opus", "o", "claude_code",
                             _out(True, {"severity": "minor", "problem": "typo in README"}))
    b = _verdict_from_output("neon", "n", "agy",
                             _out(True, {"severity": "minor", "problem": "typo in README"}))
    review = merge_supervisor_reviews([a, b])
    assert review.approved is True
    assert review.deferred_minors == ["[opus, neon] MINOR: typo in README"]
    assert review.declined_to_judge == ["[opus, neon] Windows paths — spec targets macOS"]


def test_run_ledger_records_rulings_and_minors(tmp_path):
    ledger = RunLedger(tmp_path / "ledger.md", run_id="r1", spec_path="specs/x.md")
    ledger.note("Fix round 1/3: off by one")
    ledger.ruling("reverted fix round 2", "made things worse", "round discarded")
    ledger.minor("rename helper")
    again = RunLedger(tmp_path / "ledger.md", run_id="r1", spec_path="specs/x.md")
    assert again.rulings() == ["reverted fix round 2 — made things worse — round discarded"]
    assert again.minors() == ["rename helper"]
    assert (tmp_path / "ledger.md").read_text().startswith("# Run ledger — run r1")


async def test_supervise_app_sends_a_scoped_payload_on_re_review(tmp_path):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n  supervisor: [openrouter/s]\n  fixer: [openrouter/f]\n"
        "limits:\n  max_parallel_calls: 2\n  max_tokens: 1000\n  timeout_seconds: 10\n"
        "backends:\n  supervisor:\n    enabled: true\n    reviewers:\n"
        "      - {name: neon, type: openrouter, model: openrouter/s}\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg)
    seen: list[dict] = []

    async def complete_structured(model, system, user, role=None, json_schema=None,
                                  use_harness=True, **kwargs):
        seen.append(json.loads(user))
        return "openrouter/s", json.dumps({"approved": True, "summary": "ok", "findings": []})

    router.complete_structured = complete_structured  # type: ignore[method-assign]
    spec = ParsedSpec(summary="s", requirements=[Requirement(id="R001", title="t",
                                                             description="d")])
    (tmp_path / "app.py").write_text("x = 1\n")
    vround = VerificationRound(round_number=2, passed=True, stack_detected="python", checks=[])

    await build_mod.supervise_app(router, spec, tmp_path, vround)
    await build_mod.supervise_app(
        router, spec, tmp_path, vround,
        open_findings=["CRITICAL (app.py:1): crashes"], fix_diff="-x = 0\n+x = 1\n",
        fix_diagnosis="guard empty input",
    )

    first, second = seen
    assert "review_scope" not in first
    assert second["review_scope"] == "re-review"
    assert second["open_findings"] == ["CRITICAL (app.py:1): crashes"]
    assert second["fix_diff"].startswith("-x = 0")
    assert second["fix_diagnosis"] == "guard empty input"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
async def test_run_rereviews_with_open_findings_and_reports_decisions(tmp_path, monkeypatch):
    spec = ParsedSpec(summary="Demo", requirements=[Requirement(id="R001", title="Run",
                                                                description="Runs")])
    plan = Plan(
        spec=spec,
        decisions=[ToolDecision(requirement_id="R001", options=[{"name": "stdlib"},
                                                                {"name": "alt"}],
                                pick="stdlib", rationale="Small", confidence="medium")],
    )
    from_run = tmp_path / "prev_run"
    from_run.mkdir()
    (from_run / "spec.json").write_text(spec.model_dump_json(), encoding="utf-8")
    (from_run / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    spec_file = tmp_path / "spec.md"
    spec_file.write_text("# Demo\n", encoding="utf-8")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/b]\n  fixer: [openrouter/f]\n  supervisor: [openrouter/s]\n"
        "limits:\n  max_parallel_calls: 2\n  max_tokens: 1000\n  timeout_seconds: 10\n"
        "  max_fix_rounds: 3\n"
        "verification:\n  require_e2e_tests: false\n"
        "pipeline:\n  product_history: true\n"
        "backends:\n  supervisor:\n    enabled: true\n    reviewers:\n"
        "      - {name: neon, type: openrouter, model: openrouter/s}\n",
        encoding="utf-8",
    )

    async def fake_build(*args, **kwargs):
        return GeneratedApp(summary="b", stack="python",
                            files=[GeneratedFile(path="app.py", content="x = 0\n")])

    async def fake_verify(app_dir: Path):
        return "python", [CheckResult(name="pytest", command="pytest", passed=True,
                                      exit_code=0)]

    reviews: list[dict] = []

    async def fake_supervise(router, spec, app_dir, vround, *, plan=None, **kwargs):
        reviews.append(kwargs)
        if len(reviews) == 1:
            out = _out(False, {"severity": "important", "problem": "x must be 1",
                               "file": "app.py", "fix": "set x = 1"})
        else:
            out = _out(True, {"severity": "minor", "problem": "add a docstring"})
        return merge_supervisor_reviews([_verdict_from_output("neon", "s", "openrouter", out)])

    async def fake_fix(*args, **kwargs):
        return PatchResult(diagnosis="set x to 1", root_cause="x hard-coded",
                           evidence=["app.py:1"],
                           files=[GeneratedFile(path="app.py", content="x = 1\n")])

    monkeypatch.setattr(runner_mod, "build_app", fake_build)
    monkeypatch.setattr(runner_mod, "supervise_app", fake_supervise)
    monkeypatch.setattr(runner_mod, "fix_app", fake_fix)

    await run_build(spec_file, tmp_path / "runs", tmp_path / "app" / "demo", config_path=cfg,
                    from_run=from_run, verify_fn=fake_verify,
                    ledger_path=tmp_path / "usage" / "ledger.jsonl")

    first, second = reviews
    assert "open_findings" not in first
    assert second["open_findings"] == ["IMPORTANT (app.py): x must be 1 Fix: set x = 1"]
    assert second["fix_diagnosis"] == "set x to 1"
    assert "+x = 1" in second["fix_diff"]

    [out_dir] = list((tmp_path / "runs").iterdir())
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## Decisions made for you" in report
    assert "R001 uses stdlib — Small — medium confidence" in report
    assert "## Deferred minors" in report and "MINOR: add a docstring" in report
    ledger = (out_dir / "ledger.md").read_text(encoding="utf-8")
    assert "Fix round 1/3" in ledger and "Supervisor re-review scoped to 1" in ledger


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
async def test_supervisor_changes_requested_still_runs_fixer_after_verify_exhausts_max_fix_rounds(
    tmp_path, monkeypatch
):
    spec = ParsedSpec(summary="Demo", requirements=[Requirement(id="R001", title="Run",
                                                                description="Runs")])
    plan = Plan(
        spec=spec,
        decisions=[
            ToolDecision(
                requirement_id="R001",
                options=[{"name": "stdlib"}, {"name": "alt"}],
                pick="stdlib",
                rationale="Small",
                confidence="medium",
            )
        ],
    )
    from_run = tmp_path / "prev_run"
    from_run.mkdir()
    (from_run / "spec.json").write_text(spec.model_dump_json(), encoding="utf-8")
    (from_run / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    spec_file = tmp_path / "spec.md"
    spec_file.write_text("# Demo\n", encoding="utf-8")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/b]\n  fixer: [openrouter/f]\n  supervisor: [openrouter/s]\n"
        "limits:\n  max_parallel_calls: 2\n  max_tokens: 1000\n  timeout_seconds: 10\n"
        "  max_fix_rounds: 2\n  max_review_fix_rounds: 2\n"
        "verification:\n  require_e2e_tests: false\n"
        "pipeline:\n  product_history: true\n"
        "backends:\n  supervisor:\n    enabled: true\n    reviewers:\n"
        "      - {name: neon, type: openrouter, model: openrouter/s}\n",
        encoding="utf-8",
    )

    async def fake_build(*args, **kwargs):
        return GeneratedApp(summary="b", stack="python",
                            files=[GeneratedFile(path="app.py", content="x = 0\n")])

    verify_calls = 0

    async def fake_verify(app_dir: Path):
        nonlocal verify_calls
        verify_calls += 1
        if verify_calls <= 2:
            return "python", [
                CheckResult(
                    name="pytest",
                    command="pytest",
                    passed=False,
                    exit_code=1,
                    stderr=f"AssertionError step {verify_calls}",
                )
            ]
        return "python", [CheckResult(name="pytest", command="pytest", passed=True, exit_code=0)]

    reviews: list[dict] = []

    async def fake_supervise(router, spec, app_dir, vround, *, plan=None, **kwargs):
        reviews.append(kwargs)
        if len(reviews) == 1:
            out = _out(False, {"severity": "important", "problem": "x must be 3",
                               "file": "app.py", "fix": "set x = 3"})
        else:
            out = _out(True)
        return merge_supervisor_reviews([_verdict_from_output("neon", "s", "openrouter", out)])

    fix_inputs: list[list[str]] = []

    async def fake_fix(router, spec, app_dir, vround, *args, **kwargs):
        fix_inputs.append([c.name for c in vround.checks if not c.passed])
        val = len(fix_inputs)
        return PatchResult(
            diagnosis=f"set x to {val}",
            root_cause="wrong value",
            evidence=["app.py:1"],
            files=[GeneratedFile(path="app.py", content=f"x = {val}\n")],
        )

    monkeypatch.setattr(runner_mod, "build_app", fake_build)
    monkeypatch.setattr(runner_mod, "supervise_app", fake_supervise)
    monkeypatch.setattr(runner_mod, "fix_app", fake_fix)

    out_dir = await run_build(
        spec_file,
        tmp_path / "runs",
        tmp_path / "app" / "demo",
        config_path=cfg,
        from_run=from_run,
        verify_fn=fake_verify,
        ledger_path=tmp_path / "usage" / "ledger.jsonl",
    )

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "verified"
    assert len(reviews) == 2
    assert len(fix_inputs) == 3
    assert fix_inputs[2] == ["supervisor-review"]
    assert manifest["fix_rounds"] == 3


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
async def test_review_fix_loop_stops_after_max_review_fix_rounds_and_skips_rereview_on_revert(
    tmp_path, monkeypatch
):
    spec = ParsedSpec(summary="Demo", requirements=[Requirement(id="R001", title="Run",
                                                                description="Runs")])
    plan = Plan(
        spec=spec,
        decisions=[
            ToolDecision(
                requirement_id="R001",
                options=[{"name": "stdlib"}, {"name": "alt"}],
                pick="stdlib",
                rationale="Small",
                confidence="medium",
            )
        ],
    )
    from_run = tmp_path / "prev_run"
    from_run.mkdir()
    (from_run / "spec.json").write_text(spec.model_dump_json(), encoding="utf-8")
    (from_run / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    spec_file = tmp_path / "spec.md"
    spec_file.write_text("# Demo\n", encoding="utf-8")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/b]\n  fixer: [openrouter/f]\n  supervisor: [openrouter/s]\n"
        "limits:\n  max_parallel_calls: 2\n  max_tokens: 1000\n  timeout_seconds: 10\n"
        "  max_fix_rounds: 1\n  max_review_fix_rounds: 2\n"
        "verification:\n  require_e2e_tests: false\n"
        "pipeline:\n  product_history: true\n"
        "backends:\n  supervisor:\n    enabled: true\n    reviewers:\n"
        "      - {name: neon, type: openrouter, model: openrouter/s}\n",
        encoding="utf-8",
    )

    async def fake_build(*args, **kwargs):
        return GeneratedApp(summary="b", stack="python",
                            files=[GeneratedFile(path="app.py", content="x = 0\n")])

    async def fake_verify(app_dir: Path):
        text = (app_dir / "app.py").read_text(encoding="utf-8")
        if "x = -1" in text:
            return "python", [
                CheckResult(name="pytest", command="pytest", passed=False, exit_code=1,
                            stderr="negative x forbidden")
            ]
        return "python", [CheckResult(name="pytest", command="pytest", passed=True, exit_code=0)]

    reviews: list[dict] = []

    async def fake_supervise(router, spec, app_dir, vround, *, plan=None, **kwargs):
        reviews.append(kwargs)
        out = _out(False, {"severity": "important", "problem": f"still wrong #{len(reviews)}",
                           "file": "app.py", "fix": "fix x"})
        return merge_supervisor_reviews([_verdict_from_output("neon", "s", "openrouter", out)])

    fix_inputs: list[list[str]] = []

    async def fake_fix(router, spec, app_dir, vround, *args, **kwargs):
        fix_inputs.append([c.name for c in vround.checks if not c.passed])
        # First review-fix round breaks pytest (triggers revert to review_sha);
        # second review-fix round passes pytest cleanly.
        val = -1 if len(fix_inputs) == 1 else len(fix_inputs)
        return PatchResult(
            diagnosis=f"try {val}",
            root_cause="wrong value",
            evidence=["app.py:1"],
            files=[GeneratedFile(path="app.py", content=f"x = {val}\n")],
        )

    monkeypatch.setattr(runner_mod, "build_app", fake_build)
    monkeypatch.setattr(runner_mod, "supervise_app", fake_supervise)
    monkeypatch.setattr(runner_mod, "fix_app", fake_fix)

    out_dir = await run_build(
        spec_file,
        tmp_path / "runs",
        tmp_path / "app" / "demo",
        config_path=cfg,
        from_run=from_run,
        verify_fn=fake_verify,
        ledger_path=tmp_path / "usage" / "ledger.jsonl",
    )

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "verification_failed"
    # Review #1 -> Fix #1 (reverted, so skip redundant review) -> Fix #2 -> Review #2 -> stop.
    assert len(fix_inputs) == 2
    assert fix_inputs[0] == ["supervisor-review"]
    assert fix_inputs[1] == ["supervisor-review"]
    assert len(reviews) == 2


async def test_review_fix_budget_survives_failed_verification_without_product_history(
    tmp_path, monkeypatch
):
    spec = ParsedSpec(summary="Demo", requirements=[Requirement(id="R001", title="Run",
                                                                description="Runs")])
    plan = Plan(
        spec=spec,
        decisions=[
            ToolDecision(
                requirement_id="R001",
                options=[{"name": "stdlib"}, {"name": "alt"}],
                pick="stdlib",
                rationale="Small",
                confidence="medium",
            )
        ],
    )
    from_run = tmp_path / "prev_run"
    from_run.mkdir()
    (from_run / "spec.json").write_text(spec.model_dump_json(), encoding="utf-8")
    (from_run / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    spec_file = tmp_path / "spec.md"
    spec_file.write_text("# Demo\n", encoding="utf-8")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/b]\n  fixer: [openrouter/f]\n  supervisor: [openrouter/s]\n"
        "limits:\n  max_parallel_calls: 2\n  max_tokens: 1000\n  timeout_seconds: 10\n"
        "  max_fix_rounds: 0\n  max_review_fix_rounds: 2\n"
        "verification:\n  require_e2e_tests: false\n"
        "pipeline:\n  product_history: false\n"
        "backends:\n  supervisor:\n    enabled: true\n    reviewers:\n"
        "      - {name: neon, type: openrouter, model: openrouter/s}\n",
        encoding="utf-8",
    )

    async def fake_build(*args, **kwargs):
        return GeneratedApp(summary="b", stack="python",
                            files=[GeneratedFile(path="app.py", content="x = 0\n")])

    async def fake_verify(app_dir: Path):
        text = (app_dir / "app.py").read_text(encoding="utf-8")
        if "x = -1" in text:
            return "python", [
                CheckResult(name="pytest", command="pytest", passed=False, exit_code=1,
                            stderr="negative x forbidden")
            ]
        return "python", [CheckResult(name="pytest", command="pytest", passed=True, exit_code=0)]

    reviews: list[dict] = []

    async def fake_supervise(router, spec, app_dir, vround, *, plan=None, **kwargs):
        reviews.append(kwargs)
        if len(reviews) == 1:
            out = _out(False, {"severity": "important", "problem": "x must be 2",
                               "file": "app.py", "fix": "set x = 2"})
        else:
            out = _out(True)
        return merge_supervisor_reviews([_verdict_from_output("neon", "s", "openrouter", out)])

    fix_inputs: list[list[str]] = []

    async def fake_fix(router, spec, app_dir, vround, *args, **kwargs):
        fix_inputs.append([c.name for c in vround.checks if not c.passed])
        value = -1 if len(fix_inputs) == 1 else 2
        return PatchResult(
            diagnosis=f"set x to {value}",
            root_cause="wrong value",
            evidence=["app.py:1"],
            files=[GeneratedFile(path="app.py", content=f"x = {value}\n")],
        )

    monkeypatch.setattr(runner_mod, "build_app", fake_build)
    monkeypatch.setattr(runner_mod, "supervise_app", fake_supervise)
    monkeypatch.setattr(runner_mod, "fix_app", fake_fix)

    out_dir = await run_build(
        spec_file,
        tmp_path / "runs",
        tmp_path / "app" / "demo",
        config_path=cfg,
        from_run=from_run,
        verify_fn=fake_verify,
        ledger_path=tmp_path / "usage" / "ledger.jsonl",
    )

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "verified"
    assert manifest["fix_rounds"] == 2
    assert fix_inputs == [["supervisor-review"], ["pytest", "supervisor-review"]]
    assert len(reviews) == 2
