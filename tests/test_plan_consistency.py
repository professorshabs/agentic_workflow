"""Tests for `/plan` consistency upgrade (Phase 3, docs/PLAN_CONSISTENCY_DESIGN.md).

All tests are offline and stub every model / supervisor / harness call.
"""

from __future__ import annotations

from pathlib import Path

from atlas.tui.plan_review import (
    check_shell_syntax,
    lint_plan_structure,
    lint_requirements_tests,
    missing_check_tests,
)

# ---------------------------------------------------------------------------
# Task 1: Deterministic plan lint & test-graph closure
# ---------------------------------------------------------------------------


def test_check_shell_syntax_catches_invalid_shell_and_allows_valid():
    assert check_shell_syntax("pytest tests/ && ruff check .") is None
    err = check_shell_syntax("if true; then pytest tests/")
    assert err is not None
    assert "syntax" in err.lower()


def test_missing_check_tests_unions_files_and_requirements():
    plan = """\
## Goal
Build pipeline
## Requirements
| R1 | 1 | `pytest tests/test_alpha.py` |
## Files
- `src/app.py`
- `tests/test_alpha.py`
- `tests/test_beta.py`
## Check
```sh
pytest tests/test_alpha.py
```
"""
    assert missing_check_tests(plan) == ["tests/test_beta.py"]


def test_missing_check_tests_covers_files_only_plan():
    plan = """\
## Goal
Fix bug
## Files
- `src/fix.py`
- `tests/test_fix.py`
## Check
```sh
ruff check .
```
"""
    assert missing_check_tests(plan) == ["tests/test_fix.py"]


def test_lint_requirements_tests_catches_cloud_and_grep_commands():
    plan = """\
## Goal
Infra
## Requirements
| Requirement | Step(s) | Test |
| :--- | :--- | :--- |
| Region | 1 | `terraform plan` (check region) |
| Workflows | 2 | `databricks bundle validate` |
| No serverless | 3 | `! grep -r "serverless" infrastructure/` |
| Dedup | 4 | `pytest tests/test_dedup.py` |
"""
    issues = lint_requirements_tests(plan)
    joined = "\n".join(issues)
    assert "terraform plan" in joined
    assert "databricks bundle validate" in joined
    assert "grep" in joined
    assert "test_dedup" not in joined


def test_lint_plan_structure_flags_duplicates_phase_order_stale_dates_and_open_decisions():
    bad_plan = """\
## Goal
Build
## Phase 2: Ingestion
Load data
## Phase 1: Foundation
Setup infra
## Schema & Modelling
First copy
## Schema & Modelling
Duplicate copy
## Risks and open questions
- **Open Decision:** Maturity window.
  - *Options:* 90 days; 120 days.
| Decision | Date |
|---|---|
| Retention | 2024-05-22 |
"""
    issues = lint_plan_structure(bad_plan, today_year=2026)
    joined = "\n".join(issues).lower()
    assert "duplicate" in joined
    assert "phase" in joined
    assert "2024-05-22" in joined
    assert "open decision" in joined


def test_lint_plan_structure_passes_clean_plan():
    clean_plan = """\
## Goal
Build
## Phase 0: Discovery
Check estate
## Phase 1: Foundation
Setup infra
## Phase 2: Ingestion
Load data
## Risks and open questions
- **Open Decision:** Maturity window.
  - *Options:* 90 days; 120 days.
  - *Recommendation:* Per-scheme configurable window.
  - *Decider:* Fraud Data Science Team.
"""
    assert lint_plan_structure(clean_plan, today_year=2026) == []


def test_plan_lint_includes_syntax_structure_and_requirements_lint(tmp_path: Path):
    from tests.test_plan_review_build import _session

    sess, _ = _session(tmp_path)
    plan_file = tmp_path / "PLAN.md"
    plan_file.write_text(
        "## Goal\nBuild\n"
        "## Requirements\n"
        "| R1 | 1 | `terraform plan` |\n"
        "## Files\n- `tests/test_missing.py`\n"
        "## Design\nOne\n## Design\nTwo\n"
        "## Check\n```sh\nif true; then pytest\n```\n",
        encoding="utf-8",
    )
    issues = sess.ergonomics._plan_lint(plan_file)
    joined = "\n".join(issues).lower()
    assert "syntax" in joined
    assert "terraform plan" in joined
    assert "test_missing.py" in joined
    assert "duplicate" in joined


# ---------------------------------------------------------------------------
# Task 2: Adversarial invariant & contradiction auditing in verify_plan_revision
# ---------------------------------------------------------------------------


def test_plan_verification_promotes_broken_invariants_and_contradictions():
    from atlas.tui.plan_review import _VERIFIER_SYSTEM, PlanVerification, UnaddressedItem

    verdict = PlanVerification(
        unaddressed=[],
        broken_invariants=[
            UnaddressedItem(
                item="Duplicate rate = unique_rows / total_rows < 0.01%",
                severity="medium",  # must be promoted to at least high
                missing="When duplicates=0 this evaluates to 100% and fails healthy runs.",
            )
        ],
        contradictions=[
            UnaddressedItem(
                item="Bronze PII vs Silver HMAC",
                severity="low",  # must be promoted to at least high
                missing="Design says no PAN reaches Bronze, but Step 6 masks PAN in Silver.",
            )
        ],
    )
    items = verdict.all_open_items()
    assert len(items) == 2
    assert all(u.severity in ("critical", "high") for u in items)
    assert any("invariant" in u.item.lower() for u in items)
    assert any("contradiction" in u.item.lower() for u in items)
    assert "counterexample" in _VERIFIER_SYSTEM.lower()
    assert "contradict" in _VERIFIER_SYSTEM.lower()


async def test_gate_revises_on_broken_invariant_even_when_unaddressed_is_empty(
    tmp_path: Path, monkeypatch
):
    from atlas.tui import plan_workflow as plan_workflow_module
    from atlas.tui.plan_review import (
        PlanFinding,
        PlanReviewResult,
        PlanVerification,
        UnaddressedItem,
        VerificationRun,
    )
    from tests.test_plan_review_build import _answers, _chat_model, _offline_models, _session

    _offline_models(monkeypatch)
    plan_v1 = (
        "## Goal\nFraud labels\n"
        "## Requirements\n| R1 | 1 | `pytest tests/test_a.py` |\n"
        "## Steps\n1. Build\n## Check\n```sh\npytest tests/test_a.py\n```"
    )
    plan_v2 = plan_v1 + "\n## Design\nDuplicate rate = unique/total < 0.01%"
    plan_v3 = plan_v1 + "\n## Design\nDuplicate rate = duplicates_removed/total < 0.01%"

    sess, _ = _session(tmp_path)
    _chat_model(monkeypatch, [plan_v1, plan_v2, plan_v3])
    _answers(monkeypatch, sess, ["cancel"])

    from atlas.tui.plan_review import PlanReviewAdvice, PlanReviewerReport

    review = PlanReviewResult(
        verdict="needs_revision",
        findings=[
            PlanFinding(severity="high", issue="Add DQ formula", fix="Define duplicate rate")
        ],
        reviewers=[
            PlanReviewerReport(
                name="sonnet",
                model="sonnet",
                harness="claude_code",
                advice=PlanReviewAdvice(verdict="needs_revision"),
            )
        ],
    )

    async def fake_review(**kwargs):
        return review

    verifications = iter(
        [
            VerificationRun(
                verification=PlanVerification(
                    unaddressed=[],
                    broken_invariants=[
                        UnaddressedItem(
                            item="Duplicate rate formula inverted",
                            severity="critical",
                            missing="Counterexample: 0 duplicates gives 100% > 0.01%",
                        )
                    ],
                )
            ),
            VerificationRun(verification=PlanVerification(unaddressed=[])),
        ]
    )

    async def fake_verify(**kwargs):
        return next(verifications)

    monkeypatch.setattr(plan_workflow_module, "review_plan_parallel", fake_review)
    monkeypatch.setattr(plan_workflow_module, "verify_plan_revision", fake_verify)

    await sess.ergonomics.plan([], "Build fraud labels")
    final_plan = (sess.workspace / "PLAN.md").read_text(encoding="utf-8")
    assert "duplicates_removed/total" in final_plan
    assert "covers the review and the requirements" in final_plan


# ---------------------------------------------------------------------------
# Task 3: Stall escalation (`chat.plan_escalate_model`)
# ---------------------------------------------------------------------------


def test_config_validates_plan_escalate_model():
    import pytest

    from atlas.config_loader import _validate_chat_config

    _validate_chat_config({"plan_escalate_model": "sonnet"})
    with pytest.raises(ValueError, match="plan_escalate_model"):
        _validate_chat_config({"plan_escalate_model": ""})
    with pytest.raises(ValueError, match="plan_escalate_model"):
        _validate_chat_config({"plan_escalate_model": 123})


async def test_gate_escalates_to_plan_escalate_model_on_stall_and_restores(
    tmp_path: Path, monkeypatch
):
    from atlas.tui import drivers as drivers_module
    from atlas.tui import plan_workflow as plan_workflow_module
    from atlas.tui.plan_review import (
        PlanFinding,
        PlanReviewAdvice,
        PlanReviewerReport,
        PlanReviewResult,
        PlanVerification,
        UnaddressedItem,
        VerificationRun,
    )
    from tests.test_plan_review_build import CFG, _answers, _chat_model, _offline_models, _session

    _offline_models(monkeypatch)
    plan_v1 = (
        "## Goal\nBuild\n"
        "## Requirements\n| R1 | 1 | `pytest tests/test_a.py` |\n"
        "## Steps\n1. Do\n## Check\n```sh\npytest tests/test_a.py\n```"
    )
    plan_v2 = plan_v1 + "\n## Design\nDraft 2"
    plan_v3 = plan_v1 + "\n## Design\nEscalated Draft 3"

    sess, _ = _session(tmp_path, cfg=CFG + "  plan_escalate_model: sonnet\n")
    sess.meta.driver = "openrouter/test-model"
    sess.meta.effort = "low"
    _chat_model(monkeypatch, [plan_v1, plan_v2])

    async def fake_harness_turn(self, **kwargs):
        return drivers_module.DriverTurnResult(
            text=plan_v3, driver=self.driver_name, model=self.model, harness=self.provider
        )

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_harness_turn)
    _answers(monkeypatch, sess, ["cancel"])

    switched_to: list[str] = []

    async def fake_handle_slash(name: str, args: list[str], raw: str) -> str:
        if name == "model" and args:
            switched_to.append(args[0])
            sess.meta.driver = args[0]
        return "continue"

    monkeypatch.setattr(sess, "handle_slash", fake_handle_slash)

    review = PlanReviewResult(
        verdict="needs_revision",
        findings=[PlanFinding(severity="high", issue="Missing detail", fix="Add detail")],
        reviewers=[
            PlanReviewerReport(
                name="sonnet",
                model="sonnet",
                harness="claude_code",
                advice=PlanReviewAdvice(verdict="needs_revision"),
            )
        ],
    )

    async def fake_review(**kwargs):
        return review

    verifications = iter(
        [
            VerificationRun(
                verification=PlanVerification(
                    unaddressed=[UnaddressedItem(item="Missing detail", severity="high")]
                )
            ),
            VerificationRun(verification=PlanVerification(unaddressed=[])),
        ]
    )

    async def fake_verify(**kwargs):
        return next(verifications)

    monkeypatch.setattr(plan_workflow_module, "review_plan_parallel", fake_review)
    monkeypatch.setattr(plan_workflow_module, "verify_plan_revision", fake_verify)

    await sess.ergonomics.plan([], "Build system")
    assert switched_to == ["sonnet", "openrouter/test-model"]
    assert sess.meta.driver == "openrouter/test-model"
    assert sess.meta.effort == "low"


# ---------------------------------------------------------------------------
# Task 4: Resilient reviewer fallback chain (`chat.supervisor_fallbacks`)
# ---------------------------------------------------------------------------


def test_config_validates_supervisor_fallbacks():
    import pytest

    from atlas.config_loader import _validate_chat_config

    _validate_chat_config({"supervisor_fallbacks": {"sonnet": ["neon-medium"]}})
    _validate_chat_config({"supervisor_fallbacks": {}})
    with pytest.raises(ValueError, match="supervisor_fallbacks"):
        _validate_chat_config({"supervisor_fallbacks": ["neon-medium"]})
    with pytest.raises(ValueError, match="supervisor_fallbacks"):
        _validate_chat_config({"supervisor_fallbacks": {"sonnet": "neon-medium"}})
    with pytest.raises(ValueError, match="supervisor_fallbacks"):
        _validate_chat_config({"supervisor_fallbacks": {"sonnet": [""]}})


async def test_supervisor_fallback_recovers_from_error_and_skips_already_selected(tmp_path: Path):
    import json

    from atlas.harnesses import HarnessError, HarnessInvocationResult
    from atlas.tui.plan_review import PlanReviewAdvice, review_plan_parallel

    (tmp_path / "PLAN.md").write_text("## Goal\nShip\n", encoding="utf-8")
    called: list[tuple[str, str]] = []

    class FakeClaude:
        async def run_structured(self, **kwargs):
            called.append(("claude_code", kwargs["model"]))
            raise HarnessError("claude timed out")

    class FakeAgy:
        async def run_structured(self, **kwargs):
            called.append(("agy", kwargs["model"]))
            payload = PlanReviewAdvice(verdict="approve", confidence="high").model_dump()
            return HarnessInvocationResult(
                text=json.dumps(payload),
                harness="agy",
                used_model=kwargs["model"],
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            )

    res = await review_plan_parallel(
        question="Review PLAN.md",
        workspace=tmp_path,
        context_summary="Requirements: ship",
        relevant_files=["PLAN.md"],
        supervisors=["sonnet"],
        fallbacks={"sonnet": ["sonnet", "neon-medium"]},
        claude_adapter=FakeClaude(),  # type: ignore[arg-type]
        agy_adapter=FakeAgy(),  # type: ignore[arg-type]
    )
    assert res is not None
    assert res.verdict == "approve"
    assert res.answered == ["neon-medium"]
    assert "sonnet" in res.failed
    # `sonnet` was already attempted, so fallback skipped it and called neon-medium once.
    assert called == [("claude_code", "sonnet"), ("agy", "gemini-4-neon-medium")]
    assert any("fell back" in n.lower() for n in res.notices)


# ---------------------------------------------------------------------------
# Task 5: Prompt hygiene (today's date, Invariants, [Assumed], Option 2, mapped Practices)
# ---------------------------------------------------------------------------


async def test_plan_prompt_includes_date_invariants_assumptions_and_mapped_practices(
    tmp_path: Path, monkeypatch
):
    from datetime import date

    from tests.test_plan_review_build import CFG, _answers, _chat_model, _offline_models, _session
    from tests.test_plan_review_upgrade import DATABRICKS_SPEC

    _offline_models(monkeypatch)
    sess, _ = _session(tmp_path, cfg=CFG + "  plan_review: false\n")
    sent = _chat_model(
        monkeypatch,
        [
            "## Goal\nBuild\n## Requirements\n| R1 | 1 | `pytest tests/test_a.py` |\n"
            "## Steps\n1. Build\n## Check\n```sh\npytest tests/test_a.py\n```"
        ],
    )
    _answers(monkeypatch, sess, ["cancel"])

    await sess.ergonomics.plan([], DATABRICKS_SPEC)
    assert sent
    prompt = sent[0]
    assert f"Today's date: {date.today().isoformat()}" in prompt
    assert "### Invariants" in prompt
    assert "[Assumed" in prompt
    assert "omit" in prompt.lower() or "irrelevant" in prompt.lower()
    assert "2-3 options" in prompt
