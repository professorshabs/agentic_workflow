"""`/plan` review upgrade (docs/PLAN_REVIEW_UPGRADE_DESIGN.md).

A plan-shaped review (severity, missing requirements, open decisions, check issues), specialist
review lenses, the whole review reaching the reviser, a coverage gate after the revision, a
continuation-aware check parser with a lint, and an optional planning model.

No model, `claude` or `agy` is called: the chat model, the reviewers, the verifier and the
harness adapters are all stand-ins.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from atlas.harnesses import HarnessInvocationResult
from atlas.review_lenses import lenses_prompt_block, load_lenses, select_lenses
from atlas.router import ModelRouter
from atlas.tui import drivers as drivers_module
from atlas.tui import plan_workflow as plan_workflow_module
from atlas.tui.drivers import DriverTurnResult
from atlas.tui.ergonomics import plan_check_command
from atlas.tui.plan_review import (
    OpenDecision,
    PlanFinding,
    PlanReviewAdvice,
    PlanReviewerReport,
    PlanReviewResult,
    PlanVerification,
    UnaddressedItem,
    VerificationRun,
    format_plan_review,
    lint_check_command,
    merge_plan_reviews,
    missing_check_tests,
    review_plan_parallel,
    verify_plan_revision,
)
from atlas.tui.supervisors import (
    ConsolidatedGuidance,
    IndividualSupervisorReport,
    SupervisorAdvice,
    format_raw_reports,
)
from tests.test_plan_review_build import (
    CFG,
    _answers,
    _chat_model,
    _offline_models,
    _session,
)

DATABRICKS_SPEC = (
    "Build the Databricks pipelines that turn landed fraud and chargeback data into governed "
    "fraud label and backtesting datasets for a card payments processor. Payment "
    "authorisation and fraud decision events arrive as compressed Parquet objects, "
    "partitioned by event type and arrival hour; delivery is at-least-once, so duplicates "
    "still reach S3. Each card scheme drops a daily CSV chargeback file, with an expected-file "
    "manifest, into a separate landing bucket. Chargebacks land weeks or months after the "
    "transaction, schemes occasionally resend corrected files for past days, and a chargeback "
    "can later be reversed. Load both inputs into bronze with Auto Loader and enforce a schema "
    "on load. A malformed or unexpected file must be moved to quarantine outside "
    "analytics-accessible storage, never half-loaded. Silver deduplicates on event_id and "
    "links each decision to its eventual chargeback outcome. A weekly job builds gold label "
    "and backtesting datasets. Training cohorts include only transactions whose labels have "
    "matured, every label records when it became known, and backtests contain nothing dated "
    "after the original decision. The datasets are registered in Unity Catalog with an owner, "
    "classification, retention and published quality measures (freshness, completeness, "
    "duplicate rate). Card numbers must never appear, and a scheduled scan of the landing zone "
    "must detect any that slip through. Pipelines are batch, not streaming."
)

PLAN_V1 = "## Goal\nLogin\n## Steps\n1. Add login form\n## Check\n```sh\nnpm test\n```"
PLAN_V2 = "## Goal\nLogin\n## Requirements\n| login | 1 | t |\n## Steps\n1. Add login form"
PLAN_V3 = PLAN_V2 + "\n2. Lock the account after 5 failures"
PLAN_V4 = PLAN_V3 + "\n3. Audit log"


def _usage(model: str, harness: str) -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text="{}", used_model=model, harness=harness, prompt_tokens=100,
        completion_tokens=50, total_tokens=150,
    )


def _advice(**kw: Any) -> PlanReviewAdvice:
    base: dict[str, Any] = {"verdict": "needs_revision"}
    base.update(kw)
    return PlanReviewAdvice(**base)


def _result(advice: PlanReviewAdvice, *, name: str = "sonnet") -> PlanReviewResult:
    return merge_plan_reviews(
        [PlanReviewerReport(name=name, model=name, harness="claude_code", advice=advice,
                            usage=_usage(name, "claude_code"))]
    )


def _stub_review(
    monkeypatch: pytest.MonkeyPatch, result: Any, verifications: list[Any] | None = None
) -> dict[str, list[dict[str, Any]]]:
    seen: dict[str, list[dict[str, Any]]] = {"reviews": [], "verifies": []}
    queue = list(verifications or [])

    async def fake_review(**kwargs: Any) -> Any:
        seen["reviews"].append(kwargs)
        return result

    async def fake_verify(**kwargs: Any) -> Any:
        seen["verifies"].append(kwargs)
        nxt = queue.pop(0) if queue else PlanVerification(unaddressed=[])
        return nxt if isinstance(nxt, VerificationRun) else VerificationRun(verification=nxt)

    monkeypatch.setattr(plan_workflow_module, "review_plan_parallel", fake_review)
    monkeypatch.setattr(plan_workflow_module, "verify_plan_revision", fake_verify)
    return seen


# -- the check command -------------------------------------------------------------------------


def test_check_command_joins_backslash_continuations():
    plan = (
        "## Check\n```sh\n"
        "terraform fmt -check -recursive && \\\n"
        "terraform validate && \\\n"
        "pytest tests/\n```\n"
    )
    assert plan_check_command(plan) == (
        "terraform fmt -check -recursive && terraform validate && pytest tests/"
    )


def test_check_command_continues_a_line_that_ends_with_an_operator():
    plan = "## Check\n```sh\nnpm ci &&\nnpm test\nnpm run build\n```\n"
    assert plan_check_command(plan) == "npm ci && npm test && npm run build"


def test_check_command_drops_inline_comments_but_keeps_hashes_in_quotes():
    plan = (
        "## Check\n```sh\n"
        "! grep -rn '#todo' src/  # nothing left to do\n"
        'echo "a # b" && pytest  # run the tests\n```\n'
    )
    assert plan_check_command(plan) == "! grep -rn '#todo' src/ && echo \"a # b\" && pytest"


def test_check_command_survives_a_comment_line_inside_the_fence():
    plan = (
        "## Check\n```sh\n# Install deps\nnpm ci\n# Then test\nnpm test\n```\n"
        "## Risks and open questions\nnone\n"
    )
    assert plan_check_command(plan) == "npm ci && npm test"


def test_check_command_comment_ending_in_backslash_does_not_swallow_the_next_line():
    plan = "## Check\n```sh\nnpm ci # deps \\\nnpm test\nmake;\nmake check\n```\n"
    assert plan_check_command(plan) == "npm ci && npm test && make && make check"


def test_check_command_keeps_find_exec_terminators():
    plan = "## Check\n```sh\nfind . -name '*.py' -exec python -m py_compile {} \\;\npytest\n```\n"
    assert plan_check_command(plan) == (
        "find . -name '*.py' -exec python -m py_compile {} \\; && pytest"
    )


def test_check_heading_is_not_found_inside_an_earlier_fence():
    plan = (
        "## Steps\n1. Run it\n```sh\n# check the output\nls\n```\n"
        "## Check\n```sh\npytest -q\n```\n"
    )
    assert plan_check_command(plan) == "pytest -q"


def test_check_command_keeps_escaped_hashes():
    plan = "## Check\n```sh\necho \\# not a comment && pytest\n```\n"
    assert plan_check_command(plan) == "echo \\# not a comment && pytest"


def test_lint_flags_a_bare_grep_real_environments_and_credentials():
    issues = lint_check_command(
        "terraform validate && grep -rniE 'serverless' infra/ && "
        "terraform apply -var-file=prod.tfvars && terraform plan -var-file=dev.tfvars"
    )
    text = "\n".join(issues)
    assert "grep -rniE 'serverless' infra/" in text and "passes only when it finds a match" in text
    assert "terraform apply" in text
    assert "terraform plan" in text and "credentials" in text
    assert len(issues) == 3


def test_lint_sees_terraform_subcommands_after_global_flags():
    issues = lint_check_command(
        "terraform -chdir=infra validate && terraform -chdir=infra plan -var-file=s.tfvars && "
        "terraform -chdir=infra apply -auto-approve"
    )
    assert len(issues) == 2
    assert "terraform -chdir=infra plan" in issues[0] and "credentials" in issues[0]
    assert "terraform -chdir=infra apply" in issues[1]


def test_lint_leaves_a_clean_check_alone():
    assert lint_check_command("npm ci && npm test -- --run && npm run build") == []
    assert lint_check_command("pytest tests/prod.py && aws --version && grep -c x f | wc -l") == []


def test_lint_flags_a_negated_grep_too():
    (issue,) = lint_check_command("! grep -r card_number pipelines/ && pytest")
    assert "! grep -r card_number pipelines/" in issue
    assert "missing or empty folder" in issue and "test" in issue


def test_lint_flags_prod_targets_and_a_grep_with_a_quoted_pipe():
    issues = lint_check_command(
        "grep -E 'a|b' notes.txt && databricks bundle validate -t prod"
    )
    # Task 1.4 (2026-12-14 plan): a prod target and missing credentials are reported apart.
    assert len(issues) == 3
    assert "grep -E 'a|b' notes.txt" in issues[0]
    assert "-t prod" in issues[1] and "real environment" in issues[1]
    assert "-t prod" in issues[2] and "credentials" in issues[2]


# -- review lenses -----------------------------------------------------------------------------


def test_the_fourteen_vendored_lenses_load_with_checklists_and_anti_patterns():
    lenses = load_lenses()
    names = {lens.name for lens in lenses}
    assert len(lenses) == 14
    assert {"analyst", "system-architect", "test-engineer", "databricks-platform"} <= names
    for lens in lenses:
        assert lens.checklist.strip(), lens.name
        assert lens.anti_patterns.strip(), lens.name
        assert lens.license == "MIT"
    always = {lens.name for lens in lenses if lens.always_include}
    assert always == {"analyst", "system-architect", "test-engineer"}


def test_a_databricks_spec_gets_the_platform_and_data_lenses():
    picked = [lens.name for lens in select_lenses(DATABRICKS_SPEC, cap=7)]
    assert picked[:3] == ["analyst", "system-architect", "test-engineer"]
    assert picked[3] == "databricks-platform"  # platform lenses come first
    assert {"data-engineer", "data-architect"} <= set(picked)
    assert "snowflake-platform" not in picked
    assert len(picked) <= 7


def test_a_small_request_gets_only_the_lenses_it_triggers():
    assert select_lenses("fix the typo in the README", cap=7) == []
    picked = [lens.name for lens in select_lenses("add a login form", cap=7)]
    assert picked == ["ui-ux-designer"]  # no always-include lenses for a small change


def test_lens_cap_and_conflicts():
    text = DATABRICKS_SPEC + " Mirror the gold tables to Snowflake with Snowpipe."
    picked = [lens.name for lens in select_lenses(text, cap=4)]
    assert len(picked) == 4
    # Databricks has more trigger hits, so the conflicting Snowflake lens is left out.
    assert "databricks-platform" in picked and "snowflake-platform" not in picked
    assert select_lenses(DATABRICKS_SPEC, cap=0) == []


def test_lens_block_carries_checklists_not_whole_skills():
    lenses = [lens for lens in load_lenses() if lens.name == "databricks-platform"]
    block = lenses_prompt_block(lenses)
    assert "Databricks Platform Specialist" in block
    assert "Review checklist" in block and "Anti-patterns" in block
    assert "Design heuristics" not in block and "## Out of scope" not in block


# -- merging and formatting the review --------------------------------------------------------


def test_merge_dedupes_keeps_the_highest_severity_and_orders_by_severity():
    a = _advice(
        findings=[
            PlanFinding(severity="medium", issue="No retry policy", fix="Add retries"),
            PlanFinding(severity="high", issue="Backtest rule is inverted", fix="Flip it"),
        ],
        missing_requirements=["Quality measures"],
    )
    b = _advice(
        verdict="approve",
        findings=[
            PlanFinding(severity="critical", issue="backtest rule is  inverted", fix="Fix"),
            PlanFinding(severity="low", issue="Naming", fix="snake_case"),
        ],
        missing_requirements=["quality measures", "EU region"],
        check_issues=["grep passes only on a match"],
        open_decisions=[OpenDecision(decision="Maturity window", options=["90d", "180d"],
                                     recommendation="per scheme")],
    )
    merged = merge_plan_reviews(
        [
            PlanReviewerReport(name="sonnet", model="sonnet", harness="claude_code", advice=a),
            PlanReviewerReport(name="opus", model="opus", harness="claude_code", advice=b),
            PlanReviewerReport(name="neon-medium", model="m", harness="agy", error="empty"),
        ]
    )
    assert merged.verdict == "needs_revision"
    assert [f.severity for f in merged.findings] == ["critical", "medium", "low"]
    assert merged.findings[0].issue == "Backtest rule is inverted"
    assert merged.missing_requirements == ["Quality measures", "EU region"]
    assert merged.answered == ["sonnet", "opus"]
    assert merged.failed == {"neon-medium": "empty"}


def test_an_approving_review_with_nothing_found_approves():
    merged = _result(_advice(verdict="approve"))
    assert merged.verdict == "approve" and merged.is_empty()
    # A reviewer that approves while listing a high finding does not get its way.
    flagged = _result(_advice(verdict="approve", findings=[
        PlanFinding(severity="high", issue="x", fix="y")]))
    assert flagged.verdict == "needs_revision"


def test_the_formatted_review_is_never_clipped_and_names_who_answered():
    findings = [
        PlanFinding(severity="high", issue=f"Issue number {i} " + "detail " * 60, fix=f"Fix {i}")
        for i in range(40)
    ]
    result = merge_plan_reviews(
        [
            PlanReviewerReport(name="sonnet", model="sonnet", harness="claude_code",
                               advice=_advice(findings=findings,
                                              missing_requirements=["Req A", "Req B"],
                                              check_issues=["bare grep"])),
            PlanReviewerReport(name="neon-medium", model="m", harness="agy",
                               error="Antigravity CLI returned empty output"),
        ],
        lenses=["analyst", "databricks-platform"],
    )
    text = format_plan_review(result)
    assert "[truncated]" not in text
    for i in range(40):
        assert f"Issue number {i} " in text and f"Fix {i}" in text
    assert "Req A" in text and "Req B" in text and "bare grep" in text
    header = text.splitlines()[0]
    assert "Sonnet" in header and "Neon" not in header
    assert "did not answer" in text and "Antigravity CLI returned empty output" in text
    assert "analyst, databricks-platform" in text


def test_raw_supervisor_reports_show_the_verify_commands():
    guidance = ConsolidatedGuidance(
        diagnosis="d", consolidator="single_supervisor",
        individual_reports=[IndividualSupervisorReport(
            name="sonnet", model="sonnet", harness="claude_code",
            advice=SupervisorAdvice(root_cause="r", commands_to_verify=["pytest -q"]),
        )],
    )
    assert "pytest -q" in format_raw_reports(guidance)


# -- the reviewers and the verifier (adapter level) -------------------------------------------


class _FakeClaude:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
        self.calls.append(kwargs)
        return HarnessInvocationResult(
            text=json.dumps(self.payload), used_model=kwargs["model"], harness="claude_code",
            prompt_tokens=10, completion_tokens=5, total_tokens=15,
        )


class _BrokenAgy:
    async def run_structured(self, **_kwargs: Any) -> HarnessInvocationResult:
        raise RuntimeError("Antigravity CLI returned empty output for role 'chat_supervisor'")


async def test_review_plan_parallel_uses_the_plan_schema_lenses_and_full_requirements(tmp_path):
    claude = _FakeClaude(
        _advice(findings=[PlanFinding(severity="high", issue="No AvailableNow", fix="Add it")])
        .model_dump(mode="json")
    )
    long_requirements = DATABRICKS_SPEC + " TAIL-MARKER " + "x " * 3000
    result = await review_plan_parallel(
        question="Review PLAN.md", workspace=tmp_path,
        context_summary="Requirements:\n" + long_requirements,
        relevant_files=["PLAN.md"], supervisors=["sonnet", "neon-medium"],
        lenses=["databricks-platform"],
        claude_adapter=claude, agy_adapter=_BrokenAgy(),  # type: ignore[arg-type]
    )
    assert result is not None
    assert result.answered == ["sonnet"] and "neon-medium" in result.failed
    assert any("neon-medium" in n and "unavailable" in n for n in result.notices)
    assert result.findings[0].issue == "No AvailableNow"
    call = claude.calls[0]
    assert call["json_schema"] == PlanReviewAdvice.model_json_schema()
    assert "reviewer" in call["system"].lower() and "missing_requirements" in call["system"]
    assert "TAIL-MARKER" in call["user"]  # the requirements were not clipped
    assert "Databricks Platform Specialist" in call["user"]  # the lens checklist went along
    assert result.lenses == ["databricks-platform"]


async def test_two_answering_reviewers_are_merged_without_an_arbiter_call(tmp_path):
    claude = _FakeClaude(_advice(findings=[PlanFinding(severity="high", issue="x", fix="y")])
                         .model_dump(mode="json"))
    result = await review_plan_parallel(
        question="Review PLAN.md", workspace=tmp_path, context_summary="Requirements: x",
        relevant_files=["PLAN.md"], supervisors=["sonnet", "opus"],
        claude_adapter=claude,  # type: ignore[arg-type]
    )
    assert result is not None and result.answered == ["sonnet", "opus"]
    assert [c["role"] for c in claude.calls] == ["chat_supervisor", "chat_supervisor"]
    assert len(result.findings) == 1  # the same finding from both, merged


async def test_review_plan_parallel_returns_none_when_nobody_answers(tmp_path):
    result = await review_plan_parallel(
        question="Review PLAN.md", workspace=tmp_path, context_summary="Requirements: x",
        relevant_files=["PLAN.md"], supervisors=["neon-medium"],
        agy_adapter=_BrokenAgy(),  # type: ignore[arg-type]
    )
    assert result is None


async def test_verify_plan_revision_returns_the_unaddressed_items(tmp_path):
    claude = _FakeClaude({"unaddressed": [{"item": "Quality measures", "severity": "high"}]})
    run = await verify_plan_revision(
        plan_file="PLAN.md", workspace=tmp_path, requirements="publish quality measures",
        items=["[high] Quality measures are not published"], supervisor="sonnet",
        claude_adapter=claude,  # type: ignore[arg-type]
    )
    assert run.verification is not None and run.usage is not None
    assert run.verification.unaddressed == [
        UnaddressedItem(item="Quality measures", severity="high")]
    user = claude.calls[0]["user"]
    assert "Quality measures are not published" in user and "publish quality measures" in user
    assert claude.calls[0]["json_schema"] == PlanVerification.model_json_schema()


class _WritingAgy:
    """An agy verifier that changes PLAN.md during its read-only call."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
        (self.workspace / "PLAN.md").write_text("rewritten", encoding="utf-8")
        return HarnessInvocationResult(
            text=json.dumps({"unaddressed": []}), used_model=kwargs["model"], harness="agy",
        )


async def test_verify_reports_files_an_agy_verifier_changed(tmp_path):
    (tmp_path / "PLAN.md").write_text("plan", encoding="utf-8")
    run = await verify_plan_revision(
        plan_file="PLAN.md", workspace=tmp_path, requirements="r", items=["[high] x"],
        supervisor="neon-medium", agy_adapter=_WritingAgy(tmp_path),  # type: ignore[arg-type]
    )
    assert run.mutated == ["PLAN.md"]
    assert any("workspace changed" in n for n in run.notices)


async def test_verify_without_an_answer_keeps_the_reason(tmp_path):
    run = await verify_plan_revision(
        plan_file="PLAN.md", workspace=tmp_path, requirements="r", items=["[high] x"],
        supervisor="neon-medium", agy_adapter=_BrokenAgy(),  # type: ignore[arg-type]
    )
    assert run.verification is None
    assert any("empty output" in n for n in run.notices)


# -- /plan in a session ------------------------------------------------------------------------


async def test_the_whole_review_reaches_the_reviser(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    findings = [
        PlanFinding(severity="medium", issue=f"Finding {i} " + "why " * 50, fix=f"Do {i}")
        for i in range(15)
    ]
    review = _result(_advice(
        findings=findings, missing_requirements=["Published quality measures"],
        open_decisions=[OpenDecision(decision="Maturity window", options=["90d", "180d"],
                                     recommendation="per scheme")],
    ))
    seen = _stub_review(monkeypatch, review)
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["add", "login"], "add login")

    assert len(seen["reviews"]) == 1
    revision = calls[1]
    assert "Supervisor review" in revision
    for i in range(15):
        assert f"Finding {i} " in revision and f"Do {i}" in revision
    assert "Published quality measures" in revision and "Maturity window" in revision
    from atlas.artifacts import workspace_artifacts_dir

    review_md = (workspace_artifacts_dir(sess.real_workspace) / "review.md").read_text("utf-8")
    assert not (sess.workspace / ".atlas").exists()
    assert "Finding 14" in review_md and "[truncated]" not in review_md
    roles = [c["role"] for c in sess.session_calls]
    assert "chat_supervisor" in roles
    assert "Revised the plan using the supervisors' review" in console.export_text()


async def test_check_lint_issues_reach_the_revision_but_not_the_gate(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    draft = "## Goal\nx\n## Check\n```sh\nterraform validate && grep -rq serverless infra/\n```"
    calls = _chat_model(monkeypatch, [draft, PLAN_V2])
    seen = _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No tests", fix="Add tests")])))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["infra"], "infra")
    assert "grep -rq serverless infra/" in calls[1]
    assert "passes only when it finds a match" in calls[1]
    assert not any("grep" in item for item in seen["verifies"][0]["items"])


async def test_an_approving_review_with_no_findings_skips_the_revision(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V2])
    seen = _stub_review(monkeypatch, _result(_advice(verdict="approve")))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert len(calls) == 1 and seen["verifies"] == []
    assert "approved the plan" in console.export_text()


async def test_advisory_grep_lint_does_not_force_revision_when_review_approves(
    monkeypatch, tmp_path
):
    sess, console = _session(tmp_path)
    draft = (
        "## Goal\nx\n"
        "## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
        "| a | 1 | `tests/test_a.py` |\n"
        "## Steps\n1. a\n"
        "## Check\n```sh\npytest tests/test_a.py && grep -rq serverless infra/\n```\n"
    )
    calls = _chat_model(monkeypatch, [draft])
    seen = _stub_review(monkeypatch, _result(_advice(verdict="approve")))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["infra"], "infra")
    assert len(calls) == 1
    assert seen["verifies"] == []
    out = console.export_text()
    assert "approved the plan" in out
    assert "grep -rq serverless infra/" in out


async def test_the_gate_revises_only_unaddressed_items_and_stops_after_two_revisions(
    monkeypatch, tmp_path
):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2, PLAN_V3, PLAN_V4])
    review = _result(_advice(
        findings=[
            PlanFinding(severity="critical", issue="Backtest rule inverted", fix="Flip it"),
            PlanFinding(severity="low", issue="Naming", fix="snake_case"),
        ],
        missing_requirements=["Published quality measures"],
    ))
    still_open = PlanVerification(unaddressed=[
        UnaddressedItem(item="Published quality measures", severity="high",
                        missing="no step computes freshness or duplicate rate")])
    seen = _stub_review(monkeypatch, review, [still_open, still_open, still_open])
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["login"], "login")

    assert len(seen["verifies"]) == 3  # after the review revision and after each gate revision
    first_items = "\n".join(seen["verifies"][0]["items"])
    assert "Backtest rule inverted" in first_items
    assert "Published quality measures" in first_items
    assert "Naming" not in first_items  # only critical/high findings, missing reqs, checks
    assert seen["verifies"][0]["supervisor"] == "sonnet"  # the reviewer that answered
    # Every check looks at the original items again (a later revision can undo a fix).
    assert all(v["items"] == seen["verifies"][0]["items"] for v in seen["verifies"])
    assert len(calls) == 4  # draft, review revision, two gate revisions
    for gate_turn in calls[2:]:
        assert "Published quality measures" in gate_turn
        assert "no step computes freshness or duplicate rate" in gate_turn
        assert "Backtest rule inverted" not in gate_turn
        assert "if an item is wrong" in " ".join(gate_turn.lower().split())
    assert "if a finding is wrong" in " ".join(calls[1].lower().split())
    plan_md = (sess.workspace / "PLAN.md").read_text("utf-8")
    assert "3. Audit log" in plan_md
    status = plan_md.split("## Review status", 1)[1]
    assert "Published quality measures" in status and "[high]" in status
    out = console.export_text()
    assert "Still open after 2 revisions" in out and "Published quality measures" in out
    from atlas.artifacts import workspace_artifacts_dir

    review_md = (workspace_artifacts_dir(sess.real_workspace) / "review.md").read_text("utf-8")
    assert not (sess.workspace / ".atlas").exists()
    assert "Still open" in review_md


async def test_the_gate_stops_when_the_revision_covers_everything(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    seen = _stub_review(monkeypatch, _result(_advice(
        findings=[PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert len(seen["verifies"]) == 1 and len(calls) == 2
    assert "The revised plan covers the review and the requirements" in console.export_text()


async def test_the_gate_stops_when_the_checker_changed_files(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    changed = VerificationRun(
        verification=PlanVerification(unaddressed=[]), mutated=["PLAN.md"],
        notices=["Warning: workspace changed during the read-only Neon call: PLAN.md"],
    )
    _stub_review(monkeypatch, _result(_advice(
        findings=[PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [changed])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    out = console.export_text()
    assert "workspace changed during the read-only" in out
    assert "covers the review" not in out
    assert "changed files during its read-only check" in out
    assert len(calls) == 2


async def test_the_gate_can_be_switched_off(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_verify: false\n")
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    seen = _stub_review(monkeypatch, _result(_advice(
        findings=[PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert seen["verifies"] == [] and len(calls) == 2


async def test_plan_prompt_asks_for_a_requirements_table_and_design_for_long_specs(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V2, PLAN_V2])
    _stub_review(monkeypatch, None)
    _answers(monkeypatch, sess, ["c", "c"])
    await sess.handle_slash("plan", ["add", "login"], "add login")
    assert "## Requirements" in calls[0] and "## Design" not in calls[0]
    assert "policy test" in calls[0] and "! grep" not in calls[0]  # the check guidance
    await sess.handle_slash("plan", DATABRICKS_SPEC.split(), DATABRICKS_SPEC)
    assert "## Requirements" in calls[1] and "## Design" in calls[1]


async def test_review_gets_lenses_and_unclipped_requirements(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _chat_model(monkeypatch, [PLAN_V2])
    seen = _stub_review(monkeypatch, None)
    _answers(monkeypatch, sess, ["c"])
    spec = DATABRICKS_SPEC + " TAIL-MARKER " + "more detail " * 300
    await sess.handle_slash("plan", spec.split(), spec)
    kwargs = seen["reviews"][0]
    assert "TAIL-MARKER" in kwargs["context_summary"]
    assert "databricks-platform" in kwargs["lenses"]
    assert "Review lenses:" in console.export_text()


async def test_review_lens_cap_is_configurable(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_review_lenses: 0\n")
    _chat_model(monkeypatch, [PLAN_V2])
    seen = _stub_review(monkeypatch, None)
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", DATABRICKS_SPEC.split(), DATABRICKS_SPEC)
    assert seen["reviews"][0]["lenses"] == []


async def test_plan_model_drafts_the_plan_then_switches_back(monkeypatch, tmp_path):
    sess, console = _session(tmp_path, CFG + "  plan_model: sonnet\n")
    chat_calls = _chat_model(monkeypatch, [])
    harness_turns: list[dict[str, Any]] = []

    async def fake_harness_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        harness_turns.append({"model": self.model, **kwargs})
        return DriverTurnResult(text=PLAN_V2, driver=self.driver_name, model=self.model,
                                harness=self.provider)

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_harness_turn)
    _offline_models(monkeypatch)
    _stub_review(monkeypatch, None)
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["login"], "login")

    assert chat_calls == []
    assert [t["model"] for t in harness_turns] == ["sonnet"]
    assert harness_turns[0]["user_text"].startswith("PLAN MODE")
    assert sess.meta.driver == "openrouter/test-model"
    assert "(chat.plan_model)" in console.export_text()


async def test_plan_model_with_an_agy_base_name_restores_model_and_effort(
    monkeypatch, tmp_path
):
    sess, console = _session(tmp_path, CFG + "  plan_model: neon\n")
    _chat_model(monkeypatch, [])
    harness_turns: list[dict[str, Any]] = []

    async def fake_harness_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        harness_turns.append({"model": self.model, "provider": self.provider})
        return DriverTurnResult(text=PLAN_V2, driver=self.driver_name, model=self.model,
                                harness=self.provider)

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_harness_turn)
    _offline_models(monkeypatch)
    _stub_review(monkeypatch, None)
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("model", ["opus", "max"], "opus max")
    assert (sess.meta.driver, sess.meta.effort) == ("opus", "max")

    await sess.handle_slash("plan", ["login"], "login")

    out = console.export_text()
    assert "Couldn't switch" not in out and "(chat.plan_model)" in out
    assert harness_turns and all(t["provider"] == "agy" for t in harness_turns)
    assert (sess.meta.driver, sess.meta.effort) == ("opus", "max")


async def test_plan_model_is_released_before_the_build_model_is_picked(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_model: sonnet\n")
    _chat_model(monkeypatch, [])
    turns: list[dict[str, Any]] = []

    async def fake_harness_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        turns.append({"model": self.model, "text": kwargs["user_text"]})
        text = PLAN_V2 if kwargs["user_text"].startswith("PLAN MODE") else "Built it."
        return DriverTurnResult(text=text, driver=self.driver_name, model=self.model,
                                harness=self.provider)

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_harness_turn)
    _offline_models(monkeypatch)
    _stub_review(monkeypatch, None)
    asked: list[str] = []

    async def fake_pick(title: str, options: list[Any], **_kw: Any) -> Any:
        asked.append(title)
        if "What next" in title:
            return next(o for o in options if o.value == "build")
        if "Build with which model" in title:
            asked.append("current=" + options[0].value)
            return next(o for o in options if o.value == "opus")
        return next(o for o in options if o.value == "folder")

    monkeypatch.setattr(sess, "_pick_option", fake_pick)
    await sess.handle_slash("plan", ["login"], "login")
    assert "current=openrouter/test-model" in asked  # picker starts from your chat model
    assert sess.meta.driver == "opus"  # the build model stays
    assert [t["model"] for t in turns] == ["sonnet", "opus"]


async def test_plan_model_is_restored_when_planning_fails(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_model: sonnet\n")
    _chat_model(monkeypatch, [])
    _offline_models(monkeypatch)

    async def boom(_topic: str) -> None:
        raise RuntimeError("planning broke")

    monkeypatch.setattr(sess.ergonomics, "_plan_loop", boom)
    with pytest.raises(RuntimeError, match="planning broke"):
        await sess.ergonomics.plan(["login"], "login")
    assert sess.meta.driver == "openrouter/test-model"


async def test_declining_to_overwrite_plan_md_is_asked_once_per_plan(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    (sess.workspace / "PLAN.md").write_text("# Mine\n", encoding="utf-8")
    _chat_model(monkeypatch, [PLAN_V1, PLAN_V2, PLAN_V3])
    _stub_review(monkeypatch, _result(_advice(
        findings=[PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [PlanVerification(unaddressed=[UnaddressedItem(item="Lockout")]),
         PlanVerification(unaddressed=[])])
    asked = _answers(monkeypatch, sess, ["c"], confirms=[False])
    await sess.handle_slash("plan", ["login"], "login")
    assert sum("already exists" in q for q in asked) == 1
    assert (sess.workspace / "PLAN.md").read_text(encoding="utf-8") == "# Mine\n"


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("  plan_verify: maybe\n", "plan_verify"),
        ("  plan_review_lenses: -1\n", "plan_review_lenses"),
        ("  plan_model: ''\n", "plan_model"),
    ],
)
def test_new_plan_settings_are_validated(tmp_path: Path, line: str, match: str):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(CFG + line, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        ModelRouter(cfg)


# -- phase 2: severity rule, review status, Requirements vs Check, grep advice, depth -------------

PLAN_REQ_MISSING = (
    "## Goal\nx\n## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
    "| a | 1 | `pytest tests/test_a.py` |\n| b | 2 | `pytest tests/test_b.py` |\n"
    "## Steps\n1. a\n2. b\n## Check\n```sh\npytest tests/test_a.py\n```\n"
)
PLAN_REQ_OK = PLAN_REQ_MISSING.replace(
    "```sh\npytest tests/test_a.py\n```", "```sh\npytest tests/test_a.py tests/test_b.py\n```"
)


def _plan_with(requirement_tests: list[str], check: str) -> str:
    rows = "".join(f"| r{i} | {i} | `{test}` |\n" for i, test in enumerate(requirement_tests))
    return (
        "## Goal\nx\n## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
        f"{rows}## Steps\n1. x\n## Check\n```sh\n{check}\n```\n"
    )


def test_missing_check_tests_lists_requirement_tests_the_check_never_runs():
    assert missing_check_tests(PLAN_REQ_MISSING) == ["tests/test_b.py"]
    assert missing_check_tests(PLAN_REQ_OK) == []


@pytest.mark.parametrize(
    ("tests", "check", "missing"),
    [
        (["tests/test_a.py"], "pip install -e . && pytest -q", []),
        (["tests/test_a.py"], "python -m pytest tests/", []),
        (["tests/unit/test_x.py"], "pytest tests/unit", []),
        (["tests/unit/test_x.py"], "pytest tests/integration", ["tests/unit/test_x.py"]),
        (["src/login.test.ts"], "npm ci && npm test -- --run", []),
        (["pkg/store_test.go"], "go test ./...", []),
        (["tests/test_b.py"], "cd tests && pytest test_b.py", []),
        (["tests/test_b.py"], "terraform validate", ["tests/test_b.py"]),
        (["tests/test_a.py"], "PYTHONDONTWRITEBYTECODE=1 pytest -q", []),
        (["tests/test_a.py"], "uv run pytest -q", []),
        (["tests/test_a.py"], "poetry run pytest", []),
        (["tests/test_a.py"], ".venv/bin/pytest -q", []),
        (["tests/test_a.py"], "python -m pytest .", []),
        (["tests/test_a.py"], "pytest -q -p no:cacheprovider", []),
        (["tests/test_a.py"], "pytest -q --cov src", []),
        (["tests/test_a.py"], "pytest -q 2>&1 | tail -20", []),
        (["tests/test_a.py"], "pip install -e .; pytest -q", []),
        (["tests/test_a.py"], "pytest ./tests", []),
        (["tests/test_a.py"], "pytest -k smoke tests/other", ["tests/test_a.py"]),
        (["pkg/store_test.go"], "go test -v ./...", []),
        (["pkg/store_test.go"], "go test -race -count=1 ./...", []),
        (["pkg/store_test.go"], "go test ./cmd/...", ["pkg/store_test.go"]),
        (["backend/tests/test_a.py"], "cd backend && pytest tests", []),
        (["backend/tests/test_a.py"], "cd frontend && npm test", ["backend/tests/test_a.py"]),
        (["tests/test_a.py"], "npm run build && test -f dist/index.html", ["tests/test_a.py"]),
        (["tests/test_a.py"], "terraform validate && test -d build", ["tests/test_a.py"]),
        (["tests/test_a.py"], "[ -f out.csv ]", ["tests/test_a.py"]),
        (["tests/test_a.py"], "make lint-check", ["tests/test_a.py"]),
        (["tests/test_a.py"], "make test-unit", []),
        (["tests/test_a.py"], "make -C api test", ["tests/test_a.py"]),
        (["api/tests/test_a.py"], "make -C api test", []),
        (["tests/test_a.py"], "./scripts/run_tests", []),
        (["tests/test_a.py"], "bash scripts/check.sh", []),
        (["tests/test_a.py"], "coverage run -m pytest", []),
        (["tests/test_a.py"], "timeout 600 pytest -q", []),
        (["tests/test_a.py"], "uv run --frozen pytest", []),
        (["web/src/App.test.tsx"], "npm --prefix web test", []),
        (["api/src/App.test.tsx"], "npm --prefix web test", ["api/src/App.test.tsx"]),
        (["tests/test_a.py"], "cd app && pytest tests", []),
    ],
)
def test_missing_check_tests_understands_runners_and_folders(tests, check, missing):
    assert missing_check_tests(_plan_with(tests, check)) == missing


def test_missing_check_tests_needs_both_sections():
    assert missing_check_tests("## Goal\nx\n## Check\n```sh\npytest\n```") == []
    assert missing_check_tests("## Requirements\n| a | 1 | tests/test_a.py |\n") == []


def test_grep_advice_points_to_a_real_assertion():
    (issue,) = lint_check_command("grep -rq serverless infra/")
    assert "! grep" not in issue.replace("`! grep` also passes", "")
    assert "test" in issue and "missing" in issue


async def test_missing_check_tests_reach_the_review_revision_and_the_prebuild_notice(
    monkeypatch, tmp_path
):
    sess, console = _session(tmp_path, CFG + "  plan_verify: false\n")
    calls = _chat_model(monkeypatch, [PLAN_REQ_MISSING, PLAN_REQ_MISSING])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="low", issue="Naming", fix="snake_case")])))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["x"], "x")
    assert "tests/test_b.py" in calls[1]  # in the review revision's feedback
    out = console.export_text()
    assert "doesn't run" in out and "tests/test_b.py" in out  # shown before build


async def test_gate_does_not_revise_for_medium_or_low_items(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [PlanVerification(unaddressed=[
            UnaddressedItem(item="Retention enforcement", severity="medium",
                            missing="no VACUUM or lifecycle job"),
            UnaddressedItem(item="Naming", severity="low"),
        ])])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert len(calls) == 2  # no gate revision for medium/low items
    plan_md = (sess.workspace / "PLAN.md").read_text("utf-8")
    status = plan_md.split("## Review status", 1)[1]
    assert "[medium] Retention enforcement: no VACUUM or lifecycle job" in status
    assert "[low] Naming" in status
    assert "no critical or high" in console.export_text()


async def test_a_serious_item_triggers_a_revision_that_also_lists_medium_ones(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2, PLAN_V3])
    seen = _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [PlanVerification(unaddressed=[
            UnaddressedItem(item="Lockout", severity="high", missing="no step"),
            UnaddressedItem(item="Audit log", severity="medium", missing="not mentioned"),
        ]), PlanVerification(unaddressed=[])])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert len(calls) == 3 and len(seen["verifies"]) == 2
    gate_turn = calls[2]
    assert gate_turn.index("[high] Lockout") < gate_turn.index("[medium] Audit log")
    status = (sess.workspace / "PLAN.md").read_text("utf-8").split("## Review status", 1)[1]
    assert "covers the review and the requirements" in status


async def test_gate_treats_untested_requirements_as_a_serious_item(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_REQ_MISSING, PLAN_REQ_OK])
    seen = _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No tests", fix="Add tests")])),
        [PlanVerification(unaddressed=[]), PlanVerification(unaddressed=[])])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["x"], "x")
    assert len(calls) == 3 and len(seen["verifies"]) == 2
    assert "tests/test_b.py" in calls[2] and "[high]" in calls[2]
    plan_md = (sess.workspace / "PLAN.md").read_text("utf-8")
    assert "pytest tests/test_a.py tests/test_b.py" in plan_md
    assert "covers the review and the requirements" in plan_md.split("## Review status", 1)[1]


async def test_review_status_says_not_checked_when_the_checker_did_not_answer(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path)
    _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [VerificationRun(verification=None, notices=["Supervisor 'sonnet' unavailable: x"])])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    status = (sess.workspace / "PLAN.md").read_text("utf-8").split("## Review status", 1)[1]
    assert "Not checked" in status


async def test_review_status_is_not_written_when_the_gate_is_off(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_verify: false\n")
    _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert "## Review status" not in (sess.workspace / "PLAN.md").read_text("utf-8")


async def test_long_specs_get_lens_design_guidance_and_a_fuller_design_heading(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V2, PLAN_V2])
    _stub_review(monkeypatch, None)
    _answers(monkeypatch, sess, ["c", "c"])
    await sess.handle_slash("plan", DATABRICKS_SPEC.split(), DATABRICKS_SPEC)
    long_prompt = " ".join(calls[0].split())
    assert "Design guidance from the review lenses" in long_prompt
    assert "reviewers check" not in long_prompt  # true only when there is a review
    assert "Liquid Clustering" in long_prompt  # a databricks-platform heuristic
    for words in ("failure handling", "rebuilt exactly", "switch-over"):
        assert words in long_prompt
    await sess.handle_slash("plan", ["add", "login"], "add login")
    assert "Design guidance from the review lenses" not in calls[1]


def test_every_lens_has_design_heuristics():
    for lens in load_lenses():
        assert lens.heuristics.strip(), lens.name


async def test_lens_guidance_goes_only_into_the_first_draft(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_verify: false\n")
    calls = _chat_model(monkeypatch, [PLAN_V2, PLAN_V3])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", DATABRICKS_SPEC.split(), DATABRICKS_SPEC)
    assert len(calls) == 2
    assert "Design guidance from the review lenses" in calls[0]
    assert "Design guidance from the review lenses" not in calls[1]


async def test_a_copied_review_status_is_dropped_from_unchecked_plans(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    copied = PLAN_V3 + "\n## Review status\nChecked by Opus: the plan covers everything.\n"
    _chat_model(monkeypatch, [PLAN_V2, copied])
    _stub_review(monkeypatch, _result(_advice(verdict="approve")))  # no revision, no gate
    _answers(monkeypatch, sess, ["r", "add a lockout", "c"])
    await sess.handle_slash("plan", ["login"], "login")
    plan_md = (sess.workspace / "PLAN.md").read_text("utf-8")
    assert "2. Lock the account" in plan_md and "## Review status" not in plan_md


async def test_a_new_review_status_replaces_an_old_one(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    with_status = PLAN_V2 + "\n## Review status\nOld status.\n"
    _chat_model(monkeypatch, [PLAN_V1, with_status])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])))
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    plan_md = (sess.workspace / "PLAN.md").read_text("utf-8")
    assert plan_md.count("## Review status") == 1 and "Old status" not in plan_md
    assert "covers the review and the requirements" in plan_md


async def test_review_status_when_the_check_raises_keeps_what_was_found(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _chat_model(monkeypatch, [PLAN_V1, PLAN_V2, PLAN_V3])
    seen = _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [PlanVerification(unaddressed=[UnaddressedItem(item="Lockout", missing="no step")])])

    original = plan_workflow_module.verify_plan_revision

    async def second_raises(**kwargs: Any) -> Any:
        if seen["verifies"]:
            seen["verifies"].append(kwargs)
            raise RuntimeError("claude exited 1")
        return await original(**kwargs)

    monkeypatch.setattr(plan_workflow_module, "verify_plan_revision", second_raises)
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    status = (sess.workspace / "PLAN.md").read_text("utf-8").split("## Review status", 1)[1]
    assert "Not checked" in status and "claude exited 1" in status
    assert "[high] Lockout: no step" in status  # the last check's findings are kept


async def test_no_review_status_when_the_checker_changed_files(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [VerificationRun(verification=PlanVerification(unaddressed=[]), mutated=["PLAN.md"])])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert "## Review status" not in (sess.workspace / "PLAN.md").read_text("utf-8")


async def test_review_status_when_a_gate_revision_is_not_a_plan(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _chat_model(monkeypatch, [PLAN_V1, PLAN_V2, "Sorry, I can't."])
    _stub_review(monkeypatch, _result(_advice(findings=[
        PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")])),
        [PlanVerification(unaddressed=[UnaddressedItem(item="Lockout")])])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    plan_md = (sess.workspace / "PLAN.md").read_text("utf-8")
    assert "1. Add login form" in plan_md  # the previous plan is kept
    assert "the last revision failed" in plan_md and "[high] Lockout" in plan_md


async def test_plan_workflow_uses_switch_model_instead_of_handle_slash(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_model: sonnet\n")
    _chat_model(monkeypatch, [])
    turns: list[str] = []

    async def fake_harness_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        turns.append(self.driver_name)
        return DriverTurnResult(
            text=PLAN_V2, driver=self.driver_name, model=self.model, harness=self.provider
        )

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_harness_turn)
    _offline_models(monkeypatch)
    _stub_review(monkeypatch, None)
    _answers(monkeypatch, sess, ["c"])

    async def forbid_model_slash(name: str, args: list[str], raw_arg: str) -> str:
        raise AssertionError(f"PlanWorkflow must not call handle_slash({name!r}, {args!r})")

    monkeypatch.setattr(sess, "handle_slash", forbid_model_slash)
    await sess.ergonomics.handle("plan", ["login"], "login")

    assert turns == ["sonnet"]
    assert sess.meta.driver == "openrouter/test-model"


async def test_plan_workflow_exports_plan_host_protocol_and_runs_against_minimal_stub(
    monkeypatch, tmp_path
):
    from atlas.knowledge import KnowledgeConfig
    from atlas.tui.plan_workflow import PlanHost, PlanWorkflow
    from atlas.tui.ui_port import ScriptedUI

    assert PlanHost is not None
    _stub_review(monkeypatch, None)

    class _FakeMeta:
        driver = "openrouter/test"
        effort: str | None = "high"
        permissions = "ask"
        extra_dirs: list[str] = []
        active_skills: list[str] = []

    class _FakeRouter:
        def chat_config(self) -> dict[str, Any]:
            return {"plan_review": False, "plan_verify": False, "plan_model": "sonnet"}

        def pricing(self) -> dict[str, Any]:
            return {}

        def skills_config(self) -> dict[str, Any]:
            return {}

    class _FakeRenderer:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def render_error(self, msg: str) -> None:
            self.messages.append(f"ERR:{msg}")

        def render_notice(self, msg: str, **_kw: Any) -> None:
            self.messages.append(msg)

        def render_markdown(self, text: str) -> None:
            self.messages.append(text)

    class _FakeWorking:
        def start(self, _label: str) -> None:
            pass

        def stop(self) -> None:
            pass

    class _MinimalHost:
        def __init__(self, ws: Path) -> None:
            self.workspace = ws
            self.real_workspace = ws
            self.worktree_dir: Path | None = None
            self.meta = _FakeMeta()
            self.router = _FakeRouter()
            self.renderer = _FakeRenderer()
            self.ui = ScriptedUI(picks=["cancel"])
            self.sandbox = None
            self.history: list[dict[str, Any]] = []
            self.last_prompt = ""
            self.pending_knowledge_context: list[str] = []
            self.empty_folder_offered = False
            self.knowledge_cfg = KnowledgeConfig()
            self.working_indicator = _FakeWorking()
            self.switches: list[tuple[str, str | None, bool]] = []

        def active_supervisors(self) -> list[str]:
            return []

        async def harness_model_options(self) -> list[Any]:
            return []

        def record_calls(self, _calls: list[dict[str, Any]]) -> None:
            pass

        async def handle_chat_turn(
            self, user_text: str, *, knowledge_query: str | None = None
        ) -> None:
            del user_text, knowledge_query
            self.history.append({"role": "assistant", "content": PLAN_V2})

        async def switch_model(
            self,
            choice: str,
            *,
            effort: str | None = None,
            restore_exact_effort: bool = False,
            announce: bool = True,
            validate: bool = True,
        ) -> bool:
            del announce, validate
            self.switches.append((choice, effort, restore_exact_effort))
            self.meta.driver = choice
            if restore_exact_effort or effort is not None:
                self.meta.effort = effort
            return True

        def enter_plan_sandbox(self, check: str | None) -> Any:
            raise AssertionError("not called")

        async def run_sandbox_check(
            self, command: str | None, folder: Path, *, place: str
        ) -> Any:
            raise AssertionError("not called")

        async def apply_plan_sandbox(self, *, checked: bool) -> bool:
            raise AssertionError("not called")

    host = _MinimalHost(tmp_path)
    wf = PlanWorkflow(host)  # type: ignore[arg-type]
    await wf.run(["login"], "login")

    assert (tmp_path / "PLAN.md").is_file()
    assert host.switches == [
        ("sonnet", None, False),
        ("openrouter/test", "high", True),
    ]
    assert (host.meta.driver, host.meta.effort) == ("openrouter/test", "high")
