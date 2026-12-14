"""Fixes from the 2026-12-14 code review of the `/plan` upgrade and the model-name change.

- `missing_check_tests` counted a test as run whenever its path appeared anywhere in the
  check (`test -f`, `ls`, `--ignore=`), and a whole-suite run counted test files of any
  language (`pytest -q` "ran" `app.test.ts`).
- `## Check` in a `~~~` fence was not parsed; `AWS_PROFILE=x aws …` escaped the lint.
- PLAN.md starts with `# Plan: {request}`: a pasted spec with its own `## Requirements` /
  `## Check` headings was read instead of the plan's sections.
- Single ordinary words (`workflows`, `shortcuts`, `composer`) picked platform lenses for
  unrelated requests, and a small lens cap dropped the platform lens.
- The coverage check re-resolved an agy-run reviewer by its bare name (`claude-…-high`
  without `agy:`), which can switch harness.
- The sandbox apply checked your edits before the approval card and wrote after it.

No model, `claude` or `agy` is called.
"""

from __future__ import annotations

from typing import Any

import pytest

from atlas.review_lenses import select_lenses
from atlas.tui.effort import nearest_effort
from atlas.tui.models import resolve_harness_model
from atlas.tui.plan_review import (
    PlanFinding,
    PlanReviewAdvice,
    PlanReviewerReport,
    PlanVerification,
    lint_check_command,
    merge_plan_reviews,
    missing_check_tests,
    plan_check_command,
)
from atlas.tui.tools import AGY_READ_ONLY_COMMANDS
from tests.test_plan_review_build import CFG, _answers, _chat_model, _offline_models, _session
from tests.test_plan_review_upgrade import _plan_with, _stub_review
from tests.test_plan_sandbox import _answers as _sandbox_answers
from tests.test_plan_sandbox import _Builder, _full_build, _install, _sandbox
from tests.test_plan_sandbox import _session as _sandbox_session

# -- which tests the check runs ------------------------------------------------------------


@pytest.mark.parametrize(
    ("tests", "check", "missing"),
    [
        # Naming a test file is not running it.
        (["tests/test_api.py"], "test -f tests/test_api.py && echo ok", ["tests/test_api.py"]),
        (["tests/test_api.py"], "ls tests/test_api.py", ["tests/test_api.py"]),
        (["tests/test_api.py"], "cat tests/test_api.py | wc -l", ["tests/test_api.py"]),
        (["tests/test_api.py"], "pytest -q --ignore=tests/test_api.py", ["tests/test_api.py"]),
        (["tests/test_api.py"], "pytest -q --ignore tests/test_api.py", ["tests/test_api.py"]),
        (["tests/unit/test_m.py"], "pytest -q --ignore tests/unit", ["tests/unit/test_m.py"]),
        (["tests/test_a.py"], "pytest -q --ignore=tests/other", []),
        (["tests/test_a.py"], "pytest -q --deselect tests/test_a.py::test_slow", []),
        # A runner runs its own language's tests only.
        (["web/src/app.test.ts"], "pytest -q", ["web/src/app.test.ts"]),
        (["svc/foo_test.go"], "pytest -q", ["svc/foo_test.go"]),
        (["web/a.test.ts"], "pytest web", ["web/a.test.ts"]),
        (["tests/test_a.py"], "npx vitest run", ["tests/test_a.py"]),
        (["tests/test_a.py"], "go test ./...", ["tests/test_a.py"]),
        (["web/a.test.ts"], "npx vitest run", []),
        # Suites that can run anything still count.
        (["web/src/app.test.ts", "tests/test_a.py"], "make test", []),
        (["tests/test_a.py"], "./scripts/run_tests", []),
        # Running a test file directly still counts.
        (["tests/test_a.py"], "python tests/test_a.py", []),
        (["tests/test_a.py"], "python -m unittest tests/test_a.py", []),
        (["tests/test_a.py"], "python -m unittest tests.test_a", []),
        (["tests/test_a.py"], "python -m unittest", []),
        (["tests/test_a.py"], "./tests/test_a.py", []),
        (["web/a.test.js"], "node --test web/a.test.js", []),
        (["web/a.test.js"], "node --test", []),
        (["tests/test_a.py"], "python tests/test_b.py", ["tests/test_a.py"]),
        # Package-manager and wrapper forms real plans use (fresh review, 2026-12-14).
        (["web/src/a.test.ts"], "pnpm vitest run web/src/a.test.ts", []),
        (["web/src/a.test.ts"], "pnpm exec vitest run", []),
        (["web/src/a.test.ts"], "yarn vitest run", []),
        (["web/src/a.test.ts"], "npm exec vitest -- run", []),
        (["web/src/a.test.ts"], "pnpm dlx vitest run", []),
        (["web/src/a.test.ts"], "npm run test:unit", []),
        (["e2e/login.spec.ts"], "npx playwright test e2e/login.spec.ts", []),
        (["e2e/login.spec.ts"], "npx playwright test", []),
        (["e2e/login.spec.ts"], "npx playwright test e2e/other.spec.ts", ["e2e/login.spec.ts"]),
        (["e2e/login.spec.ts"], "npx cypress run --spec e2e/login.spec.ts", []),
        (["tests/test_a.py"], "uvx pytest tests/test_a.py", []),
        (["tests/test_a.py"], "pipx run pytest tests", []),
        (["tests/test_a.py"], "conda run -n env pytest tests/test_a.py", []),
        (["tests/test_a.py"], "xvfb-run -a pytest tests", []),
        (["tests/test_a.py"], "bash -c 'pytest tests/test_a.py'", []),
        (["tests/test_a.py"], "bash -c 'ls tests/test_a.py'", ["tests/test_a.py"]),
        (["src/a.test.ts"], "bun test --timeout 5000", []),
        (["src/a.test.ts"], "node --import tsx --test", []),
        (["src/a.test.ts"], "node --test-reporter spec --test src/a.test.ts", []),
    ],
)
def test_check_counts_only_tests_it_actually_runs(tests, check, missing):
    assert missing_check_tests(_plan_with(tests, check)) == missing


def test_tilde_fences_are_read_like_backtick_fences():
    plan = "## Goal\nx\n## Check\n~~~sh\npytest -q &&\nnpm test\n~~~\n## Notes\nn\n"
    assert plan_check_command(plan) == "pytest -q && npm test"
    tilde = "## Requirements\n| a | 1 | `tests/test_a.py` |\n## Check\n~~~sh\npytest tests\n~~~\n"
    assert missing_check_tests(tilde) == []


def test_a_heading_inside_a_tilde_fence_does_not_end_the_section():
    plan = "## Check\n~~~sh\n# install first\npip install -e .\npytest -q\n~~~\n"
    assert plan_check_command(plan) == "pip install -e . && pytest -q"


def test_lint_still_flags_a_check_aimed_at_prod_through_a_variable():
    for check in ("DEPLOY_ENV=prod pytest tests/e2e", "TARGET=prod make smoke",
                  "STAGE=production npm run deploy:check"):
        (issue,) = lint_check_command(check)
        assert "real environment" in issue, check


def test_lint_sees_through_environment_assignments():
    (issue,) = lint_check_command("AWS_PROFILE=dev aws s3 ls")
    assert "credentials" in issue and "AWS_PROFILE=dev aws s3 ls" in issue
    (issue,) = lint_check_command("env TF_VAR_x=1 terraform -chdir=infra plan")
    assert "credentials" in issue
    assert lint_check_command("PYTHONDONTWRITEBYTECODE=1 pytest -q") == []


# -- PLAN.md's header keeps the request out of the plan's sections ---------------------------

SPEC = (
    "Fraud labels\n\n"
    "## Requirements\n| R1 | labels | `tests/test_spec_only.py` |\n\n"
    "## Check\nrun `terraform apply` against prod\n"
)
PLAN = (
    "## Goal\nLabels\n## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
    "| a | 1 | `tests/test_a.py` |\n## Steps\n1. a\n## Check\n```sh\npytest tests/test_a.py\n```\n"
)


async def test_a_pasted_spec_with_headings_does_not_hide_the_plans_sections(
    monkeypatch, tmp_path
):
    sess, console = _session(tmp_path, CFG + "  plan_review: false\n")
    _chat_model(monkeypatch, [PLAN])
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", SPEC.split(), SPEC)

    plan_md = (sess._real_workspace / "PLAN.md").read_text("utf-8")
    assert plan_md.startswith("# Plan: Fraud labels\n")
    assert "> ## Requirements" in plan_md  # the request is quoted, not a section
    out = console.export_text()
    assert "test_spec_only" not in out  # the plan's own check runs its own tests
    assert "terraform apply" not in out  # nor is the request's text linted as the check


async def test_a_one_line_request_keeps_the_old_header(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path, CFG + "  plan_review: false\n")
    _chat_model(monkeypatch, [PLAN])
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["add", "login"], "add login")
    plan_md = (sess._real_workspace / "PLAN.md").read_text("utf-8")
    assert plan_md.startswith("# Plan: add login\n\n## Goal")


# -- review lenses -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "request_text",
    [
        "Add keyboard shortcuts to the editor page",
        "Fix our GitHub workflows so CI runs on pull requests",
        "Use composer to install the PHP dependencies",
        "Press F2 to rename a file in the tree view",
        "Write a vertex shader for the water surface",
        "Take a database snapshot before the migration",
        "Press F2 to open the keyboard shortcuts panel",
        "Add keyboard shortcuts and screen mirroring",
    ],
)
def test_an_ordinary_word_alone_does_not_pick_a_platform_lens(request_text):
    picked = select_lenses(request_text, cap=7)
    assert not [lens.name for lens in picked if lens.kind == "platform"]


@pytest.mark.parametrize(
    ("request_text", "platform"),
    [
        ("Schedule the Databricks workflows for the nightly load", "databricks-platform"),
        ("Load the events into BigQuery every hour", "gcp-platform"),
        ("Orchestrate with Cloud Composer on GCP", "gcp-platform"),
        ("Build the Power BI semantic model over OneLake", "microsoft-fabric-platform"),
        ("Add dbt snapshots for the customer dimension", "dbt-analytics-engineer"),
        ("Deploy the API to Cloud Run", "gcp-platform"),
        ("Run it on Cloud Run with a Cloud SQL Postgres database", "gcp-platform"),
        ("Move the nightly jobs to Cloud Functions triggered by Pub/Sub", "gcp-platform"),
        ("Train the churn model on Vertex AI", "gcp-platform"),
        ("Build a Looker dashboard over the sales mart", "gcp-platform"),
        ("Build a Dataflow job that streams clicks", "gcp-platform"),
        ("Migrate our Azure Synapse warehouse", "microsoft-fabric-platform"),
        ("Set up Purview scanning for the lake", "microsoft-fabric-platform"),
        ("Move the reporting tables to Spanner", "gcp-platform"),
    ],
)
def test_platform_words_still_pick_their_lens(request_text, platform):
    assert platform in [lens.name for lens in select_lenses(request_text, cap=7)]


def test_a_small_cap_keeps_the_platform_lens():
    spec = "We need a Snowflake warehouse pipeline that loads daily orders. " * 20
    names = [lens.name for lens in select_lenses(spec, cap=3)]
    assert "snowflake-platform" in names and len(names) == 3
    full = [lens.name for lens in select_lenses(spec, cap=7)]
    assert full[:3] == ["analyst", "system-architect", "test-engineer"]  # order unchanged


# -- the coverage check asks the reviewer that answered, on the same harness ------------------


async def test_the_check_runs_an_agy_reviewer_on_agy(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _offline_models(monkeypatch)
    _chat_model(monkeypatch, [PLAN, PLAN])
    advice = PlanReviewAdvice(
        verdict="needs_revision",
        findings=[PlanFinding(severity="high", issue="No lockout", fix="Lock after 5")],
    )
    review = merge_plan_reviews([
        PlanReviewerReport(name="claude-opus-6-high", model="claude-opus-6-high",
                           harness="agy", advice=advice),
    ])
    seen = _stub_review(monkeypatch, review, [PlanVerification(unaddressed=[])])
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["login"], "login")

    supervisor = seen["verifies"][0]["supervisor"]
    spec = resolve_harness_model(supervisor)
    assert spec is not None and spec[0] == "agy", supervisor


# -- the sandbox apply checks your folder again after you approve -----------------------------


async def test_an_edit_made_while_the_apply_card_is_open_is_not_overwritten(
    monkeypatch, tmp_path
):
    sess, console = _sandbox_session(tmp_path, permissions="ask")
    builder = _Builder(sess, [_full_build])
    _install(monkeypatch, builder)
    _sandbox_answers(monkeypatch, sess, ["b", "1", "s"])

    async def approve_after_an_edit(title: str, diff: str) -> bool:
        main = sess._real_workspace / "src" / "main.js"
        main.parent.mkdir(exist_ok=True)
        main.write_text("// I wrote this while the card was open\n")
        return True

    monkeypatch.setattr(sess, "_diff_approval_cb", approve_after_an_edit)
    await sess.handle_slash("plan", ["a", "horse"], "a horse")

    main = sess._real_workspace / "src" / "main.js"
    assert main.read_text() == "// I wrote this while the card was open\n"
    assert not (sess._real_workspace / "dist").exists()  # nothing applied
    assert _sandbox(sess).is_dir()  # kept for /sandbox apply
    assert "src/main.js" in console.export_text()


async def test_a_conflict_you_accepted_then_edited_again_is_not_overwritten(
    monkeypatch, tmp_path
):
    sess, _ = _sandbox_session(tmp_path, permissions="ask")
    readme = sess._real_workspace / "README.md"
    readme.write_text("mine\n")

    def build_and_user_edits(ws):
        _full_build(ws)
        (ws / "README.md").write_text("from the build\n")
        readme.write_text("my first edit\n")

    builder = _Builder(sess, [build_and_user_edits])
    _install(monkeypatch, builder)
    _sandbox_answers(monkeypatch, sess, ["b", "1", "s"], confirms=[True])  # overwrite: yes

    async def approve_after_another_edit(title: str, diff: str) -> bool:
        readme.write_text("my second edit, made while the card was open\n")
        return True

    monkeypatch.setattr(sess, "_diff_approval_cb", approve_after_another_edit)
    await sess.handle_slash("plan", ["a", "horse"], "a horse")

    assert readme.read_text() == "my second edit, made while the card was open\n"
    assert _sandbox(sess).is_dir()


async def test_a_late_edit_past_the_diff_cut_off_is_still_noticed(monkeypatch, tmp_path):
    from atlas.tui import plan_sandbox

    monkeypatch.setattr(plan_sandbox, "_MAX_DIFF_CHARS", 10)  # every diff is cut
    sess, _ = _sandbox_session(tmp_path, permissions="ask")
    readme = sess._real_workspace / "README.md"
    readme.write_text("mine\n")

    def build_and_user_edits(ws):
        _full_build(ws)
        (ws / "README.md").write_text("from the build\n")
        readme.write_text("my first edit\n")

    builder = _Builder(sess, [build_and_user_edits])
    _install(monkeypatch, builder)
    _sandbox_answers(monkeypatch, sess, ["b", "1", "s"], confirms=[True])

    async def approve_after_another_edit(title: str, diff: str) -> bool:
        readme.write_text("my second edit\n")
        return True

    monkeypatch.setattr(sess, "_diff_approval_cb", approve_after_another_edit)
    await sess.handle_slash("plan", ["a", "horse"], "a horse")
    assert readme.read_text() == "my second edit\n"


def test_a_fence_line_with_an_info_string_does_not_close_a_fence():
    plan = "## Check\n```sh\npytest -q\n```py\nprint(1)\n```\n## Notes\n"
    assert plan_check_command(plan) == "pytest -q"
    from atlas.tui.plan_review import _CHECK_HEADING_RE, _section_body
    body = _section_body("## Check\n```\n## not a heading\n```text\n```\n## Next\n",
                         _CHECK_HEADING_RE)
    assert body is not None and "## not a heading" in body and "## Next" not in body


def test_a_request_whose_first_line_is_a_bare_hash_still_gets_a_title():
    from atlas.tui.ergonomics import plan_file_header
    header = plan_file_header("#\nFraud labels\n## Requirements\n- a")
    assert header.startswith("# Plan: Fraud labels\n")


# -- small ones ----------------------------------------------------------------------------


def test_read_only_agy_commands_cannot_write_files():
    # `git log --output=F`, `tree -o F` and `file -C` write files, and agy matches a rule as a
    # token prefix, so none of them can be allowed without asking.
    for writer in ("git log", "tree", "file"):
        assert writer not in AGY_READ_ONLY_COMMANDS


def test_nearest_effort_with_no_levels_keeps_the_target():
    assert nearest_effort("high", ()) == "high"


def test_plain_claude_names_go_to_claude_code_but_agy_level_ids_go_to_agy():
    """The documented rule (ARCHITECTURE.md): plain `claude-*` runs on Claude Code, except the
    level ids agy lists for its Claude models (`claude-opus-5-5-high`)."""
    assert resolve_harness_model("claude-opus-5-5") == (
        "claude_code", "claude-opus-5-5", "claude-opus-5-5"
    )
    spec: Any = resolve_harness_model("claude-opus-5-5-high")
    assert spec[0] == "agy"


def test_lint_splits_semicolon_and_or_and_reports_multiple_issues_per_command():
    issues_semi = lint_check_command("pytest -q; aws s3 ls")
    assert any("credentials" in i for i in issues_semi)
    issues_or = lint_check_command("false || terraform apply")
    assert any("real environment" in i for i in issues_or)
    issues_both = lint_check_command("grep -r secret prod.env")
    assert any("passes only when it finds a match" in i for i in issues_both)
    assert any("real environment" in i for i in issues_both)


@pytest.mark.parametrize(
    ("tests", "check", "missing"),
    [
        (["tests/integration_test.rs"], "cargo test", []),
        (["tests/integration_test.rs"], "cargo test --test integration_test", []),
        (["tests/integration_test.rs"], "cargo test --test other_test",
         ["tests/integration_test.rs"]),
        (["tests/integration_test.rs"], "pytest -q", ["tests/integration_test.rs"]),
        (["web/src/a.test.ts"], "npm --prefix=web test", []),
        (["other/a.test.ts"], "npm --prefix=web test", ["other/a.test.ts"]),
        (["web/src/a.test.ts"], "pnpm --dir=web test", []),
        (["web/src/a.test.ts"], "make -Cweb test", []),
        (["other/a.test.ts"], "make -Cweb test", ["other/a.test.ts"]),
        (["web/src/a.test.ts"], "make --directory=web test", []),
    ],
)
def test_check_handles_rust_tests_and_glued_directory_flags(tests, check, missing):
    assert missing_check_tests(_plan_with(tests, check)) == missing


def test_effort_and_display_tag_helpers_are_shared():
    from atlas.tui import effort, models

    assert models.EFFORT_LEVELS == effort.EFFORT_LEVELS
    assert models.append_display_tag("Claude Opus 5.5", "supervisor") == (
        "Claude Opus 5.5 (supervisor)"
    )
    assert models.append_display_tag("Gemini 4 Neon (medium)", "supervisor") == (
        "Gemini 4 Neon (medium, supervisor)"
    )
