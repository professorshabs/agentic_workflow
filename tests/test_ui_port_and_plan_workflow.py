"""Interface-level tests for `TerminalUI` port, `PlanWorkflow`, and `plan_check_lint` (Phase 7)."""

from __future__ import annotations

import re
from pathlib import Path

from atlas.tui.plan_check_lint import (
    check_shell_syntax,
    lint_check_command,
    lint_check_command_split,
    lint_plan_structure,
    missing_check_tests,
    plan_check_command,
)
from atlas.tui.plan_workflow import PlanRunState, PlanWorkflow
from atlas.tui.ui_port import ScriptedUI
from tests.test_plan_review_build import CFG, _chat_model, _session


def test_plan_check_lint_module_is_standalone_and_functional() -> None:
    plan = (
        "## Goal\nBuild widget\n"
        "## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
        "| R1 | 1 | `tests/test_widget.py` |\n"
        "## Steps\n1. Build\n"
        "## Check\n```sh\npytest tests/test_widget.py\n```\n"
    )
    cmd = plan_check_command(plan)
    assert cmd == "pytest tests/test_widget.py"
    assert lint_check_command(cmd) == []
    assert check_shell_syntax(cmd) is None
    assert missing_check_tests(plan) == []
    assert lint_plan_structure(plan) == []


async def test_scripted_ui_drives_plan_workflow_without_session_monkeypatches(
    monkeypatch, tmp_path: Path
) -> None:
    plan = (
        "## Goal\nLogin\n"
        "## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
        "| R1 | 1 | `tests/test_login.py` |\n"
        "## Steps\n1. Add login\n"
        "## Check\n```sh\npytest tests/test_login.py\n```\n"
    )
    ui = ScriptedUI(picks=["c"], confirms=[True], answers=[])
    sess, console = _session(tmp_path, CFG + "  plan_review: false\n")
    sess.ui = ui
    _chat_model(monkeypatch, [plan])

    assert isinstance(sess.ergonomics._plan_workflow, PlanWorkflow)
    assert isinstance(sess.ergonomics._plan_workflow.state, PlanRunState)

    await sess.handle_slash("plan", ["add", "login"], "add login")

    assert (sess.real_workspace / "PLAN.md").is_file()
    assert ui.pick_titles and any("PLAN.md is ready" in t for t in ui.pick_titles)
    assert "Plan kept in PLAN.md" in console.export_text()


def test_tui_delegated_modules_have_no_private_session_attribute_leaks() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "atlas" / "tui"
    pattern = re.compile(r"\b(?:self\.s|sess)\._[a-zA-Z0-9_]+")
    for name in ("plan_workflow.py", "ergonomics.py", "slash_handlers.py"):
        text = (root / name).read_text(encoding="utf-8")
        leaks = pattern.findall(text)
        assert leaks == [], f"{name} still reaches into private session members: {leaks}"


def test_real_env_and_credentials_check_lint_stay_blocking_while_grep_is_advisory(
    tmp_path: Path,
) -> None:
    blocking, advisory = lint_check_command_split(
        "grep -q ok README.md && terraform apply -auto-approve && aws s3 ls"
    )
    assert len(advisory) == 1 and "grep" in advisory[0]
    assert len(blocking) == 2
    assert any("real environment" in b for b in blocking)
    assert any("cloud credentials" in b for b in blocking)

    sess, _ = _session(tmp_path)
    plan_file = tmp_path / "PLAN.md"
    plan_file.write_text(
        "## Goal\nDeploy\n"
        "## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
        "| R1 | 1 | `tests/test_app.py` |\n"
        "## Approach\nOption A vs Option B.\n"
        "## Steps\n1. Do it\n"
        "## Check\n```sh\npytest tests/test_app.py && terraform apply\n```\n",
        encoding="utf-8",
    )
    plan_blocking, plan_advisory = sess.ergonomics._plan_workflow._plan_lint_split(plan_file)
    assert any("real environment" in item for item in plan_blocking)
    assert plan_advisory == []


def test_quote_aware_check_splitter_handles_compound_bash_and_sh_commands() -> None:
    plan = (
        "## Goal\nMonorepo\n"
        "## Requirements\n| Requirement | Step(s) | Test |\n|---|---|---|\n"
        "| R1 | 1 | `backend/tests/test_a.py` |\n"
        "| R2 | 2 | `web/app.test.ts` |\n"
        "## Steps\n1. Backend\n2. Web\n"
        "## Check\n```sh\n"
        "bash -c 'cd backend && pytest tests/test_a.py' && "
        'sh -c "cd web && npm test"\n'
        "```\n"
    )
    assert missing_check_tests(plan) == []


async def test_scripted_ui_drives_sandbox_apply_end_to_end_and_legacy_hooks_removed(
    tmp_path: Path,
) -> None:
    from atlas.tui.drivers import HarnessChatDriver

    pw_src = (
        Path(__file__).resolve().parents[1] / "src" / "atlas" / "tui" / "plan_workflow.py"
    ).read_text(encoding="utf-8")
    assert "_ergonomics_hook" not in pw_src
    assert not hasattr(HarnessChatDriver, "MODEL_MAP")

    # ScriptedUI drives app.py's apply_plan_sandbox (conflict confirm + diff approval picker).
    ui = ScriptedUI(picks=["yes"], confirms=[True])
    sess, _ = _session(tmp_path, CFG + "  plan_review: false\n")
    sess.meta.permissions = "ask"
    sess.ui = ui
    (sess.real_workspace / "hello.txt").write_text("v0\n", encoding="utf-8")
    sandbox = sess.enter_plan_sandbox("test -f hello.txt")
    (sandbox.root / "hello.txt").write_text("v1\n", encoding="utf-8")
    (sess.real_workspace / "hello.txt").write_text("user\n", encoding="utf-8")

    applied = await sess.apply_plan_sandbox(checked=True)
    assert applied is True
    assert (sess.real_workspace / "hello.txt").read_text(encoding="utf-8") == "v1\n"
    assert any("Overwrite your version?" in q for q in ui.confirm_questions)
    assert any("Apply the sandbox build" in t for t in ui.pick_titles)

    # ScriptedUI also drives _harness_works_in_folder and _approval_cb without mutating sess._*.
    sess2, _ = _session(tmp_path / "s2", CFG + "  plan_review: false\n")
    ui2 = ScriptedUI(picks=["yes"], confirms=[True], interactive=True)
    sess2.ui = ui2
    assert await sess2._harness_works_in_folder() is True
    assert any("Trust " in q for q in ui2.confirm_questions)
    decision = await sess2._approval_cb("write_file", "Write a.py", "+x = 1")
    assert decision == "yes"
    assert any("Write a.py" in t for t in ui2.pick_titles)
