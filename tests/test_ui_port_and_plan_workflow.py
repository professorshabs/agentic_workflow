"""Interface-level tests for `TerminalUI` port, `PlanWorkflow`, and `plan_check_lint` (Phase 7)."""

from __future__ import annotations

import re
from pathlib import Path

from atlas.tui.plan_check_lint import (
    check_shell_syntax,
    lint_check_command,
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
