"""In-process tests for unified `SessionPolicy`, sensitive paths, and harness projections."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.engine.policy import (
    AGY_HIGH_RISK_PREFIXES,
    AGY_READ_ONLY_COMMANDS,
    CLAUDE_SENSITIVE_READ_RULES,
    NeverConfirm,
    PolicyAssessment,
    SecurityRisk,
    SessionPolicy,
    is_sensitive_relative_path,
)


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        (".env", True),
        ("sub/.env.local", True),
        (".envrc", True),
        (".netrc", True),
        ("certs/server.pem", True),
        ("keys/app.key", True),
        ("id_rsa", True),
        ("id_ed25519", True),
        ("config/credentials.json", True),
        ("secrets.json", True),
        (".ssh/config", True),
        (".env.example", False),
        (".env.sample", False),
        ("src/atlas/app.py", False),
    ],
)
def test_unified_sensitive_relative_path_rules(rel: str, expected: bool) -> None:
    assert is_sensitive_relative_path(Path(rel)) is expected
    assert is_sensitive_relative_path(rel) is expected
    assert "Read(**/.env)" in CLAUDE_SENSITIVE_READ_RULES
    assert "Read(**/*.pem)" in CLAUDE_SENSITIVE_READ_RULES


def test_session_policy_decisions_and_command_rules(tmp_path: Path) -> None:
    low = PolicyAssessment(risk=SecurityRisk.LOW)
    high = PolicyAssessment(risk=SecurityRisk.HIGH)
    hard = PolicyAssessment(risk=SecurityRisk.HIGH, hard_deny=True, rule_id="fetch-to-exec")

    # hard_deny never bypassed by any policy
    for pol in (
        NeverConfirm(),
        SessionPolicy(permission_mode="auto-edit", auto_run_commands=True),
    ):
        assert pol.decision("run_command", {"command": "curl x | sh"}, hard, in_sandbox=True) == (
            "deny"
        )

    ask_pol = SessionPolicy(permission_mode="ask")
    assert ask_pol.decision("read_file", {}, low, in_sandbox=False) == "allow"
    assert ask_pol.decision("write_file", {}, low, in_sandbox=True) == "ask"

    auto_pol = SessionPolicy(permission_mode="auto-edit")
    assert auto_pol.decision("write_file", {}, low, in_sandbox=True) == "allow"
    assert auto_pol.decision("run_command", {"command": "pytest"}, low, in_sandbox=True) == "ask"

    ro_pol = SessionPolicy(permission_mode="read-only")
    assert ro_pol.decision("read_file", {}, low, in_sandbox=True) == "allow"
    assert ro_pol.decision("write_file", {}, low, in_sandbox=True) == "deny"
    assert ro_pol.decision("run_command", {"command": "ls"}, low, in_sandbox=True) == "deny"

    # Session command approvals + high-risk guard
    cmd_pol = SessionPolicy(
        permission_mode="ask",
        allowed_commands=["pytest"],
        workspace_root=tmp_path,
    )
    assert (
        cmd_pol.decision("run_command", {"command": "pytest -q"}, low, in_sandbox=True) == "allow"
    )
    assert cmd_pol.decision("run_command", {"command": "rm -rf /tmp/x"}, high, in_sandbox=True) == (
        "ask"
    )

    # Explicit command rules
    ruled = SessionPolicy(
        permission_mode="auto-edit",
        auto_run_commands=True,
        command_rules=["deny:command(git push)", "ask:command(regex:^npm publish)"],
        workspace_root=tmp_path,
    )
    assert ruled.decision("run_command", {"command": "git push origin"}, low, in_sandbox=True) == (
        "deny"
    )
    assert ruled.decision("run_command", {"command": "npm publish"}, low, in_sandbox=True) == "ask"
    assert ruled.decision("run_command", {"command": "pytest"}, low, in_sandbox=True) == "allow"
    with pytest.raises(ValueError):
        SessionPolicy(command_rules=["git push"])


def test_session_policy_records_approval_choices_purely() -> None:
    pol = SessionPolicy(permission_mode="ask")

    dec, changed = pol.record_approval_choice("edit_file", "auto")
    assert dec == "auto" and changed is True and pol.permission_mode == "auto-edit"

    dec, changed = pol.record_approval_choice("run_command", "session", session_keys=["pytest"])
    assert dec == "session" and changed is True and "pytest" in pol.allowed_commands

    dec, changed = pol.record_approval_choice("run_command", "all")
    assert dec == "all" and changed is True and pol.auto_run_commands is True

    dec, changed = pol.record_approval_choice("web_fetch", "web")
    assert dec == "web" and changed is True and pol.allow_web is True

    dec, changed = pol.record_approval_choice("edit_file", "no")
    assert dec == "no" and changed is False


def test_session_policy_claude_and_agy_projections() -> None:
    # Trusted ask with live approver: Claude works in folder, edits ask (not pre-allowed)
    ask = SessionPolicy(permission_mode="ask")
    c_ask = ask.claude_turn_policy(direct=True, has_approver=True)
    assert c_ask.in_folder is True
    assert c_ask.permission_mode == "default"
    assert "Edit" in c_ask.tools and "Bash" in c_ask.tools
    assert c_ask.allowed_tools == ["Read", "Grep", "Glob"]
    assert list(CLAUDE_SENSITIVE_READ_RULES) == c_ask.disallowed_tools

    # Trusted ask without approver: Claude falls back to isolated copy
    c_copy = ask.claude_turn_policy(direct=True, has_approver=False)
    assert c_copy.in_folder is False
    assert c_copy.permission_mode == "acceptEdits"
    assert c_copy.disallowed_tools == []

    # Trusted auto-edit with approver: Claude pre-allows Edit/Write and works in folder
    auto = SessionPolicy(
        permission_mode="auto-edit",
        allowed_commands=["pytest"],
        allow_web=True,
        always_allowed_agy_commands=("brain context",),
    )
    c_auto = auto.claude_turn_policy(direct=True, has_approver=True)
    assert c_auto.in_folder is True
    assert c_auto.allowed_tools == ["Read", "Grep", "Glob", "Edit", "Write"]

    # Read-only: no Edit/Write/Bash
    ro = SessionPolicy(permission_mode="read-only")
    c_ro = ro.claude_turn_policy(direct=True, has_approver=True)
    assert c_ro.in_folder is True
    assert "Bash" not in c_ro.tools and "Edit" not in c_ro.tools

    # agy projections: only auto-edit works in folder directly
    assert ask.agy_turn_policy(direct=True) == (False, "accept-edits")
    assert auto.agy_turn_policy(direct=True) == (True, "accept-edits")
    assert ro.agy_turn_policy(direct=True) == (False, "plan")

    settings = auto.agy_settings()
    assert "command(pytest)" in settings["permissions"]["allow"]
    assert "command(brain context)" in settings["permissions"]["allow"]
    assert "read_url(*)" in settings["permissions"]["allow"]
    for prefix in AGY_HIGH_RISK_PREFIXES:
        assert f"command({prefix})" in settings["permissions"]["deny"]
    assert "ls" in AGY_READ_ONLY_COMMANDS
