"""Headless `agy` can't ask before a command, so without an allow rule even `ls` is skipped
("headless agy cannot prompt for permission (run_command: ls -la …)"). Like Claude Code's
read-only commands, a short list of commands that only look is always allowed; anything that
can change files or run another program still needs `/permissions allow …`.
"""

from __future__ import annotations

from atlas.tui.tools import (
    AGY_HIGH_RISK_PREFIXES,
    AGY_READ_ONLY_COMMANDS,
    agy_permission_settings,
)


def _rules(**kw: object) -> dict:
    args = {"allowed_commands": [], "auto_run_commands": False, "allow_web": False, **kw}
    rules = agy_permission_settings(**args)  # type: ignore[arg-type]
    assert rules is not None
    return rules


def test_reading_and_listing_need_no_session_approval() -> None:
    allow = _rules()["permissions"]["allow"]
    for cmd in ("ls", "pwd", "cat", "head", "tail", "wc", "grep", "git status",
                "node --version", "npm --version"):
        assert f"command({cmd})" in allow
    assert "command(*)" not in allow
    # `git log` left the list on 2026-12-14: a prefix rule also allows `git log --output=F`,
    # which writes a file (tests/test_code_review_fixes.py).
    assert "command(git log)" not in allow


def test_commands_that_change_things_or_run_programs_are_not_on_the_list() -> None:
    for risky in ("rm", "mv", "cp", "find", "sed", "awk", "rg", "node", "npm", "python3",
                  "git", "git diff", "git branch", "git checkout", "echo", "touch", "chmod"):
        assert risky not in AGY_READ_ONLY_COMMANDS, risky
    allow = _rules()["permissions"]["allow"]
    assert "command(node)" not in allow and "command(npm)" not in allow


def test_high_risk_commands_are_always_denied() -> None:
    """Deny beats allow in agy, so `ls && rm -rf x` can't slip through on the `ls` rule."""
    deny = _rules()["permissions"]["deny"]
    for prefix in AGY_HIGH_RISK_PREFIXES:
        assert f"command({prefix})" in deny


def test_session_approvals_are_added_once() -> None:
    allow = _rules(allowed_commands=["npm test", "ls"], allow_web=True)["permissions"]["allow"]
    assert allow.count("command(ls)") == 1
    assert "command(npm test)" in allow and "read_url(*)" in allow


def test_all_commands_keeps_its_own_rule() -> None:
    allow = _rules(auto_run_commands=True)["permissions"]["allow"]
    assert allow == ["command(*)"]
