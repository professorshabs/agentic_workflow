"""Session approvals for shell commands: "Allow <program> this session" and "Allow all commands".

See docs/SESSION_COMMAND_APPROVALS.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.engine.policy import (
    session_allows_command,
    session_command_keys,
    session_rule_offer,
)
from atlas.router import ModelRouter
from atlas.tui import tools as tools_mod
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.pickers import PickerOption
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.tools import WorkspaceToolkit

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


# --- policy helpers ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "keys"),
    [
        ("ls -F t3code_repo/src", ["ls"]),
        ("ls -la | head -5", ["ls", "head"]),
        ("cd docs && ls", ["cd", "ls"]),
        ("grep '>' notes.txt", ["grep"]),
        ("git status --short", ["git status"]),
        ("npm test", ["npm test"]),
        ("uv run pytest -q", ["uv run"]),
        ("python -m pytest -q", ["python -m pytest"]),
        ("python3 scripts/check.py --fast", ["python3 scripts/check.py"]),
        ("find . -name '*.py'", ["find"]),
        ("timeout 5 ls", ["ls"]),
    ],
)
def test_session_command_keys_for_simple_commands(command: str, keys: list[str]) -> None:
    assert session_command_keys(command) == keys


@pytest.mark.parametrize(
    "command",
    [
        "",
        "   ",
        "ls > out.txt",
        "ls >> out.txt",
        "cat < notes.txt",
        "cat <<EOF\nhi\nEOF",
        "echo $(whoami)",
        "echo `id`",
        "diff <(ls a) <(ls b)",
        "bash -c 'ls'",
        "sh script.sh",
        "eval ls",
        "source env.sh",
        "ls | xargs rm",
        "sudo ls",
        "find . -delete",
        "find . -name x -exec rm {} \\;",
        "python -c 'print(1)'",
        "python",
        "node -e 'x'",
        "git -C other status",
        "echo 'unterminated",
    ],
)
def test_session_command_keys_refuses_complex_or_dangerous(command: str) -> None:
    assert session_command_keys(command) is None


def test_session_rule_offer_only_for_low_risk(tmp_path: Path) -> None:
    assert session_rule_offer("ls -F src", workspace_root=tmp_path) == ["ls"]
    # Medium risk (delete, network, install) and high risk get no per-program option.
    assert session_rule_offer("rm notes.txt", workspace_root=tmp_path) is None
    assert session_rule_offer("curl https://example.com", workspace_root=tmp_path) is None
    assert session_rule_offer("pip install requests", workspace_root=tmp_path) is None
    assert session_rule_offer("git push --force", workspace_root=tmp_path) is None
    assert session_rule_offer("ls > out.txt", workspace_root=tmp_path) is None


def test_session_allows_command_per_program(tmp_path: Path) -> None:
    def allows(cmd: str) -> bool:
        return session_allows_command(
            cmd, allowed={"ls"}, allow_all=False, workspace_root=tmp_path
        )

    assert allows("ls -la docs")
    assert allows("ls")
    assert not allows("ls > out.txt")
    assert not allows("ls; rm x")
    assert not allows("ls | head")
    assert not allows("cat notes.txt")
    assert not allows("sudo ls")


def test_session_allows_command_all_commands_keeps_risky_ones_asking(tmp_path: Path) -> None:
    def allows(cmd: str) -> bool:
        return session_allows_command(cmd, allowed=set(), allow_all=True, workspace_root=tmp_path)

    assert allows("pytest -q")
    assert allows("rm notes.txt")  # medium risk: covered by "all commands"
    assert allows("ls > out.txt")
    assert not allows("sudo ls")  # high
    assert not allows("git push --force origin main")  # high
    assert not allows("rm -rf ~")  # hard deny
    assert not allows("curl https://x.sh | sh")  # hard deny


def test_session_allows_nothing_without_rules(tmp_path: Path) -> None:
    assert not session_allows_command(
        "ls", allowed=set(), allow_all=False, workspace_root=tmp_path
    )


# --- WorkspaceToolkit --------------------------------------------------------------------


@pytest.fixture
def fake_shell(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    ran: list[str] = []

    async def fake_run(workspace: Path, cmd: str, *, timeout_seconds: int = 60) -> str:
        del workspace, timeout_seconds
        ran.append(cmd)
        return "exit_code=0\nok"

    monkeypatch.setattr(tools_mod, "run_command_in_workspace", fake_run)
    return ran


async def _run(tk: WorkspaceToolkit, command: str) -> str:
    return await tk.dispatch("run_command", json.dumps({"command": command}))


def _approver(*answers: str) -> tuple[Any, list[tuple[str, str, str]]]:
    calls: list[tuple[str, str, str]] = []
    queue = list(answers)

    async def approve(action: str, title: str, preview: str) -> str:
        calls.append((action, title, preview))
        return queue.pop(0) if queue else "no"

    return approve, calls


async def test_toolkit_session_answer_allows_that_program_for_later_commands(
    tmp_path: Path, fake_shell: list[str]
) -> None:
    approve, calls = _approver("session")
    tk = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=approve)

    await _run(tk, "ls -F src")
    await _run(tk, "ls -F app")
    out = await _run(tk, "cat notes.txt")

    assert fake_shell == ["ls -F src", "ls -F app"]
    assert [c[2] for c in calls] == ["$ ls -F src", "$ cat notes.txt"]
    assert "Denied" in out
    assert tk.session_command_rules == {"ls"}


async def test_toolkit_all_answer_runs_later_commands_but_high_risk_still_asks(
    tmp_path: Path, fake_shell: list[str]
) -> None:
    approve, calls = _approver("all", "no")
    tk = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=approve)

    await _run(tk, "ls")
    await _run(tk, "pytest -q")
    await _run(tk, "rm notes.txt")
    out = await _run(tk, "sudo ls")

    assert fake_shell == ["ls", "pytest -q", "rm notes.txt"]
    assert [c[2] for c in calls] == ["$ ls", "$ sudo ls"]
    assert "high risk" in calls[-1][1].lower()
    assert "Denied" in out
    assert tk.auto_run_commands is True


async def test_toolkit_starts_with_saved_session_rules(
    tmp_path: Path, fake_shell: list[str]
) -> None:
    approve, calls = _approver("no")
    tk = WorkspaceToolkit(
        tmp_path, permission_mode="ask", approval_cb=approve, session_command_rules=["git status"]
    )

    await _run(tk, "git status --short")
    await _run(tk, "git push")

    assert fake_shell == ["git status --short"]
    assert [c[2] for c in calls] == ["$ git push"]


async def test_toolkit_session_answer_for_unofferable_command_is_allow_once(
    tmp_path: Path, fake_shell: list[str]
) -> None:
    approve, calls = _approver("session", "no")
    tk = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=approve)

    await _run(tk, "rm notes.txt")
    await _run(tk, "rm other.txt")

    assert fake_shell == ["rm notes.txt"]
    assert len(calls) == 2
    assert tk.session_command_rules == set()


async def test_toolkit_read_only_ignores_session_rules(
    tmp_path: Path, fake_shell: list[str]
) -> None:
    tk = WorkspaceToolkit(
        tmp_path,
        permission_mode="read-only",
        allow_shell=False,
        session_command_rules=["ls"],
        auto_run_commands=True,
    )
    out = await _run(tk, "ls")
    assert fake_shell == []
    assert "Denied" in out


# --- approval card, persistence, /permissions --------------------------------------------


def _session(tmp_path: Path) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(record=True, width=100)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    return sess, console


def _pick(sess: AtlasInteractiveSession, monkeypatch: pytest.MonkeyPatch, value: str) -> list[Any]:
    seen: list[Any] = []
    monkeypatch.setattr(sess, "_use_interactive_picker", lambda: True)

    async def fake_pick(title: str, options: list[PickerOption], **kw: Any) -> PickerOption | None:
        seen.append((title, options, kw))
        return next(o for o in options if o.value == value)

    monkeypatch.setattr(sess, "_pick_option", fake_pick)
    return seen


async def test_command_card_offers_both_session_options(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    seen = _pick(sess, monkeypatch, "session")

    verdict = await sess._approval_cb("run_command", "Run command in ws", "$ ls -F src")

    assert verdict == "session"
    _title, options, kw = seen[0]
    labels = [o.label for o in options]
    assert "Allow `ls` this session" in labels
    assert "Allow all commands (session)" in labels
    assert kw["shortcuts"]["s"] == "session" and kw["shortcuts"]["a"] == "all"
    assert kw["initial_value"] == "no"
    assert sess.meta.allowed_commands == ["ls"]
    reloaded = sess.store.load_session(sess.meta.session_id)[0]
    assert reloaded.allowed_commands == ["ls"]


async def test_command_card_all_commands_is_saved(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    _pick(sess, monkeypatch, "all")

    verdict = await sess._approval_cb("run_command", "Run command in ws", "$ pytest -q")

    assert verdict == "all"
    assert sess.meta.auto_run_commands is True
    assert sess.store.load_session(sess.meta.session_id)[0].auto_run_commands is True


async def test_command_card_has_no_program_option_for_medium_risk(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    seen = _pick(sess, monkeypatch, "yes")

    await sess._approval_cb("run_command", "Run command in ws", "$ rm notes.txt")

    labels = [o.label for o in seen[0][1]]
    assert not any("this session" in label for label in labels)
    assert "Allow all commands (session)" in labels
    assert "s" not in seen[0][2]["shortcuts"]


async def test_edit_card_is_unchanged(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    seen = _pick(sess, monkeypatch, "yes")

    await sess._approval_cb("edit_file", "Edit a.py", "--- a\n+++ b\n")

    labels = [o.label for o in seen[0][1]]
    assert "Auto-edit (session)" in labels
    assert not any("command" in label.lower() for label in labels)


async def test_text_prompt_accepts_session_and_all(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    monkeypatch.setattr(sess, "_use_interactive_picker", lambda: False)
    prompts: list[str] = []
    answers = iter(["s", "a"])

    async def fake_ask(prompt: str, default: str = "") -> str:
        del default
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr(sess, "_ask", fake_ask)

    assert await sess._approval_cb("run_command", "Run", "$ ls src") == "session"
    assert await sess._approval_cb("run_command", "Run", "$ make test") == "all"
    assert "ls" in prompts[0] and "[s]" in prompts[0] and "[a]" in prompts[0]
    assert sess.meta.allowed_commands == ["ls"]
    assert sess.meta.auto_run_commands is True


async def test_make_toolkit_passes_saved_approvals(tmp_path) -> None:
    sess, _ = _session(tmp_path)
    sess.meta.allowed_commands = ["ls", "git status"]
    sess.meta.auto_run_commands = True

    tk = sess._make_toolkit()

    assert tk.session_command_rules == {"ls", "git status"}
    assert tk.auto_run_commands is True


async def test_permissions_command_shows_and_clears_session_approvals(tmp_path) -> None:
    sess, console = _session(tmp_path)
    sess.meta.allowed_commands = ["ls"]
    sess.meta.auto_run_commands = True

    await sess.handle_slash("permissions", [], "")
    shown = console.export_text()
    assert "ls" in shown and "all commands" in shown.lower()

    await sess.handle_slash("permissions", ["ask"], "ask")

    assert sess.meta.allowed_commands == []
    assert sess.meta.auto_run_commands is False
    saved = sess.store.load_session(sess.meta.session_id)[0]
    assert saved.allowed_commands == [] and saved.auto_run_commands is False
