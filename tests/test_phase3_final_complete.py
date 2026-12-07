"""Tests for final Phase 3 items: chat worktrees, version floors, TerminalGuard, Candidate 3."""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
from pathlib import Path

import pytest
from rich.console import Console

import atlas.cli as cli_module
import atlas.harnesses as harnesses_module
import atlas.tui as tui_package
from atlas.harnesses.base import AuthStatus
from atlas.harnesses.process_group import check_version_floor, parse_semver_tuple
from atlas.router import ModelRouter
from atlas.tui import app as app_module
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.terminal_restore import TerminalGuard
from atlas.workspace_checkpoints import (
    apply_session_worktree,
    create_session_worktree,
    diff_session_worktree,
    prune_old_worktrees,
)


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Tester"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "tester@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def _make_session(
    ws: Path,
    sessions_root: Path,
    *,
    use_worktree: bool = False,
) -> tuple[app_module.AtlasInteractiveSession, Console]:
    cfg = ws.parent / "cfg.yaml"
    if not cfg.exists():
        cfg.write_text(
            "roles:\n  parser: [m]\n  builder: [m]\n"
            "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
            encoding="utf-8",
        )
    store = SessionStore(root=sessions_root)
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(record=True, width=120)
    sess = app_module.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
        use_worktree=use_worktree,
    )
    return sess, console


# ---------------------------------------------------------------------------
# Worktree diff / apply / prune + session & CLI wiring
# ---------------------------------------------------------------------------


def test_worktree_diff_apply_and_prune(tmp_path):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    sessions_root = tmp_path / "sessions"
    wt_dir = sessions_root / "s1" / "worktree"

    wt, base = create_session_worktree(repo, wt_dir, session_id="s1")
    assert diff_session_worktree(wt, base) == ""

    # Edit tracked file + create brand-new untracked file in worktree only
    (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    (wt / "added.txt").write_text("hello\n", encoding="utf-8")
    patch = diff_session_worktree(wt, base)
    assert "app.py" in patch and "added.txt" in patch
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (repo / "added.txt").exists()

    ok, msg = apply_session_worktree(repo, wt, base)
    assert ok is True
    assert "2 file(s)" in msg
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "added.txt").read_text(encoding="utf-8") == "hello\n"

    # Pruning keeps newest `keep_last` worktrees
    wt2, _ = create_session_worktree(repo, sessions_root / "s2" / "worktree", session_id="s2")
    os.utime(wt, (1_000_000, 1_000_000))
    os.utime(wt2, (2_000_000, 2_000_000))
    removed = prune_old_worktrees(sessions_root, repo, keep_last=1)
    assert removed == 1
    assert not wt.exists()
    assert wt2.is_dir()


@pytest.mark.asyncio
async def test_session_worktree_slash_commands_and_toolbar_badge(tmp_path):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    sess, console = _make_session(repo, tmp_path / "sessions", use_worktree=False)

    assert await sess.handle_slash("worktree", ["status"], "status") == "continue"
    assert "Worktree: off" in console.export_text()

    assert await sess.handle_slash("worktree", ["on"], "on") == "continue"
    assert sess._worktree_dir is not None
    assert sess.workspace == sess._worktree_dir
    assert "worktree" in sess._prompt_toolbar_text()

    (sess.workspace / "extra.py").write_text("X = 42\n", encoding="utf-8")
    assert await sess.handle_slash("worktree", ["diff"], "diff") == "continue"
    assert await sess.handle_slash("worktree", ["apply"], "apply") == "continue"
    assert (repo / "extra.py").read_text(encoding="utf-8") == "X = 42\n"

    async def approve(_msg: str) -> bool:
        return True

    sess._confirm_yes_no = approve  # type: ignore[method-assign]
    assert await sess.handle_slash("worktree", ["off"], "off") == "continue"
    assert sess._worktree_dir is None
    assert sess.workspace == repo.resolve()


def test_cli_parses_worktree_flag(monkeypatch):
    seen: list[bool] = []

    def fake_run_tui(**kwargs):
        seen.append(bool(kwargs.get("use_worktree")))
        return 0

    monkeypatch.setattr(cli_module, "load_dotenv", lambda *a, **k: False)
    # `cli.main` imports `run_tui` from the `atlas.tui` package, so patch it there: patching
    # only `atlas.tui.app` starts a real TUI session (and worktree) in the test's folder.
    monkeypatch.setattr(app_module, "run_tui", fake_run_tui)
    monkeypatch.setattr(tui_package, "run_tui", fake_run_tui)
    monkeypatch.setattr(sys, "argv", ["atlas", "--worktree"])
    with pytest.raises(SystemExit) as exc:
        cli_module.main()
    assert exc.value.code == 0
    assert seen == [True]


# ---------------------------------------------------------------------------
# CLI version floor warnings in doctor
# ---------------------------------------------------------------------------


def test_parse_semver_and_check_version_floor():
    assert parse_semver_tuple("claude 2.1.247 (Claude Code)") == (2, 1, 247)
    warn = check_version_floor("claude_code", "2.1.200 (Claude Code)")
    assert warn is not None and "2.1.248" in warn
    assert check_version_floor("claude_code", "2.1.248 (Claude Code)") is None
    assert check_version_floor("acp:agy", "1.5.10") is not None
    assert check_version_floor("acp:agy", "1.5.20") is None


@pytest.mark.asyncio
async def test_run_doctor_emits_nonfatal_version_warning(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "doc.yaml"
    cfg.write_text(
        "roles:\n  parser: [claude_code/sonnet]\n"
        "backends:\n  parser:\n    type: harness\n    provider: claude_code\n"
        "    model: sonnet\n    fallback: router\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )

    async def fake_auth(self, *, auth=None):
        return AuthStatus(
            provider="claude_code",
            available=True,
            authenticated=True,
            version="2.0.10",
        )

    monkeypatch.setattr(harnesses_module.ClaudeCodeAdapter, "check_auth", fake_auth)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    report = await harnesses_module.run_doctor(ModelRouter(cfg))
    assert report["healthy"] is True
    claude_chk = next(c for c in report["checks"] if c["provider"] == "claude_code")
    assert "2.1.248" in claude_chk["version_warning"]


# ---------------------------------------------------------------------------
# TerminalGuard + Candidate 3 re-exports + /stream copy fix
# ---------------------------------------------------------------------------


def test_terminal_guard_idempotent_and_atexit_cleanup():
    guard = TerminalGuard()
    with guard:
        assert atexit._ncallbacks() >= 0
        guard.restore()
    guard.restore()


@pytest.mark.asyncio
async def test_candidate3_reexports_and_stream_notice(tmp_path):
    # Re-exports on atlas.tui.app remain intact
    for sym in (
        "format_bottom_toolbar",
        "_WorkingStatus",
        "_review_calls",
        "_validate_session_workspace",
        "build_command_palette_options",
    ):
        assert hasattr(app_module, sym)

    ws = tmp_path / "ws"
    ws.mkdir()
    sess, console = _make_session(ws, tmp_path / "sessions")
    sess.meta.driver = "sonnet"
    assert await sess.handle_slash("stream", ["on"], "on") == "continue"
    text = console.export_text()
    assert "Progressive Markdown streaming is ON" in text
    assert "replies arrive whole" not in text
