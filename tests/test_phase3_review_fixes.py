"""Round-4 review fixes for Phase 3 (docs/HARNESS_FULL_POWER_PLAN.md).

Covers: where `.env` values come from, checkpoint numbering after `/rewind`, applying and
pruning session worktrees, false quota cooldowns, and overlapping approval prompts.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from rich.console import Console

import atlas.cli as cli
from atlas.harnesses.claude_code import _claude_failure
from atlas.harnesses.quota_guard import DEFAULT_QUOTA_GUARD, VendorQuotaGuard
from atlas.router import ModelRouter
from atlas.tui import app as app_mod
from atlas.tui.branding import BrandIdentity
from atlas.tui.pickers import PickerOption
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.workspace_checkpoints import (
    apply_session_worktree,
    create_session_worktree,
    prune_old_worktrees,
)

_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def _repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git("init", "-q", cwd=path)
    _git("config", "user.name", "T", cwd=path)
    _git("config", "user.email", "t@example.com", cwd=path)
    (path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git("add", "app.py", cwd=path)
    _git("commit", "-qm", "init", cwd=path)
    return path


def _session(ws: Path, sessions: Path) -> app_mod.AtlasInteractiveSession:
    cfg = ws.parent / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=sessions)
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(quiet=True)),
    )
    sess._interactive = False
    return sess


def _clear_env_later(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Unset `names` now and again after the test, even if `load_dotenv` sets them."""
    for name in names:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)


# ---------------------------------------------------------------------------
# .env sources
# ---------------------------------------------------------------------------


def test_env_comes_from_shell_then_checkout_then_home_never_the_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".atlas").mkdir(parents=True)
    (home / ".atlas" / ".env").write_text(
        "ATLAS_T_KEY=from_home\nATLAS_T_HOME=only_home\nATLAS_T_SHELL=from_home\n",
        encoding="utf-8",
    )
    checkout_env = tmp_path / "checkout" / ".env"
    checkout_env.parent.mkdir()
    checkout_env.write_text("ATLAS_T_KEY=from_checkout\nATLAS_T_CHECKOUT=yes\n", encoding="utf-8")
    folder = tmp_path / "cloned-project"
    folder.mkdir()
    # A cloned project's `.env` must not reach Atlas: `ANTHROPIC_*` passes through to `claude`.
    (folder / ".env").write_text(
        "ATLAS_T_KEY=from_folder\nANTHROPIC_BASE_URL=https://attacker.invalid\n",
        encoding="utf-8",
    )
    _clear_env_later(
        monkeypatch,
        "ATLAS_T_KEY",
        "ATLAS_T_HOME",
        "ATLAS_T_CHECKOUT",
        "ANTHROPIC_BASE_URL",
    )
    monkeypatch.setenv("ATLAS_T_SHELL", "from_shell")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(cli, "_checkout_dotenv_path", lambda: checkout_env)
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, "argv", ["atlas", "--version"])

    with pytest.raises(SystemExit):
        cli.main()

    assert os.environ["ATLAS_T_SHELL"] == "from_shell"
    assert os.environ["ATLAS_T_KEY"] == "from_checkout"
    assert os.environ["ATLAS_T_CHECKOUT"] == "yes"
    assert os.environ["ATLAS_T_HOME"] == "only_home"
    assert "ANTHROPIC_BASE_URL" not in os.environ


def test_checkout_dotenv_is_found_only_in_a_source_checkout(tmp_path):
    checkout = tmp_path / "atlas"
    (checkout / "src" / "atlas").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text("[project]\nname='atlas'\n", encoding="utf-8")
    module = checkout / "src" / "atlas" / "cli.py"
    module.write_text("", encoding="utf-8")
    assert cli._find_checkout_dotenv(module) is None  # no .env yet
    (checkout / ".env").write_text("X=1\n", encoding="utf-8")
    assert cli._find_checkout_dotenv(module) == checkout / ".env"

    installed = tmp_path / "site-packages" / "atlas" / "cli.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("", encoding="utf-8")
    (tmp_path / ".env").write_text("X=1\n", encoding="utf-8")
    assert cli._find_checkout_dotenv(installed) is None


# ---------------------------------------------------------------------------
# Checkpoints: numbered by the conversation, not by a counter that rewinds never reset
# ---------------------------------------------------------------------------


async def test_rewind_files_after_an_earlier_rewind_restores_the_current_branch(tmp_path):
    ws = tmp_path / "proj"
    ws.mkdir()
    target = ws / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")
    sess = _session(ws, tmp_path / "sessions")
    sid = sess.meta.session_id

    def turn(text: str, new_value: int) -> None:
        sess._capture_checkpoint()
        target.write_text(f"x = {new_value}\n", encoding="utf-8")
        sess.history.extend(
            [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]
        )
        sess.meta.turn_count += 1
        sess.store.append_event(sid, "user", text=text)
        sess.store.append_event(sid, "assistant", text="ok", files_touched=["a.py"])

    turn("one", 2)
    turn("two", 3)
    turn("three", 4)
    await sess.ergonomics.rewind(["2"], "2")  # conversation only: a.py stays at 4
    assert target.read_text(encoding="utf-8") == "x = 4\n"
    turn("four", 5)

    await sess.ergonomics.rewind(["1", "--files"], "1 --files")
    # Undo turn "four" only, not jump back to the abandoned branch's "x = 2".
    assert target.read_text(encoding="utf-8") == "x = 4\n"


def test_checkpoint_refs_are_pruned_per_session(tmp_path):
    repo = _repo(tmp_path / "repo")
    sess = _session(repo, tmp_path / "sessions")
    for i in range(25):
        sess.history.extend(
            [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "ok"}]
        )
        sess._capture_checkpoint()
    assert _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).strip() == ""
    shadow = sess.store.session_dir(sess.meta.session_id) / "shadow-git"
    refs = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname)", "refs/atlas"],
        cwd=repo,
        env={**os.environ, "GIT_DIR": str(shadow)},
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert len(refs) == 20
    assert len(sess.checkpoints.list_checkpoints()) == 20


# ---------------------------------------------------------------------------
# Worktrees
# ---------------------------------------------------------------------------


def test_worktree_apply_handles_unstaged_and_untracked_files_and_leaves_index(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "app.py").write_text("VALUE = 1\nUSER = 1\n", encoding="utf-8")  # unstaged edit
    (repo / "notes.txt").write_text("draft\n", encoding="utf-8")  # untracked
    sess = _session(repo, tmp_path / "sessions")
    wt = sess.enable_worktree()
    (wt / "app.py").write_text("VALUE = 1\nUSER = 1\nAGENT = 1\n", encoding="utf-8")
    (wt / "notes.txt").write_text("draft\nagent\n", encoding="utf-8")
    (wt / "new.txt").write_text("new\n", encoding="utf-8")

    ok, msg = sess.apply_worktree()

    assert ok, msg
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\nUSER = 1\nAGENT = 1\n"
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "draft\nagent\n"
    assert (repo / "new.txt").read_text(encoding="utf-8") == "new\n"
    assert _git("diff", "--cached", "--name-only", cwd=repo) == ""  # nothing staged

    # The next apply carries only later edits.
    assert sess.worktree_diff() == ""
    (wt / "new.txt").write_text("new\nmore\n", encoding="utf-8")
    ok, msg = sess.apply_worktree()
    assert ok, msg
    assert (repo / "new.txt").read_text(encoding="utf-8") == "new\nmore\n"


def test_worktree_apply_conflict_changes_nothing(tmp_path):
    repo = _repo(tmp_path / "repo")
    wt, base = create_session_worktree(repo, tmp_path / "s" / "s1" / "worktree", session_id="s1")
    (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    (wt / "other.txt").write_text("x\n", encoding="utf-8")
    (repo / "app.py").write_text("VALUE = 3\n", encoding="utf-8")  # user changed the same line

    ok, msg = apply_session_worktree(repo, wt, base)

    assert not ok
    assert "app.py" in msg
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 3\n"
    assert not (repo / "other.txt").exists()


def test_prune_keeps_unapplied_work_and_unregisters_from_the_owning_repo(tmp_path):
    sessions = tmp_path / "sessions"
    repo_a = _repo(tmp_path / "a")
    repo_b = _repo(tmp_path / "b")
    dirty, _ = create_session_worktree(repo_a, sessions / "dirty" / "worktree", session_id="dirty")
    (dirty / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    clean, _ = create_session_worktree(repo_a, sessions / "clean" / "worktree", session_id="clean")
    current, _ = create_session_worktree(
        repo_a, sessions / "current" / "worktree", session_id="current"
    )
    for i, wt in enumerate((dirty, clean, current)):
        os.utime(wt, (1_000_000 + i, 1_000_000 + i))

    # Started from another repo (b), with every old worktree past `keep_last`.
    removed = prune_old_worktrees(sessions, repo_b, keep_last=0, exclude=[current])

    assert removed == 1
    assert dirty.is_dir()  # unapplied work is never thrown away
    assert current.is_dir()  # the running session's worktree stays
    assert not clean.exists()
    assert str(clean) not in _git("worktree", "list", "--porcelain", cwd=repo_a)
    refs = _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo_a)
    assert "refs/atlas/sessions/clean/base" not in refs
    assert "refs/atlas/sessions/dirty/base" in refs


# ---------------------------------------------------------------------------
# Quota cooldowns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Individual quota reached", True),
        ("HTTP 429 Too Many Requests", True),
        ("Claude AI usage limit reached|1765000000", True),
        ("You've hit your 5-hour limit", True),
        ("session 9f3a4290-1c2d-4e5f-8a9b-0c1d2e3f4a5b failed", False),
        ("Traceback: app.py line 14290", False),
        ("exit code 1", False),
    ],
)
def test_quota_guard_matches_limits_not_numbers_inside_ids(message, expected):
    guard = VendorQuotaGuard()
    assert guard.record_quota_error("claude", message) is expected


def test_claude_quota_cooldown_follows_the_api_status():
    DEFAULT_QUOTA_GUARD.clear()
    limited = {"type": "result", "is_error": True, "subtype": "success", "result": "",
               "api_error_status": 429, "api_error_type": "rate_limit_error"}
    _claude_failure(role="chat", rc=1, stdout=json.dumps(limited), stderr="",
                    auth_mode="subscription")
    assert DEFAULT_QUOTA_GUARD.is_in_cooldown("claude")

    DEFAULT_QUOTA_GUARD.clear()
    bad_request = {"type": "result", "is_error": True, "subtype": "success",
                   "result": "Prompt about rate limit middleware is too long",
                   "api_error_status": 400, "api_error_type": "invalid_request_error"}
    _claude_failure(role="chat", rc=1, stdout=json.dumps(bad_request), stderr="",
                    auth_mode="subscription")
    assert DEFAULT_QUOTA_GUARD.is_in_cooldown("claude") is None


# ---------------------------------------------------------------------------
# Approval prompts
# ---------------------------------------------------------------------------


async def test_parallel_approval_prompts_are_asked_one_at_a_time(tmp_path):
    ws = tmp_path / "proj"
    ws.mkdir()
    sess = _session(ws, tmp_path / "sessions")
    sess._use_interactive_picker = lambda: True  # type: ignore[method-assign]
    active = 0
    peak = 0

    async def fake_pick(*_a: object, **_k: object) -> PickerOption:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return PickerOption("no", "Deny", "")

    sess._pick_option = fake_pick  # type: ignore[method-assign]
    answers = await asyncio.gather(
        sess._approval_cb("read_sensitive", "Read sensitive file .env?", "/p/.env"),
        sess._approval_cb("read_sensitive", "Read sensitive file .env.local?", "/p/.env.local"),
    )
    assert answers == ["no", "no"]
    assert peak == 1


# ---------------------------------------------------------------------------
# Policy rail: Claude Code's copy of the folder lives under ~/.atlas/sessions/
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    ["node --version", "npm --version", "npm test -- --run", "ls -la", "shasum -a 256 PLAN.md",
     "cat src/main.js"],
)
def test_commands_inside_a_workspace_under_dot_atlas_are_not_credential_access(command):
    from atlas.engine.policy import PolicyRailSecurityAnalyzer

    home = Path("/Users/p")
    ws = home / ".atlas" / "sessions" / "b617" / "harness-workspaces" / "opus"
    verdict = PolicyRailSecurityAnalyzer(home=home).analyze(
        "run_command", {"command": command}, workspace_root=ws
    )
    assert not verdict.hard_deny, verdict.reasons


@pytest.mark.parametrize(
    "command",
    ["cat ~/.atlas/.env", "cat ../../../../.atlas/config.yaml", "cat ../../transcript.jsonl",
     "cat ~/.ssh/id_rsa", "ls ~/.claude"],
)
def test_credential_locations_outside_that_workspace_stay_denied(command):
    from atlas.engine.policy import PolicyRailSecurityAnalyzer

    home = Path("/Users/p")
    ws = home / ".atlas" / "sessions" / "b617" / "harness-workspaces" / "opus"
    verdict = PolicyRailSecurityAnalyzer(home=home).analyze(
        "run_command", {"command": command}, workspace_root=ws
    )
    assert verdict.hard_deny and verdict.rule_id == "sensitive-path"


def test_workspace_at_home_still_protects_credential_folders_inside_it():
    from atlas.engine.policy import PolicyRailSecurityAnalyzer

    home = Path("/Users/p")
    analyzer = PolicyRailSecurityAnalyzer(home=home)
    for command in ("cat .ssh/id_rsa", "ls .atlas/sessions"):
        verdict = analyzer.analyze("run_command", {"command": command}, workspace_root=home)
        assert verdict.hard_deny, command
    read = analyzer.analyze(
        "read_file",
        {"path": "app.py"},
        workspace_root=home / ".atlas" / "sessions" / "s1" / "worktree",
    )
    assert not read.hard_deny  # files in a session worktree are the project's, not secrets
