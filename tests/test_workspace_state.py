"""TDD tests for Item #3 PR B: `SessionWorkspaceManager` (`atlas.tui.workspace_state`)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from atlas.trust import TrustStore
from atlas.tui.session import SessionStore
from atlas.tui.workspace_state import SessionWorkspaceManager


def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    (path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True)


def _make_manager(tmp_path: Path) -> tuple[SessionWorkspaceManager, SessionStore, Any]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    store = SessionStore(tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask", config_path="cfg.yaml")
    ws = SessionWorkspaceManager(real_workspace=repo, store=store, meta=meta)
    return ws, store, meta


def test_workspace_manager_defaults_trust_and_empty(tmp_path: Path) -> None:
    ws, _store, meta = _make_manager(tmp_path)
    assert ws.real_workspace == (tmp_path / "repo").resolve()
    assert ws.workspace == ws.real_workspace
    assert ws.worktree_dir is None
    assert ws.worktree_base_commit is None
    assert ws.sandbox is None
    assert ws.checkpoints.workspace == ws.real_workspace
    assert ws.checkpoints.session_id == meta.session_id
    assert ws.is_empty() is False

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / ".git").mkdir()
    ws.workspace = empty_dir
    assert ws.is_empty() is True

    trust = TrustStore(tmp_path / "trust.json")
    assert ws.is_trusted(trust) is False
    trust.trust(ws.real_workspace)
    assert ws.is_trusted(trust) is True


def test_rebuild_checkpoints_tracks_rebound_session(tmp_path: Path) -> None:
    ws, store, meta1 = _make_manager(tmp_path)
    cp1 = ws.checkpoints
    assert cp1.session_id == meta1.session_id

    meta2 = store.create_session(
        cwd=ws.real_workspace, driver="gemma", permissions="ask", config_path="cfg.yaml"
    )
    ws.rebind_session(meta2)
    cp2 = ws.rebuild_checkpoints()
    assert cp2 is ws.checkpoints
    assert cp2 is not cp1
    assert cp2.session_id == meta2.session_id
    assert cp2.workspace == ws.workspace


def test_worktree_lifecycle_and_apply(tmp_path: Path) -> None:
    ws, _store, meta = _make_manager(tmp_path)
    wt = ws.enable_worktree()
    assert wt.is_dir()
    assert ws.workspace == wt
    assert ws.worktree_dir == wt
    assert ws.checkpoints.workspace == wt
    assert meta.worktree_active is True

    (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    diff = ws.worktree_diff()
    assert "-VALUE = 1" in diff and "+VALUE = 2" in diff

    ok, _msg = ws.apply_worktree()
    assert ok is True
    assert (ws.real_workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"

    ws.disable_worktree(remove=True)
    assert ws.workspace == ws.real_workspace
    assert ws.worktree_dir is None
    assert ws.worktree_base_commit is None
    assert ws.checkpoints.workspace == ws.real_workspace
    assert meta.worktree_active is False


def test_disable_worktree_preserves_owner_when_transferred(tmp_path: Path) -> None:
    ws, _store, meta = _make_manager(tmp_path)
    meta.worktree_owner_session_id = "orig-owner"
    meta.worktree_transferred_to = "next-session"
    ws.disable_worktree(remove=False)
    assert meta.worktree_owner_session_id == "orig-owner"


def test_plan_sandbox_enter_and_leave(tmp_path: Path) -> None:
    ws, _store, _meta = _make_manager(tmp_path)
    sb = ws.enter_plan_sandbox(None)
    assert ws.sandbox is sb
    assert ws.workspace == sb.root
    assert ws.checkpoints.workspace == sb.root

    ws.leave_plan_sandbox(discard=True)
    assert ws.sandbox is None
    assert ws.workspace == ws.real_workspace
    assert ws.checkpoints.workspace == ws.real_workspace
    assert not sb.root.exists()


async def test_session_resume_rebuilds_checkpoints(tmp_path: Path) -> None:
    from io import StringIO

    from rich.console import Console

    from atlas.router import ModelRouter
    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.branding import load_branding
    from atlas.tui.renderer import TUIRenderer

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n",
        encoding="utf-8",
    )
    store = SessionStore(tmp_path / "sessions")
    s1 = store.create_session(cwd=repo, driver="gemma", permissions="ask", config_path=str(cfg))
    s2 = store.create_session(cwd=repo, driver="gemma", permissions="ask", config_path=str(cfg))
    brand = load_branding()
    sess = AtlasInteractiveSession(
        workspace=repo,
        router=ModelRouter(cfg),
        store=store,
        meta=s1,
        brand=brand,
        renderer=TUIRenderer(brand, console=Console(file=StringIO(), force_terminal=False)),
    )
    assert sess.checkpoints.session_id == s1.session_id
    await sess.handle_slash("resume", [s2.session_id], s2.session_id)
    assert sess.meta.session_id == s2.session_id
    assert sess.checkpoints.session_id == s2.session_id


async def test_fork_keeps_workspace_manager_and_checkpoints_in_sync(tmp_path: Path) -> None:
    from io import StringIO

    from rich.console import Console

    from atlas.router import ModelRouter
    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.branding import load_branding
    from atlas.tui.renderer import TUIRenderer

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n",
        encoding="utf-8",
    )
    store = SessionStore(tmp_path / "sessions")
    s1 = store.create_session(cwd=repo, driver="gemma", permissions="ask", config_path=str(cfg))
    brand = load_branding()
    sess = AtlasInteractiveSession(
        workspace=repo,
        router=ModelRouter(cfg),
        store=store,
        meta=s1,
        brand=brand,
        renderer=TUIRenderer(brand, console=Console(file=StringIO(), force_terminal=False)),
    )
    assert sess.meta is sess.ws.meta
    await sess.ergonomics.fork([], "my fork")
    assert sess.meta.session_id != s1.session_id
    assert sess.meta is sess.ws.meta
    assert sess.ws.meta.session_id == sess.meta.session_id
    assert sess.checkpoints.session_id == sess.meta.session_id


def _make_session(tmp_path: Path) -> tuple[Any, SessionStore, Path]:
    from io import StringIO

    from rich.console import Console

    from atlas.router import ModelRouter
    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=repo,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(file=StringIO(), no_color=True, width=200)),
    )
    # One turn: checkpoint, then the model changes a file.
    sess.checkpoints.capture(0)
    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    for role, kind, text in (("user", "user", "q"), ("assistant", "assistant", "a")):
        sess.history.append({"role": role, "content": text})
        store.append_event(meta.session_id, kind, text=text)
    return sess, store, repo


async def test_rewind_files_still_works_right_after_a_fork(tmp_path: Path) -> None:
    sess, _store, repo = _make_session(tmp_path)
    parent = sess.meta.session_id
    await sess.dispatch_user_input("/fork")
    assert sess.meta.session_id != parent
    assert [r.turn_index for r in sess.checkpoints.list_checkpoints()] == [0]
    await sess.dispatch_user_input("/rewind 1 --files")
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"


async def test_a_fork_never_overwrites_the_parents_checkpoints(tmp_path: Path) -> None:
    from atlas.workspace_checkpoints import WorkspaceCheckpointStore

    sess, store, repo = _make_session(tmp_path)
    parent = sess.meta.session_id
    await sess.dispatch_user_input("/fork")
    (repo / "app.py").write_text("VALUE = 3\n", encoding="utf-8")
    sess.checkpoints.capture(0)  # the fork reaches the same turn number

    parents = WorkspaceCheckpointStore(
        workspace=repo, session_id=parent, session_dir=store.session_dir(parent)
    )
    assert parents.restore(0) == ["app.py"]
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"


async def test_fork_says_so_when_checkpoints_cannot_be_copied(
    tmp_path: Path, monkeypatch: Any
) -> None:
    sess, store, _repo = _make_session(tmp_path)

    def broken(*_a: Any, **_kw: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("atlas.workspace_checkpoints.shutil.copytree", broken)
    parent = sess.meta.session_id
    await sess.dispatch_user_input("/fork")
    assert sess.meta.session_id != parent  # the fork itself still happens
    out = sess.renderer.console.file.getvalue()
    assert "disk full" in out and "/rewind --files" in out
    assert not (store.session_dir(sess.meta.session_id) / "shadow-git").exists()
