"""Tests for resuming git worktree sessions on `atlas -c` / `--resume` (ROADMAP L46)."""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.router import ModelRouter
from atlas.tui import app as app_mod
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionMetadata, SessionStore
from atlas.workspace_checkpoints import create_session_worktree, load_session_worktree

_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def _repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git("init", "-q", cwd=path)
    _git("config", "user.name", "Test", cwd=path)
    _git("config", "user.email", "test@example.com", cwd=path)
    (path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git("add", "app.py", cwd=path)
    _git("commit", "-qm", "init", cwd=path)
    return path


def _make_session(
    ws: Path,
    store: SessionStore,
    meta: SessionMetadata,
    cfg_path: Path,
    *,
    use_worktree: bool = False,
) -> tuple[app_mod.AtlasInteractiveSession, io.StringIO]:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, no_color=True, width=400)
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg_path),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
        use_worktree=use_worktree,
    )
    sess._interactive = False
    return sess, buf


def test_dirty_worktree_reattaches_on_resume_without_worktree_flag(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")

    sess1, buf1 = _make_session(repo, store, meta, cfg, use_worktree=True)
    wt = sess1.worktree_dir
    assert wt is not None and wt.is_dir()
    (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    (wt / "new.txt").write_text("hello\n", encoding="utf-8")
    sess1._cleanup_worktree_on_exit()
    assert wt.is_dir()
    assert "atlas -c" in buf1.getvalue() or "--resume" in buf1.getvalue()

    reloaded, _ = store.load_session(meta.session_id)
    assert reloaded.worktree_active is True
    assert reloaded.worktree_base_commit

    sess2, buf2 = _make_session(repo, store, reloaded, cfg, use_worktree=False)
    assert sess2.worktree_dir == wt
    assert sess2.workspace == wt
    assert sess2.checkpoints.workspace == wt
    assert "Reattached session worktree" in buf2.getvalue()
    diff = sess2.worktree_diff()
    assert "VALUE = 2" in diff
    assert "new.txt" in diff

    ok, msg = sess2.apply_worktree()
    assert ok, msg
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (repo / "new.txt").read_text(encoding="utf-8") == "hello\n"


def test_resumed_worktree_preserves_advanced_base_after_apply(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")

    sess1, _ = _make_session(repo, store, meta, cfg, use_worktree=True)
    wt = sess1.worktree_dir
    assert wt is not None
    (wt / "app.py").write_text("VALUE = 10\n", encoding="utf-8")
    ok, msg = sess1.apply_worktree()
    assert ok, msg
    assert sess1.worktree_diff() == ""
    (wt / "extra.txt").write_text("round 2\n", encoding="utf-8")
    sess1._cleanup_worktree_on_exit()

    reloaded, _ = store.load_session(meta.session_id)
    sess2, _ = _make_session(repo, store, reloaded, cfg, use_worktree=False)
    assert sess2.worktree_dir == wt
    diff = sess2.worktree_diff()
    assert "extra.txt" in diff
    assert "app.py" not in diff

    ok2, msg2 = sess2.apply_worktree()
    assert ok2, msg2
    assert (repo / "extra.txt").read_text(encoding="utf-8") == "round 2\n"


def test_resume_with_use_worktree_flag_reattaches_instead_of_failing(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")

    sess1, _ = _make_session(repo, store, meta, cfg, use_worktree=True)
    wt = sess1.worktree_dir
    assert wt is not None
    (wt / "app.py").write_text("VALUE = 99\n", encoding="utf-8")
    sess1._cleanup_worktree_on_exit()

    reloaded, _ = store.load_session(meta.session_id)
    sess2, buf2 = _make_session(repo, store, reloaded, cfg, use_worktree=True)
    assert sess2.worktree_dir == wt
    assert "Worktree skipped" not in buf2.getvalue()
    assert "Reattached session worktree" in buf2.getvalue()
    assert (wt / "app.py").read_text(encoding="utf-8") == "VALUE = 99\n"
    # Calling enable_worktree again is idempotent.
    assert sess2.enable_worktree() == wt


def test_legacy_preserved_worktree_without_metadata_flag_still_reattaches(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")

    wt_target = store.session_dir(meta.session_id) / "worktree"
    wt, base = create_session_worktree(repo, wt_target, session_id=meta.session_id)
    (wt / "app.py").write_text("VALUE = 7\n", encoding="utf-8")

    # Legacy session.json has no worktree_active / worktree_base_commit set.
    reloaded, _ = store.load_session(meta.session_id)
    assert reloaded.worktree_active is False
    assert reloaded.worktree_base_commit is None

    sess, buf = _make_session(repo, store, reloaded, cfg, use_worktree=False)
    assert sess.worktree_dir == wt
    assert sess.workspace == wt
    assert sess._worktree_base_commit == base
    assert "VALUE = 7" in sess.worktree_diff()
    assert "Reattached session worktree" in buf.getvalue()


def test_clean_exit_and_worktree_off_do_not_reattach_on_next_resume(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")

    # Clean exit removes worktree and clears metadata.
    meta_a = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    sess_a, _ = _make_session(repo, store, meta_a, cfg, use_worktree=True)
    wt_a = sess_a.worktree_dir
    assert wt_a is not None
    sess_a._cleanup_worktree_on_exit()
    assert not wt_a.exists()
    reloaded_a, _ = store.load_session(meta_a.session_id)
    assert reloaded_a.worktree_active is False
    resumed_a, _ = _make_session(repo, store, reloaded_a, cfg, use_worktree=False)
    assert resumed_a.worktree_dir is None
    assert resumed_a.workspace == repo.resolve()

    # `/worktree off` (`disable_worktree(remove=True)`) removes dirty worktree and clears metadata.
    meta_b = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    sess_b, _ = _make_session(repo, store, meta_b, cfg, use_worktree=True)
    wt_b = sess_b.worktree_dir
    assert wt_b is not None
    (wt_b / "app.py").write_text("VALUE = 123\n", encoding="utf-8")
    sess_b.disable_worktree(remove=True)
    assert not wt_b.exists()
    reloaded_b, _ = store.load_session(meta_b.session_id)
    assert reloaded_b.worktree_active is False
    resumed_b, _ = _make_session(repo, store, reloaded_b, cfg, use_worktree=False)
    assert resumed_b.worktree_dir is None
    assert resumed_b.workspace == repo.resolve()


def test_crashed_clean_worktree_reattaches_and_survives_startup_prune(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")

    # Target session crashed with a clean worktree (oldest mtime).
    target_meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    target_wt, _ = create_session_worktree(
        repo,
        store.session_dir(target_meta.session_id) / "worktree",
        session_id=target_meta.session_id,
    )
    os.utime(target_wt, (1_700_000_000, 1_700_000_000))

    # Create 16 newer clean worktrees (> keep_last=15) so target_wt would be pruned if not excluded.
    for i in range(16):
        other = store.create_session(cwd=repo, driver="gemma", permissions="ask")
        owt, _ = create_session_worktree(
            repo, store.session_dir(other.session_id) / "worktree", session_id=other.session_id
        )
        t = 1_700_001_000 + i * 10
        os.utime(owt, (t, t))

    reloaded, _ = store.load_session(target_meta.session_id)
    resumed, _ = _make_session(repo, store, reloaded, cfg, use_worktree=False)
    assert resumed.worktree_dir == target_wt
    assert target_wt.is_dir()


def test_wrong_repo_worktree_is_not_attached_or_deleted(tmp_path: Path) -> None:
    repo_a = _repo(tmp_path / "repo_a")
    repo_b = _repo(tmp_path / "repo_b")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo_a, driver="gemma", permissions="ask")

    sess1, _ = _make_session(repo_a, store, meta, cfg, use_worktree=True)
    wt = sess1.worktree_dir
    assert wt is not None
    (wt / "app.py").write_text("VALUE = 55\n", encoding="utf-8")
    sess1._cleanup_worktree_on_exit()

    load_res = load_session_worktree(repo_b, wt, session_id=meta.session_id)
    assert load_res.status == "wrong_repo"
    assert load_res.owner_repo == repo_a.resolve()

    reloaded, _ = store.load_session(meta.session_id)
    sess2, buf2 = _make_session(repo_b, store, reloaded, cfg, use_worktree=False)
    assert sess2.worktree_dir is None
    assert sess2.workspace == repo_b.resolve()
    assert wt.is_dir()
    assert (wt / "app.py").read_text(encoding="utf-8") == "VALUE = 55\n"
    assert str(repo_a.resolve()) in buf2.getvalue()


def test_missing_or_corrupted_worktree_clears_stale_metadata_and_warns(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")

    # Missing worktree when metadata says worktree_active=True.
    meta_missing = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    meta_missing.worktree_active = True
    meta_missing.worktree_base_commit = "deadbeef"
    store.save_metadata(meta_missing)

    reloaded_m, _ = store.load_session(meta_missing.session_id)
    sess_m, buf_m = _make_session(repo, store, reloaded_m, cfg, use_worktree=False)
    assert sess_m.worktree_dir is None
    assert sess_m.workspace == repo.resolve()
    assert "no longer" in buf_m.getvalue().lower()
    after_m, _ = store.load_session(meta_missing.session_id)
    assert after_m.worktree_active is False
    assert after_m.worktree_base_commit is None

    # Corrupted directory (not a git worktree) is never deleted, metadata cleared, user warned.
    meta_corrupt = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    meta_corrupt.worktree_active = True
    store.save_metadata(meta_corrupt)
    corrupt_dir = store.session_dir(meta_corrupt.session_id) / "worktree"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "keep.txt").write_text("do not delete\n", encoding="utf-8")

    reloaded_c, _ = store.load_session(meta_corrupt.session_id)
    sess_c, buf_c = _make_session(repo, store, reloaded_c, cfg, use_worktree=False)
    assert sess_c.worktree_dir is None
    assert sess_c.workspace == repo.resolve()
    assert (corrupt_dir / "keep.txt").read_text(encoding="utf-8") == "do not delete\n"
    assert "worktree" in buf_c.getvalue().lower()
    after_c, _ = store.load_session(meta_corrupt.session_id)
    assert after_c.worktree_active is False


def test_headless_continue_last_reattaches_worktree_and_preserves_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    sessions = tmp_path / "sessions"
    store = SessionStore(root=sessions)
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")

    sess1, _ = _make_session(repo, store, meta, cfg, use_worktree=True)
    wt = sess1.worktree_dir
    assert wt is not None
    (wt / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
    sess1._cleanup_worktree_on_exit()

    seen_workspaces: list[Path] = []

    async def fake_turn(self: Any, _text: str) -> None:
        seen_workspaces.append(self.workspace)
        (self.workspace / "from_headless.txt").write_text("ok\n", encoding="utf-8")
        self.history.append({"role": "assistant", "content": "done"})

    monkeypatch.setattr(app_mod.AtlasInteractiveSession, "handle_chat_turn", fake_turn)

    rc = app_mod.run_headless_prompt(
        "continue",
        workspace=repo,
        config_path=str(cfg),
        continue_last=True,
        no_local_start=True,
        session_root=sessions,
    )
    assert rc == 0
    assert seen_workspaces == [wt]
    assert (wt / "from_headless.txt").read_text(encoding="utf-8") == "ok\n"
    assert not (repo / "from_headless.txt").exists()
    assert wt.is_dir()


async def test_clear_carries_worktree_over_and_preserves_resume_after_apply(
    tmp_path: Path,
) -> None:
    """Review sequence: --worktree -> edit -> /clear -> apply -> edit -> exit -> atlas -c."""
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    orig_id = meta.session_id

    sess1, _ = _make_session(repo, store, meta, cfg, use_worktree=True)
    wt = sess1.worktree_dir
    assert wt is not None
    (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")

    # /clear starts a new session anchored to `repo` (not `wt`) and carries the worktree over.
    assert await sess1.handle_slash("clear", [], "") == "continue"
    cleared_id = sess1.meta.session_id
    assert cleared_id != orig_id
    assert sess1.meta.cwd == str(repo.resolve())
    assert sess1.meta.worktree_active is True
    assert sess1.meta.worktree_owner_session_id == orig_id

    # A second /clear preserves the original owner session ID.
    assert await sess1.handle_slash("clear", [], "") == "continue"
    latest_id = sess1.meta.session_id
    assert latest_id != cleared_id
    assert sess1.meta.worktree_owner_session_id == orig_id

    # /worktree apply updates the repo to VALUE = 2 and advances the owner's base ref.
    ok, msg = sess1.apply_worktree()
    assert ok, msg
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"

    # Make another edit and exit: worktree is preserved.
    (wt / "app.py").write_text("VALUE = 3\n", encoding="utf-8")
    sess1._cleanup_worktree_on_exit()
    assert wt.is_dir()

    # `atlas -c` (latest session for `repo`) finds the latest session, not the pre-/clear one.
    listed = store.list_sessions(cwd=repo)
    assert listed and listed[0].session_id == latest_id
    reloaded, _ = store.load_session(latest_id)
    sess2, buf2 = _make_session(repo, store, reloaded, cfg, use_worktree=False)
    assert sess2.worktree_dir == wt
    assert "Reattached session worktree" in buf2.getvalue()

    # Diff must contain ONLY VALUE = 2 -> VALUE = 3 (not the already-applied 1 -> 2 change).
    diff = sess2.worktree_diff()
    assert "-VALUE = 2" in diff
    assert "+VALUE = 3" in diff
    assert "-VALUE = 1" not in diff

    # Applying succeeds cleanly without conflict.
    ok2, msg2 = sess2.apply_worktree()
    assert ok2, msg2
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 3\n"


async def test_resuming_old_session_after_clear_does_not_reattach_or_delete_transferred_worktree(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    orig_id = meta.session_id

    sess1, _ = _make_session(repo, store, meta, cfg, use_worktree=True)
    wt = sess1.worktree_dir
    assert wt is not None
    (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")

    # /clear transfers ownership from orig_id -> new_id.
    assert await sess1.handle_slash("clear", [], "") == "continue"
    new_id = sess1.meta.session_id
    sess1._cleanup_worktree_on_exit()
    assert wt.is_dir()

    # Explicitly resuming the pre-/clear old session must NOT attach or allow deleting `wt`.
    old_meta, _ = store.load_session(orig_id)
    assert old_meta.worktree_transferred_to == new_id
    sess_old, buf_old = _make_session(repo, store, old_meta, cfg, use_worktree=False)
    assert sess_old.worktree_dir is None
    assert sess_old.workspace == repo.resolve()
    assert new_id in buf_old.getvalue()
    with pytest.raises(RuntimeError, match="transferred"):
        sess_old.enable_worktree()
    # Calling disable_worktree on old session is a no-op and leaves the worktree intact.
    sess_old.disable_worktree(remove=True)
    assert wt.is_dir()
    assert (wt / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"

    # The owning new session still reattaches and can finish / disable it cleanly.
    new_meta, _ = store.load_session(new_id)
    sess_new, _ = _make_session(repo, store, new_meta, cfg, use_worktree=False)
    assert sess_new.worktree_dir == wt
    sess_new.disable_worktree(remove=True)
    assert not wt.exists()

    # Once the transferred worktree is gone, resuming the old session with `--worktree` clears the
    # stale pointer and creates a fresh worktree instead of silently ignoring `--worktree`.
    old_meta2, _ = store.load_session(orig_id)
    sess_old2, buf_old2 = _make_session(repo, store, old_meta2, cfg, use_worktree=True)
    assert sess_old2.worktree_dir is not None and sess_old2.worktree_dir.is_dir()
    assert "transferred" not in buf_old2.getvalue().lower()
    old_meta3, _ = store.load_session(orig_id)
    assert old_meta3.worktree_transferred_to is None
    sess_old2.disable_worktree(remove=True)


async def test_double_clear_preserves_transfer_guard_on_intermediate_session(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    s1_id = meta.session_id

    sess, _ = _make_session(repo, store, meta, cfg, use_worktree=True)
    wt = sess.worktree_dir
    assert wt is not None
    (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")

    assert await sess.handle_slash("clear", [], "") == "continue"
    s2_id = sess.meta.session_id
    assert await sess.handle_slash("clear", [], "") == "continue"
    s3_id = sess.meta.session_id
    sess._cleanup_worktree_on_exit()
    assert wt.is_dir()

    # Resuming intermediate S2 must still recognize the physical S1/worktree and point to S3.
    s2_meta, _ = store.load_session(s2_id)
    assert s2_meta.worktree_owner_session_id == s1_id
    assert s2_meta.worktree_transferred_to == s3_id
    sess_s2, buf_s2 = _make_session(repo, store, s2_meta, cfg, use_worktree=False)
    assert sess_s2.worktree_dir is None
    assert s3_id in buf_s2.getvalue()
    with pytest.raises(RuntimeError, match=s3_id):
        sess_s2.enable_worktree()
    sess_s2.disable_worktree(remove=True)
    assert wt.is_dir()
    s2_reloaded, _ = store.load_session(s2_id)
    assert s2_reloaded.worktree_owner_session_id == s1_id
    assert s2_reloaded.worktree_transferred_to == s3_id

    # Resuming original S1 must chase S1 -> S2 -> S3 and name S3 directly.
    s1_meta, _ = store.load_session(s1_id)
    assert s1_meta.worktree_transferred_to == s2_id
    sess_s1, buf_s1 = _make_session(repo, store, s1_meta, cfg, use_worktree=False)
    assert sess_s1.worktree_dir is None
    assert s3_id in buf_s1.getvalue()
    with pytest.raises(RuntimeError, match=s3_id):
        sess_s1.enable_worktree()

    # S3 still owns and can remove the worktree; afterwards S2 clears both stale fields.
    s3_meta, _ = store.load_session(s3_id)
    sess_s3, _ = _make_session(repo, store, s3_meta, cfg, use_worktree=False)
    assert sess_s3.worktree_dir == wt
    sess_s3.disable_worktree(remove=True)
    assert not wt.exists()

    s2_after, _ = store.load_session(s2_id)
    sess_s2_after, _ = _make_session(repo, store, s2_after, cfg, use_worktree=False)
    assert sess_s2_after.worktree_dir is None
    s2_clean, _ = store.load_session(s2_id)
    assert s2_clean.worktree_transferred_to is None
    assert s2_clean.worktree_owner_session_id is None


def test_worktree_transfer_chain_handles_cycle_safely(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    s1 = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    s2 = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    s1.worktree_transferred_to = s2.session_id
    s2.worktree_transferred_to = s1.session_id
    store.save_metadata(s1)
    store.save_metadata(s2)
    (store.session_dir(s1.session_id) / "worktree").mkdir(parents=True)

    sess_s1, buf_s1 = _make_session(repo, store, s1, cfg, use_worktree=False)
    assert sess_s1._resolve_worktree_transfer_target() == s2.session_id
    assert s2.session_id in buf_s1.getvalue()


def test_missing_base_ref_falls_back_to_head_with_warning_notice(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")

    wt_target = store.session_dir(meta.session_id) / "worktree"
    wt, _base = create_session_worktree(repo, wt_target, session_id=meta.session_id)
    # Delete the recorded base ref and leave metadata without a base commit.
    _git("update-ref", "-d", f"refs/atlas/sessions/{meta.session_id}/base", cwd=repo)

    res = load_session_worktree(repo, wt, session_id=meta.session_id, expected_base_commit=None)
    assert res.status == "attached"
    assert res.used_head_fallback is True

    reloaded, _ = store.load_session(meta.session_id)
    sess, buf = _make_session(repo, store, reloaded, cfg, use_worktree=False)
    assert sess.worktree_dir == wt
    out = buf.getvalue().lower()
    assert "fell back to worktree head" in out or "base commit was missing" in out
