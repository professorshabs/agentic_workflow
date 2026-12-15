"""TDD tests for shadow-repo checkpoints under ~/.atlas (ROADMAP L45)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

from atlas.workspace_checkpoints import (
    WorkspaceCheckpointStore,
    _snapshot_commit,
    create_session_worktree,
    remove_session_worktree,
)


def _git(*args: str, cwd: Path, git_dir: Path | None = None) -> str:
    env = dict(os.environ)
    if git_dir is not None:
        env["GIT_DIR"] = str(git_dir)
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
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


def _object_files(git_dir: Path) -> set[str]:
    objs = git_dir / "objects"
    if not objs.is_dir():
        return set()
    return {
        p.relative_to(objs).as_posix()
        for p in objs.rglob("*")
        if p.is_file()
    }


def test_git_repo_checkpoints_use_shadow_git_and_leave_user_repo_clean(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    (repo / "notes.txt").write_text("untracked\n", encoding="utf-8")
    objs_before = _object_files(repo / ".git")
    head_before = _git("rev-parse", "HEAD", cwd=repo).strip()

    sdir = tmp_path / "sessions" / "s-clean"
    store = WorkspaceCheckpointStore(workspace=repo, session_id="s-clean", session_dir=sdir)
    rec0 = store.capture(0, label="before turn 1")
    assert rec0 is not None
    assert rec0.storage == "shadow"

    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    (repo / "notes.txt").unlink()
    (repo / "added.py").write_text("x = 1\n", encoding="utf-8")
    rec1 = store.capture(1)
    assert rec1 is not None and rec1.storage == "shadow"

    # User repository must have zero refs/atlas refs and zero new objects.
    assert _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).strip() == ""
    assert _object_files(repo / ".git") == objs_before
    assert _git("rev-parse", "HEAD", cwd=repo).strip() == head_before

    # Shadow repo exists under session_dir with 0o700 permissions and holds the checkpoint refs.
    shadow = sdir / "shadow-git"
    assert shadow.is_dir()
    if os.name == "posix":
        assert stat.S_IMODE(shadow.stat().st_mode) == 0o700
    shadow_refs = _git(
        "for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo, git_dir=shadow
    ).split()
    assert shadow_refs == [
        "refs/atlas/sessions/s-clean/turn-0",
        "refs/atlas/sessions/s-clean/turn-1",
    ]

    # Restore turn 0 cleanly without modifying repo HEAD or objects.
    changed = store.restore(0)
    assert set(changed) >= {"app.py", "notes.txt", "added.py"}
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "untracked\n"
    assert not (repo / "added.py").exists()
    assert _object_files(repo / ".git") == objs_before


def test_shadow_repo_prunes_old_refs_per_session_without_touching_user_repo(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path / "repo")
    sdir = tmp_path / "sessions" / "s-prune"
    store = WorkspaceCheckpointStore(workspace=repo, session_id="s-prune", session_dir=sdir)
    for i in range(25):
        (repo / "app.py").write_text(f"VALUE = {i}\n", encoding="utf-8")
        assert store.capture(i) is not None

    assert _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).strip() == ""
    shadow = sdir / "shadow-git"
    shadow_refs = _git(
        "for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo, git_dir=shadow
    ).split()
    assert len(shadow_refs) == 20
    assert len(store.list_checkpoints()) == 20


def test_legacy_repo_checkpoints_still_restore_prune_and_continue_into_shadow(
    tmp_path: Path,
) -> None:
    repo = _repo(tmp_path / "repo")
    sdir = tmp_path / "sessions" / "s-legacy"
    sdir.mkdir(parents=True)

    # Seed a legacy checkpoint directly inside repo/.git with no `storage` field in JSON.
    legacy_ref = "refs/atlas/sessions/s-legacy/turn-0"
    legacy_commit = _snapshot_commit(
        workspace=repo,
        git_dir=repo / ".git",
        ref_name=legacy_ref,
        message="legacy checkpoint turn 0",
    )
    assert legacy_commit is not None
    (sdir / "checkpoints.json").write_text(
        json.dumps(
            [
                {
                    "turn_index": 0,
                    "ref": legacy_ref,
                    "commit": legacy_commit,
                    "created_at": "2026-12-14T00:00:00+00:00",
                    "label": "",
                }
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    store = WorkspaceCheckpointStore(workspace=repo, session_id="s-legacy", session_dir=sdir)
    loaded = store.list_checkpoints()
    assert len(loaded) == 1
    assert loaded[0].storage == "legacy_repo"

    # Mutate file -> restore from legacy repo commit still works.
    (repo / "app.py").write_text("VALUE = 99\n", encoding="utf-8")
    changed = store.restore(0)
    assert "app.py" in changed
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    # Next capture writes cleanly into shadow-git (does not fail trying to parent on legacy OID).
    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    rec1 = store.capture(1)
    assert rec1 is not None
    assert rec1.storage == "shadow"
    assert (sdir / "shadow-git").is_dir()

    # Pruning removes the stale legacy ref from repo/.git while keeping turn-1 in shadow-git.
    removed = store.prune_old_refs(keep_last=1)
    assert removed == 1
    assert _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).strip() == ""
    shadow_refs = _git(
        "for-each-ref",
        "--format=%(refname)",
        "refs/atlas",
        cwd=repo,
        git_dir=sdir / "shadow-git",
    ).split()
    assert shadow_refs == ["refs/atlas/sessions/s-legacy/turn-1"]


def test_legacy_non_git_shadow_checkpoints_without_storage_field_still_restore(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "hello.txt").write_text("v1\n", encoding="utf-8")
    sdir = tmp_path / "sessions" / "s-plain"
    store = WorkspaceCheckpointStore(workspace=plain, session_id="s-plain", session_dir=sdir)
    rec0 = store.capture(0)
    assert rec0 is not None

    # Strip the `storage` field to mimic a pre-upgrade non-git session.
    meta_path = sdir / "checkpoints.json"
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    for item in raw:
        item.pop("storage", None)
    meta_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")

    (plain / "hello.txt").write_text("v2\n", encoding="utf-8")
    changed = store.restore(0)
    assert "hello.txt" in changed
    assert (plain / "hello.txt").read_text(encoding="utf-8") == "v1\n"


def test_checkpoints_inside_session_worktree_stay_in_shadow_git(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    sdir = tmp_path / "sessions" / "s-wt"
    wt_path, _ = create_session_worktree(repo, sdir / "worktree", session_id="s-wt")
    try:
        store = WorkspaceCheckpointStore(workspace=wt_path, session_id="s-wt", session_dir=sdir)
        rec0 = store.capture(0)
        assert rec0 is not None and rec0.storage == "shadow"
        (wt_path / "app.py").write_text("VALUE = 77\n", encoding="utf-8")
        rec1 = store.capture(1)
        assert rec1 is not None and rec1.storage == "shadow"

        # Repo refs/atlas contains ONLY the worktree base ref (zero turn-* checkpoint refs).
        repo_refs = _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).split()
        assert repo_refs == ["refs/atlas/sessions/s-wt/base"]

        # Restore works inside the worktree.
        changed = store.restore(0)
        assert "app.py" in changed
        assert (wt_path / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        remove_session_worktree(repo, wt_path, session_id="s-wt")


def test_history_off_does_not_create_shadow_git_or_checkpoints(tmp_path: Path) -> None:
    from rich.console import Console

    from atlas.router import ModelRouter
    from atlas.tui import app as app_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

    repo = _repo(tmp_path / "repo")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=repo,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(quiet=True)),
    )
    sess._interactive = False

    store.disable_history(meta.session_id)
    sdir = store.session_dir(meta.session_id)
    assert not sdir.exists()

    sess._capture_checkpoint()
    assert not sdir.exists()
    assert not (sdir / "shadow-git").exists()
    assert not (sdir / "checkpoints.json").exists()
    assert _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).strip() == ""


def test_prune_keep_last_zero_and_hardening_edges(
    tmp_path: Path, monkeypatch: object
) -> None:
    import pytest

    mp = monkeypatch
    assert isinstance(mp, pytest.MonkeyPatch)

    repo = _repo(tmp_path / "repo")
    sdir = tmp_path / "sessions" / "s-hard"
    store = WorkspaceCheckpointStore(workspace=repo, session_id="s-hard", session_dir=sdir)

    # Ambient GIT_* env vars must not hijack shadow capture into repo/.git.
    mp.setenv("GIT_DIR", str(repo / ".git"))
    mp.setenv("GIT_OBJECT_DIRECTORY", str(repo / ".git" / "objects"))
    objs_before = _object_files(repo / ".git")
    assert store.capture(0) is not None
    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert store.capture(1) is not None
    assert _object_files(repo / ".git") == objs_before
    assert _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).strip() == ""
    mp.delenv("GIT_DIR", raising=False)
    mp.delenv("GIT_OBJECT_DIRECTORY", raising=False)

    # Hardened permissions: session_dir=0o700, shadow-git=0o700, checkpoints.json=0o600.
    if os.name == "posix":
        assert stat.S_IMODE(sdir.stat().st_mode) == 0o700
        assert stat.S_IMODE((sdir / "shadow-git").stat().st_mode) == 0o700
        assert stat.S_IMODE((sdir / "checkpoints.json").stat().st_mode) == 0o600

    # Delete turn-0 externally -> prune_old_refs(keep_last=0) removes turn-1 only (exact count=1).
    shadow = sdir / "shadow-git"
    _git("update-ref", "-d", "refs/atlas/sessions/s-hard/turn-0", cwd=repo, git_dir=shadow)
    removed = store.prune_old_refs(keep_last=0)
    assert removed == 1
    assert store.list_checkpoints() == []
    assert (
        _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo, git_dir=shadow).strip()
        == ""
    )

    # Symlinked shadow-git must be refused without following or chmodding the target.
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    if os.name == "posix":
        os.chmod(outside, 0o755)
    sym_sdir = tmp_path / "sessions" / "s-sym"
    sym_sdir.mkdir(parents=True)
    (sym_sdir / "shadow-git").symlink_to(outside)
    sym_store = WorkspaceCheckpointStore(workspace=repo, session_id="s-sym", session_dir=sym_sdir)
    assert sym_store.capture(0) is None
    if os.name == "posix":
        assert stat.S_IMODE(outside.stat().st_mode) == 0o755

    # Regular file at shadow-git returns None cleanly (no FileExistsError).
    file_sdir = tmp_path / "sessions" / "s-file"
    file_sdir.mkdir(parents=True)
    (file_sdir / "shadow-git").write_text("not a dir\n", encoding="utf-8")
    file_store = WorkspaceCheckpointStore(
        workspace=repo, session_id="s-file", session_dir=file_sdir
    )
    assert file_store.capture(0) is None

    # Half-initialized shadow-git (objects/ without HEAD) is repaired by capture().
    half_sdir = tmp_path / "sessions" / "s-half"
    (half_sdir / "shadow-git" / "objects").mkdir(parents=True)
    half_store = WorkspaceCheckpointStore(
        workspace=repo, session_id="s-half", session_dir=half_sdir
    )
    rec = half_store.capture(0)
    assert rec is not None and rec.storage == "shadow"
    assert (half_sdir / "shadow-git" / "HEAD").is_file()

    # Overwriting a legacy checkpoint at the same turn_index cleans up the old ref in repo/.git.
    ow_sdir = tmp_path / "sessions" / "s-ow"
    ow_sdir.mkdir(parents=True)
    legacy_ref = "refs/atlas/sessions/s-ow/turn-0"
    legacy_commit = _snapshot_commit(
        workspace=repo, git_dir=repo / ".git", ref_name=legacy_ref, message="legacy 0"
    )
    assert legacy_commit is not None
    (ow_sdir / "checkpoints.json").write_text(
        json.dumps(
            [
                {
                    "turn_index": 0,
                    "ref": legacy_ref,
                    "commit": legacy_commit,
                    "created_at": "2026-12-14T00:00:00+00:00",
                    "label": "",
                }
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ow_store = WorkspaceCheckpointStore(workspace=repo, session_id="s-ow", session_dir=ow_sdir)
    rec_new = ow_store.capture(0)
    assert rec_new is not None and rec_new.storage == "shadow"
    assert _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).strip() == ""
