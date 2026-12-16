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
    prune_old_shadow_repos,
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

        # Repo refs/atlas contains ONLY the worktree base ref (zero turn-* checkpoint refs),
        # and shadow-git configures alternates to the owning repo's shared objects dir.
        repo_refs = _git("for-each-ref", "--format=%(refname)", "refs/atlas", cwd=repo).split()
        assert repo_refs == ["refs/atlas/sessions/s-wt/base"]
        alt_file = sdir / "shadow-git" / "objects" / "info" / "alternates"
        assert alt_file.is_file()
        assert str((repo / ".git" / "objects").resolve()) in alt_file.read_text(encoding="utf-8")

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


def test_shadow_repo_uses_git_alternates_and_root_commits(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    # Commit a 100 KB tracked file so we can prove shadow-git reuses its blob via alternates.
    (repo / "big.bin").write_bytes(b"A" * 100_000)
    _git("add", "big.bin", cwd=repo)
    _git("commit", "-qm", "add big", cwd=repo)
    big_oid = _git("hash-object", "big.bin", cwd=repo).strip()
    objs_before = _object_files(repo / ".git")

    sdir = tmp_path / "sessions" / "s-alt"
    store = WorkspaceCheckpointStore(workspace=repo, session_id="s-alt", session_dir=sdir)
    rec0 = store.capture(0)
    assert rec0 is not None
    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    rec1 = store.capture(1)
    assert rec1 is not None

    shadow = sdir / "shadow-git"
    alternates = shadow / "objects" / "info" / "alternates"
    assert alternates.is_file()
    assert str((repo / ".git" / "objects").resolve()) in alternates.read_text(encoding="utf-8")

    # big.bin's blob must NOT be copied into shadow-git/objects, and repo/.git stays untouched.
    assert not (shadow / "objects" / big_oid[:2] / big_oid[2:]).exists()
    assert _object_files(repo / ".git") == objs_before

    # Checkpoints are root commits (no parent links) so pruning stale refs frees unreachable data.
    commit_text = _git("cat-file", "-p", rec1.commit, cwd=repo, git_dir=shadow)
    assert "\nparent " not in f"\n{commit_text}"

    # Restore still recovers big.bin and app.py cleanly via alternates.
    (repo / "big.bin").write_bytes(b"corrupted")
    changed = store.restore(0)
    assert set(changed) >= {"big.bin", "app.py"}
    assert (repo / "big.bin").read_bytes() == b"A" * 100_000


def test_restore_fails_closed_when_alternate_object_was_pruned_by_gc(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    (repo / "ephemeral.txt").write_text("only in rewritten commit\n", encoding="utf-8")
    _git("add", "ephemeral.txt", cwd=repo)
    _git("commit", "-qm", "ephemeral", cwd=repo)

    sdir = tmp_path / "sessions" / "s-gc"
    store = WorkspaceCheckpointStore(workspace=repo, session_id="s-gc", session_dir=sdir)
    rec0 = store.capture(0)
    assert rec0 is not None

    # Rewrite history and run `git gc --prune=now` so ephemeral.txt's blob disappears from repo.
    (repo / "ephemeral.txt").write_text("rewritten content\n", encoding="utf-8")
    _git("add", "ephemeral.txt", cwd=repo)
    _git("commit", "--amend", "-qm", "rewritten", cwd=repo)
    _git("reflog", "expire", "--expire=now", "--all", cwd=repo)
    _git("gc", "--prune=now", "-q", cwd=repo)

    # Add an extra workspace file that must NOT be deleted when restore fails closed.
    (repo / "keep_me.txt").write_text("must survive\n", encoding="utf-8")
    changed = store.restore(0)
    assert changed == []
    assert store.last_restore_error
    err_low = store.last_restore_error.lower()
    assert "pruned" in err_low or "missing" in err_low
    assert (repo / "keep_me.txt").read_text(encoding="utf-8") == "must survive\n"
    assert (repo / "ephemeral.txt").read_text(encoding="utf-8") == "rewritten content\n"


def test_prune_old_shadow_repos_keeps_newest_and_excluded_and_preserves_transcripts(
    tmp_path: Path,
) -> None:
    sessions_root = tmp_path / "sessions"
    sessions_root.mkdir()
    dirs: list[Path] = []
    for i in range(5):
        sdir = sessions_root / f"sess-{i}"
        (sdir / "shadow-git" / "objects").mkdir(parents=True)
        (sdir / "shadow-git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (sdir / "session.json").write_text("{}", encoding="utf-8")
        (sdir / "transcript.jsonl").write_text("", encoding="utf-8")
        t = 1_700_000_000 + i * 100
        os.utime(sdir / "shadow-git", (t, t))
        dirs.append(sdir)

    # A symlinked shadow-git must never cause its target outside sessions_root to be deleted.
    outside = tmp_path / "outside_target"
    outside.mkdir()
    (outside / "safe.txt").write_text("ok\n", encoding="utf-8")
    sym_sdir = sessions_root / "sess-sym"
    sym_sdir.mkdir()
    (sym_sdir / "shadow-git").symlink_to(outside)

    # Keep 2 newest (sess-3, sess-4) plus excluded oldest (sess-0) -> prunes sess-1 and sess-2.
    removed = prune_old_shadow_repos(sessions_root, keep_last=2, exclude=[dirs[0]])
    assert removed == 2
    assert (dirs[0] / "shadow-git").is_dir()
    assert not (dirs[1] / "shadow-git").exists()
    assert not (dirs[2] / "shadow-git").exists()
    assert (dirs[3] / "shadow-git").is_dir()
    assert (dirs[4] / "shadow-git").is_dir()
    # Transcripts and session metadata survive shadow-git pruning.
    assert (dirs[1] / "session.json").is_file()
    assert (dirs[1] / "transcript.jsonl").is_file()
    assert (outside / "safe.txt").read_text(encoding="utf-8") == "ok\n"

    # Activity ranking uses max(shadow-git mtime, checkpoints.json mtime) so an older resumed
    # session that recently captured a checkpoint is kept ahead of newer idle sessions.
    resumed_root = tmp_path / "sessions_resumed"
    resumed_root.mkdir()
    old_active = resumed_root / "old-active"
    (old_active / "shadow-git" / "objects").mkdir(parents=True)
    (old_active / "shadow-git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (old_active / "checkpoints.json").write_text("[]\n", encoding="utf-8")
    os.utime(old_active / "shadow-git", (1_600_000_000, 1_600_000_000))
    os.utime(old_active / "checkpoints.json", (1_900_000_000, 1_900_000_000))

    newer_idle = resumed_root / "newer-idle"
    (newer_idle / "shadow-git" / "objects").mkdir(parents=True)
    (newer_idle / "shadow-git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    os.utime(newer_idle / "shadow-git", (1_800_000_000, 1_800_000_000))

    assert prune_old_shadow_repos(resumed_root, keep_last=1) == 1
    assert (old_active / "shadow-git").is_dir()
    assert not (newer_idle / "shadow-git").exists()


def test_prune_old_shadow_repos_scopes_keep_last_per_project(tmp_path: Path) -> None:
    sessions_root = tmp_path / "sessions_multi"
    sessions_root.mkdir()
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    a_dirs: list[Path] = []
    b_dirs: list[Path] = []
    # Project A has 4 older sessions; Project B has 4 newer sessions.
    for i in range(4):
        sa = sessions_root / f"a-{i}"
        (sa / "shadow-git" / "objects").mkdir(parents=True)
        (sa / "shadow-git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (sa / "session.json").write_text(
            json.dumps({"cwd": str(proj_a.resolve())}), encoding="utf-8"
        )
        t = 1_700_000_000 + i * 10
        os.utime(sa / "shadow-git", (t, t))
        a_dirs.append(sa)

    for i in range(4):
        sb = sessions_root / f"b-{i}"
        (sb / "shadow-git" / "objects").mkdir(parents=True)
        (sb / "shadow-git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (sb / "session.json").write_text(
            json.dumps({"cwd": str(proj_b.resolve())}), encoding="utf-8"
        )
        t = 1_800_000_000 + i * 10
        os.utime(sb / "shadow-git", (t, t))
        b_dirs.append(sb)

    # Corrupt/binary session.json and NUL-byte cwd must not abort pruning of valid sessions.
    corrupt_bin = sessions_root / "corrupt-bin"
    (corrupt_bin / "shadow-git" / "objects").mkdir(parents=True)
    (corrupt_bin / "session.json").write_bytes(b"\xff\xfe\x00not-utf8")
    corrupt_nul = sessions_root / "corrupt-nul"
    (corrupt_nul / "shadow-git" / "objects").mkdir(parents=True)
    (corrupt_nul / "session.json").write_text(json.dumps({"cwd": "bad\x00path"}), encoding="utf-8")

    # Global call keeps keep_last=2 per project (so Project B never wipes out Project A).
    removed = prune_old_shadow_repos(sessions_root, keep_last=2)
    assert removed == 4
    assert not (a_dirs[0] / "shadow-git").exists()
    assert not (a_dirs[1] / "shadow-git").exists()
    assert (a_dirs[2] / "shadow-git").is_dir()
    assert (a_dirs[3] / "shadow-git").is_dir()
    assert not (b_dirs[0] / "shadow-git").exists()
    assert not (b_dirs[1] / "shadow-git").exists()
    assert (b_dirs[2] / "shadow-git").is_dir()
    assert (b_dirs[3] / "shadow-git").is_dir()

    # Scoped workspace call prunes only Project B, leaving Project A untouched.
    removed_b = prune_old_shadow_repos(sessions_root, keep_last=1, workspace=proj_b)
    assert removed_b == 1
    assert (a_dirs[2] / "shadow-git").is_dir()
    assert (a_dirs[3] / "shadow-git").is_dir()
    assert not (b_dirs[2] / "shadow-git").exists()
    assert (b_dirs[3] / "shadow-git").is_dir()


async def test_rewind_files_surfaces_last_restore_error_when_shadow_pruned(tmp_path: Path) -> None:
    import io
    import shutil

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
    buf = io.StringIO()
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=repo,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(file=buf, no_color=True, width=200)),
    )
    sess._interactive = False

    assert sess.checkpoints.capture(0) is not None
    sess.history.extend(
        [{"role": "user", "content": "edit"}, {"role": "assistant", "content": "ok"}]
    )
    sess.meta.turn_count = 1
    store.append_event(meta.session_id, "user", text="edit")
    store.append_event(meta.session_id, "assistant", text="ok")

    # Simulate the session's shadow-git having been pruned.
    shutil.rmtree(store.session_dir(meta.session_id) / "shadow-git")
    await sess.ergonomics.rewind(["1", "--files"], "1 --files")
    out = buf.getvalue().lower()
    assert "missing" in out or "pruned" in out
