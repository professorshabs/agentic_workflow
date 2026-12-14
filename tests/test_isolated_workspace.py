"""Interface-level tests for `IsolatedWorkspace` (one conflict rule, TOCTOU `apply()`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.isolated_workspace import (
    ApplyResult,
    IsolatedWorkspace,
    apply_workspace_changes,
    move_generated_dirs,
)


def test_create_changes_apply_and_cleanup_on_real_directories(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "app.py").write_text("x = 1\n", encoding="utf-8")
    (real / "drop.txt").write_text("bye\n", encoding="utf-8")
    (real / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (real / ".atlas" / "artifacts").mkdir(parents=True)
    (real / ".atlas" / "artifacts" / "plan.md").write_text("plan\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real, exclude_prefixes=(".atlas/",))
    try:
        # Sensitive files are excluded from the copy.
        assert not (ws.project_copy / ".env").exists()
        assert (ws.project_copy / "app.py").read_text(encoding="utf-8") == "x = 1\n"

        # Agent modifies app.py, creates new.py, deletes drop.txt, and writes ignored .atlas file.
        (ws.project_copy / "app.py").write_text("x = 2\n", encoding="utf-8")
        (ws.project_copy / "new.py").write_text("y = 3\n", encoding="utf-8")
        (ws.project_copy / "drop.txt").unlink()
        (ws.project_copy / ".atlas" / "artifacts" / "plan.md").write_text(
            "mutated\n", encoding="utf-8"
        )

        changes = ws.changes(max_diff_chars=60_000)
        assert len(changes) == 1
        ch = changes[0]
        assert ch.created == ["new.py"]
        assert ch.modified == ["app.py"]
        assert ch.deleted == ["drop.txt"]
        assert ch.conflicts == []
        assert "x = 2" in ch.diff_text

        result = ws.apply(changes)
        assert isinstance(result, ApplyResult)
        assert result.applied is True
        assert result.files_applied == 3
        assert result.conflicts == []
        assert result.stale_files == []
        assert (real / "app.py").read_text(encoding="utf-8") == "x = 2\n"
        assert (real / "new.py").read_text(encoding="utf-8") == "y = 3\n"
        assert not (real / "drop.txt").exists()
        assert (real / ".env").read_text(encoding="utf-8") == "SECRET=1\n"
        assert (real / ".atlas" / "artifacts" / "plan.md").read_text(encoding="utf-8") == "plan\n"
    finally:
        ws.cleanup()
    assert not ws.root.exists()


def test_unified_three_way_conflict_rule_and_disjoint_edits_apply_cleanly(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "a.txt").write_text("v0\n", encoding="utf-8")
    (real / "b.txt").write_text("v0\n", encoding="utf-8")
    (real / "c.txt").write_text("v0\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real)
    try:
        # Both sides edit a.txt differently -> conflict.
        (real / "a.txt").write_text("user\n", encoding="utf-8")
        (ws.project_copy / "a.txt").write_text("agent\n", encoding="utf-8")
        # Both sides edit b.txt identically -> NOT a conflict (clean no-op).
        (real / "b.txt").write_text("same\n", encoding="utf-8")
        (ws.project_copy / "b.txt").write_text("same\n", encoding="utf-8")
        # User edits c.txt, agent does not touch it -> ignored (disjoint).
        (real / "c.txt").write_text("user-only\n", encoding="utf-8")
        # Agent edits new file d.txt -> clean.
        (ws.project_copy / "d.txt").write_text("agent-new\n", encoding="utf-8")

        (ch,) = ws.changes(max_diff_chars=60_000)
        assert ch.conflicts == ["a.txt"]
        assert "c.txt" not in ch.files
        assert "d.txt" in ch.created

        # Default apply() refuses because a.txt conflicts — writes NOTHING (not even d.txt).
        blocked = ws.apply([ch])
        assert blocked.applied is False
        assert blocked.conflicts == [str(real / "a.txt")]
        assert blocked.stale_files == []
        assert (real / "a.txt").read_text(encoding="utf-8") == "user\n"
        assert not (real / "d.txt").exists()

        # Explicit overwrite_conflicts=True applies when real hasn't moved since changes().
        forced = ws.apply([ch], overwrite_conflicts=True)
        assert forced.applied is True
        assert (real / "a.txt").read_text(encoding="utf-8") == "agent\n"
        assert (real / "c.txt").read_text(encoding="utf-8") == "user-only\n"
        assert (real / "d.txt").read_text(encoding="utf-8") == "agent-new\n"
    finally:
        ws.cleanup()


def test_apply_enforces_fail_closed_toctou_check_even_with_overwrite_conflicts(
    tmp_path: Path,
) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "a.txt").write_text("v0\n", encoding="utf-8")
    (real / "ok.txt").write_text("v0\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real)
    try:
        (ws.project_copy / "a.txt").write_text("agent-a\n", encoding="utf-8")
        (ws.project_copy / "ok.txt").write_text("agent-ok\n", encoding="utf-8")

        changes = ws.changes()
        assert changes[0].conflicts == []

        # User edits a.txt AFTER changes() was shown for approval (TOCTOU race).
        (real / "a.txt").write_text("user-while-approving\n", encoding="utf-8")

        # Even with overwrite_conflicts=True, apply() MUST refuse and write NOTHING.
        res = ws.apply(changes, overwrite_conflicts=True)
        assert res.applied is False
        assert res.stale_files == [str(real / "a.txt")]
        assert (real / "a.txt").read_text(encoding="utf-8") == "user-while-approving\n"
        assert (real / "ok.txt").read_text(encoding="utf-8") == "v0\n"
    finally:
        ws.cleanup()


def test_disjoint_edit_during_approval_still_applies_cleanly(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "agent.txt").write_text("v0\n", encoding="utf-8")
    (real / "unrelated.txt").write_text("u0\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real)
    try:
        (ws.project_copy / "agent.txt").write_text("v1\n", encoding="utf-8")
        changes = ws.changes()

        # User edits an unrelated file while the approval card is open.
        (real / "unrelated.txt").write_text("u1\n", encoding="utf-8")

        res = ws.apply(changes)
        assert res.applied is True
        assert (real / "agent.txt").read_text(encoding="utf-8") == "v1\n"
        assert (real / "unrelated.txt").read_text(encoding="utf-8") == "u1\n"
    finally:
        ws.cleanup()


def test_copies_never_symlink_env_dirs_and_relocate_generated_dirs(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / ".venv" / "bin").mkdir(parents=True)
    (real / ".venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (real / "node_modules" / "oldpkg").mkdir(parents=True)
    (real / "node_modules" / "oldpkg" / "index.js").write_text("old\n", encoding="utf-8")
    (real / "main.py").write_text("print(1)\n", encoding="utf-8")

    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "lib.py").write_text("X = 1\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real, extras=[extra])
    try:
        # Copies NEVER symlink .venv or node_modules back into real.
        assert not (ws.project_copy / ".venv").exists()
        assert not (ws.project_copy / ".venv").is_symlink()
        assert not (ws.project_copy / "node_modules").exists()
        assert not (ws.project_copy / "node_modules").is_symlink()

        assert len(ws.extras) == 1
        assert ws.add_dirs == [ws.extras[0][1]]
        assert "ADDED FOLDERS" in ws.added_folders_note()

        # Agent creates dist/ and a new .venv in copy, plus edits extra/lib.py.
        (ws.project_copy / "dist").mkdir()
        (ws.project_copy / "dist" / "out.js").write_text("ok\n", encoding="utf-8")
        (ws.project_copy / ".venv" / "bin").mkdir(parents=True)
        (ws.extras[0][1] / "lib.py").write_text("X = 2\n", encoding="utf-8")

        changes = ws.changes()
        assert len(changes) == 1 and changes[0].real == extra.resolve()
        diff_all = ws.combined_diff(changes)
        assert f"# {extra.resolve()}" in diff_all
        res = ws.apply(changes, move_generated=True)
        assert res.applied is True
        assert (extra / "lib.py").read_text(encoding="utf-8") == "X = 2\n"
        assert (real / "dist" / "out.js").is_file()
        assert "`dist/`" in res.note
        # Real .venv already existed so new copy .venv wasn't moved over it.
        assert (real / ".venv" / "bin" / "python").is_file()
    finally:
        ws.cleanup()


def test_attach_reattaches_persisted_copy_and_checks_conflicts(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "a.py").write_text("a = 1\n", encoding="utf-8")
    copy_dir = tmp_path / "sandbox"

    ws = IsolatedWorkspace.create(real, project_copy=copy_dir, exclude_prefixes=(".atlas/",))
    base_hashes = dict(ws.base[real.resolve()])
    (copy_dir / "a.py").write_text("a = 2\n", encoding="utf-8")

    reattached = IsolatedWorkspace.attach(
        real, copy_dir, base=base_hashes, exclude_prefixes=(".atlas/",)
    )
    (ch,) = reattached.changes()
    assert ch.modified == ["a.py"]
    assert ch.conflicts == []
    # User edits a.py after attach -> apply() fails closed on TOCTOU.
    (real / "a.py").write_text("a = 9\n", encoding="utf-8")
    res = reattached.apply([ch])
    assert res.applied is False
    assert res.stale_files == [str(real / "a.py")]
    reattached.cleanup()
    assert not copy_dir.exists()


def test_move_generated_dirs_skips_symlinked_parent_in_real_workspace(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    real = tmp_path / "real"
    real.mkdir()
    (real / "packages").mkdir()
    (real / "packages" / "app").symlink_to(outside)

    copy = tmp_path / "copy"
    nm = copy / "packages" / "app" / "node_modules"
    nm.mkdir(parents=True)
    (nm / "pkg.js").write_text("x", encoding="utf-8")

    moved, venvs = move_generated_dirs(copy, real)
    assert moved == [] and venvs == []
    assert not (outside / "node_modules").exists()
    assert nm.exists()


def test_apply_workspace_changes_blocks_intermediate_scratch_symlink_and_bad_rel(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "sub").symlink_to(outside)

    dest = tmp_path / "dest"
    dest.mkdir()

    with pytest.raises(ValueError, match="scratch symlink"):
        apply_workspace_changes(
            scratch, dest, created=["sub/secret.txt"], modified=[], deleted=[]
        )
    assert not (dest / "sub" / "secret.txt").exists()

    with pytest.raises(ValueError, match="Unsafe workspace change path"):
        apply_workspace_changes(
            scratch, dest, created=["../outside/secret.txt"], modified=[], deleted=[]
        )


def test_isolated_workspace_guards_overlap_with_extras_and_attach(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="isolated"):
        IsolatedWorkspace.create(proj, [extra], project_copy=extra)
    assert (extra / "keep.txt").read_text(encoding="utf-8") == "keep"

    copy_dir = tmp_path / "copy_dir"
    with pytest.raises(ValueError, match="isolated"):
        IsolatedWorkspace.create(proj, [extra], project_copy=copy_dir, extras_root=copy_dir / "ex")

    with pytest.raises(ValueError, match="isolated"):
        IsolatedWorkspace.attach(proj, proj / "nested", base={})


def test_apply_fails_closed_when_change_state_is_missing_and_is_multi_folder_atomic(
    tmp_path: Path,
) -> None:
    from atlas.isolated_workspace import FolderChange

    real = tmp_path / "project"
    real.mkdir()
    (real / "a.txt").write_text("v0\n", encoding="utf-8")
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "b.txt").write_text("b0\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real, extras=[extra])
    try:
        (ws.project_copy / "a.txt").write_text("v1\n", encoding="utf-8")
        (ws.extras[0][1] / "b.txt").write_text("b1\n", encoding="utf-8")

        # Empty state={} must fail closed even with overwrite_conflicts=True.
        unverified = FolderChange(
            real=real.resolve(),
            copy=ws.project_copy,
            diff_text="",
            created=[],
            modified=["a.txt"],
            deleted=[],
            state={},
        )
        res_empty = ws.apply([unverified], overwrite_conflicts=True)
        assert res_empty.applied is False
        assert res_empty.stale_files == [str(real.resolve() / "a.txt")]
        assert (real / "a.txt").read_text(encoding="utf-8") == "v0\n"

        # Multi-folder atomicity: clean project + conflicting extra writes NEITHER.
        (extra / "b.txt").write_text("user-b\n", encoding="utf-8")
        changes = ws.changes()
        res_multi = ws.apply(changes)
        assert res_multi.applied is False
        assert res_multi.conflicts == [str(extra.resolve() / "b.txt")]
        assert (real / "a.txt").read_text(encoding="utf-8") == "v0\n"
        assert (extra / "b.txt").read_text(encoding="utf-8") == "user-b\n"
    finally:
        ws.cleanup()


def test_isolated_workspace_preserves_and_applies_github_workflows(tmp_path: Path) -> None:
    real = tmp_path / "project"
    (real / ".github" / "workflows").mkdir(parents=True)
    (real / ".github" / "workflows" / "ci.yml").write_text("name: CI v1\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real)
    try:
        copy_ci = ws.project_copy / ".github" / "workflows" / "ci.yml"
        assert copy_ci.is_file()
        assert copy_ci.read_text(encoding="utf-8") == "name: CI v1\n"

        copy_ci.write_text("name: CI v2\n", encoding="utf-8")
        new_wf = ws.project_copy / ".github" / "workflows" / "release.yml"
        new_wf.write_text("name: Release\n", encoding="utf-8")

        changes = ws.changes()
        assert len(changes) == 1
        assert ".github/workflows/ci.yml" in changes[0].modified
        assert ".github/workflows/release.yml" in changes[0].created

        res = ws.apply(changes)
        assert res.applied is True
        assert (real / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8") == (
            "name: CI v2\n"
        )
        assert (real / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8") == (
            "name: Release\n"
        )
    finally:
        ws.cleanup()


def test_apply_validates_all_folders_before_writing_any_folder(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    real = tmp_path / "project"
    real.mkdir()
    (real / "ok.txt").write_text("v0\n", encoding="utf-8")
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "x.txt").write_text("x0\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real, extras=[extra])
    try:
        (ws.project_copy / "ok.txt").write_text("v1\n", encoding="utf-8")
        (ws.extras[0][1] / "new.txt").write_text("bad\n", encoding="utf-8")
        changes = ws.changes()
        # Race: target in added folder becomes a symlink to outside right before apply().
        (extra / "new.txt").symlink_to(outside / "pwned.txt")

        with pytest.raises(ValueError, match="workspace symlink"):
            ws.apply(changes)
        # Project folder MUST remain untouched because all folders are pre-validated first.
        assert (real / "ok.txt").read_text(encoding="utf-8") == "v0\n"
    finally:
        ws.cleanup()
