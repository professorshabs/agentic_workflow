"""Interface-level tests for the deep `IsolatedWorkspace` module (real temp directories)."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.isolated_workspace import IsolatedWorkspace


def test_create_diff_apply_and_cleanup_lifecycle(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (real / "drop.py").write_text("old\n", encoding="utf-8")
    (real / ".env").write_text("SECRET=1\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real)
    try:
        # Sensitive files are excluded from the copy.
        assert not (ws.project_copy / ".env").exists()
        assert (ws.project_copy / "keep.py").read_text(encoding="utf-8") == "x = 1\n"

        # Mutate the isolated copy: modify, create, delete.
        (ws.project_copy / "keep.py").write_text("x = 2\n", encoding="utf-8")
        (ws.project_copy / "new.py").write_text("y = 3\n", encoding="utf-8")
        (ws.project_copy / "drop.py").unlink()

        changes = ws.changes()
        assert len(changes) == 1
        ch = changes[0]
        assert ch.modified == ["keep.py"]
        assert ch.created == ["new.py"]
        assert ch.deleted == ["drop.py"]
        assert ch.conflicts == []
        assert "+x = 2" in ch.diff_text

        note = ws.apply(changes)
        assert note == ""
        assert (real / "keep.py").read_text(encoding="utf-8") == "x = 2\n"
        assert (real / "new.py").read_text(encoding="utf-8") == "y = 3\n"
        assert not (real / "drop.py").exists()
        assert (real / ".env").read_text(encoding="utf-8") == "SECRET=1\n"
    finally:
        ws.cleanup()
    assert not ws.root.exists()


def test_three_way_conflicts_and_against_base_semantics(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "a.txt").write_text("v0\n", encoding="utf-8")
    (real / "b.txt").write_text("v0\n", encoding="utf-8")
    (real / "c.txt").write_text("v0\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real, exclude_prefixes=(".atlas/",))
    try:
        # Both sides edit a.txt differently -> conflict.
        (ws.project_copy / "a.txt").write_text("copy\n", encoding="utf-8")
        (real / "a.txt").write_text("user\n", encoding="utf-8")
        # Both sides make the identical edit to b.txt -> not a 3-way conflict.
        (ws.project_copy / "b.txt").write_text("same\n", encoding="utf-8")
        (real / "b.txt").write_text("same\n", encoding="utf-8")
        # User edits c.txt, copy does not touch it -> ignored when against_base=True.
        (real / "c.txt").write_text("user-only\n", encoding="utf-8")
        # .atlas/ changes are excluded.
        (ws.project_copy / ".atlas").mkdir()
        (ws.project_copy / ".atlas" / "plan.md").write_text("ignored\n", encoding="utf-8")

        (ch,) = ws.changes(against_base=True, max_diff_chars=60_000)
        assert ch.modified == ["a.txt", "b.txt"]
        assert ch.conflicts == ["a.txt"]
        assert "c.txt" not in ch.files
        assert ".atlas/plan.md" not in ch.files
        # State map tracks (now_real, now_copy) hashes for TOCTOU verification.
        assert "a.txt" in ch.state and ch.state["a.txt"][0] != ch.state["a.txt"][1]
    finally:
        ws.cleanup()


def test_extra_dirs_link_env_dirs_and_generated_dirs_relocation(tmp_path: Path) -> None:
    real = tmp_path / "project"
    extra = tmp_path / "shared-lib"
    real.mkdir()
    extra.mkdir()
    (real / ".venv").mkdir()
    (real / ".venv" / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    (real / "app.py").write_text("ok = True\n", encoding="utf-8")
    (extra / "lib.py").write_text("v = 1\n", encoding="utf-8")

    ws = IsolatedWorkspace.create(real, extras=[extra], link_env_dirs=True)
    try:
        assert (ws.project_copy / ".venv").is_symlink()
        assert len(ws.add_dirs) == 1
        assert "ADDED FOLDERS:" in ws.added_folders_note()
        assert str(extra.resolve()) in ws.added_folders_note()

        # Edit extra folder and create dist/ + a copy-local venv/.
        (ws.add_dirs[0] / "lib.py").write_text("v = 2\n", encoding="utf-8")
        (ws.project_copy / "dist").mkdir()
        (ws.project_copy / "dist" / "bundle.js").write_text("console.log(1);\n", encoding="utf-8")
        (ws.project_copy / "venv").mkdir()

        changes = ws.changes()
        assert len(changes) == 1 and changes[0].real == extra.resolve()
        diff = ws.combined_diff(changes)
        assert f"# {extra.resolve()}" in diff

        note = ws.apply(changes, move_generated=True)
        assert (extra / "lib.py").read_text(encoding="utf-8") == "v = 2\n"
        assert (real / "dist" / "bundle.js").is_file()
        assert "`dist/`" in note
        assert "`venv/`" in note
    finally:
        ws.cleanup()


def test_isolation_guards_and_attach_rehydrate(tmp_path: Path) -> None:
    real = tmp_path / "project"
    real.mkdir()
    (real / "f.py").write_text("a = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="isolated"):
        IsolatedWorkspace.create(real, project_copy=real / "sub")

    copy_dir = tmp_path / "persisted-sandbox"
    ws = IsolatedWorkspace.create(real, project_copy=copy_dir, exclude_prefixes=(".atlas/",))
    saved_base = dict(ws.base[real.resolve()])
    (copy_dir / "f.py").write_text("a = 2\n", encoding="utf-8")

    reattached = IsolatedWorkspace.attach(
        real, copy_dir, base=saved_base, exclude_prefixes=(".atlas/",)
    )
    (ch,) = reattached.changes(against_base=True)
    assert ch.modified == ["f.py"]
    assert reattached.stale_folders() == []
    (real / "f.py").write_text("a = 3\n", encoding="utf-8")
    assert reattached.stale_folders() == ["project"]
    reattached.cleanup()
    assert not copy_dir.exists()


def test_move_generated_dirs_skips_symlinked_parent_in_real_workspace(tmp_path: Path) -> None:
    from atlas.isolated_workspace import move_generated_dirs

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
    from atlas.isolated_workspace import apply_workspace_changes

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
