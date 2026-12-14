"""Deep isolated workspace lifecycle: copy, 3-way diff/conflicts, atomic apply, and cleanup.

Used by:
- `HarnessChatDriver.run_turn` (per-turn copy when not working directly in a trusted folder);
- `PlanSandbox` (`/plan` sandbox builds);
- `run_scratch_handoff` (escalation hand-off);
- `/supervise` full-access supervisor reviews.
"""

from __future__ import annotations

import contextlib
import difflib
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from atlas.engine.policy import is_sensitive_relative_path
from atlas.harnesses.base import (
    _WORKSPACE_IGNORED_DIRS,
    snapshot_file_hashes,
)
from atlas.workspace_checkpoints import clone_file_fast

# Environments a copy may use to run tests (`.venv/bin/pytest`, `npm test`), linked rather
# than copied. They are ignored by the diff, so nothing in them is ever applied back.
LINKED_ENV_DIRS = (".venv", "venv", "node_modules")

# Folders install and build commands make. A harness turn's copy leaves them out of its
# diff, so they are moved into the user's folder after the diff is applied.
MOVABLE_GENERATED_DIRS = frozenset({"node_modules", "dist", "build"})
# Python virtual environments hard-code their own path, so a moved one doesn't work.
UNMOVABLE_GENERATED_DIRS = frozenset({".venv", "venv"})


def workspace_hashes(folder: Path) -> dict[str, str]:
    """File hashes of a chat workspace; links to data outside it are skipped, not fatal."""
    return snapshot_file_hashes(folder, skip_escaping_symlinks=True)


def filtered_workspace_hashes(
    folder: Path,
    *,
    exclude_sensitive: bool = True,
    exclude_prefixes: Sequence[str] = (),
) -> dict[str, str]:
    """Workspace hashes with sensitive files and optional relative-path prefixes omitted."""
    hashes = workspace_hashes(folder)
    if not exclude_sensitive and not exclude_prefixes:
        return hashes
    prefixes = tuple(exclude_prefixes)
    return {
        rel: digest
        for rel, digest in hashes.items()
        if (not exclude_sensitive or not is_sensitive_relative_path(Path(rel)))
        and (not prefixes or not rel.startswith(prefixes))
    }


def copy_workspace_tree(src: Path, dst: Path, *, link_env_dirs: bool = False) -> None:
    """Copy `src` into `dst`, leaving out ignored folders, credential files and links.

    `link_env_dirs` links top-level `.venv`, `venv` and `node_modules` into the copy, so a
    harness can run the project's tests there. Commands that write into them change the real
    folders, so they still need the user's approval.
    """
    if link_env_dirs:
        dst.mkdir(parents=True, exist_ok=True)
        for name in LINKED_ENV_DIRS:
            env_dir = src / name
            if env_dir.is_dir() and not env_dir.is_symlink() and not (dst / name).exists():
                (dst / name).symlink_to(env_dir.resolve(), target_is_directory=True)
    for dirpath, dirnames, filenames in os.walk(src):
        rel_dir = Path(dirpath).relative_to(src)
        dirnames[:] = [
            d
            for d in dirnames
            if d not in _WORKSPACE_IGNORED_DIRS
            and not (Path(dirpath) / d).is_symlink()
            and not is_sensitive_relative_path(rel_dir / d)
        ]
        (dst / rel_dir).mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            sfile = Path(dirpath) / fname
            if (
                sfile.is_symlink()
                or not sfile.is_file()
                or fname in _WORKSPACE_IGNORED_DIRS
                or is_sensitive_relative_path(rel_dir / fname)
            ):
                continue
            clone_file_fast(sfile, dst / rel_dir / fname)


def move_generated_dirs(copy_root: Path, real_root: Path) -> tuple[list[str], list[str]]:
    """Move `node_modules/`, `dist/` and `build/` a turn created in its copy into the real
    folder, where they don't exist yet (at any depth whose parent folder exists there).

    Returns `(moved, venvs)`: relative paths moved, and virtual environments created in the
    copy that were left behind. Linked folders (an existing `node_modules`) and folders the
    real folder already has are left alone.
    """
    moved: list[str] = []
    venvs: list[str] = []
    copy_root = copy_root.resolve()
    real_root = real_root.resolve()
    if not copy_root.is_dir():
        return moved, venvs
    for dirpath, dirnames, _files in os.walk(copy_root):
        here = Path(dirpath)
        rel_dir = here.relative_to(copy_root)
        keep: list[str] = []
        for name in dirnames:
            src = here / name
            if src.is_symlink():
                continue
            rel = rel_dir / name
            dst = real_root / rel
            if name in MOVABLE_GENERATED_DIRS or name in UNMOVABLE_GENERATED_DIRS:
                if dst.exists() or dst.is_symlink():
                    continue
                # Reject any symlinked parent directory under `real_root` so a crafted copy
                # cannot escape the workspace boundary via `shutil.move`.
                cur = real_root
                parent_escaped = False
                for part in rel.parts[:-1]:
                    cur = cur / part
                    if cur.is_symlink():
                        parent_escaped = True
                        break
                if parent_escaped or not dst.parent.is_dir():
                    continue
                try:
                    dst.parent.resolve().relative_to(real_root)
                except ValueError:
                    continue
                if name in UNMOVABLE_GENERATED_DIRS:
                    venvs.append(rel.as_posix())
                    continue
                shutil.move(str(src), str(dst))
                moved.append(rel.as_posix())
                continue
            if name in _WORKSPACE_IGNORED_DIRS:
                continue
            keep.append(name)
        dirnames[:] = keep
    return moved, venvs


def generated_dirs_note(moved: list[str], venvs: list[str]) -> str:
    """The reply's note about `move_generated_dirs` ("" when there is nothing to say)."""
    parts: list[str] = []
    if moved:
        parts.append(
            "Also moved into your folder: " + ", ".join(f"`{m}/`" for m in moved) + "."
        )
    if venvs:
        parts.append(
            ", ".join(f"`{v}/`" for v in venvs)
            + " was made in Atlas's copy and can't be moved (a virtual environment points at "
            "its own path). Create it in your folder, e.g. `uv sync` or "
            "`python -m venv .venv` and install again."
        )
    return "".join(f"\n\n{part}" for part in parts)


def _unified_diff_text(
    old_dir: Path, new_dir: Path, rel_paths: Sequence[str], *, max_diff_chars: int
) -> str:
    diff_chunks: list[str] = []
    for rel in rel_paths:
        bfile = old_dir / rel
        afile = new_dir / rel
        old_lines = (
            bfile.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if bfile.is_file()
            else []
        )
        new_lines = (
            afile.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if afile.is_file()
            else []
        )
        diff_chunks.extend(
            difflib.unified_diff(
                old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3
            )
        )
    diff_text = "".join(diff_chunks)
    if len(diff_text) > max_diff_chars:
        diff_text = diff_text[:max_diff_chars] + "\n... [diff truncated]"
    return diff_text


def compute_workspace_diff(
    before_dir: Path,
    after_dir: Path,
    *,
    exclude_sensitive: bool = False,
    exclude_prefixes: Sequence[str] = (),
    max_diff_chars: int = 12_000,
) -> tuple[str, list[str], list[str], list[str]]:
    """Compute unified diff + created/modified/deleted file lists between two folders."""
    before_hashes = filtered_workspace_hashes(
        before_dir, exclude_sensitive=exclude_sensitive, exclude_prefixes=exclude_prefixes
    )
    after_hashes = filtered_workspace_hashes(
        after_dir, exclude_sensitive=exclude_sensitive, exclude_prefixes=exclude_prefixes
    )
    before_keys = set(before_hashes)
    after_keys = set(after_hashes)
    created = sorted(after_keys - before_keys)
    deleted = sorted(before_keys - after_keys)
    modified = sorted(k for k in (before_keys & after_keys) if before_hashes[k] != after_hashes[k])
    diff_text = _unified_diff_text(
        before_dir, after_dir, [*modified, *created, *deleted], max_diff_chars=max_diff_chars
    )
    return diff_text, created, modified, deleted


def apply_workspace_changes(
    src_scratch: Path,
    dest_workspace: Path,
    *,
    created: Sequence[str],
    modified: Sequence[str],
    deleted: Sequence[str],
) -> None:
    """Atomically copy created/modified files and remove deleted files with strict path guards."""
    root = dest_workspace.resolve()

    def destination_for(rel: str) -> Path:
        relative = Path(rel)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(p in (".", "..") for p in relative.parts)
        ):
            raise ValueError(f"Unsafe workspace change path: {rel}")
        if is_sensitive_relative_path(relative):
            raise ValueError(f"Refusing to apply a sensitive workspace path: {rel}")
        target = root / relative
        current = root
        for part in relative.parts[:-1]:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"Refusing to write through workspace symlink: {current}")
        if target.is_symlink():
            raise ValueError(f"Refusing to replace workspace symlink: {target}")
        try:
            target.parent.resolve().relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Workspace change escapes project directory: {rel}") from exc
        return target

    src_root = src_scratch.resolve()

    def source_for(rel: str) -> Path:
        relative = Path(rel)
        current = src_root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"Refusing to apply scratch symlink: {rel}")
        target = src_root / relative
        try:
            target.resolve().relative_to(src_root)
        except ValueError as exc:
            raise ValueError(f"Scratch change escapes copy directory: {rel}") from exc
        return target

    for rel in [*created, *modified]:
        dst = destination_for(rel)
        src = source_for(rel)
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", dir=str(dst.parent))
            os.close(fd)
            try:
                shutil.copy2(src, tmp_name)
                os.replace(tmp_name, dst)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
    for rel in deleted:
        dst = destination_for(rel)
        if dst.is_file():
            dst.unlink()


def _ensure_isolated(candidate: Path, protected: Sequence[Path], message: str) -> Path:
    expanded = candidate.expanduser()
    if expanded.is_symlink():
        raise ValueError(f"Refusing symlinked isolated workspace: {expanded}")
    resolved = expanded.resolve()
    for real in protected:
        real_resolved = real.resolve()
        if (
            resolved == real_resolved
            or real_resolved in resolved.parents
            or resolved in real_resolved.parents
        ):
            raise ValueError(message)
    return resolved


def _remove_path(path: Path) -> None:
    try:
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


@dataclass
class FolderChange:
    """What an isolated run changed in its copy of one folder."""

    real: Path
    copy: Path
    diff_text: str
    created: list[str]
    modified: list[str]
    deleted: list[str]
    conflicts: list[str] = field(default_factory=list)
    state: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)

    @property
    def files(self) -> list[str]:
        return [*self.modified, *self.created, *self.deleted]


@dataclass
class IsolatedWorkspace:
    """Isolated copy of a project (and optional `/add-dir` folders) with base hashes,
    3-way conflict diffing, atomic apply, generated-folder moves, and cleanup."""

    root: Path
    project: tuple[Path, Path]
    extras: list[tuple[Path, Path]] = field(default_factory=list)
    base: dict[Path, dict[str, str]] = field(default_factory=dict)
    exclude_prefixes: tuple[str, ...] = ()
    cleanup_paths: list[Path] = field(default_factory=list)

    @property
    def project_real(self) -> Path:
        return self.project[0]

    @property
    def project_copy(self) -> Path:
        return self.project[1]

    @property
    def pairs(self) -> list[tuple[Path, Path]]:
        return [self.project, *self.extras]

    @property
    def add_dirs(self) -> list[Path]:
        return [copy for _real, copy in self.extras]

    @classmethod
    def create(
        cls,
        project: Path,
        extras: Sequence[Path] = (),
        *,
        project_copy: Path | None = None,
        extras_root: Path | None = None,
        link_env_dirs: bool = False,
        exclude_prefixes: Sequence[str] = (),
        temp_prefix: str = "atlas-copy-",
    ) -> IsolatedWorkspace:
        """Copy `project` and `extras` into isolated directories and record base file hashes."""
        real_project = project.resolve()
        real_extras = [Path(e).expanduser().resolve() for e in extras]
        protected = [real_project, *real_extras]
        prefixes = tuple(exclude_prefixes)

        if project_copy is not None:
            copy_dir = _ensure_isolated(
                project_copy,
                protected,
                "Isolated workspace must be isolated from the project and added folders.",
            )
            root = copy_dir
            cleanup_paths = [copy_dir]
            if copy_dir.exists():
                shutil.rmtree(copy_dir)
            copy_dir.mkdir(parents=True, mode=0o700)
        else:
            root = Path(tempfile.mkdtemp(prefix=temp_prefix)).resolve()
            copy_dir = root / "ws"
            copy_dir.mkdir(mode=0o700)
            cleanup_paths = [root]

        ws = cls(
            root=root,
            project=(real_project, copy_dir),
            exclude_prefixes=prefixes,
            cleanup_paths=cleanup_paths,
        )
        try:
            ws.base[real_project] = filtered_workspace_hashes(
                real_project, exclude_sensitive=True, exclude_prefixes=prefixes
            )
            copy_workspace_tree(real_project, copy_dir, link_env_dirs=link_env_dirs)

            if real_extras:
                if extras_root is not None:
                    extra_parent = _ensure_isolated(
                        extras_root,
                        [*protected, copy_dir],
                        "Copies of added folders must be isolated from the folders.",
                    )
                    if extra_parent.exists():
                        shutil.rmtree(extra_parent)
                    extra_parent.mkdir(parents=True, mode=0o700)
                    ws.cleanup_paths.append(extra_parent)
                else:
                    extra_parent = root
                for idx, real in enumerate(real_extras):
                    sub_name = f"dir{idx}-{real.name or 'root'}"
                    ecopy = extra_parent / sub_name
                    ecopy.mkdir(mode=0o700)
                    ws.base[real] = filtered_workspace_hashes(
                        real, exclude_sensitive=True, exclude_prefixes=prefixes
                    )
                    copy_workspace_tree(real, ecopy)
                    ws.extras.append((real, ecopy))
        except BaseException:
            ws.cleanup()
            raise
        return ws

    @classmethod
    def attach(
        cls,
        real: Path,
        copy: Path,
        *,
        base: dict[str, str],
        exclude_prefixes: Sequence[str] = (),
    ) -> IsolatedWorkspace:
        """Reattach an existing persisted copy (such as a resumed `/plan` sandbox)."""
        real_resolved = real.resolve()
        copy_resolved = _ensure_isolated(
            copy,
            [real_resolved],
            "Isolated workspace must be isolated from the project folder.",
        )
        return cls(
            root=copy_resolved,
            project=(real_resolved, copy_resolved),
            base={real_resolved: dict(base)},
            exclude_prefixes=tuple(exclude_prefixes),
            cleanup_paths=[copy_resolved],
        )

    def stale_folders(self) -> list[str]:
        """Labels of real folders that changed anywhere since the copy was created."""
        stale: list[str] = []
        for idx, (real, _copy) in enumerate(self.pairs):
            now = filtered_workspace_hashes(
                real, exclude_sensitive=True, exclude_prefixes=self.exclude_prefixes
            )
            if now != self.base.get(real, {}):
                stale.append("project" if idx == 0 else str(real))
        return stale

    def changes(
        self,
        *,
        max_diff_chars: int = 12_000,
        against_base: bool = False,
    ) -> list[FolderChange]:
        """Compute per-folder changes, unified diffs, 3-way conflicts, and hash states."""
        out: list[FolderChange] = []
        for real, copy in self.pairs:
            if not copy.is_dir():
                continue
            now_real = filtered_workspace_hashes(
                real, exclude_sensitive=True, exclude_prefixes=self.exclude_prefixes
            )
            now_copy = filtered_workspace_hashes(
                copy, exclude_sensitive=True, exclude_prefixes=self.exclude_prefixes
            )
            before = self.base.get(real, {})

            if against_base:
                changed = sorted(
                    rel
                    for rel in set(before) | set(now_copy)
                    if before.get(rel) != now_copy.get(rel)
                )
                created = [r for r in changed if r not in before]
                deleted = [r for r in changed if r not in now_copy]
                modified = [r for r in changed if r in before and r in now_copy]
                diff_order = changed
            else:
                real_keys = set(now_real)
                copy_keys = set(now_copy)
                created = sorted(copy_keys - real_keys)
                deleted = sorted(real_keys - copy_keys)
                modified = sorted(k for k in (real_keys & copy_keys) if now_real[k] != now_copy[k])
                diff_order = [*modified, *created, *deleted]

            if not (created or modified or deleted):
                continue

            conflicts = [
                rel
                for rel in diff_order
                if now_real.get(rel) != before.get(rel) and now_real.get(rel) != now_copy.get(rel)
            ]
            diff_text = _unified_diff_text(real, copy, diff_order, max_diff_chars=max_diff_chars)
            state = {rel: (now_real.get(rel), now_copy.get(rel)) for rel in diff_order}
            out.append(
                FolderChange(
                    real=real,
                    copy=copy,
                    diff_text=diff_text,
                    created=created,
                    modified=modified,
                    deleted=deleted,
                    conflicts=conflicts,
                    state=state,
                )
            )
        return out

    def conflicts(self, changes: Sequence[FolderChange], *, three_way: bool = True) -> list[str]:
        """Files in `changes` that also changed in the real folder since the copy was made."""
        clashes: list[str] = []
        for change in changes:
            now_real = filtered_workspace_hashes(
                change.real, exclude_sensitive=True, exclude_prefixes=self.exclude_prefixes
            )
            now_copy = (
                filtered_workspace_hashes(
                    change.copy, exclude_sensitive=True, exclude_prefixes=self.exclude_prefixes
                )
                if three_way
                else {}
            )
            before = self.base.get(change.real, {})
            for rel in change.files:
                if now_real.get(rel) != before.get(rel) and (
                    not three_way or now_real.get(rel) != now_copy.get(rel)
                ):
                    clashes.append(str(change.real / rel))
        return clashes

    def combined_diff(
        self, changes: Sequence[FolderChange], *, headers: bool | None = None
    ) -> str:
        """One diff across all changed folders (`# <folder>` header per folder when multiple)."""
        use_headers = len(self.pairs) > 1 if headers is None else headers
        return combined_diff(changes, headers=use_headers)

    def apply(self, changes: Sequence[FolderChange], *, move_generated: bool = True) -> str:
        """Apply all changes atomically and optionally relocate generated dirs from the project."""
        for change in changes:
            apply_workspace_changes(
                change.copy,
                change.real,
                created=change.created,
                modified=change.modified,
                deleted=change.deleted,
            )
        if not move_generated:
            return ""
        moved, venvs = move_generated_dirs(self.project_copy, self.project_real)
        return generated_dirs_note(moved, venvs)

    def added_folders_note(self, *, one_diff: bool = False) -> str:
        """Prompt lines mapping each added folder to its copy ("" without added folders)."""
        if not self.extras:
            return ""
        lines = [f"- {real} is at {copy}" for real, copy in self.extras]
        diff_phrase = "one diff" if one_diff else "a diff"
        return (
            "ADDED FOLDERS: the user also added these folders. Work on them at these copies; "
            f"your changes come back to the user as {diff_phrase}.\n" + "\n".join(lines)
        )

    def cleanup(self) -> None:
        """Remove every isolated directory created for this workspace."""
        for path in self.cleanup_paths or [self.root]:
            _remove_path(path)


def combined_diff(changes: Sequence[FolderChange], *, headers: bool) -> str:
    """One diff for several folders (`# <folder>` above each when `headers`)."""
    if not headers:
        return "\n".join(c.diff_text for c in changes)
    return "\n".join(f"# {c.real}\n{c.diff_text}" for c in changes)


def added_folders_note(copies: IsolatedWorkspace) -> str:
    """Prompt lines that map each added folder to its copy ("" without added folders)."""
    return copies.added_folders_note()


__all__ = [
    "FolderChange",
    "IsolatedWorkspace",
    "LINKED_ENV_DIRS",
    "MOVABLE_GENERATED_DIRS",
    "UNMOVABLE_GENERATED_DIRS",
    "added_folders_note",
    "apply_workspace_changes",
    "combined_diff",
    "compute_workspace_diff",
    "copy_workspace_tree",
    "filtered_workspace_hashes",
    "generated_dirs_note",
    "move_generated_dirs",
    "workspace_hashes",
]
