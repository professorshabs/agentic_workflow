"""Scratch-copy harness hand-off (`Sonnet` -> `Neon Medium`) with diff preview & approval."""

from __future__ import annotations

import contextlib
import difflib
import os
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import Field

from atlas.harnesses import (
    AntigravityCLIAdapter,
    ClaudeCodeAdapter,
    HarnessInvocationResult,
)
from atlas.harnesses.base import (
    _WORKSPACE_IGNORED_DIRS,
    _is_sensitive_snapshot_path,
    snapshot_file_hashes,
)
from atlas.schemas import StrictModel
from atlas.workspace_checkpoints import clone_file_fast

from .models import resolve_harness_model

DiffApprovalFn = Callable[[str, str], Awaitable[bool]]


class HandoffResult(StrictModel):
    """Result of executing a task in a scratch copy via a frontier harness."""

    applied: bool
    harness: str
    model: str
    diff_text: str
    summary: str
    created_files: list[str] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    usage: HarnessInvocationResult | None = None
    notices: list[str] = Field(default_factory=list)


def workspace_hashes(folder: Path) -> dict[str, str]:
    """File hashes of a chat workspace; links to data outside it are skipped, not fatal."""
    return snapshot_file_hashes(folder, skip_escaping_symlinks=True)


# Environments a copy may use to run tests (`.venv/bin/pytest`, `npm test`), linked rather
# than copied. They are ignored by the diff, so nothing in them is ever applied back.
LINKED_ENV_DIRS = (".venv", "venv", "node_modules")


def _copy_workspace_tree(src: Path, dst: Path, *, link_env_dirs: bool = False) -> None:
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
            and not _is_sensitive_snapshot_path(rel_dir / d)
        ]
        (dst / rel_dir).mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            sfile = Path(dirpath) / fname
            if (
                sfile.is_symlink()
                or not sfile.is_file()
                or fname in _WORKSPACE_IGNORED_DIRS
                or _is_sensitive_snapshot_path(rel_dir / fname)
            ):
                continue
            clone_file_fast(sfile, dst / rel_dir / fname)


# Folders install and build commands make. A harness turn's copy leaves them out of its
# diff, so they are moved into the user's folder after the diff is applied.
MOVABLE_GENERATED_DIRS = frozenset({"node_modules", "dist", "build"})
# Python virtual environments hard-code their own path, so a moved one doesn't work.
UNMOVABLE_GENERATED_DIRS = frozenset({".venv", "venv"})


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
                if dst.exists() or dst.is_symlink() or not dst.parent.is_dir():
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


def compute_workspace_diff(
    before_dir: Path, after_dir: Path, *, exclude_sensitive: bool = False
) -> tuple[str, list[str], list[str], list[str]]:
    """Compute unified diff + created/modified/deleted file lists between two folders."""
    before_hashes = workspace_hashes(before_dir)
    after_hashes = workspace_hashes(after_dir)
    if exclude_sensitive:
        before_hashes = {
            rel: digest for rel, digest in before_hashes.items()
            if not _is_sensitive_snapshot_path(Path(rel))
        }
        after_hashes = {
            rel: digest for rel, digest in after_hashes.items()
            if not _is_sensitive_snapshot_path(Path(rel))
        }
    before_keys = set(before_hashes)
    after_keys = set(after_hashes)
    created = sorted(after_keys - before_keys)
    deleted = sorted(before_keys - after_keys)
    modified = sorted(k for k in (before_keys & after_keys) if before_hashes[k] != after_hashes[k])

    diff_chunks: list[str] = []
    for rel in [*modified, *created, *deleted]:
        bfile = before_dir / rel
        afile = after_dir / rel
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
    if len(diff_text) > 12_000:
        diff_text = diff_text[:12_000] + "\n... [diff truncated]"
    return diff_text, created, modified, deleted


def apply_workspace_changes(
    src_scratch: Path,
    dest_workspace: Path,
    *,
    created: list[str],
    modified: list[str],
    deleted: list[str],
) -> None:
    root = dest_workspace.resolve()

    def destination_for(rel: str) -> Path:
        relative = Path(rel)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(p in (".", "..") for p in relative.parts)
        ):
            raise ValueError(f"Unsafe workspace change path: {rel}")
        if _is_sensitive_snapshot_path(relative):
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

    for rel in [*created, *modified]:
        src = src_scratch / rel
        if src.is_symlink():
            raise ValueError(f"Refusing to apply scratch symlink: {rel}")
        dst = destination_for(rel)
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


async def run_scratch_handoff(
    *,
    prompt_text: str,
    workspace: Path,
    handoff_order: list[str] | None = None,
    permission_mode: str = "ask",
    approval_cb: DiffApprovalFn | None = None,
    timeout_seconds: float = 420.0,
    claude_adapter: ClaudeCodeAdapter | None = None,
    agy_adapter: AntigravityCLIAdapter | None = None,
) -> HandoffResult:
    """Run Sonnet then Neon Medium in an isolated scratch copy and apply diff on approval."""
    if permission_mode == "read-only":
        raise PermissionError("Hand-off disabled in read-only permission mode.")

    resolved_ws = workspace.resolve()
    initial_workspace_hashes = workspace_hashes(resolved_ws)
    order = list(handoff_order or ["sonnet", "neon-medium"])
    claude = claude_adapter or ClaudeCodeAdapter()
    agy = agy_adapter or AntigravityCLIAdapter()

    tmp_parent = Path(tempfile.mkdtemp(prefix="atlas-handoff-"))
    scratch_root = tmp_parent / "ws"
    notices: list[str] = []

    try:
        _copy_workspace_tree(resolved_ws, scratch_root)
        target_scratch = scratch_root

        if workspace_hashes(resolved_ws) != initial_workspace_hashes:
            raise RuntimeError(
                "Workspace changed while preparing the hand-off; retry against the latest files."
            )

        invocation: HarnessInvocationResult | None = None
        summary = ""
        used_harness = ""
        used_model = ""
        last_exc: Exception | None = None

        for target in order:
            spec = resolve_harness_model(target)
            if spec is None:
                continue
            provider, model_id, _ = spec
            try:
                if provider == "claude_code":
                    build_res, inv = await claude.run_workspace_task(
                        role="builder",
                        model=model_id,
                        prompt_text=prompt_text,
                        app_dir=target_scratch,
                        timeout_seconds=timeout_seconds,
                        sandbox=True,
                        auth="subscription",
                        max_budget_usd=3.00,
                    )
                else:
                    build_res, inv = await agy.run_workspace_task(
                        role="builder",
                        model=model_id,
                        prompt_text=prompt_text,
                        app_dir=target_scratch,
                        timeout_seconds=timeout_seconds,
                        sandbox=True,
                    )
                invocation = inv
                summary = build_res.summary
                used_harness = inv.harness
                used_model = inv.used_model
                break
            except Exception as exc:
                last_exc = exc
                notices.append(f"Hand-off target '{target}' failed: {exc}")

        if invocation is None:
            raise RuntimeError(
                "All hand-off harnesses failed"
                + (f" ({last_exc})" if last_exc is not None else "")
            )

        if workspace_hashes(resolved_ws) != initial_workspace_hashes:
            message = (
                "Workspace changed during the hand-off; no changes were applied. "
                "Retry the task."
            )
            notices.append(message)
            return HandoffResult(
                applied=False,
                harness=used_harness,
                model=used_model,
                diff_text="",
                summary=f"{summary}\n\n{message}",
                usage=invocation,
                notices=notices,
            )

        diff_text, created, modified, deleted = compute_workspace_diff(
            resolved_ws, target_scratch, exclude_sensitive=True
        )
        changed = bool(created or modified or deleted)
        applied = False
        if changed:
            if permission_mode == "auto-edit":
                approved = True
            elif approval_cb is not None:
                approved = await approval_cb(
                    f"Apply {used_harness}/{used_model} hand-off diff?", diff_text
                )
            else:
                approved = False
            if not approved:
                notices.append("The hand-off diff was declined; the workspace was left unchanged.")
            elif workspace_hashes(resolved_ws) != initial_workspace_hashes:
                notices.append(
                    "Workspace changed while awaiting approval; the hand-off diff was not applied."
                )
            else:
                apply_workspace_changes(
                    target_scratch,
                    resolved_ws,
                    created=created,
                    modified=modified,
                    deleted=deleted,
                )
                applied = True

        if changed and not applied:
            summary = (
                f"{summary}\n\nChanges were not applied. "
                "The workspace still has its original files."
            )

        return HandoffResult(
            applied=applied,
            harness=used_harness,
            model=used_model,
            diff_text=diff_text,
            summary=summary,
            created_files=created,
            modified_files=modified,
            deleted_files=deleted,
            usage=invocation,
            notices=notices,
        )
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)


_UNUSED_ANY = Any


@dataclass
class FolderChange:
    """What a harness changed in its copy of one folder."""

    real: Path
    copy: Path
    diff_text: str
    created: list[str]
    modified: list[str]
    deleted: list[str]

    @property
    def files(self) -> list[str]:
        return [*self.modified, *self.created, *self.deleted]


@dataclass
class FolderCopies:
    """Copies of the project (and `/add-dir` folders) for one harness run, with the file
    hashes of the real folders when they were copied, so changes can be checked per file."""

    root: Path
    project: tuple[Path, Path]
    extras: list[tuple[Path, Path]] = field(default_factory=list)
    base: dict[Path, dict[str, str]] = field(default_factory=dict)

    @property
    def pairs(self) -> list[tuple[Path, Path]]:
        return [self.project, *self.extras]

    @property
    def add_dirs(self) -> list[Path]:
        return [copy for _real, copy in self.extras]

    def changes(self) -> list[FolderChange]:
        out: list[FolderChange] = []
        for real, copy in self.pairs:
            diff, created, modified, deleted = compute_workspace_diff(
                real, copy, exclude_sensitive=True
            )
            if created or modified or deleted:
                out.append(FolderChange(real, copy, diff, created, modified, deleted))
        return out

    def conflicts(self, changes: list[FolderChange]) -> list[str]:
        """Files these changes touch that changed in the real folder since the copy."""
        clashes: list[str] = []
        for change in changes:
            now = workspace_hashes(change.real)
            before = self.base.get(change.real, {})
            for rel in change.files:
                if now.get(rel) != before.get(rel):
                    clashes.append(str(change.real / rel))
        return clashes

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def copy_folders(project: Path, extras: list[Path] | tuple[Path, ...] = ()) -> FolderCopies:
    """Copy `project` (with its `.venv` / `node_modules` linked) and `extras` to a new private
    temp folder."""
    root = Path(tempfile.mkdtemp(prefix="atlas-copy-"))
    real_project = project.resolve()
    project_copy = root / "ws"
    copies = FolderCopies(root=root, project=(real_project, project_copy))
    try:
        project_copy.mkdir(mode=0o700)
        copies.base[real_project] = workspace_hashes(real_project)
        _copy_workspace_tree(real_project, project_copy, link_env_dirs=True)
        for idx, extra in enumerate(extras):
            real = Path(extra).expanduser().resolve()
            copy = root / f"dir{idx}-{real.name or 'root'}"
            copy.mkdir(mode=0o700)
            copies.base[real] = workspace_hashes(real)
            _copy_workspace_tree(real, copy)
            copies.extras.append((real, copy))
    except BaseException:
        copies.cleanup()
        raise
    return copies


def combined_diff(changes: list[FolderChange], *, headers: bool) -> str:
    """One diff for several folders (`# <folder>` above each when `headers`)."""
    if not headers:
        return "\n".join(c.diff_text for c in changes)
    return "\n".join(f"# {c.real}\n{c.diff_text}" for c in changes)


def added_folders_note(copies: FolderCopies) -> str:
    """Prompt lines that map each added folder to its copy ("" without added folders)."""
    if not copies.extras:
        return ""
    lines = [f"- {real} is at {copy}" for real, copy in copies.extras]
    return (
        "ADDED FOLDERS: the user also added these folders. Work on them at these copies; "
        "your changes come back to the user as a diff.\n" + "\n".join(lines)
    )
