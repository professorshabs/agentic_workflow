"""Path-jailed local workspace file and shell primitives shared by DIY chat and local harness."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import posixpath
from pathlib import Path

from atlas.engine.edit import EditError, FileHistoryManager, atomic_write_text, resolve_unique_edit
from atlas.engine.sandbox import SeatbeltConfig, cleanup_sandbox_temp, wrap_command_with_sandbox
from atlas.verify import credential_free_env

logger = logging.getLogger("atlas.engine.workspace_tools")

MAX_READ_CHARS = 28_000
MAX_CMD_OUTPUT_CHARS = 8_000
MAX_LIST_ENTRIES = 200

_WORKSPACE_IGNORED_DIRS = frozenset(
    {
        ".agents",
        ".git",
        ".github",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)


def resolve_workspace_path(
    resolved_app_dir: Path,
    raw_path: str,
    *,
    allow_skill_symlink: bool = False,
    for_write: bool = False,
) -> tuple[Path, str]:
    """Validate `raw_path` stays in `resolved_app_dir`, returning `(resolved, rel_posix)`."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Path must be a non-empty string.")
    root = resolved_app_dir.resolve()
    cleaned = raw_path.strip()
    candidate = Path(cleaned)
    joined = candidate if candidate.is_absolute() else (root / candidate)
    logical = Path(os.path.normpath(str(joined)))
    try:
        rel_logical = logical.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path '{raw_path}' escapes workspace directory.") from exc

    rel_posix = "." if rel_logical == Path(".") else rel_logical.as_posix()
    if for_write:
        if rel_posix == ".":
            raise ValueError("Target path must name a file inside the workspace, not '.'")
        if rel_logical.parts and rel_logical.parts[0] == ".agents":
            raise ValueError("Modifying files inside '.agents/' is not permitted.")

    in_skills = len(rel_logical.parts) >= 2 and rel_logical.parts[:2] == (".agents", "skills")
    resolved = logical.resolve()
    if allow_skill_symlink and in_skills:
        return resolved, rel_posix

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path '{raw_path}' resolves outside workspace directory.") from exc
    return resolved, rel_posix


def list_files_in_workspace(resolved_app_dir: Path, raw_path: str = ".") -> str:
    """List files under `raw_path` inside `resolved_app_dir` with sizes in bytes."""
    target, rel_posix = resolve_workspace_path(
        resolved_app_dir, raw_path or ".", allow_skill_symlink=True
    )
    if not target.exists():
        return f"Directory not found: {rel_posix}"
    if target.is_file():
        return f"{rel_posix} ({target.stat().st_size} bytes)"

    include_agents = rel_posix == ".agents" or rel_posix.startswith(".agents/")
    rows: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _WORKSPACE_IGNORED_DIRS or (include_agents and d == ".agents")
        )
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            try:
                rel_entry = full.relative_to(target).as_posix()
                display = (
                    rel_entry
                    if rel_posix == "."
                    else posixpath.join(rel_posix.rstrip("/"), rel_entry)
                )
                size = full.stat().st_size
            except OSError:
                continue
            rows.append(f"{display} ({size} B)")
            if len(rows) >= MAX_LIST_ENTRIES:
                truncated = True
                break
        if truncated:
            break
    if not rows:
        return f"(no files in {rel_posix})"
    if truncated:
        rows.append(f"... (truncated after {MAX_LIST_ENTRIES} entries)")
    return "\n".join(rows)


def read_file_in_workspace(
    resolved_app_dir: Path,
    raw_path: str,
    *,
    start_line: int = 1,
    end_line: int = 500,
) -> str:
    """Read a line-numbered UTF-8 slice of a file inside `resolved_app_dir`."""
    target, rel_posix = resolve_workspace_path(
        resolved_app_dir, raw_path, allow_skill_symlink=True
    )
    if not target.is_file():
        return f"File not found: {rel_posix}"

    start = max(1, int(start_line or 1))
    end = max(start, int(end_line or (start + 499)))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    if total == 0:
        return f"{rel_posix} is empty (0 lines)."
    if start > total:
        return f"{rel_posix} has only {total} lines (requested start_line={start})."

    slice_end = min(end, total)
    selected = lines[start - 1 : slice_end]
    body = "\n".join(f"{idx}: {line}" for idx, line in enumerate(selected, start=start))
    if len(body) > MAX_READ_CHARS:
        body = body[:MAX_READ_CHARS].rstrip()
        last_shown = start + body.count("\n")
        body += (
            f"\n... [truncated at {MAX_READ_CHARS} chars; "
            f"read next range with start_line={last_shown + 1}]"
        )
    elif slice_end < total:
        body += f"\n... [lines {start}-{slice_end} of {total}; next start_line={slice_end + 1}]"
    return body


def _protected_error(rel_posix: str) -> str:
    logger.warning("[build] Blocked modification of read-only pre-seeded file: %s", rel_posix)
    return (
        f"Error: '{rel_posix}' is a pre-seeded read-only file and cannot be modified. "
        "Use read_file to inspect it and write the application files instead."
    )


def write_file_in_workspace(
    resolved_app_dir: Path,
    raw_path: str,
    content: str,
    *,
    protected_lower: set[str] | None = None,
    history: FileHistoryManager | None = None,
) -> str:
    """Write `content` atomically inside `resolved_app_dir`, recording undo history if provided."""
    if not isinstance(content, str):
        raise ValueError("'content' must be a string.")
    target, rel_posix = resolve_workspace_path(resolved_app_dir, raw_path, for_write=True)
    if protected_lower and rel_posix.lower() in protected_lower:
        return _protected_error(rel_posix)
    if history is not None and target.is_file():
        with contextlib.suppress(OSError):
            history.record(target, target.read_text(encoding="utf-8", errors="replace"))
    atomic_write_text(target, content)
    encoded_len = len(content.encode("utf-8"))
    line_count = len(content.splitlines())
    logger.info("[build] local write_file: %s (%d bytes)", rel_posix, encoded_len)
    return f"Wrote {rel_posix} ({encoded_len} bytes, {line_count} lines)."


def edit_file_in_workspace(
    resolved_app_dir: Path,
    raw_path: str,
    old_text: str,
    new_text: str,
    *,
    protected_lower: set[str] | None = None,
    history: FileHistoryManager | None = None,
) -> str:
    """Apply a unique-match (with fuzzy cascade) edit inside `resolved_app_dir`."""
    if not isinstance(old_text, str) or not old_text:
        raise ValueError("'old_text' must be a non-empty string.")
    if not isinstance(new_text, str):
        raise ValueError("'new_text' must be a string.")
    target, rel_posix = resolve_workspace_path(resolved_app_dir, raw_path, for_write=True)
    if protected_lower and rel_posix.lower() in protected_lower:
        return _protected_error(rel_posix)
    if not target.is_file():
        return f"Error: file not found: {rel_posix}"
    original = target.read_text(encoding="utf-8", errors="replace")
    try:
        resolution = resolve_unique_edit(original, old_text, new_text)
    except EditError as exc:
        return f"Error: {exc} (in {rel_posix}). Read the file to verify the exact text."
    updated = resolution.new_content
    if history is not None:
        with contextlib.suppress(OSError):
            history.record(target, original)
    atomic_write_text(target, updated)
    size = len(updated.encode("utf-8"))
    logger.info("[build] local edit_file: %s (%d bytes)", rel_posix, size)
    fuzzy = "" if resolution.stage.value == "exact" else f", matched {resolution.stage.value}"
    return f"Edited {rel_posix} ({size} bytes{fuzzy})."


async def run_command_in_workspace(
    resolved_app_dir: Path,
    command: str,
    *,
    timeout_seconds: int = 60,
    sandbox_cfg: SeatbeltConfig | None = None,
) -> str:
    """Run `command` in `resolved_app_dir` with a scrubbed environment (optional Seatbelt)."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("'command' must be a non-empty string.")
    timeout = float(min(max(int(timeout_seconds or 60), 5), 120))
    env = credential_free_env()
    argv = ["/bin/sh", "-c", command]
    temp_dir: Path | None = None
    if sandbox_cfg is not None:
        argv, env, temp_dir = wrap_command_with_sandbox(command, cfg=sandbox_cfg, env=env)
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(resolved_app_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            return f"Error: command timed out after {timeout:.0f}s."
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            raise
    finally:
        if temp_dir is not None:
            cleanup_sandbox_temp(temp_dir)
    out = stdout_b.decode("utf-8", errors="replace")
    err = stderr_b.decode("utf-8", errors="replace")
    combined = f"exit_code={proc.returncode}\n"
    if out:
        combined += f"stdout:\n{out}"
    if err:
        combined += f"\nstderr:\n{err}"
    if len(combined) > MAX_CMD_OUTPUT_CHARS:
        combined = combined[:MAX_CMD_OUTPUT_CHARS] + "\n... [output truncated]"
    return combined.strip()


__all__ = [
    "MAX_CMD_OUTPUT_CHARS",
    "MAX_LIST_ENTRIES",
    "MAX_READ_CHARS",
    "edit_file_in_workspace",
    "list_files_in_workspace",
    "read_file_in_workspace",
    "resolve_workspace_path",
    "run_command_in_workspace",
    "write_file_in_workspace",
]
