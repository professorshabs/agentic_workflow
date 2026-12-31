"""`ACPAdapter`: host any Agent Client Protocol agent as an Atlas harness (ADR 0002 C1).

Works with `agy acp`, Zed's `claude-agent-acp` and `codex-acp`, and `opencode acp`. The
agent runs as a child process in its own process group; Atlas is the ACP *client*:

- it answers `fs/read_text_file` only inside the working folder;
- it answers `fs/write_text_file` only for workspace tasks, and only inside `app_dir`
  (never offered to `agy`, which then edits natively inside the sandbox);
- it answers `session/request_permission` with "reject" for read-only roles;
- it advertises no terminal capability.

Read-only roles are also checked after the fact: file hashes before and after the turn
must match, or the call fails.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from atlas.engine.policy import is_protected_system_path, is_sensitive_relative_path
from atlas.engine.sandbox import (
    _SYSTEM_READ_SUBPATHS,
    SeatbeltConfig,
    _canonical,
    cleanup_sandbox_temp,
    wrap_argv_with_sandbox,
)
from atlas.schemas import WorkspaceBuildResult

from .acp_contracts import (
    ACP_PRESET_ENV_PREFIXES,
    ACP_PRESETS,
    ACPCapabilities,
    ACPProtocolError,
    encode_notification,
    encode_request,
    encode_response,
    initialize_params,
    negotiate,
    parse_line,
    permission_request_for_approval,
    permission_response,
    text_prompt,
    update_rate_limit,
    update_text,
    update_tool_event,
    update_usage,
)
from .approval_bridge import ApprovalHandler, ApprovalRequest
from .base import (
    AuthStatus,
    HarnessAdapter,
    HarnessError,
    HarnessInvocationResult,
    HarnessUnavailableError,
    capture_workspace_build_result,
    find_git_changes_outside_app,
    scoped_subprocess_env,
    snapshot_file_hashes,
    snapshot_git_status,
)
from .process_group import (
    IdleTimeoutError,
    default_pid_registry_path,
    forget_pid,
    spawn_in_group,
    stop_group,
)

logger = logging.getLogger("atlas.harnesses.acp")

_API_KEY_NAMES = {
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTIGRAVITY_API_KEY", "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
}


def _inside(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


_PRESET_AUTH_FILES: dict[str, tuple[str, ...]] = {
    # These are the credential files the CLIs consume directly. Keep the containing
    # settings/history directories denied; a preset gets no general read access to them.
    "claude": (".credentials.json",),
    "codex": ("auth.json",),
    "agy": (
        "credentials.db",
        "application_default_credentials.json",
        "active_config",
        "configurations/config_default",
    ),
}

_SNAPSHOT_MAX_FILES = 200
_SNAPSHOT_MAX_TOTAL_BYTES = 20 * 1024 * 1024
_SNAPSHOT_MAX_DISK_BYTES = 256 * 1024 * 1024


@dataclass
class _ReadOnlySnapshot:
    saved_bytes: dict[str, bytes] = field(default_factory=dict)
    backup_files: dict[str, Path] = field(default_factory=dict)
    clean_git_files: set[str] = field(default_factory=set)
    entries: dict[str, tuple[str, int, int, str | None, int]] = field(default_factory=dict)
    entries_complete: bool = True
    include_ignored: bool = False
    git_root: Path | None = None
    work_git_prefix: PurePosixPath | None = None
    complete: bool = True


def _snapshot_readonly_entries(
    work: Path,
) -> tuple[dict[str, tuple[str, int, int, str | None, int]], bool]:
    """Record dirs, symlinks and file metadata omitted by the content-hash walker.

    External symlinks, hard links and special files make an unsandboxed rollback incomplete:
    writes through them can affect data that is not represented by workspace-relative files.
    """
    root = work.resolve()
    entries: dict[str, tuple[str, int, int, str | None, int]] = {}
    complete = True

    def onerror(_exc: OSError) -> None:
        nonlocal complete
        complete = False

    try:
        root_stat = root.lstat()
        if not stat.S_ISDIR(root_stat.st_mode):
            return {}, False
        entries["."] = (
            "dir", stat.S_IMODE(root_stat.st_mode), root_stat.st_mtime_ns, None, 0
        )
    except OSError:
        return {}, False

    for dir_name, dirnames, filenames in os.walk(
        root, topdown=True, followlinks=False, onerror=onerror
    ):
        parent = Path(dir_name)
        for name in [*dirnames, *filenames]:
            path = parent / name
            rel = path.relative_to(root).as_posix()
            try:
                info = path.lstat()
                mode = stat.S_IMODE(info.st_mode)
                if stat.S_ISLNK(info.st_mode):
                    target = os.readlink(path)
                    entries[rel] = ("symlink", mode, info.st_mtime_ns, target, 0)
                    if not _inside(root, path.resolve(strict=False)):
                        complete = False
                    if name in dirnames:
                        dirnames.remove(name)
                elif stat.S_ISDIR(info.st_mode):
                    entries[rel] = ("dir", mode, info.st_mtime_ns, None, 0)
                elif stat.S_ISREG(info.st_mode):
                    entries[rel] = ("file", mode, info.st_mtime_ns, None, info.st_nlink)
                    if info.st_nlink > 1:
                        complete = False
                else:
                    entries[rel] = ("special", mode, info.st_mtime_ns, None, 0)
                    complete = False
            except OSError:
                complete = False
    return entries, complete


def _command_read_allowances(
    command: list[str], *, env: dict[str, str], home: Path, cwd: Path
) -> tuple[list[Path], list[Path]]:
    """Derive minimal read-only allowances for an ACP executable and its script arguments."""
    if not command:
        return [], []
    read_dirs: list[Path] = []
    read_files: list[Path] = []
    seen_dirs: set[Path] = set()
    seen_files: set[Path] = set()

    canon_home = _canonical(home)
    system_roots = {_canonical(Path(p)) for p in _SYSTEM_READ_SUBPATHS}
    temp_roots = {
        _canonical(Path("/tmp")),
        _canonical(Path("/var")),
        _canonical(Path(tempfile.gettempdir())),
    }
    denied_roots = {
        _canonical(canon_home / sub)
        for sub in SeatbeltConfig(workspace_root=cwd).denied_read_subpaths
    }
    generic_home_dirs = {
        _canonical(p)
        for p in (
            canon_home,
            canon_home / ".local",
            canon_home / ".local" / "share",
            canon_home / ".config",
            canon_home / ".cache",
            canon_home / "Documents",
            canon_home / "Desktop",
            canon_home / "Downloads",
            canon_home / "Library",
        )
    }

    def overlaps(path: Path, root: Path) -> bool:
        """Whether either path is the other or lies below it."""
        return path == root or path in root.parents or root in path.parents

    def add_dir(p: Path) -> None:
        cp = _canonical(p)
        if cp in seen_dirs or not cp.is_dir():
            return
        if (
            cp in canon_home.parents
            or cp in generic_home_dirs
            or any(overlaps(cp, root) for root in temp_roots)
            or any(overlaps(cp, root) for root in system_roots)
            or any(overlaps(cp, root) for root in denied_roots)
        ):
            return
        seen_dirs.add(cp)
        read_dirs.append(cp)

    def add_file(p: Path) -> None:
        cp = _canonical(p)
        if cp in seen_files:
            return
        seen_files.add(cp)
        read_files.append(cp)

    def allow_verified_runtime_prefix(prefix: Path) -> bool:
        cp = _canonical(prefix)
        if (
            cp in canon_home.parents
            or cp in generic_home_dirs
            or any(overlaps(cp, root) for root in temp_roots)
            or any(overlaps(cp, root) for root in system_roots)
            or any(overlaps(cp, root) for root in denied_roots)
        ):
            return False

        # 1. Python virtual environment (`pyvenv.cfg`)
        pyvenv_cfg = cp / "pyvenv.cfg"
        try:
            if pyvenv_cfg.is_file():
                for sub in ("bin", "lib", "lib64"):
                    add_dir(cp / sub)
                add_file(pyvenv_cfg)
                return True
        except OSError:
            return False

        # 2. Standalone Python runtime (uv, pyenv, conda, mise)
        lib_dir = cp / "lib"
        try:
            if lib_dir.is_dir() and any(
                (py / "encodings" / "__init__.py").is_file()
                for py in lib_dir.glob("python*")
                if py.is_dir()
            ):
                add_dir(cp / "bin")
                add_dir(lib_dir)
                return True
        except OSError:
            return False

        # 3. Standalone Node runtime (nvm, fnm, volta, mise)
        nm_dir = cp / "lib" / "node_modules"
        try:
            if nm_dir.is_dir():
                add_dir(cp / "bin")
                add_dir(nm_dir)
                return True
        except OSError:
            return False

        return False

    exe = command[0]
    found = shutil.which(exe, path=env.get("PATH")) or shutil.which(exe) or exe
    raw_bin = Path(found).expanduser()
    if not raw_bin.is_absolute():
        raw_bin = cwd / raw_bin
    bin_candidates = [raw_bin.absolute(), _canonical(raw_bin)]
    for cand in bin_candidates:
        if cand.parent.name in {"bin", "Scripts"}:
            if not allow_verified_runtime_prefix(cand.parent.parent) and cand.is_file():
                add_file(cand)
        elif cand.is_file():
            add_file(cand)

    for arg in command[1:]:
        if not arg or arg.startswith("-"):
            continue
        candidate = Path(arg).expanduser()
        if not candidate.is_absolute():
            candidate = cwd / candidate
        try:
            if candidate.is_file():
                add_file(candidate)
        except OSError:
            continue

    return read_dirs, read_files


def _preset_auth_files(preset_name: str, *, home: Path, env: dict[str, str]) -> list[Path]:
    """Return existing credential files only; never allow an entire login directory."""
    preset_root = {
        "claude": Path(env.get("CLAUDE_CONFIG_DIR") or home / ".claude"),
        "codex": Path(env.get("CODEX_HOME") or home / ".codex"),
        "agy": Path(env.get("CLOUDSDK_CONFIG") or home / ".config" / "gcloud"),
    }.get(preset_name)
    if preset_root is None:
        return []
    root = preset_root.expanduser()
    if not root.is_absolute():
        root = home / root
    files: list[Path] = []
    for relative in _PRESET_AUTH_FILES.get(preset_name, ()):
        candidate = root / relative
        try:
            if candidate.is_file():
                files.append(candidate.resolve())
        except OSError:
            continue
    return files


def _acp_sandbox_config(
    cwd: Path,
    *,
    allow_writes: bool,
    preset_name: str,
    allow_network: bool = False,
    command: list[str] | None = None,
    env: dict[str, str] | None = None,
    add_dirs: Sequence[Path] = (),
) -> SeatbeltConfig:
    if not isinstance(allow_network, bool):
        raise ValueError("ACP sandbox allow_network must be true or false")
    home = _canonical(Path.home())
    defaults = list(SeatbeltConfig(workspace_root=cwd).denied_read_subpaths)
    denied = defaults
    subprocess_env = env or {}
    read_dirs, read_files = _command_read_allowances(
        command or [], env=subprocess_env, home=home, cwd=cwd
    )
    write_dirs: list[Path] = []
    seen_reads = set(read_dirs)
    seen_writes: set[Path] = set()
    denied_roots = {_canonical(home / sub) for sub in defaults}
    system_roots = {_canonical(Path(p)) for p in _SYSTEM_READ_SUBPATHS}
    for extra in add_dirs:
        cp = _canonical(extra)
        if not cp.is_dir():
            continue
        if (
            cp == Path(cp.anchor)
            or cp == home
            or cp in home.parents
            or any(cp == r or r in cp.parents or cp in r.parents for r in denied_roots)
            or any(cp == r or r in cp.parents or cp in r.parents for r in system_roots)
        ):
            continue
        if cp not in seen_reads:
            seen_reads.add(cp)
            read_dirs.append(cp)
        if allow_writes and cp not in seen_writes:
            seen_writes.add(cp)
            write_dirs.append(cp)
    auth_files = _preset_auth_files(preset_name, home=home, env=subprocess_env)
    return SeatbeltConfig(
        workspace_root=cwd,
        extra_read_paths=read_dirs,
        extra_read_files=read_files,
        extra_write_paths=write_dirs,
        auth_read_files=auth_files,
        allow_workspace_write=allow_writes,
        allow_network=allow_network,
        restrict_reads=True,
        denied_read_subpaths=denied,
    )


def _identify_clean_git_files(work: Path) -> tuple[Path | None, PurePosixPath | None, set[str]]:
    """Return `(git_root, work_prefix, clean_work_rels)` for files matching HEAD."""
    resolved_work = work.resolve()
    try:
        top = subprocess.run(
            [
                "git", "--no-optional-locks", "-C", str(resolved_work),
                "rev-parse", "--show-toplevel",
            ],
            capture_output=True,
            timeout=5,
            check=False,
        )
        if top.returncode != 0:
            return None, None, set()
        git_root = Path(top.stdout.decode("utf-8", errors="replace").strip()).resolve()
        head_check = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(git_root), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        if head_check.returncode != 0:
            return None, None, set()
        rel_work = resolved_work.relative_to(git_root)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None, set()

    work_prefix = PurePosixPath(rel_work.as_posix()) if rel_work.parts else PurePosixPath(".")
    work_arg = "." if work_prefix == PurePosixPath(".") else work_prefix.as_posix()
    prefix_str = work_prefix.as_posix()

    def to_work_rel(repo_rel: str) -> str | None:
        if work_prefix == PurePosixPath("."):
            return repo_rel
        if repo_rel.startswith(prefix_str + "/"):
            return repo_rel[len(prefix_str) + 1 :]
        return None

    try:
        ls_proc = subprocess.run(
            [
                "git", "--no-optional-locks", "-C", str(git_root),
                "ls-tree", "-r", "--name-only", "-z", "HEAD", "--", work_arg,
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        diff_proc = subprocess.run(
            [
                "git", "--no-optional-locks", "-C", str(git_root),
                "diff", "--name-only", "-z", "HEAD", "--", work_arg,
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        status_proc = subprocess.run(
            [
                "git", "--no-optional-locks", "-C", str(git_root),
                "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", work_arg,
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None, set()

    if ls_proc.returncode != 0 or diff_proc.returncode != 0 or status_proc.returncode != 0:
        return None, None, set()

    tracked_rels: set[str] = set()
    for item in ls_proc.stdout.split(b"\0"):
        if not item:
            continue
        rel = to_work_rel(item.decode("utf-8", errors="replace"))
        if rel is not None:
            tracked_rels.add(rel)

    dirty_rels: set[str] = set()
    for item in diff_proc.stdout.split(b"\0"):
        if not item:
            continue
        rel = to_work_rel(item.decode("utf-8", errors="replace"))
        if rel is not None:
            dirty_rels.add(rel)

    entries = status_proc.stdout.split(b"\0")
    idx = 0
    while idx < len(entries):
        raw_entry = entries[idx]
        idx += 1
        if len(raw_entry) < 4:
            continue
        xy = raw_entry[:2].decode("ascii", errors="replace")
        p1 = raw_entry[3:].decode("utf-8", errors="replace")
        rel1 = to_work_rel(p1)
        if rel1 is not None:
            dirty_rels.add(rel1)
        if "R" in xy or "C" in xy:
            if idx < len(entries) and entries[idx]:
                rel2 = to_work_rel(entries[idx].decode("utf-8", errors="replace"))
                if rel2 is not None:
                    dirty_rels.add(rel2)
            idx += 1

    return git_root, work_prefix, tracked_rels - dirty_rels


def _capture_readonly_snapshot(
    work: Path,
    hashes: dict[str, str],
    *,
    backup_dir: Path | None = None,
    max_files: int | None = None,
    max_total_bytes: int | None = None,
    max_disk_bytes: int | None = None,
    entries: dict[str, tuple[str, int, int, str | None, int]] | None = None,
    entries_complete: bool = True,
    include_ignored: bool = False,
) -> _ReadOnlySnapshot:
    """Capture pre-turn state so read-only calls can roll back without clobbering dirty edits."""
    file_cap = _SNAPSHOT_MAX_FILES if max_files is None else max_files
    mem_cap = _SNAPSHOT_MAX_TOTAL_BYTES if max_total_bytes is None else max_total_bytes
    disk_cap = _SNAPSHOT_MAX_DISK_BYTES if max_disk_bytes is None else max_disk_bytes

    if len(hashes) <= file_cap:
        captured: dict[str, bytes] = {}
        total = 0
        mem_ok = True
        for rel in hashes:
            path = work / rel
            try:
                if not path.is_file():
                    continue
                size = path.stat().st_size
                if total + size > mem_cap:
                    mem_ok = False
                    break
                data = path.read_bytes()
            except OSError:
                mem_ok = False
                break
            captured[rel] = data
            total += len(data)
        if mem_ok:
            return _ReadOnlySnapshot(
                saved_bytes=captured,
                entries=dict(entries or {}),
                entries_complete=entries_complete,
                include_ignored=include_ignored,
                complete=entries_complete,
            )

    git_root, work_prefix, clean_git_files = _identify_clean_git_files(work)
    snap = _ReadOnlySnapshot(
        clean_git_files=clean_git_files,
        entries=dict(entries or {}),
        entries_complete=entries_complete,
        include_ignored=include_ignored,
        git_root=git_root,
        work_git_prefix=work_prefix,
        complete=entries_complete,
    )
    mem_total = 0
    disk_total = 0
    for rel in hashes:
        is_link_alias = (entries or {}).get(rel, ("", 0, 0, None, 0))[0] == "symlink"
        if rel in clean_git_files and not is_link_alias:
            continue
        path = work / rel
        try:
            if not path.is_file():
                continue
            size = path.stat().st_size
            if mem_total + size <= mem_cap:
                snap.saved_bytes[rel] = path.read_bytes()
                mem_total += size
            elif backup_dir is not None and disk_total + size <= disk_cap:
                dest = (backup_dir / rel).resolve()
                if not _inside(backup_dir.resolve(), dest):
                    snap.complete = False
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
                snap.backup_files[rel] = dest
                disk_total += size
            else:
                snap.complete = False
        except OSError:
            snap.complete = False
    return snap


def _rollback_workspace(
    work: Path,
    before_hashes: dict[str, str],
    after_hashes: dict[str, str],
    snapshot: _ReadOnlySnapshot,
    after_entries: dict[str, tuple[str, int, int, str | None, int]] | None = None,
    *,
    after_complete: bool = True,
) -> list[str]:
    """Undo file and metadata changes made during an aborted read-only call."""
    resolved_work = work.resolve()
    failures: list[str] = []
    before_entries = snapshot.entries
    current_entries = after_entries or {}

    def target_for(rel: str) -> Path | None:
        posix = PurePosixPath(rel)
        if posix.is_absolute() or ".." in posix.parts:
            return None
        if rel in ("", "."):
            return resolved_work
        target = resolved_work.joinpath(*posix.parts)
        try:
            parent = target.parent.resolve()
        except OSError:
            return None
        if parent != resolved_work and resolved_work not in parent.parents:
            return None
        return target

    def remove_entry(rel: str) -> None:
        target = target_for(rel)
        if target is None:
            failures.append(f"{rel} (outside workspace)")
            return
        try:
            info = target.lstat()
            if stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode):
                target.rmdir()
            else:
                target.unlink()
        except FileNotFoundError:
            return
        except OSError as exc:
            failures.append(f"{rel} ({exc})")

    # A chmod-to-000 operation can otherwise prevent rollback from removing or restoring
    # children. Temporarily make changed directories owner-accessible; exact mode is restored
    # in the final metadata pass.
    for rel, prior in before_entries.items():
        if prior[0] != "dir" or current_entries.get(rel) == prior:
            continue
        target = target_for(rel)
        if target is not None and target.is_dir() and not target.is_symlink():
            with contextlib.suppress(OSError):
                os.chmod(target, prior[1] | 0o700)

    additions = (
        set(current_entries) - set(before_entries)
        if before_entries
        else set(after_hashes) - set(before_hashes)
    )
    for rel in sorted(additions, key=lambda p: (p.count("/"), p), reverse=True):
        remove_entry(rel)

    # Recreate old directories and links before restoring regular file contents.
    for rel, prior in sorted(before_entries.items(), key=lambda item: item[0].count("/")):
        if current_entries.get(rel) == prior:
            continue
        kind, _mode, _mtime_ns, link_target, _nlink = prior
        target = target_for(rel)
        if target is None:
            failures.append(f"{rel} (outside workspace)")
            continue
        try:
            if kind == "dir":
                if target.is_symlink() or (target.exists() and not target.is_dir()):
                    remove_entry(rel)
                target.mkdir(parents=True, exist_ok=True)
            elif kind == "symlink":
                if target.is_symlink() or target.exists():
                    remove_entry(rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(link_target or "", target)
        except OSError as exc:
            failures.append(f"{rel} ({exc})")

    git_restore_rels: list[str] = []
    changed_hashes = {
        rel for rel, old_hash in before_hashes.items() if after_hashes.get(rel) != old_hash
    }
    for rel in sorted(changed_hashes):
        target = target_for(rel)
        if target is None:
            failures.append(f"{rel} (outside workspace)")
            continue
        prior_entry = before_entries.get(rel)
        was_symlink = prior_entry is not None and prior_entry[0] == "symlink"
        try:
            if was_symlink:
                if not target.is_symlink():
                    failures.append(f"{rel} (pre-call symlink was not restored)")
                    continue
            elif target.is_symlink():
                target.unlink()
            elif target.is_dir():
                target.rmdir()
        except OSError as exc:
            failures.append(f"{rel} ({exc})")
            continue
        if rel in snapshot.saved_bytes:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(snapshot.saved_bytes[rel])
            except OSError as exc:
                failures.append(f"{rel} ({exc})")
        elif rel in snapshot.backup_files:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(snapshot.backup_files[rel], target)
            except OSError as exc:
                failures.append(f"{rel} ({exc})")
        elif rel in snapshot.clean_git_files and snapshot.git_root is not None:
            git_restore_rels.append(rel)
        else:
            failures.append(f"{rel} (no pre-call snapshot)")

    if git_restore_rels and snapshot.git_root is not None:
        prefix = snapshot.work_git_prefix
        for rel in git_restore_rels:
            target = target_for(rel)
            if target is None:
                failures.append(f"{rel} (outside workspace)")
                continue
            repo_rel = (
                rel
                if prefix is None or prefix == PurePosixPath(".")
                else (prefix / rel).as_posix()
            )
            try:
                proc = subprocess.run(
                    [
                        "git", "--no-optional-locks", "-C", str(snapshot.git_root),
                        "show", f"HEAD:{repo_rel}",
                    ],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                if proc.returncode != 0:
                    stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
                    err = stderr_text or f"exit {proc.returncode}"
                    failures.append(f"{rel} (git show failed: {err})")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if was_symlink:
                    if target.is_symlink():
                        target.unlink()
                    os.symlink(os.fsdecode(proc.stdout), target)
                else:
                    target.write_bytes(proc.stdout)
            except (OSError, subprocess.SubprocessError) as exc:
                failures.append(f"{rel} (git show restore error: {exc})")

    # Restore modes and modification times after file and directory contents are back.
    metadata_order = sorted(
        before_entries.items(),
        key=lambda item: (item[1][0] == "dir", -item[0].count("/")),
    )
    for rel, prior in metadata_order:
        if current_entries.get(rel) == prior and rel not in changed_hashes:
            continue
        kind, mode, mtime_ns, _link_target, _nlink = prior
        target = target_for(rel)
        if target is None or not (target.exists() or target.is_symlink()):
            continue
        try:
            if kind == "symlink":
                if target.is_symlink():
                    atime_ns = target.lstat().st_atime_ns
                    os.utime(target, ns=(atime_ns, mtime_ns), follow_symlinks=False)
            elif not target.is_symlink():
                os.chmod(target, mode)
                atime_ns = target.stat().st_atime_ns
                os.utime(target, ns=(atime_ns, mtime_ns))
        except OSError as exc:
            failures.append(f"{rel} (metadata restore failed: {exc})")

    post_hashes = snapshot_file_hashes(
        resolved_work,
        skip_escaping_symlinks=True,
        include_ignored=snapshot.include_ignored,
    )
    if post_hashes != before_hashes:
        known_bad = {f.partition(" (")[0] for f in failures}
        for rel in sorted(set(before_hashes) | set(post_hashes)):
            if before_hashes.get(rel) != post_hashes.get(rel) and rel not in known_bad:
                failures.append(f"{rel} (post-rollback mismatch)")

    if before_entries:
        post_entries, post_complete = _snapshot_readonly_entries(resolved_work)
        known_bad = {f.partition(" (")[0] for f in failures}
        for rel in sorted(set(before_entries) | set(post_entries)):
            if before_entries.get(rel) != post_entries.get(rel) and rel not in known_bad:
                failures.append(f"{rel} (post-rollback metadata mismatch)")
        if snapshot.entries_complete and not post_complete:
            failures.append("workspace (post-rollback snapshot remains incomplete)")

    if snapshot.entries_complete and not after_complete:
        failures.append(
            "workspace (post-call snapshot found a hard link, external symlink, special file, "
            "or unreadable path; external effects cannot be verified)"
        )

    return failures


class ACPClient:
    """One ACP agent process and its JSON-RPC session."""

    def __init__(
        self,
        command: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        allow_writes: bool,
        sandbox: bool = True,
        allow_network: bool = False,
        preset_name: str = "",
        on_text: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        approver: ApprovalHandler | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        add_dirs: Sequence[Path] = (),
        in_folder: bool = False,
        spawn_fn: Callable[..., Awaitable[Any]] | None = None,
        terminate_fn: Callable[[Any], Awaitable[Any]] | None = None,
        wrap_sandbox_with_spawn_fn: bool = False,
    ) -> None:
        if not isinstance(allow_network, bool):
            raise ValueError("ACPClient allow_network must be true or false")
        self.command = command
        self.cwd = cwd
        self.env = env
        self.allow_writes = allow_writes
        self.sandbox = sandbox
        self.allow_network = allow_network
        self.preset_name = preset_name
        self.on_text = on_text
        self.on_event = on_event
        self.approver = approver
        self.mcp_servers: list[dict[str, Any]] = list(mcp_servers) if mcp_servers else []
        self.add_dirs: tuple[Path, ...] = tuple(Path(d).expanduser().resolve() for d in add_dirs)
        self.in_folder = in_folder
        self._spawn_fn = spawn_fn
        self._terminate_fn = terminate_fn
        self._wrap_sandbox_with_spawn_fn = wrap_sandbox_with_spawn_fn
        self.proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._reader: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._sandbox_temp_dir: Path | None = None
        self.sandboxed: bool = False
        self.stderr_tail = ""
        self.text_parts: list[str] = []
        self.writes: list[str] = []
        self.permission_requests = 0
        self.waiting_seconds = 0.0
        self._approval_started_at: float | None = None
        self._last_activity = time.monotonic()
        self.turn_usage: dict[str, Any] = {}
        self.last_session_id: str | None = None
        self.capabilities: ACPCapabilities | None = None
        self._write_lock = asyncio.Lock()
        self._approval_lock = asyncio.Lock()

    def paused_seconds(self) -> float:
        """Total time spent waiting on approvals, including a prompt currently open."""
        open_wait = (
            max(0.0, time.monotonic() - self._approval_started_at)
            if self._approval_started_at is not None
            else 0.0
        )
        return self.waiting_seconds + open_wait

    async def __aenter__(self) -> ACPClient:
        spawn_argv = list(self.command)
        spawn_env = dict(self.env)
        if self._spawn_fn is not None and not self._wrap_sandbox_with_spawn_fn:
            try:
                self.proc = await self._spawn_fn(spawn_argv, cwd=self.cwd, env=spawn_env)
            except OSError as exc:
                raise HarnessUnavailableError(
                    f"Could not start ACP agent {self.command}: {exc}"
                ) from exc
            self._last_activity = time.monotonic()
            self._reader = asyncio.create_task(self._read_loop())
            self._stderr_task = asyncio.create_task(self._drain_stderr())
            return self

        exe = self.command[0]
        if (
            shutil.which(exe, path=self.env.get("PATH")) is None
            and shutil.which(exe) is None
            and not Path(exe).is_file()
        ):
            raise HarnessUnavailableError(
                f"Could not start ACP agent {self.command}: `{exe}` not found."
            )
        if self.sandbox:
            if self.preset_name == "agy":
                # `agy acp` needs `~/.gemini/antigravity-cli` and macOS Keychain for its language
                # server + OAuth login, does not accept `--settings`, and macOS Seatbelt does not
                # nest with `agy acp --sandbox`. Native `--sandbox` covers terminal commands only
                # (not built-in file tools or network isolation), so fail closed when callers
                # require `allow_network=False` or read-only in-folder execution.
                if not self.allow_network:
                    raise HarnessUnavailableError(
                        "ACP preset 'agy' uses native `agy --sandbox`, which cannot enforce "
                        "allow_network=False. Pass allow_network=True (or sandbox=False)."
                    )
                if self.in_folder and not self.allow_writes:
                    raise HarnessUnavailableError(
                        "ACP preset 'agy' cannot run read-only directly in your folder "
                        "(`agy acp` does not accept `--settings` deny rules and cannot run "
                        "under outer Seatbelt). Use an `agy` CLI model "
                        "(`chat.agy_chat_transport: cli`) or switch out of read-only mode."
                    )
                if "--sandbox" not in spawn_argv:
                    spawn_argv.append("--sandbox")
                self.sandboxed = True
            else:
                cfg = _acp_sandbox_config(
                    self.cwd,
                    allow_writes=self.allow_writes,
                    preset_name=self.preset_name,
                    allow_network=self.allow_network,
                    command=self.command,
                    env=self.env,
                    add_dirs=self.add_dirs,
                )
                spawn_argv, spawn_env, temp_dir, sandboxed = wrap_argv_with_sandbox(
                    self.command, cfg=cfg, env=self.env
                )
                if not sandboxed:
                    cleanup_sandbox_temp(temp_dir)
                    raise HarnessUnavailableError(
                        f"ACP sandbox requested for {self.command[0]!r} (sandbox=True), "
                        "but Seatbelt is unavailable or refused the profile. "
                        "Pass sandbox=False to run unsandboxed."
                    )
                self._sandbox_temp_dir = temp_dir
                self.sandboxed = True
        registry = default_pid_registry_path()
        try:
            if self._spawn_fn is not None:
                self.proc = await self._spawn_fn(spawn_argv, cwd=self.cwd, env=spawn_env)
            else:
                self.proc = await spawn_in_group(
                    *spawn_argv,
                    cwd=self.cwd,
                    env=spawn_env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    limit=16 * 1024 * 1024,
                    registry_path=registry,
                )
        except OSError as exc:
            if self._sandbox_temp_dir is not None:
                cleanup_sandbox_temp(self._sandbox_temp_dir)
                self._sandbox_temp_dir = None
            raise HarnessUnavailableError(
                f"Could not start ACP agent {self.command}: {exc}"
            ) from exc
        self._last_activity = time.monotonic()
        self._reader = asyncio.create_task(self._read_loop())
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        try:
            proc = self.proc
            registry = default_pid_registry_path()
            if proc is not None and self._terminate_fn is not None:
                with contextlib.suppress(Exception):
                    if proc.stdin is not None:
                        proc.stdin.close()
                with contextlib.suppress(Exception):
                    await self._terminate_fn(proc)
            elif proc is not None and proc.returncode is None:
                with contextlib.suppress(Exception):
                    if proc.stdin is not None:
                        proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except TimeoutError:
                    await stop_group(
                        proc,
                        term_grace=3.0,
                        prefer_sigint=False,
                        registry_path=registry,
                    )
                else:
                    pid = getattr(proc, "pid", None)
                    if isinstance(pid, int):
                        forget_pid(registry, pid)
            elif proc is not None:
                pid = getattr(proc, "pid", None)
                if isinstance(pid, int):
                    forget_pid(registry, pid)
            for task in (self._reader, self._stderr_task):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(HarnessError("ACP agent exited before replying."))
            self._pending.clear()
        finally:
            if self._sandbox_temp_dir is not None:
                cleanup_sandbox_temp(self._sandbox_temp_dir)
                self._sandbox_temp_dir = None

    def _kill_group(self, sig: signal.Signals) -> None:
        proc = self.proc
        if proc is None or proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(proc.pid), sig)

    async def _send(self, payload: bytes) -> None:
        proc = self.proc
        if proc is None or proc.stdin is None:
            raise HarnessError("ACP agent is not running.")
        async with self._write_lock:
            proc.stdin.write(payload)
            await proc.stdin.drain()

    async def request(self, method: str, params: dict[str, Any], *, timeout: float) -> Any:
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self._send(encode_request(rid, method, params))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(rid, None)

    async def request_with_activity(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float,
        idle_timeout: float | None = None,
        poll_interval: float = 1.0,
    ) -> Any:
        """Send a request enforcing total and idle limits while excluding approval-card wait."""
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        started = time.monotonic()
        paused_start = self.paused_seconds()
        self._last_activity = started
        await self._send(encode_request(rid, method, params))
        try:
            while not fut.done():
                now = time.monotonic()
                active_elapsed = max(0.0, (now - started) - (self.paused_seconds() - paused_start))
                if active_elapsed >= timeout:
                    raise TimeoutError(f"ACP {method} exceeded total timeout ({timeout:.0f}s)")
                if idle_timeout is not None and self._approval_started_at is None:
                    idle_elapsed = max(0.0, now - self._last_activity)
                    if idle_elapsed >= idle_timeout:
                        raise IdleTimeoutError(
                            f"ACP {method} produced no output for {idle_timeout:.0f}s"
                        )
                    step = max(
                        0.01,
                        min(poll_interval, timeout - active_elapsed, idle_timeout - idle_elapsed),
                    )
                else:
                    step = max(0.01, min(poll_interval, timeout - active_elapsed))
                await asyncio.wait({fut}, timeout=step)
            return fut.result()
        finally:
            self._pending.pop(rid, None)

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        await self._send(encode_notification(method, params))

    async def _drain_stderr(self) -> None:
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        while True:
            chunk = await proc.stderr.read(4096)
            if not chunk:
                return
            self._last_activity = time.monotonic()
            self.stderr_tail = (self.stderr_tail + chunk.decode("utf-8", "replace"))[-4000:]

    async def _read_loop(self) -> None:
        proc = self.proc
        assert proc is not None and proc.stdout is not None
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            self._last_activity = time.monotonic()
            msg = parse_line(line)
            if msg is None:
                if line.strip():
                    logger.debug("ACP agent printed non-JSON to stdout: %r", line[:200])
                continue
            if "id" in msg and ("result" in msg or "error" in msg) and "method" not in msg:
                fut = self._pending.get(int(msg["id"])) if isinstance(msg["id"], int) else None
                if fut is not None and not fut.done():
                    if "error" in msg and msg["error"] is not None:
                        err = msg["error"] if isinstance(msg["error"], dict) else {}
                        fut.set_exception(
                            ACPProtocolError(
                                str(err.get("message") or "ACP error"),
                                code=err.get("code"),
                                data=err.get("data"),
                            )
                        )
                    else:
                        fut.set_result(msg.get("result"))
                continue
            method = str(msg.get("method") or "")
            params = msg.get("params") or {}
            if "id" in msg:
                asyncio.create_task(self._answer(msg["id"], method, params))
            elif method == "session/update":
                text = update_text(params)
                if text:
                    self.text_parts.append(text)
                    if self.on_text is not None:
                        self.on_text(text)
                usage = update_usage(params)
                if usage is not None:
                    self.turn_usage = dict(usage)
                rl = update_rate_limit(params, provider=self.preset_name or "acp")
                if rl is not None and self.on_event is not None:
                    self.on_event(rl)
                if self.on_event is not None:
                    ev = update_tool_event(params)
                    if ev is not None:
                        self.on_event(ev)
        for fut in self._pending.values():
            if not fut.done():
                tail = self.stderr_tail.strip()[-400:]
                fut.set_exception(HarnessError(f"ACP agent exited. {tail}".strip()))

    async def _answer(self, rid: Any, method: str, params: dict[str, Any]) -> None:
        try:
            result = await self._handle(method, params)
            await self._send(encode_response(rid, result=result))
        except ACPProtocolError as exc:
            await self._send(
                encode_response(rid, error={"code": exc.code or -32000, "message": str(exc)})
            )
        except Exception as exc:  # never let a handler bug kill the session
            await self._send(encode_response(rid, error={"code": -32603, "message": str(exc)}))

    async def _handle(self, method: str, params: dict[str, Any]) -> Any:
        self._last_activity = time.monotonic()
        if method == "session/request_permission":
            self.permission_requests += 1
            if self.approver is not None:
                tool_name, raw_input = permission_request_for_approval(params)
                req = ApprovalRequest(tool_name=tool_name, input=raw_input)
                async with self._approval_lock:
                    started = time.monotonic()
                    self._approval_started_at = started
                    try:
                        decision = await self.approver(req)
                        allowed = bool(decision.allow)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        allowed = False
                    finally:
                        self.waiting_seconds += max(0.0, time.monotonic() - started)
                        self._approval_started_at = None
                        self._last_activity = time.monotonic()
                return permission_response(params.get("options"), allow=allowed)
            return permission_response(params.get("options"), allow=self.allow_writes)
        if method == "fs/read_text_file":
            path = Path(str(params.get("path") or ""))
            if not path.is_absolute():
                path = self.cwd / path
            allowed_roots = (self.cwd, *self.add_dirs)
            matched_root: Path | None = None
            for root in allowed_roots:
                if _inside(root, path):
                    matched_root = root
                    break
            if matched_root is None or not path.is_file():
                raise ACPProtocolError(f"Read outside the workspace refused: {path}", code=-32001)
            if self.in_folder:
                if is_protected_system_path(path, workspace_root=self.cwd):
                    raise ACPProtocolError(f"Sensitive file read refused: {path}", code=-32001)
                try:
                    rel = path.resolve().relative_to(matched_root.resolve()).as_posix()
                except (ValueError, OSError):
                    rel = ""
                if rel and is_sensitive_relative_path(rel):
                    raise ACPProtocolError(f"Sensitive file read refused: {path}", code=-32001)
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            start = max(1, int(params.get("line") or 1)) - 1
            limit = params.get("limit")
            chunk = lines[start : start + int(limit)] if limit else lines[start:]
            return {"content": "".join(chunk)}
        if method == "fs/write_text_file":
            path = Path(str(params.get("path") or ""))
            if not path.is_absolute():
                path = self.cwd / path
            if not self.allow_writes:
                raise ACPProtocolError("This Atlas role is read-only.", code=-32001)
            if not _inside(self.cwd, path):
                raise ACPProtocolError(f"Write outside the workspace refused: {path}", code=-32001)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(params.get("content") or ""), encoding="utf-8")
            self.writes.append(str(path))
            return None
        raise ACPProtocolError(f"Method not supported by Atlas: {method}", code=-32601)

    async def initialize(self, *, timeout: float = 30.0) -> ACPCapabilities:
        result = await self.request(
            "initialize",
            initialize_params(allow_writes=self.allow_writes, preset=self.preset_name),
            timeout=timeout,
        )
        self.capabilities = negotiate(result, preset=self.preset_name)
        return self.capabilities

    async def prompt(
        self,
        text: str,
        *,
        model: str | None,
        timeout: float,
        session_id: str | None = None,
    ) -> str:
        active_sid = ""
        if session_id:
            try:
                resumed = await self.request(
                    "session/resume",
                    {
                        "sessionId": session_id,
                        "cwd": str(self.cwd),
                        "mcpServers": self.mcp_servers,
                    },
                    timeout=30.0,
                )
                active_sid = str((resumed or {}).get("sessionId") or session_id)
            except (ACPProtocolError, TimeoutError):
                active_sid = ""
        if not active_sid:
            session = await self.request(
                "session/new",
                {"cwd": str(self.cwd), "mcpServers": self.mcp_servers},
                timeout=60.0,
            )
            active_sid = str((session or {}).get("sessionId") or "")
        if not active_sid:
            raise HarnessError("ACP agent returned no sessionId.")
        self.last_session_id = active_sid
        if model:
            with contextlib.suppress(ACPProtocolError, TimeoutError):
                await self.request(
                    "session/set_model", {"sessionId": active_sid, "modelId": model}, timeout=10.0
                )
        try:
            await self.request(
                "session/prompt",
                {"sessionId": active_sid, "prompt": text_prompt(text)},
                timeout=timeout,
            )
        except (TimeoutError, asyncio.CancelledError):
            with contextlib.suppress(Exception):
                await self.notify("session/cancel", {"sessionId": active_sid})
            raise
        return "".join(self.text_parts)


def _acp_env(preset: str | None, auth: str | None) -> dict[str, str]:
    prefixes = ACP_PRESET_ENV_PREFIXES.get(preset or "", ())
    drop = set() if (auth or "").strip().lower() == "api" else set(_API_KEY_NAMES)
    return scoped_subprocess_env(prefixes, {"NO_COLOR", "XDG_CONFIG_HOME"}, drop_names=drop)


class ACPAdapter(HarnessAdapter):
    """Harness adapter over any ACP agent (stdio JSON-RPC)."""

    provider = "acp"

    def __init__(
        self,
        *,
        command: list[str],
        name: str = "acp",
        preset: str | None = None,
        env: dict[str, str] | None = None,
        allow_network: bool = False,
    ) -> None:
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(part, str) and part.strip() for part in command)
        ):
            raise ValueError("ACPAdapter command must be a non-empty list of strings")
        if not isinstance(allow_network, bool):
            raise ValueError("ACPAdapter allow_network must be true or false")
        self.command = list(command)
        self.name = name
        self.preset = preset
        self._env = env
        self.allow_network = allow_network
        self.last_session_id: str | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> ACPAdapter:
        cfg = cfg or {}
        preset = str(cfg["preset"]) if cfg.get("preset") else None
        command = cfg.get("command") or (ACP_PRESETS.get(preset) if preset else None)
        if not command:
            raise ValueError("acp backends need `command: [...]` or `preset: agy|claude|...`")
        allow_network = cfg.get("allow_network", False)
        if not isinstance(allow_network, bool):
            raise ValueError("acp.allow_network must be true or false")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(part, str) and part.strip() for part in command)
        ):
            raise ValueError("acp.command must be a non-empty list of strings")
        return cls(
            command=command,
            name=str(cfg.get("name") or preset or "acp"),
            preset=preset,
            allow_network=allow_network,
        )

    def _env_for(self, auth: str | None) -> dict[str, str]:
        return dict(self._env) if self._env is not None else _acp_env(self.preset, auth)

    async def _run(
        self,
        *,
        text: str,
        cwd: Path,
        model: str | None,
        timeout_seconds: float,
        auth: str | None,
        allow_writes: bool,
        sandbox: bool = True,
        on_text: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        approver: ApprovalHandler | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        session_id: str | None = None,
        after: Callable[[ACPClient], Awaitable[None]] | None = None,
    ) -> tuple[str, ACPClient, float]:
        started = time.monotonic()
        client = ACPClient(
            self.command,
            cwd=cwd,
            env=self._env_for(auth),
            allow_writes=allow_writes,
            sandbox=sandbox,
            allow_network=self.allow_network,
            preset_name=self.preset or "",
            on_text=on_text,
            on_event=on_event,
            approver=approver,
            mcp_servers=mcp_servers,
        )
        async with client:
            out = ""
            failure: BaseException | None = None
            try:
                await client.initialize(timeout=min(60.0, timeout_seconds))
                out = await client.prompt(
                    text, model=model, timeout=timeout_seconds, session_id=session_id
                )
                self.last_session_id = client.last_session_id or session_id
            except TimeoutError as exc:
                failure = HarnessError(
                    f"ACP agent {self.name} timed out after {timeout_seconds:.0f}s."
                )
                failure.__cause__ = exc
            except ACPProtocolError as exc:
                failure = HarnessError(f"ACP agent {self.name} error: {exc}")
                failure.__cause__ = exc
            except BaseException as exc:
                # Preserve cancellation and unexpected failures, but still close the child
                # and run the read-only guard before returning control to the caller.
                failure = exc

            try:
                await client.close()
            except BaseException as exc:
                if failure is None:
                    failure = exc
            if after is not None:
                try:
                    await after(client)
                except BaseException as guard_error:
                    if failure is not None:
                        raise HarnessError(
                            f"ACP call failed ({failure}); read-only guard also failed "
                            f"({guard_error})."
                        ) from failure
                    raise
            if failure is not None:
                raise failure
        return out, client, round((time.monotonic() - started) * 1000, 1)

    async def check_auth(
        self, auth: str | None = None, *, sandbox: bool = True
    ) -> AuthStatus:
        if shutil.which(self.command[0]) is None:
            return AuthStatus(
                provider=f"acp:{self.name}", available=False, authenticated=False,
                details=f"`{self.command[0]}` not found on PATH.",
                login_hint=f"Install it so `{' '.join(self.command)}` runs.",
            )
        try:
            with tempfile.TemporaryDirectory(prefix="atlas-acp-auth-") as tmp:
                client = ACPClient(
                    self.command,
                    cwd=Path(tmp).resolve(),
                    env=self._env_for(auth),
                    allow_writes=False,
                    sandbox=sandbox,
                    allow_network=self.allow_network,
                    preset_name=self.preset or "",
                )
                async with client:
                    caps = await client.initialize(timeout=30.0)
        except (HarnessError, TimeoutError, ACPProtocolError) as exc:
            return AuthStatus(
                provider=f"acp:{self.name}", available=True, authenticated=False,
                details=f"ACP initialize failed: {exc}",
            )
        return AuthStatus(
            provider=f"acp:{self.name}",
            available=True,
            authenticated=True,
            auth_mode="subscription" if (auth or "subscription") != "api" else "api_key",
            binary_path=shutil.which(self.command[0]),
            version=caps.agent_version,
            details=(
                f"ACP protocol {caps.protocol_version}"
                + (f"; auth methods: {', '.join(caps.auth_methods)}" if caps.auth_methods else "")
            ),
            auth_source=f"agent-managed ({' '.join(self.command)})",
        )

    async def run_structured(
        self,
        *,
        role: str,
        model: str,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float = 180.0,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        tools: list[str] | None = None,
        cwd: Path | None = None,
        effort: str | None = None,
        sandbox: bool = True,
    ) -> HarnessInvocationResult:
        del max_budget_usd, tools, effort
        schema_hint = (
            "\n\nReturn ONLY a JSON object matching this JSON Schema, with no prose:\n"
            + json.dumps(json_schema)
            if json_schema is not None
            else ""
        )
        text = (
            "SYSTEM INSTRUCTIONS:\nYou are in read-only mode: do not create, edit or delete "
            f"files or run commands.\n{system.strip()}\n\nUSER REQUEST:\n{user.strip()}"
            f"{schema_hint}"
        )
        with tempfile.TemporaryDirectory(prefix="atlas-acp-") as tmp, tempfile.TemporaryDirectory(
            prefix="atlas-acp-bak-"
        ) as bak_tmp:
            work = (cwd or Path(tmp)).resolve()
            outer_seatbelt = sandbox and self.preset != "agy"
            include_ignored = not outer_seatbelt
            before = snapshot_file_hashes(
                work,
                skip_escaping_symlinks=True,
                include_ignored=include_ignored,
            )
            before_entries, entries_complete = _snapshot_readonly_entries(work)
            snapshot = _capture_readonly_snapshot(
                work,
                before,
                backup_dir=Path(bak_tmp),
                entries=before_entries,
                entries_complete=entries_complete,
                include_ignored=include_ignored,
            )
            if not outer_seatbelt and not snapshot.complete:
                label = (
                    "read-only ACP call ({role}) without outer Seatbelt"
                    if sandbox
                    else "unsandboxed read-only ACP call ({role})"
                ).format(role=role)
                raise HarnessError(
                    f"Cannot safely run {label} in '{work}': workspace contains unsupported "
                    "paths, external links, unreadable entries, or exceeds rollback snapshot "
                    "limits."
                )

            async def guard(client: ACPClient) -> None:
                del client
                after_hashes = snapshot_file_hashes(
                    work,
                    skip_escaping_symlinks=True,
                    include_ignored=include_ignored,
                )
                after_entries, after_complete = _snapshot_readonly_entries(work)
                if (
                    after_hashes != before
                    or after_entries != before_entries
                    or (snapshot.entries_complete and not after_complete)
                ):
                    unrecovered = _rollback_workspace(
                        work,
                        before,
                        after_hashes,
                        snapshot,
                        after_entries,
                        after_complete=after_complete,
                    )
                    detail = (
                        "; rollback incomplete for: " + ", ".join(unrecovered)
                        if unrecovered
                        else ""
                    )
                    raise HarnessError(
                        f"ACP agent {self.name} changed files during a read-only call ({role})"
                        f"{detail}."
                    )

            out, _client, elapsed = await self._run(
                text=text, cwd=work, model=model, timeout_seconds=timeout_seconds,
                auth=auth, allow_writes=False, sandbox=sandbox, after=guard,
            )
        if not out.strip():
            raise HarnessError(f"ACP agent {self.name} returned no text for role '{role}'.")
        agent_ver = _client.capabilities.agent_version if _client.capabilities else None
        return HarnessInvocationResult(
            text=out.strip(),
            used_model=model,
            harness=f"acp:{self.name}",
            harness_version=agent_ver,
            auth_mode="api_key" if (auth or "") == "api" else "subscription",
            elapsed_ms=elapsed,
            exit_code=0,
            cost_source="subscription" if (auth or "") != "api" else "unavailable",
        )

    async def run_workspace_task(
        self,
        *,
        role: str,
        model: str,
        prompt_text: str,
        app_dir: Path,
        timeout_seconds: float = 600.0,
        sandbox: bool = True,
        skill_dirs: list[Path] | None = None,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        effort: str | None = None,
        approver: ApprovalHandler | None = None,
        on_text: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        session_id: str | None = None,
        select_model: bool = True,
    ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
        """`select_model=False` keeps the agent's own model (`model` is then only a label,
        such as the preset name of an `acp:<preset>` chat model)."""
        del skill_dirs, max_budget_usd, effort
        app_dir.mkdir(parents=True, exist_ok=True)
        root = app_dir.resolve()
        before = snapshot_file_hashes(root)
        before_git = snapshot_git_status(root)
        out, client, elapsed = await self._run(
            text=prompt_text,
            cwd=root,
            model=model if select_model else None,
            timeout_seconds=timeout_seconds,
            auth=auth,
            allow_writes=True,
            sandbox=sandbox,
            on_text=on_text,
            on_event=on_event,
            approver=approver,
            mcp_servers=mcp_servers,
            session_id=session_id,
        )
        escaped = find_git_changes_outside_app(root, before_git)
        if escaped:
            raise HarnessError(
                f"ACP agent {self.name} modified files outside '{app_dir}': "
                + ", ".join(escaped)
            )
        agent_ver = client.capabilities.agent_version if client.capabilities else None
        build = capture_workspace_build_result(
            root,
            before,
            summary=out.strip() or f"Workspace built by ACP agent {self.name}",
            harness=f"acp:{self.name}",
            harness_version=agent_ver,
            model=model,
            exit_code=0,
        )
        invocation = HarnessInvocationResult(
            text=out.strip() or build.summary,
            used_model=model,
            harness=f"acp:{self.name}",
            harness_version=agent_ver,
            auth_mode="api_key" if (auth or "") == "api" else "subscription",
            elapsed_ms=elapsed,
            exit_code=0,
            cost_source="subscription" if (auth or "") != "api" else "unavailable",
        )
        del role
        return build, invocation


__all__ = ["ACPAdapter", "ACPClient"]
