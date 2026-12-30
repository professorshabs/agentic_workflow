"""Workspace APFS cloning, hash-manifest caching, temp-index git checkpoints, and worktrees."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from atlas.harnesses.base import (
    _WORKSPACE_IGNORED_DIRS,
    _is_sensitive_snapshot_path,
    snapshot_file_hashes,
)

_LIBSYSTEM_CLONEFILE: Any = None
if sys.platform == "darwin":
    with contextlib.suppress(Exception):
        _libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _fn = getattr(_libc, "clonefile", None)
        if _fn is not None:
            _fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
            _fn.restype = ctypes.c_int
            _LIBSYSTEM_CLONEFILE = _fn


def clone_file_fast(src: Path, dst: Path) -> None:
    """Clone `src` -> `dst` via macOS APFS `clonefile(2)` when possible, else `shutil.copy2`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _LIBSYSTEM_CLONEFILE is not None:
        if dst.exists() or dst.is_symlink():
            with contextlib.suppress(OSError):
                dst.unlink()
        try:
            rc = int(
                _LIBSYSTEM_CLONEFILE(
                    os.fsencode(src),
                    os.fsencode(dst),
                    0,
                )
            )
            if rc == 0:
                with contextlib.suppress(OSError):
                    shutil.copystat(src, dst)
                return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


class WorkspaceHashManifest:
    """In-memory `(size, mtime_ns, sha256)` cache to avoid re-hashing unchanged workspace files."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[int, int, str]] = {}

    def snapshot(self, root: Path, *, exclude_sensitive: bool = False) -> dict[str, str]:
        base = root.resolve()
        hashes: dict[str, str] = {}
        seen: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(base):
            rel_dir = Path(dirpath).relative_to(base)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in _WORKSPACE_IGNORED_DIRS
                and not (Path(dirpath) / d).is_symlink()
                and (not exclude_sensitive or not _is_sensitive_snapshot_path(rel_dir / d))
            )
            for fname in sorted(filenames):
                if fname in _WORKSPACE_IGNORED_DIRS:
                    continue
                rel_path = rel_dir / fname if rel_dir != Path(".") else Path(fname)
                if exclude_sensitive and _is_sensitive_snapshot_path(rel_path):
                    continue
                fpath = Path(dirpath) / fname
                try:
                    if fpath.is_symlink():
                        resolved = fpath.resolve()
                        if base not in resolved.parents and resolved != base:
                            continue
                    if not fpath.is_file():
                        continue
                    st = fpath.stat()
                except OSError:
                    continue
                rel = rel_path.as_posix()
                seen.add(rel)
                cached = self._entries.get(rel)
                if cached is not None and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
                    hashes[rel] = cached[2]
                else:
                    try:
                        digest = _sha256_file(fpath)
                    except OSError:
                        continue
                    self._entries[rel] = (st.st_size, st.st_mtime_ns, digest)
                    hashes[rel] = digest
        for stale in set(self._entries) - seen:
            self._entries.pop(stale, None)
        return hashes


@dataclass(frozen=True)
class CheckpointRecord:
    """One saved workspace checkpoint snapshot (Git temp-index tree + commit)."""

    turn_index: int
    ref: str
    commit: str
    created_at: str
    label: str = ""
    storage: Literal["shadow", "legacy_repo"] = "shadow"


def _iter_checkpoint_relpaths(workspace: Path) -> list[str]:
    base = workspace.resolve()
    rels: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = Path(dirpath).relative_to(base)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _WORKSPACE_IGNORED_DIRS
            and not (Path(dirpath) / d).is_symlink()
            and not _is_sensitive_snapshot_path(rel_dir / d)
        )
        for fname in sorted(filenames):
            if fname in _WORKSPACE_IGNORED_DIRS:
                continue
            rel_path = rel_dir / fname if rel_dir != Path(".") else Path(fname)
            if _is_sensitive_snapshot_path(rel_path):
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            rels.append(rel_path.as_posix())
    return rels


def _run_git(
    args: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        input=input_bytes,
        capture_output=True,
        check=False,
        timeout=30.0,
    )


def _git_author_env(base_env: dict[str, str]) -> dict[str, str]:
    return {
        **base_env,
        "GIT_AUTHOR_NAME": base_env.get("GIT_AUTHOR_NAME", "Atlas"),
        "GIT_AUTHOR_EMAIL": base_env.get("GIT_AUTHOR_EMAIL", "atlas@local"),
        "GIT_COMMITTER_NAME": base_env.get("GIT_COMMITTER_NAME", "Atlas"),
        "GIT_COMMITTER_EMAIL": base_env.get("GIT_COMMITTER_EMAIL", "atlas@local"),
    }


_AMBIENT_GIT_ENV_KEYS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_COMMON_DIR",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _clean_git_env(
    *,
    git_dir: Path | None = None,
    work_tree: Path | None = None,
    index_file: Path | None = None,
) -> dict[str, str]:
    """Return a copy of `os.environ` with ambient `GIT_*` overrides scrubbed."""
    env = {k: v for k, v in os.environ.items() if k not in _AMBIENT_GIT_ENV_KEYS}
    if git_dir is not None:
        env["GIT_DIR"] = str(git_dir)
    if work_tree is not None:
        env["GIT_WORK_TREE"] = str(work_tree)
    if index_file is not None:
        env["GIT_INDEX_FILE"] = str(index_file)
    return env


def _ensure_dir_0700(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)


def _atomic_write_json_0600(path: Path, payload: Any) -> None:
    _ensure_dir_0700(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
        with contextlib.suppress(OSError):
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _snapshot_commit(
    *,
    workspace: Path,
    git_dir: Path,
    ref_name: str,
    message: str,
    parent_commit: str | None = None,
) -> str | None:
    if shutil.which("git") is None:
        return None
    rels = _iter_checkpoint_relpaths(workspace)
    with tempfile.TemporaryDirectory(prefix="atlas-git-idx-") as tmpdir:
        tmp_index = Path(tmpdir) / "index"
        env = _git_author_env(
            _clean_git_env(git_dir=git_dir, work_tree=workspace, index_file=tmp_index)
        )
        if rels:
            payload = ("\0".join(rels) + "\0").encode("utf-8")
            add_res = _run_git(
                ["update-index", "--add", "--replace", "-z", "--stdin"],
                env=env,
                cwd=workspace,
                input_bytes=payload,
            )
            if add_res.returncode != 0:
                return None
            tree_res = _run_git(["write-tree"], env=env, cwd=workspace)
        else:
            tree_res = _run_git(["mktree"], env=env, cwd=workspace, input_bytes=b"")
        if tree_res.returncode != 0:
            return None
        tree_oid = tree_res.stdout.decode("utf-8", errors="replace").strip()
        if not tree_oid:
            return None
        commit_cmd = ["commit-tree", tree_oid, "-m", message]
        if parent_commit:
            commit_cmd.extend(["-p", parent_commit])
        commit_res = _run_git(commit_cmd, env=env, cwd=workspace)
        if commit_res.returncode != 0:
            return None
        commit_oid = commit_res.stdout.decode("utf-8", errors="replace").strip()
        if not commit_oid:
            return None
        upd = _run_git(["update-ref", ref_name, commit_oid], env=env, cwd=workspace)
        if upd.returncode != 0:
            return None
        return commit_oid


class WorkspaceCheckpointStore:
    """Capture and restore per-turn workspace snapshots using an isolated shadow Git repo."""

    def __init__(self, *, workspace: Path, session_id: str, session_dir: Path) -> None:
        self.workspace = workspace.resolve()
        self.session_id = session_id
        self.session_dir = session_dir.resolve()
        self._meta_file = self.session_dir / "checkpoints.json"
        self.last_restore_error: str = ""

    def _workspace_objects_dir(self) -> Path | None:
        """Return the owning repository's `.git/objects` dir for read-only git alternates."""
        common = _common_git_dir(self.workspace)
        if common is None:
            return None
        objs = common / "objects"
        if not objs.is_dir():
            return None
        try:
            return objs.resolve()
        except OSError:
            return None

    def _configure_alternates(self, shadow: Path) -> None:
        """Point `shadow-git/objects/info/alternates` at the repo's objects dir (read-only).

        Lets git reuse tracked file blobs from the user's repository without writing a single
        byte into `workspace/.git`, cutting first-checkpoint size & latency by >100x on large
        repos.
        """
        objs = self._workspace_objects_dir()
        if objs is None:
            return
        try:
            shadow_objs = (shadow / "objects").resolve()
        except OSError:
            return
        if objs == shadow_objs:
            return
        raw_path = str(objs)
        if "\n" in raw_path or "\r" in raw_path:
            return
        line = json.dumps(raw_path) if raw_path.startswith(("#", '"')) else raw_path
        alt_file = shadow / "objects" / "info" / "alternates"
        try:
            _ensure_dir_0700(alt_file.parent)
            if alt_file.is_file():
                existing = alt_file.read_text(encoding="utf-8", errors="replace").splitlines()
                if line in existing:
                    return
                content = "\n".join([*existing, line]) + "\n"
            else:
                content = line + "\n"
            fd, tmp_name = tempfile.mkstemp(prefix=".alternates.", dir=str(alt_file.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(content)
                with contextlib.suppress(OSError):
                    os.chmod(tmp_name, 0o600)
                os.replace(tmp_name, alt_file)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
        except OSError:
            return

    def _shadow_git_dir(self, *, init: bool = False) -> Path | None:
        if shutil.which("git") is None:
            return None
        shadow = self.session_dir / "shadow-git"
        if shadow.is_symlink():
            return None
        if shadow.exists() and not shadow.is_dir():
            return None
        if (shadow / "HEAD").is_file() and (shadow / "objects").is_dir():
            with contextlib.suppress(OSError):
                os.chmod(shadow, 0o700)
            if init:
                self._configure_alternates(shadow)
            return shadow
        if not init:
            return None
        _ensure_dir_0700(self.session_dir)
        _ensure_dir_0700(shadow)
        init_res = _run_git(
            ["init", "--bare", str(shadow)], env=_clean_git_env(), cwd=self.workspace
        )
        if init_res.returncode != 0 or not (
            (shadow / "HEAD").is_file() and (shadow / "objects").is_dir()
        ):
            return None
        with contextlib.suppress(OSError):
            os.chmod(shadow, 0o700)
        self._configure_alternates(shadow)
        return shadow

    def _legacy_repo_git_dir(self) -> Path | None:
        """Resolve `workspace/.git` strictly for restoring/pruning pre-shadow checkpoints."""
        if shutil.which("git") is None:
            return None
        real_git = self.workspace / ".git"
        if real_git.is_dir():
            return real_git
        if real_git.is_file():
            res = _run_git(
                ["rev-parse", "--git-dir"], env=_clean_git_env(), cwd=self.workspace
            )
            if res.returncode == 0:
                gpath = Path(res.stdout.decode("utf-8", errors="replace").strip())
                return gpath if gpath.is_absolute() else (self.workspace / gpath).resolve()
        return None

    def _commit_exists(self, git_dir: Path, commit: str) -> bool:
        if not commit:
            return False
        res = _run_git(
            ["cat-file", "-e", f"{commit}^{{commit}}"],
            env=_clean_git_env(git_dir=git_dir),
            cwd=self.workspace,
        )
        return res.returncode == 0

    def _ref_exists(self, git_dir: Path, ref_name: str) -> bool:
        if not ref_name:
            return False
        res = _run_git(
            ["rev-parse", "--verify", "-q", ref_name],
            env=_clean_git_env(git_dir=git_dir),
            cwd=self.workspace,
        )
        return res.returncode == 0

    def _delete_ref_if_present(self, git_dir: Path, ref_name: str) -> bool:
        if not self._ref_exists(git_dir, ref_name):
            return False
        env = _clean_git_env(git_dir=git_dir)
        res = _run_git(["update-ref", "-d", ref_name], env=env, cwd=self.workspace)
        return res.returncode == 0

    def _git_dir_for_record(self, rec: CheckpointRecord) -> Path | None:
        shadow = self._shadow_git_dir(init=False)
        if rec.storage == "shadow":
            return shadow
        # Legacy records (missing `storage` in older checkpoints.json) lived in `shadow-git`
        # for non-git workspaces and in `workspace/.git` for git repos. Check for `rec.ref`
        # rather than commit OID, because `shadow-git` can also see repo commits via alternates.
        if shadow is not None and self._ref_exists(shadow, rec.ref):
            return shadow
        legacy = self._legacy_repo_git_dir()
        if legacy is not None:
            return legacy
        if shadow is not None and self._commit_exists(shadow, rec.commit):
            return shadow
        return None

    def _load_records(self) -> list[CheckpointRecord]:
        if not self._meta_file.is_file():
            return []
        try:
            raw = json.loads(self._meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        records: list[CheckpointRecord] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                raw_storage = item.get("storage")
                storage: Literal["shadow", "legacy_repo"] = (
                    "shadow" if raw_storage == "shadow" else "legacy_repo"
                )
                records.append(
                    CheckpointRecord(
                        turn_index=int(item["turn_index"]),
                        ref=str(item["ref"]),
                        commit=str(item["commit"]),
                        created_at=str(item.get("created_at") or ""),
                        label=str(item.get("label") or ""),
                        storage=storage,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return records

    def _save_records(self, records: list[CheckpointRecord]) -> None:
        payload = [
            {
                "turn_index": r.turn_index,
                "ref": r.ref,
                "commit": r.commit,
                "created_at": r.created_at,
                "label": r.label,
                "storage": r.storage,
            }
            for r in records
        ]
        _atomic_write_json_0600(self._meta_file, payload)

    def list_checkpoints(self) -> list[CheckpointRecord]:
        return self._load_records()

    def capture(self, turn_index: int, *, label: str = "") -> CheckpointRecord | None:
        git_dir = self._shadow_git_dir(init=True)
        if git_dir is None:
            return None
        existing = self._load_records()
        # Each checkpoint is an independent root commit (`parent_commit=None`) so pruning old
        # refs makes superseded snapshots unreachable rather than chaining them forever.
        ref_name = f"refs/atlas/sessions/{self.session_id}/turn-{turn_index}"
        commit = _snapshot_commit(
            workspace=self.workspace,
            git_dir=git_dir,
            ref_name=ref_name,
            message=f"atlas checkpoint turn {turn_index}",
            parent_commit=None,
        )
        if not commit:
            return None
        rec = CheckpointRecord(
            turn_index=turn_index,
            ref=ref_name,
            commit=commit,
            created_at=datetime.now(UTC).isoformat(),
            label=label,
            storage="shadow",
        )
        replaced_legacy = [
            r for r in existing if r.turn_index == turn_index and r.storage == "legacy_repo"
        ]
        filtered = [r for r in existing if r.turn_index != turn_index]
        filtered.append(rec)
        filtered.sort(key=lambda r: r.turn_index)
        self._save_records(filtered)
        with contextlib.suppress(OSError):
            os.utime(git_dir, None)
        if replaced_legacy:
            legacy_git = self._legacy_repo_git_dir()
            if legacy_git is not None:
                for old in replaced_legacy:
                    self._delete_ref_if_present(legacy_git, old.ref)
        with contextlib.suppress(Exception):
            self.prune_old_refs()
        return rec

    def diff_since(self, turn_index: int) -> str | None:
        """Unified diff from the newest checkpoint at or before `turn_index` to the folder now.

        `None` when there is no such checkpoint or git can't make the diff. Both sides leave
        out what checkpoints never hold (`.env`, keys, ignored folders). The snapshot of the
        folder now goes under a temporary ref, deleted before returning.
        """
        older = [r for r in self._load_records() if r.turn_index <= turn_index]
        if not older:
            return None
        rec = max(older, key=lambda r: r.turn_index)
        git_dir = self._shadow_git_dir(init=False)
        if git_dir is None or not self._commit_exists(git_dir, rec.commit):
            return None
        tmp_ref = f"refs/atlas/tmp/{self.session_id}/diff-{os.getpid()}"
        try:
            now = _snapshot_commit(
                workspace=self.workspace,
                git_dir=git_dir,
                ref_name=tmp_ref,
                message="atlas diff (temporary)",
            )
            if not now:
                return None
            res = _run_git(
                ["diff", "--no-color", "--no-ext-diff", "--no-textconv", rec.commit, now],
                env=_clean_git_env(git_dir=git_dir),
                cwd=self.workspace,
            )
        finally:
            self._delete_ref_if_present(git_dir, tmp_ref)
        if res.returncode != 0:
            return None
        return res.stdout.decode("utf-8", errors="replace")

    def restore(self, turn_index: int) -> list[str]:
        """Restore workspace files to checkpoint `turn_index`; return changed relative paths.

        Fails closed before touching any workspace file if commit, tree, or referenced blob
        objects are missing (e.g. after a repository history rewrite + `git gc --prune=now`
        when using git alternates), setting `self.last_restore_error`.
        """
        self.last_restore_error = ""
        target = next((r for r in self._load_records() if r.turn_index == turn_index), None)
        if target is None:
            return []
        git_dir = self._git_dir_for_record(target)
        if git_dir is None:
            self.last_restore_error = (
                f"Checkpoint #{turn_index} could not be restored because its shadow checkpoint "
                "repository is missing or was pruned."
            )
            return []

        before_hashes = snapshot_file_hashes(self.workspace, skip_escaping_symlinks=True)
        with tempfile.TemporaryDirectory(prefix="atlas-git-restore-") as tmpdir:
            tmp_index = Path(tmpdir) / "index"
            env = _clean_git_env(
                git_dir=git_dir, work_tree=self.workspace, index_file=tmp_index
            )
            ls_res = _run_git(
                ["ls-tree", "-r", "-z", target.commit],
                env=env,
                cwd=self.workspace,
            )
            if ls_res.returncode != 0:
                self.last_restore_error = (
                    f"Checkpoint #{turn_index} cannot be restored because its commit or tree "
                    "objects are missing (they may have been pruned after a git history rewrite)."
                )
                return []
            target_paths: set[str] = set()
            blob_oids: set[str] = set()
            for entry in ls_res.stdout.split(b"\0"):
                if not entry:
                    continue
                meta_part, sep, path_part = entry.partition(b"\t")
                if not sep or not path_part:
                    continue
                target_paths.add(path_part.decode("utf-8", errors="replace"))
                fields = meta_part.decode("utf-8", errors="replace").split()
                if len(fields) >= 3 and fields[1] == "blob":
                    blob_oids.add(fields[2])

            if blob_oids:
                check_res = _run_git(
                    ["cat-file", "--batch-check=%(objecttype)"],
                    env=env,
                    cwd=self.workspace,
                    input_bytes=("\n".join(sorted(blob_oids)) + "\n").encode("utf-8"),
                )
                lines = check_res.stdout.decode("utf-8", errors="replace").splitlines()
                if (
                    check_res.returncode != 0
                    or len(lines) != len(blob_oids)
                    or any(line.strip() != "blob" for line in lines)
                ):
                    self.last_restore_error = (
                        f"Checkpoint #{turn_index} cannot be restored because some referenced "
                        "file objects are missing (they may have been pruned from the "
                        "repository's git history)."
                    )
                    return []

            current_paths = set(_iter_checkpoint_relpaths(self.workspace))
            changed: set[str] = set()
            for extra in sorted(current_paths - target_paths):
                fpath = self.workspace / extra
                with contextlib.suppress(OSError):
                    fpath.unlink()
                    changed.add(extra)

            if target_paths:
                read_res = _run_git(["read-tree", target.commit], env=env, cwd=self.workspace)
                if read_res.returncode != 0:
                    self.last_restore_error = (
                        f"Checkpoint #{turn_index} restore failed while reading checkpoint tree."
                    )
                    return sorted(changed)
                co_res = _run_git(
                    ["checkout-index", "-a", "-f"],
                    env=env,
                    cwd=self.workspace,
                )
                if co_res.returncode != 0:
                    self.last_restore_error = (
                        f"Checkpoint #{turn_index} restore failed while writing workspace files."
                    )
                    return sorted(changed)

        after_hashes = snapshot_file_hashes(self.workspace, skip_escaping_symlinks=True)
        for path, digest in after_hashes.items():
            if before_hashes.get(path) != digest:
                changed.add(path)
        for path in before_hashes:
            if path not in after_hashes:
                changed.add(path)
        return sorted(changed)

    def copy_from(self, other: WorkspaceCheckpointStore) -> int:
        """Give this (new) session its own copy of `other`'s checkpoints, for `/fork`.

        A copy, not a shared store: both sessions number turns alike, so sharing would let the
        fork overwrite the parent's checkpoints. Returns how many were copied. Checkpoints from
        before shadow repos stay with the parent: their refs live in the user's own `.git`,
        where pruning the fork would delete them. Raises `OSError` when the copy fails.
        """
        records = [r for r in other._load_records() if r.storage == "shadow"]
        source = other._shadow_git_dir(init=False)
        target = self.session_dir / "shadow-git"
        if not records or source is None or target.exists() or target.is_symlink():
            return 0
        _ensure_dir_0700(self.session_dir)
        try:
            shutil.copytree(
                source,
                target,
                ignore=shutil.ignore_patterns("*.lock"),
                copy_function=lambda src, dst: clone_file_fast(Path(src), Path(dst)),
            )
            self._save_records(records)
        except OSError:
            shutil.rmtree(target, ignore_errors=True)
            raise
        return len(records)

    def prune_old_refs(self, *, keep_last: int = 20) -> int:
        keep = max(0, keep_last)
        records = self._load_records()
        if len(records) <= keep:
            return 0
        stale, kept = (records, []) if keep == 0 else (records[:-keep], records[-keep:])
        removed = 0
        for rec in stale:
            git_dir = self._git_dir_for_record(rec)
            if git_dir is None:
                continue
            if self._delete_ref_if_present(git_dir, rec.ref):
                removed += 1
        self._save_records(kept)
        return removed


def _session_base_ref(session_id: str) -> str:
    return f"refs/atlas/sessions/{session_id}/base"


def _common_git_dir(path: Path) -> Path | None:
    """The shared `.git` directory of the repository or worktree at `path`."""
    if shutil.which("git") is None or not (path / ".git").exists():
        return None
    res = _run_git(["rev-parse", "--git-common-dir"], env=_clean_git_env(), cwd=path)
    if res.returncode != 0:
        return None
    out = res.stdout.decode("utf-8", errors="replace").strip()
    if not out:
        return None
    common = Path(out)
    return common if common.is_absolute() else (path / common).resolve()


def _worktree_owner_repo(worktree_dir: Path) -> Path | None:
    """The main checkout a session worktree was created from."""
    common = _common_git_dir(worktree_dir)
    if common is None or common.name != ".git":
        return None
    return common.parent


def _rev_parse(path: Path, rev: str) -> str | None:
    res = _run_git(["rev-parse", "--verify", "-q", rev], env=dict(os.environ), cwd=path)
    if res.returncode != 0:
        return None
    return res.stdout.decode("utf-8", errors="replace").strip() or None


@dataclass(frozen=True)
class WorktreeLoadResult:
    """Outcome of probing an existing session worktree on disk for resume reattachment."""

    status: Literal["missing", "attached", "wrong_repo", "broken"]
    worktree_dir: Path | None = None
    base_commit: str | None = None
    owner_repo: Path | None = None
    used_head_fallback: bool = False
    reason: str = ""


def load_session_worktree(
    workspace: Path,
    worktree_dir: Path,
    *,
    session_id: str,
    expected_base_commit: str | None = None,
) -> WorktreeLoadResult:
    """Validate an existing session git worktree and resolve its base snapshot commit.

    Never mutates or deletes `worktree_dir`. Distinguishes `missing`, `attached`, `wrong_repo`
    (worktree belongs to another git checkout), and `broken` (unreadable / non-worktree / git
    unavailable).
    """
    if not worktree_dir.exists() and not worktree_dir.is_symlink():
        return WorktreeLoadResult(status="missing")
    if worktree_dir.is_symlink() or not worktree_dir.is_dir():
        return WorktreeLoadResult(
            status="broken",
            reason="expected a worktree directory, not a symlink or regular file",
        )
    if shutil.which("git") is None:
        return WorktreeLoadResult(status="broken", reason="git is not available on PATH")
    if not (worktree_dir / ".git").is_file():
        return WorktreeLoadResult(
            status="broken",
            reason="directory is not a linked git worktree (missing .git file)",
        )
    owner = _worktree_owner_repo(worktree_dir)
    if owner is None:
        return WorktreeLoadResult(
            status="broken",
            reason="could not determine owning git repository",
        )
    owner_resolved = owner.resolve()
    ws_resolved = workspace.resolve()
    if owner_resolved != ws_resolved:
        return WorktreeLoadResult(
            status="wrong_repo",
            owner_repo=owner_resolved,
            reason=f"worktree belongs to {owner_resolved}, not {ws_resolved}",
        )
    head = _rev_parse(worktree_dir, "HEAD")
    if not head:
        return WorktreeLoadResult(
            status="broken",
            owner_repo=owner_resolved,
            reason="could not resolve HEAD in preserved worktree",
        )
    used_head_fallback = False
    base_commit = _rev_parse(worktree_dir, _session_base_ref(session_id))
    if not base_commit and expected_base_commit:
        base_commit = _rev_parse(worktree_dir, f"{expected_base_commit}^{{commit}}")
    if not base_commit:
        base_commit = head
        used_head_fallback = True
    return WorktreeLoadResult(
        status="attached",
        worktree_dir=worktree_dir.resolve(),
        base_commit=base_commit,
        owner_repo=owner_resolved,
        used_head_fallback=used_head_fallback,
    )


def create_session_worktree(
    workspace: Path,
    worktree_dir: Path,
    *,
    session_id: str,
) -> tuple[Path, str]:
    """Create a detached, locked git worktree seeded with all current tracked+untracked files."""
    ws = workspace.resolve()
    git_dir = ws / ".git"
    if not git_dir.exists() or shutil.which("git") is None:
        raise RuntimeError(f"Workspace is not a git repository: {ws}")
    ref_name = _session_base_ref(session_id)
    commit = _snapshot_commit(
        workspace=ws,
        git_dir=git_dir,
        ref_name=ref_name,
        message=f"atlas base snapshot ({session_id})",
    )
    if not commit:
        raise RuntimeError(f"Could not capture snapshot commit for worktree in {ws}")
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    res = _run_git(
        ["worktree", "add", "--detach", "--lock", str(worktree_dir), ref_name],
        env=dict(os.environ),
        cwd=ws,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git worktree add failed: {err}")
    return worktree_dir.resolve(), commit


def remove_session_worktree(
    workspace: Path, worktree_dir: Path, *, session_id: str | None = None
) -> None:
    """Unlock and remove an Atlas session git worktree (and its base ref) cleanly."""
    ws = workspace.resolve()
    if shutil.which("git") is not None and (ws / ".git").exists():
        _run_git(["worktree", "unlock", str(worktree_dir)], env=dict(os.environ), cwd=ws)
        _run_git(
            ["worktree", "remove", "--force", str(worktree_dir)],
            env=dict(os.environ),
            cwd=ws,
        )
        if session_id:
            _run_git(
                ["update-ref", "-d", _session_base_ref(session_id)],
                env=dict(os.environ),
                cwd=ws,
            )
    if worktree_dir.exists():
        shutil.rmtree(worktree_dir, ignore_errors=True)


def _worktree_index_diff(ws: Path, base_commit: str, diff_args: list[str]) -> str | None:
    """`git diff --cached <diff_args> base_commit` over the worktree's current files.

    Returns None when git fails. Uses a temporary index, so neither the worktree's staging
    area nor the main checkout's is touched.
    """
    if not ws.is_dir() or not (ws / ".git").exists() or shutil.which("git") is None:
        return None
    rels = _iter_checkpoint_relpaths(ws)
    with tempfile.TemporaryDirectory(prefix="atlas-wt-diff-") as tmpdir:
        tmp_index = Path(tmpdir) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(tmp_index)}
        rt = _run_git(["read-tree", base_commit], env=env, cwd=ws)
        if rt.returncode != 0:
            return None
        _run_git(["add", "-u"], env=env, cwd=ws)
        if rels:
            payload = ("\0".join(rels) + "\0").encode("utf-8")
            _run_git(
                ["update-index", "--add", "--replace", "-z", "--stdin"],
                env=env,
                cwd=ws,
                input_bytes=payload,
            )
        diff_res = _run_git(["diff", "--cached", *diff_args, base_commit], env=env, cwd=ws)
        if diff_res.returncode != 0:
            return None
        return diff_res.stdout.decode("utf-8", errors="replace")


def diff_session_worktree(worktree_dir: Path, base_commit: str) -> str:
    """Return unified diff between `base_commit` and current files inside `worktree_dir`."""
    return _worktree_index_diff(worktree_dir.resolve(), base_commit, ["--binary"]) or ""


def _worktree_changed_paths(worktree_dir: Path, base_commit: str) -> list[str] | None:
    out = _worktree_index_diff(
        worktree_dir.resolve(), base_commit, ["--name-only", "-z", "--no-renames"]
    )
    if out is None:
        return None
    return [p for p in out.split("\0") if p]


def apply_session_worktree(
    source_workspace: Path,
    worktree_dir: Path,
    base_commit: str,
) -> tuple[bool, str]:
    """Apply the worktree's changes since `base_commit` to `source_workspace`'s files.

    Plain `git apply`: all-or-nothing, works on files the user has edited (unstaged) or
    never added to git, and leaves the user's staging area alone. (`--3way` implies
    `--index`, which refuses both kinds of file and stages the result.)
    """
    patch = diff_session_worktree(worktree_dir, base_commit)
    if not patch.strip():
        return True, "No changes to apply."
    src = source_workspace.resolve()
    res = _run_git(
        ["apply", "--whitespace=nowarn", "-"],
        env=dict(os.environ),
        cwd=src,
        input_bytes=patch.encode("utf-8"),
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip() or "git apply failed"
        return False, (
            f"{err}\nNothing was changed. Those files changed in {src} since the worktree "
            "started; see `/worktree diff` and copy the changes by hand."
        )
    file_count = sum(1 for ln in patch.splitlines() if ln.startswith("diff --git "))
    return True, f"Applied worktree changes ({max(1, file_count)} file(s))."


def advance_session_worktree_base(
    worktree_dir: Path, session_id: str, *, parent_commit: str | None = None
) -> str | None:
    """Make the worktree's current files its new base (after they were applied).

    The next `/worktree diff` or `apply` then carries only later edits.
    """
    wt = worktree_dir.resolve()
    git_dir = _common_git_dir(wt)
    if git_dir is None:
        return None
    return _snapshot_commit(
        workspace=wt,
        git_dir=git_dir,
        ref_name=_session_base_ref(session_id),
        message=f"atlas applied snapshot ({session_id})",
        parent_commit=parent_commit,
    )


def _worktree_has_unapplied_changes(worktree_dir: Path, session_id: str) -> bool:
    """True unless every change since the base is already in the main checkout (or none)."""
    base = _rev_parse(worktree_dir, _session_base_ref(session_id)) or _rev_parse(
        worktree_dir, "HEAD"
    )
    if base is None:
        return True  # can't tell: keep it
    changed = _worktree_changed_paths(worktree_dir, base)
    if changed is None:
        return True
    if not changed:
        return False
    owner = _worktree_owner_repo(worktree_dir)
    if owner is None:
        return True
    for rel in changed:
        ours, theirs = worktree_dir / rel, owner / rel
        if ours.is_file() != theirs.is_file():
            return True
        try:
            if ours.is_file() and ours.read_bytes() != theirs.read_bytes():
                return True
        except OSError:
            return True
    return False


def prune_old_worktrees(
    sessions_root: Path,
    workspace: Path,
    *,
    keep_last: int = 15,
    exclude: Iterable[Path] = (),
) -> int:
    """Remove the oldest session worktrees beyond `keep_last` (newest by mtime are kept).

    Never removes a worktree in `exclude` (the running session's) or one with changes that
    are not in its main checkout yet. Each worktree is unregistered from the repository it
    was created from, which need not be `workspace`.
    """
    if not sessions_root.is_dir():
        return 0
    skip = {Path(p).resolve() for p in exclude}
    candidates: list[tuple[int, Path]] = []
    for entry in sessions_root.iterdir():
        wt = entry / "worktree"
        if wt.is_dir() and wt.resolve() not in skip:
            with contextlib.suppress(OSError):
                candidates.append((wt.stat().st_mtime_ns, wt))
    candidates.sort(key=lambda item: item[0], reverse=True)
    removed = 0
    for _mtime, wt in candidates[max(0, keep_last) :]:
        session_id = wt.parent.name
        if _worktree_has_unapplied_changes(wt, session_id):
            continue
        owner = _worktree_owner_repo(wt) or workspace
        remove_session_worktree(owner, wt, session_id=session_id)
        removed += 1
    return removed


def _session_project_key(session_dir: Path) -> str:
    """Normalized project `cwd` key from `<session_dir>/session.json`, or `""` if absent."""
    meta_path = session_dir / "session.json"
    if meta_path.is_symlink() or not meta_path.is_file():
        return ""
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(raw, dict):
        return ""
    raw_cwd = raw.get("cwd")
    if not isinstance(raw_cwd, str) or not raw_cwd.strip():
        return ""
    stripped = raw_cwd.strip()
    try:
        return str(Path(stripped).resolve())
    except (OSError, ValueError, RuntimeError):
        return stripped


def prune_old_shadow_repos(
    sessions_root: Path,
    *,
    keep_last: int = 20,
    exclude: Iterable[Path] = (),
    workspace: Path | None = None,
) -> int:
    """Remove the oldest per-session `shadow-git/` checkpoint repos beyond `keep_last` per project.

    When `workspace` is given, prunes only sessions whose `session.json` `cwd` matches
    `workspace.resolve()`. When `workspace` is `None`, groups sessions by their project `cwd`
    so working in one repository never prunes another project's checkpoint history. Preserves
    `session.json` and `transcript.jsonl`, skips symlinks, and never removes anything in `exclude`.
    """
    if not sessions_root.is_dir():
        return 0
    skip: set[Path] = set()
    for p in exclude:
        with contextlib.suppress(OSError):
            skip.add(p.resolve())
    target_project: str | None = None
    if workspace is not None:
        try:
            target_project = str(workspace.resolve())
        except OSError:
            target_project = str(workspace)
    buckets: dict[str, list[tuple[int, Path]]] = {}
    for entry in sessions_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        shadow = entry / "shadow-git"
        if shadow.is_symlink() or not shadow.is_dir():
            continue
        try:
            if entry.resolve() in skip or shadow.resolve() in skip:
                continue
            project_key = _session_project_key(entry)
            if target_project is not None and project_key != target_project:
                continue
            mtime_ns = shadow.stat().st_mtime_ns
            meta = entry / "checkpoints.json"
            if not meta.is_symlink() and meta.is_file():
                with contextlib.suppress(OSError):
                    mtime_ns = max(mtime_ns, meta.stat().st_mtime_ns)
            buckets.setdefault(project_key, []).append((mtime_ns, shadow))
        except OSError:
            continue
    removed = 0
    keep = max(0, keep_last)
    for candidates in buckets.values():
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _mtime, shadow in candidates[keep:]:
            shutil.rmtree(shadow, ignore_errors=True)
            if not shadow.exists():
                removed += 1
    return removed


__all__ = [
    "CheckpointRecord",
    "WorkspaceCheckpointStore",
    "WorkspaceHashManifest",
    "WorktreeLoadResult",
    "advance_session_worktree_base",
    "apply_session_worktree",
    "clone_file_fast",
    "create_session_worktree",
    "diff_session_worktree",
    "load_session_worktree",
    "prune_old_shadow_repos",
    "prune_old_worktrees",
    "remove_session_worktree",
]
