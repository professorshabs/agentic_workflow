"""Canonical paths for Atlas runtime state under `~/.atlas/` (Roadmap L47).

Keeps user working folders free of unsolicited Atlas files (`usage/ledger.jsonl`,
`.atlas/artifacts/`, `.atlas/lessons.json`, `.atlas/exports/`, `.atlas/last-copy.txt`).
Stdlib-only so `atlas --help` stays fast.

Layout under `ATLAS_HOME` (default `~/.atlas`):
- `usage/ledger.jsonl` — default append-only token ledger (`ATLAS_LEDGER_FILE` overrides)
- `projects/<slug>-<sha256_12>/` — per-workspace state (`0o700`, lazily created):
  - `project.json` — `{"cwd": "<resolved workspace path>"}`
  - `artifacts/` — reviewable Markdown artifacts and `<stem>.approval.json`
  - `lessons.json` — file-linked `/learn` lessons
  - `exports/` — default `/export` output when no path argument is given
  - `last-copy.txt` — `0o600` `/copy` backup
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from pathlib import Path

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def atlas_home() -> Path:
    """Base Atlas user-state directory (`ATLAS_HOME` env override, else `~/.atlas`)."""
    env_home = os.environ.get("ATLAS_HOME", "").strip()
    return Path(env_home).expanduser() if env_home else (Path.home() / ".atlas")


def default_ledger_path() -> Path:
    """Default token-usage ledger path (`ATLAS_LEDGER_FILE`, else `~/.atlas/usage/ledger.jsonl`)."""
    env_ledger = os.environ.get("ATLAS_LEDGER_FILE", "").strip()
    if env_ledger:
        return Path(env_ledger).expanduser()
    return atlas_home() / "usage" / "ledger.jsonl"


def project_state_key(workspace: Path) -> str:
    """Stable, collision-resistant directory name `<slug>-<sha256_12>` for `workspace`."""
    resolved = Path(workspace).resolve()
    raw_slug = _SLUG_RE.sub("-", resolved.name).strip(".-")[:32].strip(".-") or "project"
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    return f"{raw_slug}-{digest}"


def _write_project_marker(target_dir: Path, resolved_ws: Path) -> None:
    marker = target_dir / "project.json"
    if os.path.lexists(marker):
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    payload = json.dumps({"cwd": str(resolved_ws)}, indent=2) + "\n"
    try:
        fd = os.open(marker, flags, 0o600)
    except OSError:
        return
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        with contextlib.suppress(OSError):
            os.fchmod(fh.fileno(), 0o600)
        fh.write(payload)


def project_state_dir(workspace: Path, *, create: bool = False) -> Path:
    """Per-workspace state directory under `<atlas_home>/projects/<slug>-<sha256_12>`.

    When `create=True`, verifies that neither `<atlas_home>`, `<atlas_home>/projects`, nor the
    target project folder is a symlink (or resolves outside `<atlas_home>`), creates the folder
    with mode `0o700`, and lazily records `project.json`.
    """
    home = atlas_home()
    projects_root = home / "projects"
    resolved_ws = Path(workspace).resolve()
    target = projects_root / project_state_key(resolved_ws)
    if not create:
        return target

    if home.is_symlink():
        raise ValueError(f"Refusing to write project state: {home} is a symlink.")
    home.mkdir(parents=True, exist_ok=True)
    real_home = home.resolve()

    if projects_root.is_symlink():
        raise ValueError(f"Refusing to write project state: {projects_root} is a symlink.")
    projects_root.mkdir(mode=0o700, parents=False, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(projects_root, 0o700)
    real_projects = projects_root.resolve()
    if not real_projects.is_relative_to(real_home):
        raise ValueError(
            f"Refusing to write project state: {projects_root} resolves outside {home}."
        )

    if target.is_symlink():
        raise ValueError(f"Refusing to write project state: {target} is a symlink.")
    target.mkdir(mode=0o700, parents=False, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(target, 0o700)
    real_target = target.resolve()
    if not real_target.is_relative_to(real_projects):
        raise ValueError(
            f"Refusing to write project state: {target} resolves outside {projects_root}."
        )
    _write_project_marker(target, resolved_ws)
    return target


def safe_existing_project_state_dir(workspace: Path) -> Path | None:
    """Return existing `project_state_dir(workspace)` only if no component is a symlink."""
    home = atlas_home()
    projects_root = home / "projects"
    target = projects_root / project_state_key(workspace)
    if (
        home.is_symlink()
        or projects_root.is_symlink()
        or target.is_symlink()
        or not target.is_dir()
    ):
        return None
    try:
        real_home = home.resolve()
        real_projects = projects_root.resolve()
        real_target = target.resolve()
    except OSError:
        return None
    if not real_projects.is_relative_to(real_home) or not real_target.is_relative_to(real_projects):
        return None
    return target


def project_artifacts_dir(workspace: Path, *, create: bool = False) -> Path:
    """Per-workspace Markdown artifacts & approval directory."""
    return project_state_dir(workspace, create=create) / "artifacts"


def project_lessons_path(workspace: Path, *, create_dir: bool = False) -> Path:
    """Per-workspace `/learn` lessons file (`lessons.json`)."""
    return project_state_dir(workspace, create=create_dir) / "lessons.json"


def project_exports_dir(workspace: Path, *, create: bool = False) -> Path:
    """Per-workspace default `/export` directory."""
    return project_state_dir(workspace, create=create) / "exports"


def project_copy_backup_path(workspace: Path, *, create_dir: bool = False) -> Path:
    """Per-workspace `/copy` backup file (`last-copy.txt`)."""
    return project_state_dir(workspace, create=create_dir) / "last-copy.txt"


def skills_dir(*, create: bool = False) -> Path:
    """Managed portable skill-packs directory (`<atlas_home>/skills`, `0o700`)."""
    home = atlas_home()
    target = home / "skills"
    if not create:
        return target
    if home.is_symlink():
        raise ValueError(f"Refusing to write skills: {home} is a symlink.")
    home.mkdir(parents=True, exist_ok=True)
    real_home = home.resolve()
    if target.is_symlink():
        raise ValueError(f"Refusing to write skills: {target} is a symlink.")
    target.mkdir(mode=0o700, parents=False, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(target, 0o700)
    real_target = target.resolve()
    if not real_target.is_relative_to(real_home):
        raise ValueError(f"Refusing to write skills: {target} resolves outside {home}.")
    return target


def skills_manifest_path() -> Path:
    """Manifest JSON tracking managed skill packs under `<atlas_home>/skills/`."""
    return skills_dir() / "manifest.json"


__all__ = [
    "atlas_home",
    "default_ledger_path",
    "project_artifacts_dir",
    "project_copy_backup_path",
    "project_exports_dir",
    "project_lessons_path",
    "skills_dir",
    "skills_manifest_path",
    "project_state_dir",
    "project_state_key",
    "safe_existing_project_state_dir",
]
