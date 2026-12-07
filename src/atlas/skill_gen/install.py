"""Atomic staging, validation gate, and activation-YAML helper for `skill_gen`."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from .config import SkillGenConfig
from .render import render_skill
from .resolve import check_destination, detect_atlas_install_root
from .schemas import PipelineResult, ValidationReport
from .validate import validate_skill_dir

_STAGING_MARKER = ".atlas-staging-marker"
_STAGING_DIR_RE = re.compile(
    r"^\.(?P<slug>[a-z0-9][a-z0-9-]*)\.atlas-tmp-(?P<run>[A-Za-z0-9._-]+)$"
)


def _is_pid_alive(pid: int) -> bool:
    """Return True when `pid` refers to a currently running local OS process."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except (ProcessLookupError, OSError):
        return False
    return True


def _parse_staging_marker(marker_path: Path) -> dict[str, Any]:
    """Read staging marker metadata (supports JSON and legacy single-line `run_id`)."""
    raw = marker_path.read_text(encoding="utf-8").strip()
    if raw.startswith("{"):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            return loaded
    return {"run_id": raw}


def cleanup_stale_staging(
    parent_dir: Path,
    *,
    slug: str | None = None,
    min_age_seconds: float = 0.0,
) -> list[Path]:
    """Remove abandoned `.<slug>.atlas-tmp-*` folders with matching staging markers."""
    if not parent_dir.is_dir():
        return []
    now = time.time()
    removed: list[Path] = []
    for entry in sorted(parent_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_dir():
            continue
        match = _STAGING_DIR_RE.fullmatch(entry.name)
        if match is None:
            continue
        entry_slug = match.group("slug")
        if slug is not None and entry_slug != slug:
            continue
        marker = entry / _STAGING_MARKER
        if marker.is_symlink() or not marker.is_file():
            continue
        try:
            marker_data = _parse_staging_marker(marker)
        except OSError:
            continue
        if (
            marker_data.get("slug") != entry_slug
            or marker_data.get("run_id") != match.group("run")
        ):
            continue
        raw_pid = marker_data.get("pid")
        if not isinstance(raw_pid, int) or isinstance(raw_pid, bool) or raw_pid <= 0:
            continue
        if _is_pid_alive(raw_pid):
            continue
        if min_age_seconds > 0:
            raw_created = marker_data.get("created_at")
            created_at = (
                float(raw_created)
                if isinstance(raw_created, (int, float)) and not isinstance(raw_created, bool)
                else entry.stat().st_mtime
            )
            if (now - created_at) < min_age_seconds:
                continue
        shutil.rmtree(entry, ignore_errors=True)
        removed.append(entry)
    return removed


def format_activation_yaml(
    slug: str, *, existing_chat_skills: list[str] | None = None
) -> str:
    """Return copy-paste YAML lines to enable `slug` in `config/harness.yaml`."""
    chat_items = list(existing_chat_skills or [])
    if slug not in chat_items:
        chat_items.append(slug)
    chat_list = ", ".join(chat_items)
    return "\n".join(
        [
            "skills:",
            f"  allowlist: [..., {slug}]",
            "  by_role:",
            f'    chat: [{chat_list}]    # mention "{slug}" in a chat message to activate it',
        ]
    )


def install_skill(
    result: PipelineResult,
    *,
    destination: Path,
    skills_cfg: dict[str, Any],
    source_path: Path,
    skill_gen_cfg: SkillGenConfig,
    atlas_repo_root: Path | None = None,
) -> tuple[Path, ValidationReport]:
    """Render into a staging folder, validate, and atomically rename into `destination`."""
    slug = result.preview.suggested_slug
    repo_root = atlas_repo_root or detect_atlas_install_root(Path(__file__))

    resolved_dest, _warns, blocking = check_destination(
        slug,
        out_dir=destination.parent,
        skill_gen_cfg=skill_gen_cfg,
        skills_cfg=skills_cfg,
        source_path=source_path,
        atlas_repo_root=repo_root,
    )
    if blocking:
        raise ValueError("; ".join(blocking))

    parent = resolved_dest.parent
    parent.mkdir(parents=True, exist_ok=True)
    cleanup_stale_staging(parent, slug=slug)

    run_id = Path(result.run_dir).name
    staging_dir = parent / f".{slug}.atlas-tmp-{run_id}"
    if staging_dir.is_symlink():
        raise ValueError(f"Refusing staging path that is a symlink: {staging_dir}")
    if staging_dir.exists():
        if not staging_dir.is_dir():
            raise ValueError(f"Refusing to replace non-directory staging path: {staging_dir}")
        existing_marker = staging_dir / _STAGING_MARKER
        if existing_marker.is_symlink() or not existing_marker.is_file():
            raise ValueError(f"Refusing to replace unowned staging directory: {staging_dir}")
        marker_data = _parse_staging_marker(existing_marker)
        if marker_data.get("slug") != slug or marker_data.get("run_id") != run_id:
            raise ValueError(f"Refusing to replace unowned staging directory: {staging_dir}")
        raw_pid = marker_data.get("pid")
        if not isinstance(raw_pid, int) or isinstance(raw_pid, bool) or raw_pid <= 0:
            raise ValueError(f"Refusing staging directory without a valid owner PID: {staging_dir}")
        if raw_pid != os.getpid() and _is_pid_alive(raw_pid):
            raise ValueError(f"Another active install is already staging {staging_dir}")
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir()
    marker_path = staging_dir / _STAGING_MARKER
    marker_payload = {
        "slug": slug,
        "run_id": run_id,
        "pid": os.getpid(),
        "created_at": time.time(),
    }
    marker_path.write_text(json.dumps(marker_payload) + "\n", encoding="utf-8")

    try:
        render_skill(result, staging_dir)
        # Remove marker before validation so only real skill files remain on disk.
        marker_path.unlink(missing_ok=True)

        report = validate_skill_dir(
            staging_dir,
            expected_slug=slug,
            source_texts=[c.text for c in result.preview.chunks],
            known_chunk_ids={c.chunk_id for c in result.preview.chunks},
            verbatim_max_words=skill_gen_cfg.verbatim_max_words,
        )
        if not report.passed:
            shutil.rmtree(staging_dir, ignore_errors=True)
            return resolved_dest, report

        if resolved_dest.exists() or resolved_dest.is_symlink():
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise ValueError(f"Destination appeared concurrently: {resolved_dest}")

        os.rename(staging_dir, resolved_dest)
        return resolved_dest, report
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
