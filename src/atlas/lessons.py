"""Durable, file-linked lessons (`/learn`, ADR 0002 B9).

A lesson belongs to one file and records that file's SHA-256 when it was written. When
the file changes on disk the lesson is stale and `load_fresh` stops returning it, so the
model is never told something about code that no longer exists.

- Atlas reads and writes its lessons to `<workspace>/.atlas/lessons.json` (`.ua/` is
  design inspiration only and is never read at runtime).
- Workspace-wide rules use the key `"."` and are never invalidated.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from atlas.engine.edit import atomic_write_text
from atlas.schemas import StrictModel

LESSONS_REL = Path(".atlas") / "lessons.json"
WORKSPACE_KEY = "."
MAX_LESSON_CHARS = 1200
MAX_SECTIONS_PER_FILE = 20


class LessonSection(StrictModel):
    title: str
    line_range: tuple[int, int] | None = None
    explanation: str
    created_at: str = ""


class FileLessons(StrictModel):
    content_hash: str
    overview: str = ""
    sections: list[LessonSection] = Field(default_factory=list)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_rel_path(workspace_root: Path, rel_path: str) -> str:
    """Workspace-relative POSIX path; raises `ValueError` for paths outside the workspace."""
    raw = rel_path.strip().lstrip("@")
    if raw in ("", WORKSPACE_KEY, "./"):
        return WORKSPACE_KEY
    root = workspace_root.resolve()
    target = Path(raw) if Path(raw).is_absolute() else root / raw
    try:
        return target.resolve().relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"{rel_path!r} is outside the workspace.") from exc


def _parse_doc(raw: Any) -> dict[str, FileLessons]:
    """Parse `{"files": {rel: {...}}}` or legacy flat `{rel: {...}}`."""
    if not isinstance(raw, dict):
        return {}
    nested = raw.get("files")
    files: dict[str, Any] = nested if isinstance(nested, dict) else raw
    out: dict[str, FileLessons] = {}
    for rel, entry in files.items():
        if not isinstance(entry, dict) or "sections" not in entry:
            continue
        try:
            out[str(rel)] = FileLessons.model_validate(
                {k: v for k, v in entry.items() if k in ("content_hash", "overview", "sections")}
            )
        except ValidationError:
            continue
    return out


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class LessonStore:
    """Read and write `<workspace>/.atlas/lessons.json` with content-hash invalidation."""

    def _load(self, workspace_root: Path, rel: Path) -> dict[str, FileLessons]:
        return _parse_doc(_read_json(workspace_root / rel))

    def _is_fresh(self, workspace_root: Path, rel_path: str, entry: FileLessons) -> bool:
        if rel_path == WORKSPACE_KEY:
            return True
        target = workspace_root / rel_path
        if not target.is_file():
            return False
        try:
            return _sha256_file(target) == entry.content_hash
        except OSError:
            return False

    def load_fresh(self, workspace_root: Path, rel_path: str) -> FileLessons | None:
        """Lessons for `rel_path` whose recorded hash still matches the file on disk."""
        root = workspace_root.resolve()
        try:
            rel = normalize_rel_path(root, rel_path)
        except ValueError:
            return None
        entry = self._load(root, LESSONS_REL).get(rel)
        if entry is None or not self._is_fresh(root, rel, entry):
            return None
        return entry

    def all_fresh(self, workspace_root: Path) -> dict[str, FileLessons]:
        root = workspace_root.resolve()
        out: dict[str, FileLessons] = {}
        for rel in sorted(self._load(root, LESSONS_REL)):
            fresh = self.load_fresh(root, rel)
            if fresh is not None:
                out[rel] = fresh
        return out

    def upsert(
        self,
        workspace_root: Path,
        rel_path: str,
        section: LessonSection,
        *,
        overview: str = "",
    ) -> None:
        """Add `section` to the file's lessons, re-hashing the file; stale ones are dropped."""
        root = workspace_root.resolve()
        rel = normalize_rel_path(root, rel_path)
        if rel != WORKSPACE_KEY and not (root / rel).is_file():
            raise FileNotFoundError(f"No such file in the workspace: {rel}")
        current_hash = "" if rel == WORKSPACE_KEY else _sha256_file(root / rel)
        doc = self._load(root, LESSONS_REL)
        existing = doc.get(rel)
        keep = (
            list(existing.sections)
            if existing is not None and existing.content_hash == current_hash
            else []
        )
        stamped = section.model_copy(
            update={
                "explanation": section.explanation[:MAX_LESSON_CHARS],
                "created_at": section.created_at or datetime.now(UTC).isoformat(),
            }
        )
        keep = [s for s in keep if s.title != stamped.title][-(MAX_SECTIONS_PER_FILE - 1):]
        doc[rel] = FileLessons(
            content_hash=current_hash,
            overview=overview or (existing.overview if existing is not None else ""),
            sections=[*keep, stamped],
        )
        payload = {
            "version": 1,
            "files": {k: v.model_dump(mode="json") for k, v in sorted(doc.items())},
        }
        target = root / LESSONS_REL
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.parent.resolve().is_relative_to(root):
            # A cloned repo can ship `.atlas` as a symlink to somewhere else.
            raise ValueError(f"Refusing to write lessons: {target.parent} resolves outside {root}.")
        atomic_write_text(target, json.dumps(payload, indent=2) + "\n")

    def render(self, workspace_root: Path, rel_path: str, *, max_chars: int = 1500) -> str:
        """One line per fresh lesson for `rel_path` (empty when there are none)."""
        fresh = self.load_fresh(workspace_root, rel_path)
        if fresh is None:
            return ""
        lines: list[str] = []
        for section in fresh.sections:
            where = (
                f" L{section.line_range[0]}-{section.line_range[1]}"
                if section.line_range
                else ""
            )
            lines.append(f"lesson ({section.title}{where}): {section.explanation}")
        return "\n".join(lines)[:max_chars]


__all__ = [
    "LESSONS_REL",
    "WORKSPACE_KEY",
    "FileLessons",
    "LessonSection",
    "LessonStore",
    "normalize_rel_path",
]
