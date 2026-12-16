"""Reviewable Markdown artifacts: `plan.md`, `design.md`, `review.md` (ADR 0002 D3).

An artifact is a Markdown file plus a metadata row holding its SHA-256, so an approval
can be bound to the exact text the human read (the same rule as
`runner.record_approval(plan_sha256=...)`). Chat sessions keep artifacts under
`~/.atlas/projects/<key>/artifacts/` (with read-only fallback to legacy
`<workspace>/.atlas/artifacts/`); pipeline runs keep them in `runs/<id>/artifacts/`.

Writing one publishes an `artifact_created` event so the workflow UI can list it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from atlas.engine.edit import atomic_write_text
from atlas.schemas import StrictModel
from atlas.state_paths import project_artifacts_dir

INDEX_NAME = "index.json"
MAX_ARTIFACT_CHARS = 1_000_000
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}\.md$")


class ArtifactMetadata(StrictModel):
    name: str
    summary: str
    user_facing: bool = True
    request_feedback: bool = False
    sha256: str
    created_at: str = ""
    size: int = 0


def normalize_artifact_name(name: str) -> str:
    """`plan` -> `plan.md`; raises `ValueError` for anything that is not a plain file name."""
    raw = name.strip()
    if raw and not raw.lower().endswith(".md"):
        raw = f"{raw}.md"
    if not _NAME_RE.match(raw) or ".." in raw:
        raise ValueError(
            f"Invalid artifact name {name!r}: use letters, digits, '.', '-' or '_' "
            "(for example plan.md)."
        )
    return raw


def workspace_artifacts_dir(workspace: Path) -> Path:
    """Per-workspace artifacts directory under `~/.atlas/projects/<key>/artifacts`."""
    return project_artifacts_dir(workspace)


def run_artifacts_dir(run_dir: Path) -> Path:
    return run_dir / "artifacts"


class ArtifactStore:
    """Markdown artifacts in one directory, indexed by `index.json`.

    When `fallback_dir` is provided (e.g. legacy `<workspace>/.atlas/artifacts`), reads and
    listings fall back read-only to that directory for artifacts not yet present in `directory`.
    All writes and approvals go exclusively to `directory`.
    """

    def __init__(
        self,
        directory: Path,
        *,
        root: Path | None = None,
        fallback_dir: Path | None = None,
        fallback_root: Path | None = None,
        ensure_root: Callable[[], Path] | None = None,
    ) -> None:
        self.directory = Path(directory)
        # Writes must stay inside `root`: refuse symlinked dirs escaping outside.
        self.root = Path(root) if root is not None else None
        self.fallback_dir = Path(fallback_dir) if fallback_dir is not None else None
        self.fallback_root = Path(fallback_root) if fallback_root is not None else None
        self._ensure_root = ensure_root

    def _check_inside_root(self) -> None:
        if self.root is None:
            return
        if self.root.is_symlink():
            raise ValueError(
                f"Refusing to write artifacts: {self.root} is a symlink."
            )
        real_root = self.root.resolve()
        real_dir = self.directory.resolve()
        if not real_dir.is_relative_to(real_root):
            raise ValueError(
                f"Refusing to write artifacts: {self.directory} resolves outside {self.root}."
            )
        # Walk strictly between `self.directory` and `self.root` (stopping at lexical OR
        # resolved equality so OS symlinks above `root`, such as `/var -> /private/var` on
        # macOS, are never flagged as symlinks inside `root`).
        cur = self.directory
        while cur != self.root and cur != cur.parent:
            if cur.is_symlink():
                raise ValueError(
                    f"Refusing to write artifacts: {cur} is a symlink outside {self.root}."
                )
            if cur.resolve() == real_root:
                break
            cur = cur.parent

    def _safe_fallback_dir(self) -> Path | None:
        fb = self.fallback_dir
        if fb is None or fb == self.directory:
            return None
        if fb.is_symlink() or fb.parent.is_symlink() or not fb.is_dir():
            return None
        if self.fallback_root is not None:
            try:
                if not fb.resolve().is_relative_to(self.fallback_root.resolve()):
                    return None
            except OSError:
                return None
        return fb

    def _index_path(self, directory: Path | None = None) -> Path:
        return (directory or self.directory) / INDEX_NAME

    def _load_index(self, directory: Path | None = None) -> dict[str, ArtifactMetadata]:
        idx = self._index_path(directory)
        if idx.is_symlink():
            return {}
        try:
            raw = json.loads(idx.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        out: dict[str, ArtifactMetadata] = {}
        for item in raw.get("artifacts", []) if isinstance(raw, dict) else []:
            try:
                meta = ArtifactMetadata.model_validate(item)
            except ValidationError:
                continue
            out[meta.name] = meta
        return out

    def _save_index(self, index: dict[str, ArtifactMetadata]) -> None:
        payload: dict[str, Any] = {
            "version": 1,
            "artifacts": [m.model_dump(mode="json") for m in index.values()],
        }
        atomic_write_text(self._index_path(), json.dumps(payload, indent=2) + "\n")

    def _path(self, name: str, *, directory: Path | None = None) -> Path:
        base = directory or self.directory
        safe = normalize_artifact_name(name)
        target = (base / safe).resolve()
        if target.parent != base.resolve():
            raise ValueError(f"Invalid artifact name {name!r}.")
        return target

    def write_artifact(
        self,
        name: str,
        content: str,
        *,
        summary: str,
        user_facing: bool = True,
        request_feedback: bool = False,
    ) -> ArtifactMetadata:
        if len(content) > MAX_ARTIFACT_CHARS:
            raise ValueError(f"Artifact is too large ({len(content):,} chars).")
        if self._ensure_root is not None:
            self._ensure_root()
        self._check_inside_root()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._check_inside_root()
        target = self._path(name)
        atomic_write_text(target, content)
        meta = ArtifactMetadata(
            name=target.name,
            summary=" ".join(summary.split())[:300],
            user_facing=user_facing,
            request_feedback=request_feedback,
            sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            created_at=datetime.now(UTC).isoformat(),
            size=len(content.encode("utf-8")),
        )
        index = self._load_index()
        index[meta.name] = meta
        self._save_index(index)
        return meta

    def _safe_present_artifact(self, base: Path, name: str) -> bool:
        try:
            safe = normalize_artifact_name(name)
        except ValueError:
            return False
        candidate = base / safe
        if candidate.is_symlink() or not candidate.is_file():
            return False
        try:
            return candidate.resolve().parent == base.resolve()
        except OSError:
            return False

    def list_artifacts(self) -> list[ArtifactMetadata]:
        """Indexed artifacts whose file still exists, newest first."""
        merged: dict[str, ArtifactMetadata] = {}
        fb = self._safe_fallback_dir()
        if fb is not None:
            for name, meta in self._load_index(fb).items():
                if self._safe_present_artifact(fb, meta.name):
                    merged[name] = meta
        if not self.directory.is_symlink() and self.directory.is_dir():
            for name, meta in self._load_index().items():
                if self._safe_present_artifact(self.directory, meta.name):
                    merged[name] = meta
        return sorted(merged.values(), key=lambda m: m.created_at, reverse=True)

    def get(self, name: str) -> ArtifactMetadata | None:
        try:
            safe = normalize_artifact_name(name)
        except ValueError:
            return None
        found = self._load_index().get(safe)
        if found is not None:
            return found
        fb = self._safe_fallback_dir()
        if fb is not None:
            return self._load_index(fb).get(safe)
        return None

    def _display_path(self, name: str) -> str:
        """`name`'s path relative to `self.root` when set, else the name."""
        if self.root is None:
            return name
        try:
            return (self.directory / name).relative_to(self.root).as_posix()
        except ValueError:
            return name

    def record_approval(
        self, name: str, *, approved_by: str = "user", file: str | None = None
    ) -> dict[str, str]:
        """Bind an approval to the artifact's current SHA-256 (`<stem>.approval.json`).

        `file` is the workspace file the approval is for when the artifact is a hashed copy
        of it (`PLAN.md` for `plan.md`); without it, the approval is for the artifact itself.
        """
        if self._ensure_root is not None:
            self._ensure_root()
        self._check_inside_root()
        meta, text = self.read_artifact(name)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._check_inside_root()
        # Materialize fallback-only artifacts into `self.directory` so `copy` always exists.
        if not (self.directory / meta.name).is_file():
            meta = self.write_artifact(
                meta.name,
                text,
                summary=meta.summary,
                user_facing=meta.user_facing,
                request_feedback=meta.request_feedback,
            )
        copy = self._display_path(meta.name)
        record = {
            "file": file or copy,
            "copy": copy,
            "artifact": meta.name,
            "sha256": meta.sha256,
            "approved_by": approved_by,
            "approved_at": datetime.now(UTC).isoformat(),
        }
        target = self.directory / f"{Path(meta.name).stem}.approval.json"
        atomic_write_text(target, json.dumps(record, indent=2) + "\n")
        return record

    def _read_from_dir(self, directory: Path, name: str) -> tuple[ArtifactMetadata, str]:
        target = self._path(name, directory=directory)
        if not target.is_file():
            raise FileNotFoundError(f"No artifact named {target.name}.")
        text = target.read_text(encoding="utf-8", errors="replace")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = self._load_index(directory).get(target.name) or ArtifactMetadata(
            name=target.name, summary="(not indexed)", sha256=digest, size=len(text)
        )
        if meta.sha256 != digest:
            meta = meta.model_copy(
                update={"summary": f"{meta.summary} (edited since written)", "sha256": digest}
            )
        return meta, text

    def read_artifact(self, name: str) -> tuple[ArtifactMetadata, str]:
        """Metadata and text; the metadata's `sha256` is re-checked against the file."""
        try:
            return self._read_from_dir(self.directory, name)
        except FileNotFoundError:
            fb = self._safe_fallback_dir()
            if fb is not None:
                return self._read_from_dir(fb, name)
            raise


__all__ = [
    "ArtifactMetadata",
    "ArtifactStore",
    "normalize_artifact_name",
    "run_artifacts_dir",
    "workspace_artifacts_dir",
]
