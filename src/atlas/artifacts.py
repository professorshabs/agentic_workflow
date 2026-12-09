"""Reviewable Markdown artifacts: `plan.md`, `design.md`, `review.md` (ADR 0002 D3).

An artifact is a Markdown file plus a metadata row holding its SHA-256, so an approval
can be bound to the exact text the human read (the same rule as
`runner.record_approval(plan_sha256=...)`). Chat sessions keep artifacts in
`<workspace>/.atlas/artifacts/`; pipeline runs keep them in `runs/<id>/artifacts/`.

Writing one publishes an `artifact_created` event so the workflow UI can list it.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from atlas.engine.edit import atomic_write_text
from atlas.schemas import StrictModel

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
    return workspace / ".atlas" / "artifacts"


def run_artifacts_dir(run_dir: Path) -> Path:
    return run_dir / "artifacts"


class ArtifactStore:
    """Markdown artifacts in one directory, indexed by `index.json`."""

    def __init__(self, directory: Path, *, root: Path | None = None) -> None:
        self.directory = Path(directory)
        # Writes must stay inside `root` (the workspace): a cloned repo can ship
        # `.atlas` as a symlink to somewhere else.
        self.root = Path(root) if root is not None else None

    def _check_inside_root(self) -> None:
        if self.root is None:
            return
        real = self.directory.resolve()
        if not real.is_relative_to(self.root.resolve()):
            raise ValueError(
                f"Refusing to write artifacts: {self.directory} resolves outside {self.root}."
            )

    def _index_path(self) -> Path:
        return self.directory / INDEX_NAME

    def _load_index(self) -> dict[str, ArtifactMetadata]:
        try:
            raw = json.loads(self._index_path().read_text(encoding="utf-8"))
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

    def _path(self, name: str) -> Path:
        safe = normalize_artifact_name(name)
        target = (self.directory / safe).resolve()
        if target.parent != self.directory.resolve():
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

    def list_artifacts(self) -> list[ArtifactMetadata]:
        """Indexed artifacts whose file still exists, newest first."""
        index = self._load_index()
        present = [m for m in index.values() if (self.directory / m.name).is_file()]
        return sorted(present, key=lambda m: m.created_at, reverse=True)

    def get(self, name: str) -> ArtifactMetadata | None:
        try:
            safe = normalize_artifact_name(name)
        except ValueError:
            return None
        return self._load_index().get(safe)

    def _display_path(self, name: str) -> str:
        """`name`'s path relative to the workspace (`.atlas/artifacts/plan.md`), else the name."""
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
        self._check_inside_root()
        meta, _text = self.read_artifact(name)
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

    def read_artifact(self, name: str) -> tuple[ArtifactMetadata, str]:
        """Metadata and text; the metadata's `sha256` is re-checked against the file."""
        target = self._path(name)
        if not target.is_file():
            raise FileNotFoundError(f"No artifact named {target.name}.")
        text = target.read_text(encoding="utf-8", errors="replace")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = self._load_index().get(target.name) or ArtifactMetadata(
            name=target.name, summary="(not indexed)", sha256=digest, size=len(text)
        )
        if meta.sha256 != digest:
            meta = meta.model_copy(update={"summary": f"{meta.summary} (edited since written)",
                                           "sha256": digest})
        return meta, text


__all__ = [
    "ArtifactMetadata",
    "ArtifactStore",
    "normalize_artifact_name",
    "run_artifacts_dir",
    "workspace_artifacts_dir",
]
