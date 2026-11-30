"""UUID-keyed session persistence under `~/.atlas/sessions/` with zero repo clutter."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from atlas.events import redact
from atlas.local_bootstrap import atlas_home
from atlas.schemas import StrictModel


class SessionMetadata(StrictModel):
    """Persistent metadata for one interactive Atlas CLI session."""

    session_id: str
    cwd: str
    created_at: str
    updated_at: str
    title: str = ""
    driver: str = "gemma"
    permissions: str = "ask"
    config_path: str = ""
    linked_runs: list[str] = Field(default_factory=list)
    harness_sessions: dict[str, str] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    api_cost_usd: float | None = None
    total_calls: int = 0
    turn_count: int = 0


def _ensure_dir_0700(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _redact_payload(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        return redact(value, 16_000)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth > 4:
        return redact(str(value), 400)
    if isinstance(value, dict):
        return {str(k): _redact_payload(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_payload(v, depth + 1) for v in value]
    return redact(str(value), 1000)


class SessionStore:
    """Directory-scan session store under `~/.atlas/sessions/<uuid>/`."""

    def __init__(self, root: Path | None = None, *, history_enabled: bool = True) -> None:
        self.root = (root if root is not None else atlas_home() / "sessions").expanduser()
        self.history_enabled = history_enabled

    def session_dir(self, session_id: str) -> Path:
        safe = session_id.strip()
        if not safe or "/" in safe or "\\" in safe or ".." in safe:
            raise ValueError(f"Invalid session ID: {session_id!r}")
        return self.root / safe

    def create_session(
        self,
        *,
        cwd: Path,
        driver: str = "gemma",
        permissions: str = "ask",
        config_path: str = "",
        session_id: str | None = None,
    ) -> SessionMetadata:
        now = datetime.now(UTC).isoformat()
        meta = SessionMetadata(
            session_id=session_id or str(uuid.uuid4()),
            cwd=str(cwd.resolve()),
            created_at=now,
            updated_at=now,
            driver=driver,
            permissions=permissions,
            config_path=config_path,
        )
        if self.history_enabled:
            self.save_metadata(meta)
        return meta

    def save_metadata(self, meta: SessionMetadata) -> None:
        if not self.history_enabled:
            return
        meta.updated_at = datetime.now(UTC).isoformat()
        sdir = self.session_dir(meta.session_id)
        _atomic_write_json(sdir / "session.json", meta.model_dump(mode="json"))

    def append_event(self, session_id: str, kind: str, **payload: Any) -> None:
        if not self.history_enabled:
            return
        sdir = self.session_dir(session_id)
        _ensure_dir_0700(sdir)
        tpath = sdir / "transcript.jsonl"
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "kind": kind,
            **_redact_payload(payload),
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        fd = os.open(str(tpath), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)

    def read_transcript(self, session_id: str) -> list[dict[str, Any]]:
        tpath = self.session_dir(session_id) / "transcript.jsonl"
        if not tpath.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for raw_line in tpath.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                entries.append(parsed)
        return entries

    def replace_transcript(self, session_id: str, entries: list[dict[str, Any]]) -> None:
        if not self.history_enabled:
            return
        sdir = self.session_dir(session_id)
        _ensure_dir_0700(sdir)
        tpath = sdir / "transcript.jsonl"
        lines = [json.dumps(_redact_payload(e), ensure_ascii=False) for e in entries]
        body = ("\n".join(lines) + "\n") if lines else ""
        fd, tmp_name = tempfile.mkstemp(prefix=".transcript.", dir=str(sdir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            with contextlib.suppress(OSError):
                os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, tpath)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def disable_history(self, session_id: str) -> None:
        """Forget the current persisted session before switching to ephemeral mode."""
        sdir = self.session_dir(session_id)
        if sdir.is_symlink():
            raise ValueError(f"Refusing to remove symlinked session directory: {sdir}")
        if sdir.exists():
            shutil.rmtree(sdir)
        self.history_enabled = False

    def resolve_session_id(self, prefix_or_id: str) -> str:
        token = prefix_or_id.strip()
        if not token:
            raise FileNotFoundError("Empty session ID.")
        exact = self.session_dir(token) / "session.json"
        if exact.is_file():
            return token
        if not self.root.is_dir():
            raise FileNotFoundError(f"Session not found: {prefix_or_id}")
        matches = [
            d.name
            for d in sorted(self.root.iterdir())
            if d.is_dir() and d.name.startswith(token) and (d / "session.json").is_file()
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous session prefix '{prefix_or_id}' matches {len(matches)} sessions."
            )
        raise FileNotFoundError(f"Session not found: {prefix_or_id}")

    def load_session(self, session_id: str) -> tuple[SessionMetadata, list[dict[str, Any]]]:
        resolved = self.resolve_session_id(session_id)
        meta_path = self.session_dir(resolved) / "session.json"
        meta = SessionMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        return meta, self.read_transcript(resolved)

    def list_sessions(self, *, cwd: Path | None = None) -> list[SessionMetadata]:
        if not self.root.is_dir():
            return []
        cwd_norm = str(cwd.resolve()) if cwd is not None else None
        items: list[SessionMetadata] = []
        for entry in self.root.iterdir():
            meta_file = entry / "session.json"
            if not entry.is_dir() or not meta_file.is_file():
                continue
            try:
                meta = SessionMetadata.model_validate_json(
                    meta_file.read_text(encoding="utf-8")
                )
            except Exception:
                continue
            if cwd_norm is not None and meta.cwd != cwd_norm:
                continue
            items.append(meta)
        items.sort(key=lambda m: m.updated_at, reverse=True)
        return items

    def latest_for_cwd(self, cwd: Path) -> SessionMetadata | None:
        sessions = self.list_sessions(cwd=cwd)
        return sessions[0] if sessions else None


def record_usage_on_session(
    meta: SessionMetadata,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    total_tokens: int = 0,
    cost_usd: float | None = None,
    api_cost_usd: float | None = None,
    calls: int = 1,
) -> None:
    meta.prompt_tokens += int(prompt_tokens)
    meta.completion_tokens += int(completion_tokens)
    meta.cached_tokens += int(cached_tokens)
    meta.reasoning_tokens += int(reasoning_tokens)
    meta.total_tokens += int(total_tokens or (prompt_tokens + completion_tokens))
    meta.total_calls += int(calls)
    if cost_usd is not None:
        meta.cost_usd = round((meta.cost_usd or 0.0) + float(cost_usd), 6)
    if api_cost_usd is not None:
        meta.api_cost_usd = round((meta.api_cost_usd or 0.0) + float(api_cost_usd), 6)
