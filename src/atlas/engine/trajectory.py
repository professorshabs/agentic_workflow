"""Branching, crash-proof trajectory log (ADR 0002 B1).

Every event records its `parent_id`, and the log remembers which event is the current
leaf. `navigate_to()` moves the leaf back (a `/rewind`) without deleting anything; the
next `append()` then starts a new branch, so the earlier branch stays in the file.
`fork()` copies the current chain into a new log. Writes are append-only JSONL with an
atomically replaced `*.meta.json` (mode 0600). With `enabled=False` (`/history off`)
nothing ever touches the disk.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from atlas.engine.base import EngineModel
from atlas.engine.secrets import (
    REDACTED,
    SENSITIVE_HEADER_NAMES,
    SecretRegistry,
    active_secret_registry,
    redact_url_query,
)

_SECRET_RE = re.compile(
    r"(sk-ant-[A-Za-z0-9_\-]{12,}|sk-or-[A-Za-z0-9_\-]{12,}|sk-[A-Za-z0-9_\-]{20,}"
    r"|AIza[0-9A-Za-z_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|(?i:bearer)\s+[A-Za-z0-9._\-]{16,})"
)
_SENSITIVE_PAYLOAD_KEYS = frozenset(
    {
        "api_key", "apikey", "token", "access_token", "refresh_token", "id_token",
        "client_secret", "secret", "password", "passwd", "private_key", "credentials",
    }
)


def _redact_string(text: str, reg: SecretRegistry | None) -> str:
    cleaned = reg.mask_text(text) if reg is not None else text
    cleaned = _SECRET_RE.sub(REDACTED, cleaned)
    if "=" in cleaned or "@" in cleaned:
        cleaned = redact_url_query(cleaned)
    return cleaned


def _redact_payload(value: Any, reg: SecretRegistry | None, depth: int = 0) -> Any:
    if isinstance(value, str):
        return _redact_string(value, reg)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Path):
        return _redact_string(str(value), reg)
    if depth > 5:
        return _redact_string(str(value), reg)
    if isinstance(value, dict):
        return {
            str(k): (
                REDACTED
                if (
                    str(k).lower() in SENSITIVE_HEADER_NAMES | _SENSITIVE_PAYLOAD_KEYS
                    or str(k).lower().endswith(
                        ("_api_key", "_token", "_secret", "_password", "_private_key")
                    )
                )
                else _redact_payload(v, reg, depth + 1)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_redact_payload(v, reg, depth + 1) for v in value]
    return _redact_string(str(value), reg)


class ExecutionStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    WAITING_FOR_CONFIRMATION = "waiting_for_confirmation"
    FINISHED = "finished"
    ERROR = "error"
    STUCK = "stuck"


_S = ExecutionStatus
ALLOWED_TRANSITIONS: dict[ExecutionStatus, frozenset[ExecutionStatus]] = {
    _S.IDLE: frozenset({_S.RUNNING, _S.ERROR}),
    _S.RUNNING: frozenset(
        {_S.PAUSED, _S.WAITING_FOR_CONFIRMATION, _S.FINISHED, _S.ERROR, _S.STUCK, _S.IDLE}
    ),
    _S.PAUSED: frozenset({_S.RUNNING, _S.FINISHED, _S.ERROR, _S.IDLE}),
    _S.WAITING_FOR_CONFIRMATION: frozenset({_S.RUNNING, _S.PAUSED, _S.FINISHED, _S.ERROR}),
    _S.STUCK: frozenset({_S.RUNNING, _S.FINISHED, _S.ERROR, _S.IDLE}),
    _S.FINISHED: frozenset({_S.IDLE, _S.RUNNING}),
    _S.ERROR: frozenset({_S.IDLE, _S.RUNNING}),
}


class IllegalStateTransitionError(RuntimeError):
    pass


EventKind = Literal[
    "system", "user", "assistant", "tool_call", "tool_result", "condensation", "error", "status"
]


class TrajectoryEvent(EngineModel):
    event_id: str
    parent_id: str | None = None
    timestamp: str
    kind: EventKind
    payload: dict[str, Any] = Field(default_factory=dict)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


class TrajectoryLog:
    """Append-only event DAG with a movable leaf and a checked status machine."""

    def __init__(
        self,
        path: Path | None,
        *,
        enabled: bool = True,
        secrets: SecretRegistry | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.enabled = enabled and self.path is not None
        self.secrets = secrets
        self._events: dict[str, TrajectoryEvent] = {}
        self._order: list[str] = []
        self._leaf: str | None = None
        self._status = ExecutionStatus.IDLE
        if self.enabled and self.path is not None and self.path.is_file():
            self._load()

    # -- persistence ----------------------------------------------------------------------

    @property
    def meta_path(self) -> Path | None:
        return self.path.with_suffix(".meta.json") if self.path is not None else None

    def _redact_event(self, event: TrajectoryEvent) -> TrajectoryEvent:
        reg = self.secrets or active_secret_registry()
        safe_payload = _redact_payload(dict(event.payload), reg)
        payload = safe_payload if isinstance(safe_payload, dict) else {"value": safe_payload}
        return event.model_copy(update={"payload": payload})

    def _load(self) -> None:
        assert self.path is not None
        needs_rewrite = False
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = TrajectoryEvent.model_validate_json(line)
            except ValueError:
                needs_rewrite = True
                continue  # a torn last line after a crash is skipped, not fatal
            safe_event = self._redact_event(event)
            if safe_event.payload != event.payload:
                needs_rewrite = True
            event = safe_event
            if event.event_id not in self._events:
                self._order.append(event.event_id)
            self._events[event.event_id] = event
            self._leaf = event.event_id
        if needs_rewrite:
            # Redacting only the in-memory objects would leave historical credentials on
            # disk. Atomically replace the file with the sanitized event set before exposing
            # the loaded trajectory to resume or fork operations.
            sanitized = "".join(
                self._events[event_id].model_dump_json() + "\n" for event_id in self._order
            )
            _atomic_write_text(self.path, sanitized)
        meta = self.meta_path
        if meta is not None and meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
            disk_last = self._order[-1] if self._order else None
            tail_newer = (
                isinstance(data, dict)
                and "written_last_id" in data
                and disk_last is not None
                and data.get("written_last_id") != disk_last
            )
            leaf = data.get("leaf_event_id") if isinstance(data, dict) else None
            if not tail_newer and (leaf is None or leaf in self._events):
                self._leaf = leaf
            if isinstance(data, dict):
                with contextlib.suppress(ValueError):
                    self._status = ExecutionStatus(str(data.get("status") or "idle"))

    def _write_event(self, event: TrajectoryEvent) -> None:
        if not self.enabled or self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            fh = os.fdopen(fd, "ab")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            fh.write((event.model_dump_json() + "\n").encode("utf-8"))

    def _write_meta(self) -> None:
        if not self.enabled or self.meta_path is None:
            return
        _atomic_write_text(
            self.meta_path,
            json.dumps(
                {
                    "leaf_event_id": self._leaf,
                    "status": self._status.value,
                    "written_last_id": self._order[-1] if self._order else None,
                }
            )
            + "\n",
        )

    # -- state ------------------------------------------------------------------------------

    @property
    def leaf_event_id(self) -> str | None:
        return self._leaf

    @property
    def status(self) -> ExecutionStatus:
        return self._status

    def __len__(self) -> int:
        return len(self._order)

    def get(self, event_id: str) -> TrajectoryEvent:
        return self._events[event_id]

    def all_events(self) -> list[TrajectoryEvent]:
        """Every event on every branch, in write order."""
        return [self._events[i] for i in self._order]

    def transition(self, to: ExecutionStatus, *, reason: str = "") -> None:
        target = ExecutionStatus(to)
        if target != self._status and target not in ALLOWED_TRANSITIONS[self._status]:
            raise IllegalStateTransitionError(
                f"Cannot go from {self._status.value} to {target.value}"
                + (f" ({reason})" if reason else "")
            )
        previous = self._status
        self._status = target
        if target != previous:
            self.append("status", {"from": previous.value, "to": target.value, "reason": reason})
        else:
            self._write_meta()

    def append(self, kind: str, payload: dict[str, Any]) -> TrajectoryEvent:
        reg = self.secrets or active_secret_registry()
        safe_payload = _redact_payload(dict(payload), reg)
        event = TrajectoryEvent(
            event_id=uuid.uuid4().hex[:16],
            parent_id=self._leaf,
            timestamp=datetime.now(UTC).isoformat(),
            kind=kind,  # type: ignore[arg-type]
            payload=safe_payload if isinstance(safe_payload, dict) else {"value": safe_payload},
        )
        self._events[event.event_id] = event
        self._order.append(event.event_id)
        self._leaf = event.event_id
        self._write_event(event)
        self._write_meta()
        return event

    def _chain(self, leaf: str | None) -> list[TrajectoryEvent]:
        chain: list[TrajectoryEvent] = []
        seen: set[str] = set()
        cursor = leaf
        while cursor is not None and cursor not in seen:
            seen.add(cursor)
            event = self._events.get(cursor)
            if event is None:
                break
            chain.append(event)
            cursor = event.parent_id
        chain.reverse()
        return chain

    def rebuild_view(self) -> list[TrajectoryEvent]:
        """The active branch: root to `leaf_event_id`."""
        return self._chain(self._leaf)

    def navigate_to(self, event_id: str | None) -> list[TrajectoryEvent]:
        """Move the leaf (`/rewind`). Nothing is deleted; the next append branches off."""
        if event_id is not None and event_id not in self._events:
            raise KeyError(f"Unknown event {event_id!r}")
        self._leaf = event_id
        self._write_meta()
        return self.rebuild_view()

    def fork(
        self, *, at_event_id: str | None = None, new_path: Path | None = None
    ) -> TrajectoryLog:
        """A new log holding the chain up to `at_event_id` (default: the current leaf)."""
        leaf = at_event_id if at_event_id is not None else self._leaf
        if leaf is not None and leaf not in self._events:
            raise KeyError(f"Unknown event {leaf!r}")
        child = TrajectoryLog(
            new_path,
            enabled=self.enabled and new_path is not None,
            secrets=self.secrets,
        )
        for event in self._chain(leaf):
            safe_event = child._redact_event(event)
            child._events[safe_event.event_id] = safe_event
            child._order.append(safe_event.event_id)
            child._leaf = safe_event.event_id
            child._write_event(safe_event)
        child._write_meta()
        return child

    def render_resume_transcript(self, *, max_chars: int = 8_000) -> str:
        """A compact text replay of the active branch, newest kept when over budget."""
        lines: list[str] = []
        for event in self.rebuild_view():
            payload = self._redact_event(event).payload
            if event.kind in ("user", "assistant", "system"):
                text = str(payload.get("content") or payload.get("text") or "")
                lines.append(f"[{event.kind}] {text}")
            elif event.kind == "tool_call":
                lines.append(f"[tool_call] {payload.get('name')} {payload.get('arguments', '')}")
            elif event.kind == "tool_result":
                text = str(payload.get("content") or "")
                lines.append(f"[tool_result] {payload.get('name', '')}: {text[:400]}")
            elif event.kind == "condensation":
                lines.append(f"[summary] {str(payload.get('summary') or '')[:1200]}")
            elif event.kind == "error":
                lines.append(f"[error] {payload.get('message', '')}")
        text = "\n".join(lines)
        if len(text) <= max_chars:
            return text
        return "[... earlier events omitted ...]\n" + text[-(max_chars - 40) :]


__all__ = [
    "ALLOWED_TRANSITIONS",
    "ExecutionStatus",
    "IllegalStateTransitionError",
    "TrajectoryEvent",
    "TrajectoryLog",
]
