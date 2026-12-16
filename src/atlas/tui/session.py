"""UUID-keyed session persistence under `~/.atlas/sessions/` with zero repo clutter."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field

from atlas.engine.secrets import redact
from atlas.engine.trajectory import TrajectoryLog
from atlas.local_bootstrap import atlas_home
from atlas.schemas import StrictModel

if TYPE_CHECKING:
    from .drivers import DriverTurnResult


class SessionMetadata(StrictModel):
    """Persistent metadata for one interactive Atlas CLI session."""

    session_id: str
    cwd: str
    created_at: str
    updated_at: str
    title: str = ""
    driver: str = "gemma"
    # Effort level for the chat model (None: `chat.effort`, default medium). See tui/effort.py.
    effort: str | None = None
    permissions: str = "ask"
    config_path: str = ""
    supervisors: list[str] | None = None
    linked_runs: list[str] = Field(default_factory=list)
    harness_sessions: dict[str, str] = Field(default_factory=dict)
    # Latest cumulative usage snapshot per `<harness>:<harness_session_id>` so resumed
    # `claude -p --resume` and `agy -p --conversation` turns record per-turn deltas.
    harness_usage_totals: dict[str, dict[str, Any]] = Field(default_factory=dict)
    active_skills: list[str] = Field(default_factory=list)
    # Session approvals for shell commands (docs/SESSION_COMMAND_APPROVALS.md).
    allowed_commands: list[str] = Field(default_factory=list)
    auto_run_commands: bool = False
    # Session approval for web pages (docs/SUPERVISE_SESSION_DESIGN.md, Phase 2).
    allow_web: bool = False
    # Folders added with `/add-dir`, reachable by every model (copied, diff approved).
    extra_dirs: list[str] = Field(default_factory=list)
    # Session supervision (docs/SUPERVISE_SESSION_DESIGN.md): models, focus, merger.
    auto_supervise: list[str] = Field(default_factory=list)
    auto_supervise_focus: str = ""
    auto_supervise_merger: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    api_cost_usd: float | None = None
    total_calls: int = 0
    turn_count: int = 0
    # Newest transcript record on the active branch (`/rewind` moves it back; B1).
    leaf_event_id: str | None = None
    # True when `/rewind` moved back before turn 1 so reloading stays empty.
    head_is_empty: bool = False
    # Opt-in git worktree state so `atlas -c` / `--resume` can reattach preserved worktrees.
    worktree_active: bool = False
    worktree_base_commit: str | None = None
    # Owning session whose `<session_id>/worktree` directory & base ref are in use (carried
    # across `/clear` while a worktree stays active).
    worktree_owner_session_id: str | None = None
    # Set on an old session when `/clear` transfers its active worktree to a newer session,
    # preventing explicit `atlas --resume <old_id>` from reattaching or deleting it.
    worktree_transferred_to: str | None = None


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


def active_branch(
    entries: list[dict[str, Any]],
    leaf: str | None,
    *,
    head_is_empty: bool = False,
) -> list[dict[str, Any]]:
    """Records on the branch ending at `leaf` (records without ids are always kept)."""
    if head_is_empty:
        return []
    if leaf is None or not any(e.get("event_id") for e in entries):
        return entries
    by_id = {e["event_id"]: e for e in entries if e.get("event_id")}
    keep: set[str] = set()
    cursor: str | None = leaf
    while cursor is not None and cursor in by_id and cursor not in keep:
        keep.add(cursor)
        parent = by_id[cursor].get("parent_id")
        cursor = str(parent) if parent else None
    return [e for e in entries if not e.get("event_id") or e["event_id"] in keep]


class SessionStore:
    """Directory-scan session store under `~/.atlas/sessions/<uuid>/`."""

    def __init__(self, root: Path | None = None, *, history_enabled: bool = True) -> None:
        self.root = (root if root is not None else atlas_home() / "sessions").expanduser()
        self.history_enabled = history_enabled
        self._leaf: dict[str, str | None] = {}
        self._empty: dict[str, bool] = {}

    def leaf_event_id(self, session_id: str) -> str | None:
        return self._leaf.get(session_id)

    def is_head_empty(self, session_id: str) -> bool:
        return bool(self._empty.get(session_id, False))

    def trajectory(self, session_id: str) -> TrajectoryLog:
        """Full engine event DAG (tool calls, results, condensations) for this session.

        Writes nothing while history is off.
        """
        path = self.session_dir(session_id) / "trajectory.jsonl"
        return TrajectoryLog(path, enabled=self.history_enabled)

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
        if meta.session_id in self._leaf:
            meta.leaf_event_id = self._leaf[meta.session_id]
        if meta.session_id in self._empty:
            meta.head_is_empty = self._empty[meta.session_id]
        sdir = self.session_dir(meta.session_id)
        _atomic_write_json(sdir / "session.json", meta.model_dump(mode="json"))

    def append_event(self, session_id: str, kind: str, **payload: Any) -> str | None:
        """Append a transcript record stamped with `event_id`/`parent_id`; returns its id."""
        if not self.history_enabled:
            return None
        sdir = self.session_dir(session_id)
        _ensure_dir_0700(sdir)
        tpath = sdir / "transcript.jsonl"
        event_id = uuid.uuid4().hex[:16]
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "kind": kind,
            **_redact_payload(payload),
            "event_id": event_id,
            "parent_id": self._leaf.get(session_id),
        }
        self._leaf[session_id] = event_id
        self._empty[session_id] = False
        line = json.dumps(record, ensure_ascii=False) + "\n"
        fd = os.open(str(tpath), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        return event_id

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

    def navigate_to(self, session_id: str, event_id: str | None) -> None:
        """Move the session's leaf (`/rewind`). Nothing is deleted; the next turn branches."""
        self._leaf[session_id] = event_id
        self._empty[session_id] = event_id is None

    def fork_session(
        self, meta: SessionMetadata, entries: list[dict[str, Any]], *, title: str = ""
    ) -> SessionMetadata:
        """A new session holding `entries` (the active branch), engine trajectory included."""
        child = self.create_session(
            cwd=Path(meta.cwd),
            driver=meta.driver,
            permissions=meta.permissions,
            config_path=meta.config_path,
        )
        child.title = title or (f"fork of {meta.title}" if meta.title else "fork")
        child.turn_count = meta.turn_count
        child.active_skills = list(meta.active_skills)
        empty = self.is_head_empty(meta.session_id) or not entries
        child.head_is_empty = empty
        self._empty[child.session_id] = empty
        if not self.history_enabled:
            return child
        self.replace_transcript(child.session_id, entries)
        ids = [str(e["event_id"]) for e in entries if e.get("event_id")]
        self._leaf[child.session_id] = None if empty else (ids[-1] if ids else None)
        parent_log = self.trajectory(meta.session_id)
        if len(parent_log):
            parent_log.fork(new_path=self.session_dir(child.session_id) / "trajectory.jsonl")
        self.save_metadata(child)
        return child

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
        transcript = self.read_transcript(resolved)
        ids = [e.get("event_id") for e in transcript if e.get("event_id")]
        self._empty[resolved] = bool(meta.head_is_empty)
        self._leaf[resolved] = (
            None if meta.head_is_empty else (meta.leaf_event_id or (str(ids[-1]) if ids else None))
        )
        return meta, active_branch(
            transcript,
            self._leaf[resolved],
            head_is_empty=self._empty[resolved],
        )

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


_CUMULATIVE_HARNESSES = frozenset({"claude_code", "agy", "antigravity"})


def delta_harness_turn_usage(
    meta: SessionMetadata,
    res: DriverTurnResult,
    *,
    prices: Mapping[str, Mapping[str, Any]] | None = None,
) -> DriverTurnResult:
    """Convert cumulative resumed harness usage envelopes into per-turn deltas.

    Both `claude -p --resume` (`modelUsage` / `total_cost_usd`) and `agy -p --conversation`
    (`usage`) report cumulative running totals for the resumed conversation. Keying snapshots
    by `<harness>:<harness_session_id>` on `SessionMetadata` lets resumed turns (including
    after `atlas -c`) record exact per-turn deltas while leaving fresh sessions and
    non-monotonic/constant per-turn fixtures intact.
    """
    if res.harness not in _CUMULATIVE_HARNESSES or not res.harness_session_id:
        return res
    cur_prompt = int(res.prompt_tokens or 0)
    cur_comp = int(res.completion_tokens or 0)
    cur_cached = int(res.cached_tokens or 0)
    cur_reason = int(res.reasoning_tokens or 0)
    cur_total = int(res.total_tokens or (cur_prompt + cur_comp))
    no_cost = (res.cost_usd is None or res.cost_usd <= 0.0) and (
        res.api_cost_usd is None or res.api_cost_usd <= 0.0
    )
    if cur_prompt <= 0 and cur_comp <= 0 and cur_total <= 0 and no_cost:
        return res

    key = f"{res.harness}:{res.harness_session_id}"
    current_snapshot: dict[str, Any] = {
        "prompt_tokens": cur_prompt,
        "completion_tokens": cur_comp,
        "cached_tokens": cur_cached,
        "reasoning_tokens": cur_reason,
        "total_tokens": cur_total,
        "cost_usd": res.cost_usd,
        "api_cost_usd": res.api_cost_usd,
    }
    prev = meta.harness_usage_totals.get(key)
    if prev is None:
        meta.harness_usage_totals[key] = current_snapshot
        if res.total_tokens == 0 and cur_total > 0:
            return dataclasses.replace(res, total_tokens=cur_total)
        return res

    prev_prompt = int(prev.get("prompt_tokens") or 0)
    prev_comp = int(prev.get("completion_tokens") or 0)
    prev_cached = int(prev.get("cached_tokens") or 0)
    prev_reason = int(prev.get("reasoning_tokens") or 0)
    prev_total = int(prev.get("total_tokens") or (prev_prompt + prev_comp))
    prev_cost = prev.get("cost_usd")
    prev_api = prev.get("api_cost_usd")

    # `price_list` estimates (e.g. agy) are non-monotonic when cache_read jumps between turns,
    # so never gate token deltaing on estimated `api_cost_usd`; recompute from delta tokens.
    estimated_api_cost = res.api_cost_source == "price_list" or (
        res.harness in ("agy", "antigravity") and res.cost_usd is None
    )
    cost_ok = prev_cost is None or res.cost_usd is None or (res.cost_usd + 1e-9 >= float(prev_cost))
    api_ok = (
        True
        if estimated_api_cost
        else (
            prev_api is None
            or res.api_cost_usd is None
            or (res.api_cost_usd + 1e-9 >= float(prev_api))
        )
    )
    monotonic = (
        cur_total >= prev_total
        and cur_prompt >= prev_prompt
        and cur_comp >= prev_comp
        and cost_ok
        and api_ok
    )
    cost_increased = (
        res.cost_usd is not None
        and prev_cost is not None
        and res.cost_usd > float(prev_cost) + 1e-9
    ) or (
        not estimated_api_cost
        and res.api_cost_usd is not None
        and prev_api is not None
        and res.api_cost_usd > float(prev_api) + 1e-9
    )
    strictly_increased = (
        cur_total > prev_total
        or cur_prompt > prev_prompt
        or cur_comp > prev_comp
        or cost_increased
    )
    if not monotonic:
        # Smaller per-turn envelope (e.g. older CLI or reset conversation): treat as per-turn.
        meta.harness_usage_totals[key] = current_snapshot
        return res
    if not strictly_increased:
        # Identical constant snapshot (e.g. static test fixture): avoid zeroing out tokens.
        return res

    delta_prompt = max(0, cur_prompt - prev_prompt)
    delta_comp = max(0, cur_comp - prev_comp)
    delta_cached = max(0, cur_cached - prev_cached)
    delta_reason = max(0, cur_reason - prev_reason)
    delta_total = max(0, cur_total - prev_total)
    delta_cost = (
        round(max(0.0, res.cost_usd - float(prev_cost)), 6)
        if res.cost_usd is not None and prev_cost is not None
        else res.cost_usd
    )
    delta_api: float | None
    if estimated_api_cost:
        if res.api_cost_usd is None and prices is None:
            delta_api = None
        else:
            from atlas.telemetry import api_equivalent_cost

            recomputed, _ = api_equivalent_cost(
                {
                    "used_model": res.model,
                    "prompt_tokens": delta_prompt,
                    "completion_tokens": delta_comp,
                    "cached_tokens": delta_cached,
                    "reasoning_tokens": delta_reason,
                    "total_tokens": delta_total,
                    "cost_usd": None,
                    "cost_source": res.cost_source,
                },
                prices,
            )
            delta_api = recomputed
    else:
        delta_api = (
            round(max(0.0, res.api_cost_usd - float(prev_api)), 6)
            if res.api_cost_usd is not None and prev_api is not None
            else res.api_cost_usd
        )
    # Preserve prior cost baselines across a transient None-cost turn.
    meta.harness_usage_totals[key] = {
        **current_snapshot,
        "cost_usd": res.cost_usd if res.cost_usd is not None else prev_cost,
        "api_cost_usd": res.api_cost_usd if res.api_cost_usd is not None else prev_api,
    }
    return dataclasses.replace(
        res,
        prompt_tokens=delta_prompt,
        completion_tokens=delta_comp,
        cached_tokens=delta_cached,
        reasoning_tokens=delta_reason,
        total_tokens=delta_total,
        cost_usd=delta_cost,
        api_cost_usd=delta_api,
    )
