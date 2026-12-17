"""Long-lived Claude Code chat sessions over stream-json stdio (ROADMAP Phase B).

One `claude -p --input-format stream-json --output-format stream-json` process serves
consecutive chat turns while Claude works in the user's folder itself (a trusted folder or a
worktree), so a turn no longer pays for starting the CLI, its MCP servers and the approval
bridge, and a message can be sent while a turn runs (`steer`). Atlas stays SDK-free: this is
the CLI's documented stdio protocol. Design: docs/CLAUDE_LIVE_SESSION_DESIGN.md.

What the protocol does (measured on `claude 2.1.332` against a mock API):

- A turn is one NDJSON frame on stdin, `{"type":"user","message":{"role":"user",...}}`. Each
  turn re-emits `system/init`, streams its events and ends with a `result` envelope; the
  process then waits for the next frame.
- `modelUsage` and `total_cost_usd` in `result` are running totals for the conversation (also
  across `--resume`), as for one-shot `--resume` turns: `delta_harness_turn_usage` turns them
  into per-turn numbers.
- With `--replay-user-messages` every user frame is echoed (`isReplay: true`) when Claude takes
  it. A frame written while a turn runs (a steer) joins that turn after its next tool result,
  or, if the turn ends first, runs as a turn of its own with a second `result`. Frames queued
  together may come back as one echo, joined with newlines.
- `--resume` of an unknown conversation prints an error `result` before reading stdin and exits
  1 ("No conversation found with session ID:" on stderr).
- SIGINT stops a running turn and exits; an idle process exits at once and `--resume` keeps the
  conversation.

So a turn ends at a `result` only once every steer written during it has been echoed; if one
never is, the process is retired and the next turn resumes the conversation in a new one.
A turn that is cancelled, times out or fails also retires the process, so frames of a
half-finished turn can never be read as the next turn's.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atlas.schemas import AuthMode

from .approval_bridge import ApprovalBridge, ApprovalDecision, ApprovalHandler, ApprovalRequest
from .base import HarnessError, HarnessInvocationResult, HarnessUnavailableError
from .claude_code import (
    ALLOWED_EFFORT_LEVELS,
    ALLOWED_WORKSPACE_TOOLS,
    APPROVED_TOOLS,
    CLAUDE_CONVERSATION_NOT_FOUND,
    ClaudeCodeAdapter,
    _claude_env,
    _claude_failure,
    _extract_claude_text_and_usage,
    _parse_claude_stream_event,
    _parse_claude_stream_meta_event,
    _resolved_auth_mode,
)
from .process_group import (
    IdleTimeoutError,
    default_pid_registry_path,
    spawn_in_group,
    stop_group,
)
from .quota_guard import DEFAULT_QUOTA_GUARD

CLI_NAME = "Claude Code CLI"
# How long a turn waits, after its `result`, for Claude to take a steer it hasn't echoed yet.
DEFAULT_STEER_SETTLE_SECONDS = 10.0
_STDOUT_LIMIT = 16 * 1024 * 1024
_STDERR_TAIL_BYTES = 64 * 1024
# The longest single wait on stdout, so timeouts are re-checked even when nothing arrives.
_POLL_SECONDS = 5.0


# `spawn_fn(args, *, cwd, env)` returns an `asyncio.subprocess.Process` (tests pass fakes);
# `terminate_fn(proc)` stops it.
SpawnFn = Callable[..., Awaitable[Any]]
TerminateFn = Callable[[Any], Awaitable[Any]]


def _canonical_mcp_json(servers: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(servers), sort_keys=True, separators=(",", ":")) if servers else ""


@dataclass(frozen=True)
class ClaudeLiveConfig:
    """Everything a live `claude` process was started with.

    Two turns can share a process only when their configs are equal; any change (`/model`,
    `/effort`, `/permissions`, `/add-dir`, a new skill folder, trust or worktree) starts a new
    process that resumes the same conversation. Lists are kept as tuples and paths resolved,
    so equal settings compare equal. `owner` (the Atlas session and chat model) is not a CLI
    flag: a turn of another owner (after `/clear`, `/resume`, `/fork`) never continues this
    process's conversation, even without a session id.
    """

    model: str
    cwd: Path
    permission_mode: str = "acceptEdits"
    tools: tuple[str, ...] = ALLOWED_WORKSPACE_TOOLS
    allowed_tools: tuple[str, ...] = ()
    disallowed_tools: tuple[str, ...] = ()
    add_dirs: tuple[Path, ...] = ()
    effort: str | None = None
    sandbox: bool = True
    auth: str = "subscription"
    has_approver: bool = False
    # The extra MCP servers as canonical JSON (see `mcp_json`), so the config stays hashable.
    extra_mcp_json: str = field(default="", repr=False)  # holds the MCP server's token
    owner: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "cwd", Path(self.cwd).expanduser().resolve())
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "allowed_tools", tuple(self.allowed_tools))
        object.__setattr__(self, "disallowed_tools", tuple(self.disallowed_tools))
        object.__setattr__(
            self, "add_dirs", tuple(Path(d).expanduser().resolve() for d in self.add_dirs)
        )

    @staticmethod
    def mcp_json(servers: Mapping[str, Any] | None) -> str:
        """Canonical JSON for `extra_mcp_json` (empty when there are no extra servers)."""
        return _canonical_mcp_json(servers)

    def mcp_servers(self) -> dict[str, dict[str, Any]]:
        if not self.extra_mcp_json:
            return {}
        parsed = json.loads(self.extra_mcp_json)
        return parsed if isinstance(parsed, dict) else {}

    def validate(self) -> None:
        """Apply the same tool rules as `ClaudeCodeAdapter.run_chat_turn`."""
        if self.effort is not None and self.effort not in ALLOWED_EFFORT_LEVELS:
            raise ValueError(
                f"Unsupported Claude Code effort level '{self.effort}'; expected one of "
                f"{sorted(ALLOWED_EFFORT_LEVELS)}"
            )
        permitted = set(ALLOWED_WORKSPACE_TOOLS) | (
            set(APPROVED_TOOLS) if self.has_approver else set()
        )
        not_permitted = [t for t in self.tools if t not in permitted]
        if not_permitted:
            raise ValueError(f"Claude live session disallowed tools: {not_permitted}")
        if any(t in APPROVED_TOOLS for t in self.allowed_tools):
            raise ValueError("Commands and web tools need the user's approval; don't pre-allow.")

    def cli_args(self, binary: str, *, resume: str | None) -> list[str]:
        """The `claude` command line, before the approval bridge or MCP config flags."""
        cmd = [
            binary,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--replay-user-messages",
            "--model",
            self.model,
            *(["--effort", self.effort] if self.effort is not None else []),
            *(["--resume", resume] if resume else []),
            "--permission-mode",
            self.permission_mode,
            *(["--allowedTools", ",".join(self.allowed_tools)] if self.allowed_tools else []),
            *(["--disallowedTools", *self.disallowed_tools] if self.disallowed_tools else []),
            *(["--restricted"] if self.sandbox else []),
            "--tools",
            ",".join(self.tools),
        ]
        for directory in self.add_dirs:
            cmd.extend(["--add-dir", str(directory)])
        return cmd


async def _deny_outside_turn(request: ApprovalRequest) -> ApprovalDecision:
    """The bridge's answer when no turn is running: a stray request is never allowed."""
    del request
    return ApprovalDecision(False, "No Atlas turn is running; ask again in the next turn.")


def _user_frame(text: str) -> bytes:
    frame = {"type": "user", "message": {"role": "user", "content": text}}
    return (json.dumps(frame) + "\n").encode("utf-8")


def _replay_text(obj: Mapping[str, Any]) -> str:
    msg = obj.get("message")
    content = msg.get("content") if isinstance(msg, Mapping) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, Mapping) and block.get("type") == "text"
        )
    return ""


def _norm(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


async def _spawn_live_process(
    args: list[str], *, cwd: Path, env: dict[str, str], registry_path: Path
) -> asyncio.subprocess.Process:
    return await spawn_in_group(
        *args,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=_STDOUT_LIMIT,
        registry_path=registry_path,
    )


async def _stop_live_process(proc: asyncio.subprocess.Process, *, registry_path: Path) -> None:
    # SIGINT first: Claude stops a running turn and exits; an idle process exits at once.
    await stop_group(
        proc,
        interrupt_grace=3.0,
        term_grace=2.0,
        prefer_sigint=True,
        registry_path=registry_path,
    )


class _ResumeNotFound(Exception):
    """`--resume <id>` named a conversation this `claude` doesn't have."""


@dataclass
class LiveTurnOutcome:
    """What one live turn produced (texts of every `result`, the last envelope)."""

    text: str
    envelope: dict[str, Any]
    session_id: str | None
    retire: bool = False
    results: int = 1


@dataclass
class _TurnState:
    frames: list[str] = field(default_factory=list)
    taken: int = 0  # frames[:taken] were echoed (taken) by Claude
    steers: list[str] = field(default_factory=list)

    def steers_pending(self) -> bool:
        return len(self.frames) > 1 and self.taken < len(self.frames)

    def take(self, echoed: str) -> None:
        """Mark the frames one echo stands for, in order (several may come back as one)."""
        remaining = len(self.frames) - self.taken
        if remaining <= 0:
            return
        target = _norm(echoed)
        for count in range(remaining, 0, -1):
            joined = "\n".join(self.frames[self.taken : self.taken + count])
            if _norm(joined) == target:
                self.taken += count
                return
        # Claude may wrap a steer in its own words but keeps the text: such an echo takes the
        # oldest frame. An echo holding no frame's text takes nothing, so a stray message can
        # never end a turn early (the steer then stays pending and the process is retired).
        oldest = _norm(self.frames[self.taken])
        if oldest and oldest in target:
            self.taken += 1

    def unacknowledged_steers(self) -> int:
        return max(0, len(self.frames) - max(self.taken, 1))


class ClaudeLiveSession:
    """One running `claude -p --input-format stream-json` process and its approval bridge."""

    def __init__(
        self,
        config: ClaudeLiveConfig,
        *,
        binary: str,
        spawn_fn: SpawnFn,
        terminate_fn: TerminateFn,
        steer_settle_seconds: float = DEFAULT_STEER_SETTLE_SECONDS,
    ) -> None:
        self.config = config
        self.binary = binary
        self.session_id: str | None = None
        self._spawn_fn = spawn_fn
        self._terminate_fn = terminate_fn
        self._steer_settle = steer_settle_seconds
        self._proc: Any = None
        self._bridge: ApprovalBridge | None = None
        self._stack = contextlib.AsyncExitStack()
        self._stderr_tail = bytearray()
        # stderr since the previous turn ended: only this is used to explain an error.
        self._turn_stderr = bytearray()
        self._close_task: asyncio.Future[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._activity = time.monotonic()
        self._turn_lock = asyncio.Lock()
        self._turn: _TurnState | None = None
        self._closed = False
        self.auth_mode: AuthMode = "subscription"

    @property
    def alive(self) -> bool:
        proc = self._proc
        return not self._closed and proc is not None and proc.returncode is None

    @property
    def queued_steer_count(self) -> int:
        """Steers written during the running turn that Claude hasn't taken yet."""
        turn = self._turn
        return turn.unacknowledged_steers() if turn is not None else 0

    def stderr_tail(self) -> str:
        """The last 64 KB of stderr over the process's whole life (for diagnostics)."""
        return bytes(self._stderr_tail).decode("utf-8", errors="replace")

    def _turn_stderr_text(self) -> str:
        return bytes(self._turn_stderr).decode("utf-8", errors="replace")

    async def start(self, *, resume: str | None) -> None:
        """Start the process (and the approval bridge); `resume` continues that conversation."""
        self.config.validate()
        env = _claude_env(self.config.auth)
        self.auth_mode = _resolved_auth_mode(self.config.auth, env)
        cmd = self.config.cli_args(self.binary, resume=resume)
        mcp_servers = self.config.mcp_servers()
        try:
            if self.config.has_approver:
                bridge = await self._stack.enter_async_context(
                    ApprovalBridge(_deny_outside_turn, extra_mcp_servers=mcp_servers or None)
                )
                self._bridge = bridge
                cmd.extend(bridge.claude_args())
                env = {**env, **bridge.claude_env()}
            elif mcp_servers:
                mcp_dir = Path(tempfile.mkdtemp(prefix="atlas-mcp-live-"))
                self._stack.callback(shutil.rmtree, mcp_dir, True)
                cfg_file = mcp_dir / "mcp.json"
                fd = os.open(cfg_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump({"mcpServers": mcp_servers}, fh)
                cmd.extend(["--mcp-config", str(cfg_file)])
            try:
                self._proc = await self._spawn_fn(cmd, cwd=self.config.cwd, env=env)
            except OSError as exc:
                raise HarnessUnavailableError(f"Could not start {CLI_NAME}: {exc}") from exc
        except BaseException:
            self._closed = True
            await self._stack.aclose()
            raise
        self.session_id = resume
        self._activity = time.monotonic()
        self._stderr_task = asyncio.ensure_future(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        stream = getattr(self._proc, "stderr", None)
        if stream is None:
            return
        with contextlib.suppress(Exception):
            while True:
                chunk = await stream.read(65536)
                if not chunk:
                    return
                self._activity = time.monotonic()
                for buf in (self._stderr_tail, self._turn_stderr):
                    buf.extend(chunk)
                    if len(buf) > _STDERR_TAIL_BYTES:
                        del buf[: len(buf) - _STDERR_TAIL_BYTES]

    def _paused_seconds(self) -> float:
        return self._bridge.paused_seconds() if self._bridge is not None else 0.0

    def steer(self, text: str) -> bool:
        """Send `text` to Claude while a turn runs; False when no turn is running."""
        turn = self._turn
        proc = self._proc
        if turn is None or not self.alive or not text.strip() or proc.stdin is None:
            return False
        try:
            proc.stdin.write(_user_frame(text))
        except (BrokenPipeError, ConnectionResetError, RuntimeError, OSError):
            return False
        turn.frames.append(text)
        turn.steers.append(text)
        return True

    async def run_turn(
        self,
        prompt_text: str,
        *,
        approver: ApprovalHandler | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        timeout_seconds: float = 7200.0,
        idle_timeout_seconds: float | None = None,
    ) -> LiveTurnOutcome:
        """Send one turn and read it to its end. Any failure retires the process."""
        if approver is not None and not self.config.has_approver:
            raise ValueError("This live session was started without an approval bridge.")
        async with self._turn_lock:
            if not self.alive:
                raise HarnessError(f"{CLI_NAME} live session is not running.")
            bridge = self._bridge
            if bridge is not None:
                bridge.handler = approver if approver is not None else _deny_outside_turn
                bridge.requests.clear()  # the bridge lives for the session: keep this turn's
                bridge.denied.clear()
            self._turn = _TurnState(frames=[prompt_text])
            try:
                outcome = await self._read_turn(
                    prompt_text,
                    on_text_delta=on_text_delta,
                    on_event=on_event,
                    timeout_seconds=timeout_seconds,
                    idle_timeout_seconds=idle_timeout_seconds,
                )
            except BaseException:
                # Cancelled (Esc), timed out or failed: never reuse a process mid-turn.
                with contextlib.suppress(Exception):
                    await asyncio.shield(self.close())
                raise
            finally:
                self._turn = None
                self._turn_stderr = bytearray()
                if bridge is not None:
                    bridge.handler = _deny_outside_turn
            if outcome.retire:
                await self.close()
            return outcome

    async def _read_turn(
        self,
        prompt_text: str,
        *,
        on_text_delta: Callable[[str], None] | None,
        on_event: Callable[[dict[str, Any]], None] | None,
        timeout_seconds: float,
        idle_timeout_seconds: float | None,
    ) -> LiveTurnOutcome:
        proc = self._proc
        turn = self._turn
        assert turn is not None
        pause_base = self._paused_seconds()

        def paused() -> float:
            return self._paused_seconds() - pause_base

        started = time.monotonic()
        self._activity = started
        activity_paused = 0.0
        last_activity = started
        try:
            proc.stdin.write(_user_frame(prompt_text))
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, RuntimeError, OSError):
            pass  # the process already exited: read what it printed (e.g. a bad --resume)

        texts: list[str] = []
        deltas: list[str] = []
        last_envelope: dict[str, Any] | None = None
        results = 0
        settle_deadline: float | None = None
        while True:
            now = time.monotonic()
            if self._activity > last_activity:  # stderr output counts as activity too
                last_activity = self._activity
                activity_paused = paused()
            remaining = timeout_seconds + paused() - (now - started)
            if remaining <= 0:
                raise TimeoutError
            wait = min(remaining, _POLL_SECONDS)
            if idle_timeout_seconds is not None:
                silent = (now - last_activity) - (paused() - activity_paused)
                idle_left = idle_timeout_seconds - silent
                if idle_left <= 0:
                    raise IdleTimeoutError
                wait = min(wait, idle_left)
            if settle_deadline is not None:
                if now >= settle_deadline:
                    # A steer was never taken: Claude may still answer it, so this process
                    # can't serve the next turn. The conversation continues with --resume.
                    break
                wait = min(wait, settle_deadline - now)
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=max(wait, 0.01))
            except TimeoutError:
                continue
            except (ValueError, asyncio.LimitOverrunError) as exc:
                raise HarnessError(f"{CLI_NAME} sent an unreadable stream line: {exc}") from exc
            if not raw:
                return await self._turn_ended_by_exit(texts, deltas, last_envelope, results)
            self._activity = last_activity = time.monotonic()
            activity_paused = paused()
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            delta_txt, result_obj = _parse_claude_stream_event(line)
            if delta_txt:
                deltas.append(delta_txt)
                if on_text_delta is not None:
                    on_text_delta(delta_txt)
            if on_event is not None:
                meta = _parse_claude_stream_meta_event(line)
                if meta is not None:
                    on_event(meta)
            obj = self._json_line(line)
            if obj is None:
                continue
            etype = obj.get("type")
            if etype == "system" and obj.get("subtype") == "init":
                sid = obj.get("session_id")
                if isinstance(sid, str) and sid:
                    self.session_id = sid
                settle_deadline = None  # Claude started on the queued steer(s)
            elif etype == "user" and obj.get("isReplay") is True:
                turn.take(_replay_text(obj))
                if settle_deadline is not None and not turn.steers_pending():
                    settle_deadline = None
            if result_obj is None:
                continue
            results += 1
            last_envelope = result_obj
            sid = result_obj.get("session_id")
            if isinstance(sid, str) and sid:
                self.session_id = sid
            if result_obj.get("is_error") is True:
                self._raise_for_error_result(result_obj)
            text, _usage = _extract_claude_text_and_usage(
                json.dumps(result_obj), auth_mode=self.auth_mode
            )
            if not text.strip():
                text = "".join(deltas)
            if text.strip():
                texts.append(text.strip())
            deltas = []
            if not turn.steers_pending():
                return LiveTurnOutcome(
                    text="\n\n".join(texts),
                    envelope=result_obj,
                    session_id=self.session_id,
                    results=results,
                )
            settle_deadline = time.monotonic() + self._steer_settle
        if last_envelope is None:  # pragma: no cover - the loop only breaks after a result
            raise HarnessError(f"{CLI_NAME} ended the turn without a result.")
        return LiveTurnOutcome(
            text="\n\n".join(texts),
            envelope=last_envelope,
            session_id=self.session_id,
            retire=True,
            results=results,
        )

    @staticmethod
    def _json_line(line: str) -> dict[str, Any] | None:
        raw = line.strip()
        if not raw.startswith("{"):
            return None
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None

    def _raise_for_error_result(self, envelope: dict[str, Any]) -> None:
        payload = json.dumps(envelope)
        stderr = self._turn_stderr_text()
        if CLAUDE_CONVERSATION_NOT_FOUND in f"{payload}\n{stderr}":
            raise _ResumeNotFound(str(envelope.get("session_id") or ""))
        raise _claude_failure(
            role="chat_driver",
            rc=self._proc.returncode or 1,
            stdout=payload,
            stderr=stderr,
            auth_mode=self.auth_mode,
        )

    async def _turn_ended_by_exit(
        self,
        texts: list[str],
        deltas: list[str],
        last_envelope: dict[str, Any] | None,
        results: int,
    ) -> LiveTurnOutcome:
        proc = self._proc
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        if self._stderr_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(self._stderr_task), timeout=1.0)
        stderr = self._turn_stderr_text()
        if CLAUDE_CONVERSATION_NOT_FOUND in stderr:
            raise _ResumeNotFound(self.session_id or "")
        if last_envelope is not None:
            # Claude answered, then exited before taking a steer: keep the answer.
            if deltas:
                texts.append("".join(deltas).strip())
            return LiveTurnOutcome(
                text="\n\n".join(t for t in texts if t),
                envelope=last_envelope,
                session_id=self.session_id,
                retire=True,
                results=results,
            )
        rc = proc.returncode if proc.returncode is not None else 1
        raise _claude_failure(
            role="chat_driver",
            rc=rc,
            stdout="",
            stderr=stderr or f"{CLI_NAME} exited in the middle of a turn (exit={rc}).",
            auth_mode=self.auth_mode,
        )

    async def close(self) -> None:
        """Stop the process (SIGINT, then TERM/KILL) and the approval bridge.

        Idempotent: a later call waits for the clean-up already under way, and cancelling a
        caller (a second Esc, the time limit at exit) doesn't stop it, so the bridge's folder
        with its tokens is always removed.
        """
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.ensure_future(self._shut_down())
        await asyncio.shield(self._close_task)

    async def _shut_down(self) -> None:
        proc = self._proc
        try:
            if proc is not None:
                stdin = getattr(proc, "stdin", None)
                if stdin is not None:
                    with contextlib.suppress(Exception):
                        stdin.close()
                # Keep stdout flowing so the process can't block on a full pipe while it stops.
                drain = asyncio.ensure_future(self._discard_stdout(proc))
                try:
                    with contextlib.suppress(Exception):  # e.g. it already exited
                        await self._terminate_fn(proc)
                finally:
                    drain.cancel()
                    with contextlib.suppress(BaseException):
                        await drain
        finally:
            stderr_task, self._stderr_task = self._stderr_task, None
            if stderr_task is not None:
                stderr_task.cancel()
                with contextlib.suppress(BaseException):
                    await stderr_task
            self._bridge = None
            await self._stack.aclose()

    @staticmethod
    async def _discard_stdout(proc: Any) -> None:
        stream = getattr(proc, "stdout", None)
        if stream is None:
            return
        with contextlib.suppress(Exception):
            while await stream.read(65536):
                pass


class ClaudeLiveSessionManager:
    """Keeps at most one live Claude Code process for an Atlas chat session.

    `run_turn` reuses the running process when the turn's `ClaudeLiveConfig` equals the one it
    was started with (and `session_id`, when given, is its conversation); otherwise it closes it
    and starts one that resumes `session_id`. A conversation `claude` no longer has is started
    afresh once, with `fallback_context`, and reported with `resumed_fresh=True`.
    """

    def __init__(
        self,
        *,
        binary: str | None = None,
        version_str: str | None = None,
        adapter: ClaudeCodeAdapter | None = None,
        spawn_fn: SpawnFn | None = None,
        terminate_fn: TerminateFn | None = None,
        registry_path: Path | None = None,
        steer_settle_seconds: float = DEFAULT_STEER_SETTLE_SECONDS,
    ) -> None:
        self._binary = binary
        self._version = version_str
        self._adapter = adapter
        self._registry_path = registry_path
        self._spawn_fn = spawn_fn
        self._terminate_fn = terminate_fn
        self._steer_settle = steer_settle_seconds
        self._session: ClaudeLiveSession | None = None
        # Sessions whose close was interrupted: `close()` waits for them.
        self._closing: set[ClaudeLiveSession] = set()
        self._lock = asyncio.Lock()

    @property
    def is_alive(self) -> bool:
        return self._session is not None and self._session.alive

    @property
    def session_id(self) -> str | None:
        return self._session.session_id if self._session is not None else None

    @property
    def queued_steer_count(self) -> int:
        return self._session.queued_steer_count if self._session is not None else 0

    def steer(self, text: str) -> bool:
        """Send `text` into the running turn (`[queued]` until Claude takes it)."""
        return self._session.steer(text) if self._session is not None else False

    def _registry(self) -> Path:
        return (
            self._registry_path if self._registry_path is not None else default_pid_registry_path()
        )

    def _resolve_binary(self) -> str:
        if self._binary is None:
            adapter = self._adapter or ClaudeCodeAdapter()
            found = adapter.find_binary()
            if not found:
                raise HarnessUnavailableError(
                    "Claude Code CLI (`claude`) is not installed on PATH."
                )
            self._binary = found
        return self._binary

    async def _resolve_version(self, binary: str, auth: str) -> str | None:
        if self._version is None:
            adapter = self._adapter or ClaudeCodeAdapter()
            self._version = await adapter.binary_version(binary, _claude_env(auth))
        return self._version

    def _new_session(self, config: ClaudeLiveConfig, binary: str) -> ClaudeLiveSession:
        registry = self._registry()
        spawn_fn: SpawnFn
        if self._spawn_fn is not None:
            spawn_fn = self._spawn_fn
        else:

            async def spawn_fn(args: list[str], *, cwd: Path, env: dict[str, str]) -> Any:
                return await _spawn_live_process(args, cwd=cwd, env=env, registry_path=registry)

        terminate_fn: TerminateFn
        if self._terminate_fn is not None:
            terminate_fn = self._terminate_fn
        else:

            async def terminate_fn(proc: Any) -> None:
                await _stop_live_process(proc, registry_path=registry)

        return ClaudeLiveSession(
            config,
            binary=binary,
            spawn_fn=spawn_fn,
            terminate_fn=terminate_fn,
            steer_settle_seconds=self._steer_settle,
        )

    async def _session_for(
        self, config: ClaudeLiveConfig, binary: str, session_id: str | None
    ) -> ClaudeLiveSession:
        cur = self._session
        if (
            cur is not None
            and cur.alive
            and cur.config == config
            and (session_id is None or session_id == cur.session_id)
        ):
            return cur
        await self._drop_session()
        new = self._new_session(config, binary)
        await new.start(resume=session_id)
        self._session = new
        return new

    async def _drop_session(self) -> None:
        cur, self._session = self._session, None
        if cur is not None:
            self._closing.add(cur)
        for session in list(self._closing):
            await session.close()  # if this caller is cancelled, the next call waits again
            self._closing.discard(session)

    async def run_turn(
        self,
        config: ClaudeLiveConfig,
        prompt_text: str,
        *,
        session_id: str | None = None,
        approver: ApprovalHandler | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        fallback_context: str | None = None,
        timeout_seconds: float = 7200.0,
        idle_timeout_seconds: float | None = None,
    ) -> tuple[str, str | None, HarnessInvocationResult]:
        """Run one chat turn on the live process; same result shape as `run_chat_turn`."""
        config.validate()
        async with self._lock:
            cooldown = DEFAULT_QUOTA_GUARD.is_in_cooldown("claude")
            if cooldown:
                raise HarnessError(f"Claude Code is in quota cooldown: {cooldown}")
            binary = self._resolve_binary()
            started = time.monotonic()
            resumed_fresh = False
            turn_kw: dict[str, Any] = {
                "approver": approver,
                "on_text_delta": on_text_delta,
                "on_event": on_event,
                "timeout_seconds": timeout_seconds,
                "idle_timeout_seconds": idle_timeout_seconds,
            }
            try:
                session = await self._session_for(config, binary, session_id)
                try:
                    outcome = await session.run_turn(prompt_text, **turn_kw)
                except _ResumeNotFound:
                    if not session_id:
                        raise HarnessError(
                            f"{CLI_NAME} lost the conversation it had just started."
                        ) from None
                    await self._drop_session()
                    resumed_fresh = True
                    retry_prompt = (
                        f"{fallback_context}\n\nUSER REQUEST:\n{prompt_text}"
                        if fallback_context
                        else prompt_text
                    )
                    session = await self._session_for(config, binary, None)
                    outcome = await session.run_turn(retry_prompt, **turn_kw)
            except IdleTimeoutError:
                await self._drop_session()
                raise HarnessError(
                    f"{CLI_NAME} produced no output for {(idle_timeout_seconds or 0) / 60:.0f} "
                    "min, so Atlas stopped it (chat.turn_idle_minutes)."
                ) from None
            except TimeoutError:
                await self._drop_session()
                raise HarnessError(
                    f"{CLI_NAME} timed out after {timeout_seconds / 60:.0f} min "
                    "(chat.turn_timeout_minutes)."
                ) from None
            except _ResumeNotFound:  # pragma: no cover - the fresh retry has no --resume
                await self._drop_session()
                raise HarnessError(f"{CLI_NAME} could not resume the conversation.") from None
            except BaseException:
                await self._drop_session()
                raise
            if not session.alive:
                await self._drop_session()
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            version = await self._resolve_version(binary, config.auth)
            _text, usage = _extract_claude_text_and_usage(
                json.dumps(outcome.envelope), auth_mode=session.auth_mode
            )
            text = outcome.text.strip()
            if not text:
                raise HarnessError("Claude Code returned empty output for chat turn.", usage=usage)
            invocation = HarnessInvocationResult(
                text=text,
                used_model=config.model,
                harness="claude_code",
                harness_version=version,
                auth_mode=session.auth_mode,
                elapsed_ms=elapsed_ms,
                exit_code=0,
                resumed_fresh=resumed_fresh,
                **usage,
            )
            return text, outcome.session_id or session_id, invocation

    async def close(self) -> None:
        """Stop the live process, if any (session end, /clear, /trust off ...). Idempotent."""
        await self._drop_session()


__all__ = [
    "ClaudeLiveConfig",
    "ClaudeLiveSession",
    "ClaudeLiveSessionManager",
    "DEFAULT_STEER_SETTLE_SECONDS",
    "LiveTurnOutcome",
]
