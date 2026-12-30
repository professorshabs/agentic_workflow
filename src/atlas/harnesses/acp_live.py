"""Long-lived ACP (`agy acp` and ACP presets) chat sessions (ROADMAP Phase C).

One `ACPClient` subprocess serves consecutive chat turns while the agent works in the user's
folder itself (trusted folder, worktree, or `/plan` sandbox), avoiding cold starts, supporting
in-place `session/set_model`, routing live `session/request_permission` requests to Atlas's
approval cards, and gating mid-turn steering on `agy >= 1.5.0`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .acp import ACPClient, _acp_env
from .acp_contracts import (
    ACPCapabilities,
    ACPProtocolError,
    prompt_result_usage,
    text_prompt,
)
from .approval_bridge import ApprovalDecision, ApprovalHandler, ApprovalRequest
from .base import HarnessError, HarnessInvocationResult
from .process_group import (
    IdleTimeoutError,
    default_pid_registry_path,
    spawn_in_group,
    stop_group,
)

DEFAULT_STEER_SETTLE_SECONDS = 10.0
_STDOUT_LIMIT = 16 * 1024 * 1024

SpawnFn = Callable[..., Awaitable[Any]]
TerminateFn = Callable[[Any], Awaitable[Any]]


def _canonical_mcp_json(servers: Sequence[Mapping[str, Any]] | None) -> str:
    return (
        json.dumps([dict(s) for s in servers], sort_keys=True, separators=(",", ":"))
        if servers
        else ""
    )


def _has_http_mcp(servers: Sequence[Mapping[str, Any]]) -> bool:
    for srv in servers:
        stype = str(srv.get("type") or "").strip().lower()
        if stype in ("http", "sse") or "url" in srv:
            return True
    return False


async def _deny_outside_turn(request: ApprovalRequest) -> ApprovalDecision:
    """Deny any permission request arriving outside an active turn."""
    del request
    return ApprovalDecision(False, "No Atlas turn is running; ask again in the next turn.")


async def _spawn_acp_live_process(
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


async def _stop_acp_live_process(proc: asyncio.subprocess.Process, *, registry_path: Path) -> None:
    await stop_group(
        proc,
        term_grace=3.0,
        prefer_sigint=False,
        registry_path=registry_path,
    )


class _ACPResumeNotFound(Exception):
    """`session/resume` failed because the agent does not have the requested session id."""


@dataclass(frozen=True)
class ACPLiveConfig:
    """Everything a live ACP subprocess was started with.

    Two turns share a process only when their configs match; any change recycles the process
    and calls `session/resume`. `owner` isolates Atlas sessions across `/clear`, `/resume`,
    and `/fork` even when no `session_id` is passed.
    """

    preset: str
    command: tuple[str, ...]
    cwd: Path
    allow_writes: bool = True
    sandbox: bool = True
    allow_network: bool = True
    add_dirs: tuple[Path, ...] = ()
    auth: str = "subscription"
    mcp_servers_json: str = field(default="", repr=False)
    owner: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "command", tuple(self.command))
        object.__setattr__(self, "cwd", Path(self.cwd).expanduser().resolve())
        object.__setattr__(
            self, "add_dirs", tuple(Path(d).expanduser().resolve() for d in self.add_dirs)
        )

    @staticmethod
    def mcp_json(servers: Sequence[Mapping[str, Any]] | None) -> str:
        return _canonical_mcp_json(servers)

    def mcp_servers(self) -> list[dict[str, Any]]:
        if not self.mcp_servers_json:
            return []
        parsed = json.loads(self.mcp_servers_json)
        return [s for s in parsed if isinstance(s, dict)] if isinstance(parsed, list) else []

    def cli_command(self) -> list[str]:
        """Build command argv, adding `agy acp` flags when `preset == 'agy'`."""
        cmd = list(self.command)
        if self.preset == "agy":
            if self.sandbox and "--sandbox" not in cmd:
                cmd.append("--sandbox")
            if _has_http_mcp(self.mcp_servers()) and "--process-per-session" not in cmd:
                cmd.append("--process-per-session")
            for directory in self.add_dirs:
                cmd.extend(["--add-dir", str(directory)])
        return cmd


class ACPLiveSession:
    """One persistent ACP subprocess and its active session."""

    def __init__(
        self,
        config: ACPLiveConfig,
        *,
        env: dict[str, str] | None = None,
        spawn_fn: SpawnFn | None = None,
        terminate_fn: TerminateFn | None = None,
        steer_settle_seconds: float = DEFAULT_STEER_SETTLE_SECONDS,
        poll_interval: float = 1.0,
    ) -> None:
        self.config = config
        self._env = dict(env) if env is not None else _acp_env(config.preset, config.auth)
        self._spawn_fn = spawn_fn
        self._terminate_fn = terminate_fn
        self._steer_settle_seconds = steer_settle_seconds
        self._poll_interval = poll_interval
        self._client: ACPClient | None = None
        self._session_id: str | None = None
        self._current_model: str | None = None
        self._capabilities: ACPCapabilities | None = None
        self._closed = False
        self._in_turn = False
        self._turn_lock = asyncio.Lock()
        self._close_task: asyncio.Task[None] | None = None
        self._steer_tasks: set[asyncio.Task[Any]] = set()
        self._queued_steers = 0
        self._turn_timeout_seconds: float = 7200.0

    @property
    def alive(self) -> bool:
        if self._closed or self._client is None:
            return False
        proc = self._client.proc
        return proc is not None and proc.returncode is None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def capabilities(self) -> ACPCapabilities | None:
        return self._capabilities

    @property
    def supports_steering(self) -> bool:
        return bool(self._capabilities and self._capabilities.supports_steering)

    @property
    def queued_steer_count(self) -> int:
        return self._queued_steers

    async def start(
        self, *, on_event: Callable[[dict[str, Any]], None] | None = None
    ) -> ACPCapabilities:
        if self._client is not None:
            if self._capabilities is not None:
                return self._capabilities
        registry = default_pid_registry_path()
        use_default_spawn = self._spawn_fn is None

        async def _spawn_wrapper(args: list[str], *, cwd: Path, env: dict[str, str]) -> Any:
            if self._spawn_fn is not None:
                return await self._spawn_fn(args, cwd=cwd, env=env)
            return await _spawn_acp_live_process(args, cwd=cwd, env=env, registry_path=registry)

        async def _term_wrapper(proc: Any) -> Any:
            if self._terminate_fn is not None:
                return await self._terminate_fn(proc)
            return await _stop_acp_live_process(proc, registry_path=registry)

        client = ACPClient(
            self.config.cli_command(),
            cwd=self.config.cwd,
            env=dict(self._env),
            allow_writes=self.config.allow_writes,
            sandbox=self.config.sandbox,
            allow_network=self.config.allow_network,
            preset_name=self.config.preset,
            on_event=on_event,
            approver=_deny_outside_turn,
            mcp_servers=self.config.mcp_servers(),
            add_dirs=self.config.add_dirs,
            in_folder=True,
            spawn_fn=_spawn_wrapper,
            terminate_fn=_term_wrapper,
            wrap_sandbox_with_spawn_fn=use_default_spawn,
        )
        self._client = client
        try:
            await client.__aenter__()
            self._capabilities = await client.initialize(timeout=30.0)
            return self._capabilities
        except BaseException:
            await self.close()
            raise

    def steer(self, text: str) -> bool:
        """Send a concurrent mid-turn prompt when supported (never sends `session/cancel`)."""
        if (
            not self._in_turn
            or not self.alive
            or not self.supports_steering
            or not self._session_id
            or not text.strip()
            or self._client is None
        ):
            return False
        client = self._client
        sid = self._session_id
        self._queued_steers += 1

        async def _send_steer() -> Any:
            try:
                return await client.request(
                    "session/prompt",
                    {"sessionId": sid, "prompt": text_prompt(text)},
                    timeout=max(30.0, self._turn_timeout_seconds),
                )
            finally:
                self._queued_steers = max(0, self._queued_steers - 1)

        task = asyncio.create_task(_send_steer())
        self._steer_tasks.add(task)
        task.add_done_callback(self._steer_tasks.discard)
        return True

    async def _ensure_session_id(self, resume_session_id: str | None) -> str:
        assert self._client is not None
        if self._session_id:
            return self._session_id
        if resume_session_id:
            try:
                resumed = await self._client.request(
                    "session/resume",
                    {
                        "sessionId": resume_session_id,
                        "cwd": str(self.config.cwd),
                        "mcpServers": self.config.mcp_servers(),
                    },
                    timeout=30.0,
                )
                sid = str((resumed or {}).get("sessionId") or resume_session_id)
                self._session_id = sid
                self._client.last_session_id = sid
                return sid
            except ACPProtocolError as exc:
                if exc.code == -32002:
                    raise _ACPResumeNotFound(str(exc)) from exc
                raise
        created = await self._client.request(
            "session/new",
            {"cwd": str(self.config.cwd), "mcpServers": self.config.mcp_servers()},
            timeout=60.0,
        )
        sid = str((created or {}).get("sessionId") or "")
        if not sid:
            raise HarnessError(f"ACP agent {self.config.preset} returned no sessionId.")
        self._session_id = sid
        self._client.last_session_id = sid
        return sid

    async def run_turn(
        self,
        prompt: str,
        *,
        model: str | None = None,
        select_model: bool = False,
        resume_session_id: str | None = None,
        approver: ApprovalHandler | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        timeout_seconds: float = 7200.0,
        idle_timeout_seconds: float = 900.0,
    ) -> tuple[str, str | None, HarnessInvocationResult]:
        if not self.alive or self._client is None:
            raise HarnessError(f"ACP live session ({self.config.preset}) is not running.")
        async with self._turn_lock:
            client = self._client
            assert client is not None
            started = time.monotonic()
            client.text_parts.clear()
            client.turn_usage = {}
            client.on_text = on_text_delta
            client.on_event = on_event
            client.approver = approver if approver is not None else _deny_outside_turn
            self._in_turn = True
            self._turn_timeout_seconds = timeout_seconds
            should_retire = False
            try:
                sid = await self._ensure_session_id(resume_session_id)
                if select_model and model and model != self._current_model:
                    with contextlib.suppress(ACPProtocolError, TimeoutError):
                        await client.request(
                            "session/set_model",
                            {"sessionId": sid, "modelId": model},
                            timeout=10.0,
                        )
                        self._current_model = model
                result = await client.request_with_activity(
                    "session/prompt",
                    {"sessionId": sid, "prompt": text_prompt(prompt)},
                    timeout=timeout_seconds,
                    idle_timeout=idle_timeout_seconds,
                    poll_interval=self._poll_interval,
                )
                self._in_turn = False
                while self._steer_tasks:
                    pending = list(self._steer_tasks)
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(*pending), timeout=self._steer_settle_seconds
                        )
                    except (TimeoutError, Exception):
                        should_retire = True
                        break
                text = "".join(client.text_parts).strip()
                res_usage = prompt_result_usage(result)
                merged_usage = dict(client.turn_usage)
                if res_usage is not None:
                    for key, val in res_usage.items():
                        if key == "usage_reported":
                            merged_usage[key] = bool(merged_usage.get(key) or val)
                        elif isinstance(val, int) and val > 0:
                            merged_usage[key] = val
                        elif key not in merged_usage:
                            merged_usage[key] = val
                elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                agent_ver = self._capabilities.agent_version if self._capabilities else None
                inv = HarnessInvocationResult(
                    text=text,
                    used_model=model or self.config.preset,
                    harness=f"acp:{self.config.preset}",
                    harness_version=agent_ver,
                    auth_mode="api_key" if self.config.auth == "api" else "subscription",
                    elapsed_ms=elapsed_ms,
                    exit_code=0,
                    cost_source="subscription" if self.config.auth != "api" else "unavailable",
                    prompt_tokens=int(merged_usage.get("prompt_tokens") or 0),
                    completion_tokens=int(merged_usage.get("completion_tokens") or 0),
                    cached_tokens=int(merged_usage.get("cached_tokens") or 0),
                    reasoning_tokens=int(merged_usage.get("reasoning_tokens") or 0),
                    total_tokens=int(merged_usage.get("total_tokens") or 0),
                    usage_reported=bool(merged_usage.get("usage_reported")),
                )
                return text, sid, inv
            except _ACPResumeNotFound:
                should_retire = True
                raise
            except IdleTimeoutError as exc:
                should_retire = True
                if self._session_id:
                    with contextlib.suppress(Exception):
                        await client.notify("session/cancel", {"sessionId": self._session_id})
                raise HarnessError(
                    f"ACP agent {self.config.preset} timed out with no output "
                    f"after {idle_timeout_seconds:.0f}s."
                ) from exc
            except TimeoutError as exc:
                should_retire = True
                if self._session_id:
                    with contextlib.suppress(Exception):
                        await client.notify("session/cancel", {"sessionId": self._session_id})
                raise HarnessError(
                    f"ACP agent {self.config.preset} timed out after {timeout_seconds:.0f}s."
                ) from exc
            except asyncio.CancelledError:
                should_retire = True
                if self._session_id:
                    with contextlib.suppress(Exception):
                        await client.notify("session/cancel", {"sessionId": self._session_id})
                raise
            except ACPProtocolError as exc:
                should_retire = True
                raise HarnessError(f"ACP agent {self.config.preset} error: {exc}") from exc
            except BaseException:
                should_retire = True
                raise
            finally:
                self._in_turn = False
                client.approver = _deny_outside_turn
                client.on_text = None
                client.on_event = None
                if should_retire:
                    await self.close()

    async def close(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_impl())
        await asyncio.shield(self._close_task)

    async def _close_impl(self) -> None:
        self._closed = True
        self._in_turn = False
        for task in list(self._steer_tasks):
            if not task.done():
                task.cancel()
        if self._steer_tasks:
            with contextlib.suppress(Exception):
                await asyncio.gather(*list(self._steer_tasks), return_exceptions=True)
        self._steer_tasks.clear()
        self._queued_steers = 0
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.close()
            self._client = None


class ACPLiveSessionManager:
    """Owns at most one warm `ACPLiveSession` per Atlas chat session."""

    def __init__(
        self,
        *,
        spawn_fn: SpawnFn | None = None,
        terminate_fn: TerminateFn | None = None,
        steer_settle_seconds: float = DEFAULT_STEER_SETTLE_SECONDS,
        poll_interval: float = 1.0,
    ) -> None:
        self._spawn_fn = spawn_fn
        self._terminate_fn = terminate_fn
        self._steer_settle_seconds = steer_settle_seconds
        self._poll_interval = poll_interval
        self._session: ACPLiveSession | None = None

    @property
    def alive(self) -> bool:
        return bool(self._session and self._session.alive)

    @property
    def supports_steering(self) -> bool:
        return bool(self._session and self._session.supports_steering)

    @property
    def queued_steer_count(self) -> int:
        return self._session.queued_steer_count if self._session else 0

    def steer(self, text: str) -> bool:
        return self._session.steer(text) if self._session is not None else False

    def _can_reuse(self, config: ACPLiveConfig, session_id: str | None) -> bool:
        sess = self._session
        if sess is None or not sess.alive or sess.config != config:
            return False
        if session_id is not None and sess.session_id is not None and session_id != sess.session_id:
            return False
        return True

    async def run_turn(
        self,
        config: ACPLiveConfig,
        prompt: str,
        *,
        model: str | None = None,
        select_model: bool = False,
        session_id: str | None = None,
        approver: ApprovalHandler | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        fallback_context: str | None = None,
        timeout_seconds: float = 7200.0,
        idle_timeout_seconds: float = 900.0,
    ) -> tuple[str, str | None, HarnessInvocationResult]:
        if not self._can_reuse(config, session_id):
            await self.close()
            sess = ACPLiveSession(
                config,
                spawn_fn=self._spawn_fn,
                terminate_fn=self._terminate_fn,
                steer_settle_seconds=self._steer_settle_seconds,
                poll_interval=self._poll_interval,
            )
            await sess.start(on_event=on_event)
            self._session = sess

        assert self._session is not None
        try:
            return await self._session.run_turn(
                prompt,
                model=model,
                select_model=select_model,
                resume_session_id=session_id,
                approver=approver,
                on_text_delta=on_text_delta,
                on_event=on_event,
                timeout_seconds=timeout_seconds,
                idle_timeout_seconds=idle_timeout_seconds,
            )
        except _ACPResumeNotFound:
            await self.close()
            fresh_prompt = (
                f"{fallback_context.strip()}\n\n{prompt}"
                if fallback_context and fallback_context.strip()
                else prompt
            )
            sess = ACPLiveSession(
                config,
                spawn_fn=self._spawn_fn,
                terminate_fn=self._terminate_fn,
                steer_settle_seconds=self._steer_settle_seconds,
                poll_interval=self._poll_interval,
            )
            await sess.start(on_event=on_event)
            self._session = sess
            text, next_sid, inv = await sess.run_turn(
                fresh_prompt,
                model=model,
                select_model=select_model,
                resume_session_id=None,
                approver=approver,
                on_text_delta=on_text_delta,
                on_event=on_event,
                timeout_seconds=timeout_seconds,
                idle_timeout_seconds=idle_timeout_seconds,
            )
            inv.resumed_fresh = True
            return text, next_sid, inv

    async def close(self) -> None:
        sess = self._session
        self._session = None
        if sess is not None:
            await sess.close()


__all__ = [
    "DEFAULT_STEER_SETTLE_SECONDS",
    "ACPLiveConfig",
    "ACPLiveSession",
    "ACPLiveSessionManager",
    "_spawn_acp_live_process",
]
