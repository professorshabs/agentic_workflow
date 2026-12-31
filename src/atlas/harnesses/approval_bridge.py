"""Live approvals for `claude -p`: Atlas's side of `--permission-prompt-tool`.

`ApprovalBridge` starts a unix socket in a private temp folder and writes an `--mcp-config`
file that starts `approval_mcp.py` (a tiny stdio MCP server) with that socket and a per-run
token. Claude Code calls the server's `approve` tool for every tool use its permission rules
don't allow on their own; the server forwards it here, and `handler` (the chat's approval
prompt) decides. Requests are answered one at a time, so parallel supervisors never show two
prompts at once. See docs/SUPERVISE_SESSION_DESIGN.md (Phase 2).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
import secrets
import shutil
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APPROVAL_SERVER_NAME = "atlas"
APPROVAL_TOOL = f"mcp__{APPROVAL_SERVER_NAME}__approve"
APPROVAL_MCP_SCRIPT = Path(__file__).with_name("approval_mcp.py")
# How long Claude Code waits for an answer (ms): long enough for a person to decide.
APPROVAL_WAIT_MS = 60 * 60 * 1000
_MAX_REQUEST_BYTES = 4 * 1024 * 1024


@dataclass
class ApprovalRequest:
    """One tool use Claude wants approved."""

    tool_name: str
    input: dict[str, Any] = field(default_factory=dict)
    tool_use_id: str = ""


@dataclass
class ApprovalDecision:
    """The user's answer. `message` is shown to Claude when the call is denied."""

    allow: bool
    message: str = ""
    updated_input: dict[str, Any] | None = None


ApprovalHandler = Callable[[ApprovalRequest], Awaitable[ApprovalDecision]]


def _short_temp_root() -> str | None:
    # A unix socket path is limited to about 104 bytes on macOS; `$TMPDIR` there is long.
    return "/tmp" if os.path.isdir("/tmp") else None


def _approval_mcp_command() -> tuple[str, list[str]]:
    """Return `(command, args)` to launch the approval MCP server (frozen-binary safe)."""
    if getattr(sys, "frozen", False):
        return sys.executable, ["_approval-mcp"]
    return sys.executable, ["-I", str(APPROVAL_MCP_SCRIPT)]


class ApprovalBridge:
    """Async context manager: socket server + MCP config for one or more `claude -p` runs."""

    def __init__(
        self,
        handler: ApprovalHandler,
        *,
        extra_mcp_servers: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.handler = handler
        self.extra_mcp_servers = dict(extra_mcp_servers) if extra_mcp_servers else {}
        self.waiting_seconds = 0.0
        self._wait_started: float | None = None
        self.requests: list[ApprovalRequest] = []
        self.denied: list[ApprovalRequest] = []
        self._lock = asyncio.Lock()
        self._dir: Path | None = None
        self._server: asyncio.AbstractServer | None = None
        self.token = secrets.token_hex(16)
        self.socket_path: Path | None = None
        self.config_path: Path | None = None

    async def __aenter__(self) -> ApprovalBridge:
        self._dir = Path(tempfile.mkdtemp(prefix="atlas-ap-", dir=_short_temp_root()))
        os.chmod(self._dir, 0o700)
        self.socket_path = self._dir / "s"
        self._server = await asyncio.start_unix_server(
            self._serve, path=str(self.socket_path), limit=_MAX_REQUEST_BYTES
        )
        with contextlib.suppress(OSError):
            os.chmod(self.socket_path, 0o600)
        self.config_path = self._dir / "mcp.json"
        mcp_cmd, mcp_args = _approval_mcp_command()
        servers: dict[str, Any] = {
            **self.extra_mcp_servers,
            APPROVAL_SERVER_NAME: {
                "type": "stdio",
                "command": mcp_cmd,
                "args": mcp_args,
                "env": {
                    "ATLAS_APPROVAL_SOCKET": str(self.socket_path),
                    "ATLAS_APPROVAL_TOKEN": self.token,
                },
            },
        }
        config = {"mcpServers": servers}
        fd = os.open(self.config_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(config, fh)
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def claude_args(self, *, strict: bool = False) -> list[str]:
        """`claude` flags that route permission prompts to Atlas.

        `strict` also drops the user's own MCP servers (for role calls such as supervisors).
        """
        if self.config_path is None:
            raise RuntimeError("ApprovalBridge is not started.")
        return [
            "--mcp-config",
            str(self.config_path),
            *(["--strict-mcp-config"] if strict else []),
            "--permission-prompt-tool",
            APPROVAL_TOOL,
        ]

    @staticmethod
    def claude_env() -> dict[str, str]:
        """Environment for `claude` so it waits for a person, not the 60 s MCP default."""
        return {"MCP_TOOL_TIMEOUT": str(APPROVAL_WAIT_MS)}

    def paused_seconds(self) -> float:
        """Seconds spent waiting for the user's answers, including a prompt still open.

        `waiting_seconds` grows only once an answer comes; turn timeouts use this instead, so
        an approval card left open never counts as the harness going silent.
        """
        started = self._wait_started
        current = time.monotonic() - started if started is not None else 0.0
        return self.waiting_seconds + current

    async def _decide(self, request: ApprovalRequest) -> ApprovalDecision:
        async with self._lock:
            started = time.monotonic()
            self._wait_started = started
            try:
                return await self.handler(request)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # the chat's prompt failed: never allow by accident
                return ApprovalDecision(False, f"Atlas could not ask the user ({exc}).")
            finally:
                self._wait_started = None
                self.waiting_seconds += time.monotonic() - started

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                line = await reader.readline()
                payload = json.loads(line.decode("utf-8") or "{}")
            except (ValueError, asyncio.LimitOverrunError):
                payload = {}
            if not isinstance(payload, dict) or not hmac.compare_digest(
                str(payload.get("token") or ""), self.token
            ):
                answer: dict[str, Any] = {
                    "behavior": "deny",
                    "message": "Request was not from this Atlas session.",
                }
            else:
                raw_input = payload.get("input")
                request = ApprovalRequest(
                    tool_name=str(payload.get("tool_name") or ""),
                    input=raw_input if isinstance(raw_input, dict) else {},
                    tool_use_id=str(payload.get("tool_use_id") or ""),
                )
                self.requests.append(request)
                decision = await self._decide(request)
                if decision.allow:
                    answer = {"behavior": "allow"}
                    if isinstance(decision.updated_input, dict):
                        answer["updatedInput"] = decision.updated_input
                else:
                    self.denied.append(request)
                    answer = {
                        "behavior": "deny",
                        "message": decision.message or "The user declined this in Atlas.",
                    }
            writer.write((json.dumps(answer) + "\n").encode("utf-8"))
            await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
