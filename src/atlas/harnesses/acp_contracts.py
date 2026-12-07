"""Agent Client Protocol (ACP) wire format and version quirks (ADR 0002 C1).

ACP is JSON-RPC 2.0 over stdio, one JSON object per line. This module holds everything
protocol-shaped (framing, capability negotiation, update parsing) so `acp.py` only deals
with processes and policy, and a protocol revision touches one file.
"""

from __future__ import annotations

import json
from typing import Any

from atlas.schemas import StrictModel

PROTOCOL_VERSION = 1

# Known ACP agents. `claude-agent-acp` and `codex-acp` are Zed's adapters run via npx.
ACP_PRESETS: dict[str, list[str]] = {
    "agy": ["agy", "acp"],
    "claude": ["npx", "-y", "@zed-industries/claude-agent-acp"],
    "opencode": ["opencode", "acp"],
    "codex": ["npx", "-y", "@zed-industries/codex-acp"],
}

# Environment prefixes each preset needs (credentials are still scoped per `auth`).
ACP_PRESET_ENV_PREFIXES: dict[str, tuple[str, ...]] = {
    "agy": ("GEMINI_", "GOOGLE_", "ANTIGRAVITY_", "CLOUDSDK_"),
    "claude": ("ANTHROPIC_", "CLAUDE_", "NPM_", "NODE_"),
    "opencode": ("OPENCODE_",),
    "codex": ("OPENAI_", "CODEX_", "NPM_", "NODE_"),
}


class ACPCapabilities(StrictModel):
    protocol_version: str
    supports_streaming: bool = True
    supports_modes: bool = False
    supports_read_only: bool = False
    supports_load_session: bool = False
    supports_images: bool = False
    auth_methods: list[str] = []
    agent_name: str | None = None
    agent_version: str | None = None


class ACPProtocolError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


def encode_request(request_id: int, method: str, params: dict[str, Any] | None = None) -> bytes:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        msg["params"] = params
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def encode_notification(method: str, params: dict[str, Any] | None = None) -> bytes:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def encode_response(
    request_id: Any, *, result: Any = None, error: dict[str, Any] | None = None
) -> bytes:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def parse_line(line: bytes | str) -> dict[str, Any] | None:
    """Parse one stdout line; None for blank lines and non-JSON noise (logged by caller)."""
    text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
    text = text.strip()
    if not text.startswith("{"):
        return None
    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        return None
    return msg if isinstance(msg, dict) else None


# Presets that must edit files natively. Offering `fs.writeTextFile` to `agy acp` swaps its
# diff edits for whole-file `client_edit_file` writes (seen in t3code's Antigravity adapter;
# HARNESS_FULL_POWER_PLAN item 19). Their writes are still confined by the sandbox and
# detected by the before/after file hashes. With `sandbox=False` nothing path-checks them:
# only the git escape check after a workspace task notices writes outside the folder.
ACP_PRESETS_WITHOUT_CLIENT_WRITES: frozenset[str] = frozenset({"agy"})


def initialize_params(*, allow_writes: bool, preset: str = "") -> dict[str, Any]:
    client_writes = allow_writes and preset not in ACP_PRESETS_WITHOUT_CLIENT_WRITES
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "clientCapabilities": {
            "fs": {"readTextFile": True, "writeTextFile": client_writes},
            "terminal": False,
        },
    }


def negotiate(result: Any) -> ACPCapabilities:
    """Normalize an `initialize` result across agent versions."""
    data = result if isinstance(result, dict) else {}
    caps = data.get("agentCapabilities") or data.get("capabilities") or {}
    prompt_caps = caps.get("promptCapabilities") or {}
    version = data.get("protocolVersion", PROTOCOL_VERSION)
    info = data.get("agentInfo") or {}
    methods = data.get("authMethods") or []
    return ACPCapabilities(
        protocol_version=str(version),
        supports_streaming=True,
        supports_modes=bool(caps.get("modes") or data.get("modes")),
        supports_read_only=bool(caps.get("readOnly")),
        supports_load_session=bool(caps.get("loadSession")),
        supports_images=bool(prompt_caps.get("image")),
        auth_methods=[
            str(m.get("id") or m.get("name")) for m in methods if isinstance(m, dict)
        ],
        agent_name=str(info.get("name")) if info.get("name") else None,
        agent_version=str(info.get("version")) if info.get("version") else None,
    )


def update_text(params: Any) -> str:
    """Assistant text carried by a `session/update` notification (else "")."""
    if not isinstance(params, dict):
        return ""
    update = params.get("update") or {}
    kind = update.get("sessionUpdate") or update.get("type")
    if kind not in ("agent_message_chunk", "agent_message"):
        return ""
    content = update.get("content") or {}
    if isinstance(content, dict) and content.get("type", "text") == "text":
        return str(content.get("text") or "")
    if isinstance(content, list):
        return "".join(
            str(c.get("text") or "") for c in content if isinstance(c, dict)
        )
    return ""


def permission_response(options: Any, *, allow: bool) -> dict[str, Any]:
    """Pick an option for `session/request_permission` (or cancel when none fits)."""
    wanted = ("allow_once", "allow_always") if allow else ("reject_once", "reject_always")
    for kind in wanted:
        for opt in options if isinstance(options, list) else []:
            if isinstance(opt, dict) and opt.get("kind") == kind and opt.get("optionId"):
                return {"outcome": {"outcome": "selected", "optionId": opt["optionId"]}}
    return {"outcome": {"outcome": "cancelled"}}


def update_tool_event(params: Any) -> dict[str, Any] | None:
    """Extract normalized tool/subagent event from an ACP `session/update` notification."""
    if not isinstance(params, dict):
        return None
    update = params.get("update")
    if not isinstance(update, dict):
        return None
    kind = str(update.get("sessionUpdate") or update.get("type") or "").strip()
    if kind in ("tool_call", "tool_call_update"):
        tool_name = str(
            update.get("title") or update.get("kind") or update.get("toolCallId") or "tool"
        ).strip()
        status = str(update.get("status") or "").strip()
        raw_in = update.get("rawInput")
        summary = ""
        if isinstance(raw_in, dict) and raw_in:
            summary = next(
                (str(v) for v in raw_in.values() if isinstance(v, str) and v.strip()), ""
            )
        elif isinstance(raw_in, str):
            summary = raw_in.strip()
        if not summary:
            summary = status
        return {
            "type": "tool_use",
            "tool_name": tool_name or "tool",
            "summary": summary[:120],
            "status": status,
        }
    if kind in ("subagent", "subagent_start", "subagent_update"):
        title = str(update.get("title") or update.get("name") or update.get("status") or "subagent")
        status = str(update.get("status") or "").strip()
        return {
            "type": "subagent",
            "tool_name": "Subagent",
            "summary": title[:120],
            "status": status,
        }
    return None


def permission_request_summary(params: Any) -> tuple[str, dict[str, Any]]:
    """Extract `(tool_name, input_dict)` from an ACP `session/request_permission` request."""
    if not isinstance(params, dict):
        return "acp_tool", {}
    raw_tc = params.get("toolCall")
    tool_call: dict[str, Any] = raw_tc if isinstance(raw_tc, dict) else {}
    tool_name = str(
        tool_call.get("title")
        or tool_call.get("kind")
        or params.get("toolName")
        or "acp_tool"
    ).strip()
    raw_input = tool_call.get("rawInput")
    if raw_input is None:
        raw_input = params.get("input")
    if isinstance(raw_input, dict):
        return tool_name, raw_input
    if raw_input is not None:
        return tool_name, {"input": raw_input}
    return tool_name, {}


def text_prompt(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text}]


__all__ = [
    "ACP_PRESETS",
    "ACP_PRESET_ENV_PREFIXES",
    "PROTOCOL_VERSION",
    "ACPCapabilities",
    "ACPProtocolError",
    "encode_notification",
    "encode_request",
    "encode_response",
    "initialize_params",
    "negotiate",
    "parse_line",
    "permission_request_summary",
    "permission_response",
    "text_prompt",
    "update_text",
    "update_tool_event",
]
