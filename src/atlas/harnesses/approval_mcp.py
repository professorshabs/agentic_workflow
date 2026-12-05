"""Atlas's permission-prompt MCP server for `claude -p --permission-prompt-tool`.

Claude Code starts this file as a stdio MCP server (`--mcp-config`). When Claude wants to use a
tool that its permission rules don't allow on their own (a shell command, a web fetch), it calls
the `approve` tool here. This server forwards the request to the Atlas chat over a private unix
socket (`ATLAS_APPROVAL_SOCKET`, with the per-turn `ATLAS_APPROVAL_TOKEN`) and returns the
user's answer as the one text block Claude Code expects:

    {"behavior": "allow"}  or  {"behavior": "deny", "message": "..."}

Checked against `claude` 2.1.337: Claude calls `approve` with `tool_name`, `input` and
`tool_use_id` (docs/SUPERVISE_SESSION_DESIGN.md). Standard library only: Atlas runs it with
`python -I <this file>`, so it starts fast and imports nothing from Atlas. If Atlas can't be
reached, every request is denied.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from typing import Any

TOOL_NAME = "approve"
_FALLBACK_PROTOCOL = "2025-06-18"
_MAX_ANSWER_BYTES = 1024 * 1024

_TOOL_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": "Ask the Atlas user to approve a tool call (used by --permission-prompt-tool).",
    "inputSchema": {
        "type": "object",
        "properties": {
            "tool_name": {"type": "string"},
            "input": {"type": "object"},
            "tool_use_id": {"type": "string"},
        },
        "required": ["tool_name", "input"],
    },
}


def _deny(message: str) -> dict[str, Any]:
    return {"behavior": "deny", "message": message}


def ask_atlas(arguments: dict[str, Any]) -> dict[str, Any]:
    """Forward one approval request to Atlas and return Claude Code's answer object."""
    path = os.environ.get("ATLAS_APPROVAL_SOCKET", "")
    token = os.environ.get("ATLAS_APPROVAL_TOKEN", "")
    if not path or not token:
        return _deny("Atlas approvals are not set up for this run, so the action was not run.")
    tool_input = arguments.get("input")
    request = {
        "token": token,
        "tool_name": str(arguments.get("tool_name") or ""),
        "input": tool_input if isinstance(tool_input, dict) else {},
        "tool_use_id": str(arguments.get("tool_use_id") or ""),
    }
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.connect(path)
            conn.sendall((json.dumps(request) + "\n").encode("utf-8"))
            buf = b""
            while not buf.endswith(b"\n") and len(buf) < _MAX_ANSWER_BYTES:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
        answer = json.loads(buf.decode("utf-8") or "{}")
    except (OSError, ValueError):
        return _deny("Atlas could not be reached to approve this, so it was not run.")
    if not isinstance(answer, dict):
        return _deny("Atlas sent an unreadable answer, so the action was not run.")
    if answer.get("behavior") == "allow":
        out: dict[str, Any] = {"behavior": "allow"}
        if isinstance(answer.get("updatedInput"), dict):
            out["updatedInput"] = answer["updatedInput"]
        return out
    return _deny(str(answer.get("message") or "The user declined this in Atlas."))


def handle(message: dict[str, Any]) -> dict[str, Any] | None:
    """Answer one JSON-RPC message; `None` for notifications."""
    method = message.get("method")
    msg_id = message.get("id")
    if msg_id is None:
        return None
    if method == "initialize":
        params = message.get("params") or {}
        version = params.get("protocolVersion") if isinstance(params, dict) else None
        result: dict[str, Any] = {
            "protocolVersion": version or _FALLBACK_PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "atlas", "version": "1"},
        }
    elif method == "tools/list":
        result = {"tools": [_TOOL_SCHEMA]}
    elif method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name") if isinstance(params, dict) else None
        if name != TOOL_NAME:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": f"Unknown tool: {name}"},
            }
        arguments = params.get("arguments") if isinstance(params, dict) else None
        answer = ask_atlas(arguments if isinstance(arguments, dict) else {})
        # One text block and no `structuredContent`: anything else is "an invalid result".
        result = {"content": [{"type": "text", "text": json.dumps(answer)}]}
    elif method == "ping":
        result = {}
    else:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        reply = handle(message)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
