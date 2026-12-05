"""Live approvals for `claude -p` (docs/SUPERVISE_SESSION_DESIGN.md, Phase 2).

The MCP server is driven over stdio exactly as Claude Code drives it (the message shapes were
checked against `claude` 2.1.337); no real harness runs here.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from atlas.harnesses.approval_bridge import (
    APPROVAL_MCP_SCRIPT,
    APPROVAL_TOOL,
    ApprovalBridge,
    ApprovalDecision,
    ApprovalRequest,
)


async def _drive_mcp(env: dict[str, str], messages: list[dict]) -> list[dict]:
    """Run approval_mcp.py like Claude Code does and collect its replies."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(APPROVAL_MCP_SCRIPT),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={"PATH": os.environ.get("PATH", ""), **env},
    )
    data = "".join(json.dumps(m) + "\n" for m in messages).encode()
    out, err = await asyncio.wait_for(proc.communicate(data), timeout=30)
    assert proc.returncode == 0, err.decode()
    return [json.loads(line) for line in out.decode().splitlines() if line.strip()]


def _call(tool_name: str, tool_input: dict, msg_id: int = 2) -> dict:
    # Shape captured from claude 2.1.337.
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "tools/call",
        "params": {
            "name": "approve",
            "arguments": {"tool_name": tool_name, "input": tool_input, "tool_use_id": "toolu_x1"},
            "_meta": {"claudecode/toolUseId": "toolu_x1", "progressToken": 2},
        },
    }


def _answer(reply: dict) -> dict:
    content = reply["result"]["content"]
    assert len(content) == 1 and content[0]["type"] == "text"
    assert "structuredContent" not in reply["result"]
    return json.loads(content[0]["text"])


def _env(bridge: ApprovalBridge) -> dict[str, str]:
    assert bridge.config_path is not None
    cfg = json.loads(bridge.config_path.read_text())
    return cfg["mcpServers"]["atlas"]["env"]


async def test_handshake_lists_the_approve_tool() -> None:
    replies = await _drive_mcp(
        {},
        [
            {"jsonrpc": "2.0", "id": 0, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 9, "method": "resources/list"},
        ],
    )
    assert [r["id"] for r in replies] == [0, 1, 9]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert replies[0]["result"]["capabilities"] == {"tools": {}}
    tools = replies[1]["result"]["tools"]
    assert [t["name"] for t in tools] == ["approve"]
    assert replies[2]["error"]["code"] == -32601


async def test_allow_and_deny_reach_claude_in_the_expected_shape() -> None:
    seen: list[ApprovalRequest] = []

    async def handler(req: ApprovalRequest) -> ApprovalDecision:
        seen.append(req)
        if req.tool_name == "Bash":
            return ApprovalDecision(True)
        return ApprovalDecision(False, "No web today.")

    async with ApprovalBridge(handler) as bridge:
        replies = await _drive_mcp(
            _env(bridge),
            [
                _call("Bash", {"command": "pytest -q"}, 2),
                _call("WebFetch", {"url": "https://example.com", "prompt": "p"}, 3),
            ],
        )
    assert _answer(replies[0]) == {"behavior": "allow"}
    assert _answer(replies[1]) == {"behavior": "deny", "message": "No web today."}
    assert [(r.tool_name, r.input, r.tool_use_id) for r in seen] == [
        ("Bash", {"command": "pytest -q"}, "toolu_x1"),
        ("WebFetch", {"url": "https://example.com", "prompt": "p"}, "toolu_x1"),
    ]
    assert [r.tool_name for r in bridge.denied] == ["WebFetch"]


async def test_a_wrong_token_is_denied_without_asking() -> None:
    asked: list[str] = []

    async def handler(req: ApprovalRequest) -> ApprovalDecision:
        asked.append(req.tool_name)
        return ApprovalDecision(True)

    async with ApprovalBridge(handler) as bridge:
        env = {**_env(bridge), "ATLAS_APPROVAL_TOKEN": "not-the-token"}
        replies = await _drive_mcp(env, [_call("Bash", {"command": "ls"})])
    assert _answer(replies[0])["behavior"] == "deny"
    assert asked == []


async def test_unreachable_atlas_denies() -> None:
    replies = await _drive_mcp(
        {"ATLAS_APPROVAL_SOCKET": "/tmp/atlas-no-such-socket", "ATLAS_APPROVAL_TOKEN": "t"},
        [_call("Bash", {"command": "ls"})],
    )
    assert _answer(replies[0])["behavior"] == "deny"
    replies = await _drive_mcp({}, [_call("Bash", {"command": "ls"})])
    assert _answer(replies[0])["behavior"] == "deny"


async def test_a_failing_prompt_denies_and_waiting_time_is_counted() -> None:
    async def handler(req: ApprovalRequest) -> ApprovalDecision:
        await asyncio.sleep(0.05)
        raise RuntimeError("terminal gone")

    async with ApprovalBridge(handler) as bridge:
        replies = await _drive_mcp(_env(bridge), [_call("Bash", {"command": "make"})])
    answer = _answer(replies[0])
    assert answer["behavior"] == "deny" and "terminal gone" in answer["message"]
    assert bridge.waiting_seconds >= 0.05


async def test_requests_are_answered_one_at_a_time() -> None:
    active = 0
    peak = 0

    async def handler(req: ApprovalRequest) -> ApprovalDecision:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return ApprovalDecision(True)

    async with ApprovalBridge(handler) as bridge:
        env = _env(bridge)
        await asyncio.gather(
            *(_drive_mcp(env, [_call("Bash", {"command": f"echo {i}"})]) for i in range(3))
        )
    assert peak == 1


async def test_config_is_private_and_cleaned_up(tmp_path: Path) -> None:
    async def handler(req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(False)

    async with ApprovalBridge(handler) as bridge:
        assert bridge.config_path is not None and bridge.socket_path is not None
        folder = bridge.config_path.parent
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
        assert stat.S_IMODE(bridge.config_path.stat().st_mode) == 0o600
        assert len(str(bridge.socket_path)) < 100  # macOS limit is about 104 bytes
        args = bridge.claude_args()
        assert args == [
            "--mcp-config", str(bridge.config_path), "--permission-prompt-tool", APPROVAL_TOOL
        ]
        assert "--strict-mcp-config" in bridge.claude_args(strict=True)
        server = json.loads(bridge.config_path.read_text())["mcpServers"]["atlas"]
        assert server["command"] == sys.executable
        assert server["args"] == ["-I", str(APPROVAL_MCP_SCRIPT)]
        assert int(ApprovalBridge.claude_env()["MCP_TOOL_TIMEOUT"]) >= 600_000
    assert not folder.exists()


def test_claude_args_need_a_started_bridge() -> None:
    async def handler(req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(False)

    with pytest.raises(RuntimeError):
        ApprovalBridge(handler).claude_args()
