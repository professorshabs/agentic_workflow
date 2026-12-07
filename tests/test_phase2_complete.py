"""Phase 2 tests: HTTP MCP, ACP live permissions/events, streaming events, /usage, stream-json."""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console

from atlas.harnesses.acp import ACPClient
from atlas.harnesses.acp_contracts import (
    encode_notification,
    encode_request,
    encode_response,
    parse_line,
    permission_request_summary,
    update_tool_event,
)
from atlas.harnesses.antigravity import AntigravityCLIAdapter, _extract_agy_stream_event
from atlas.harnesses.approval_bridge import ApprovalBridge, ApprovalDecision, ApprovalRequest
from atlas.harnesses.claude_code import ClaudeCodeAdapter, _parse_claude_stream_meta_event
from atlas.harnesses.mcp_http import AtlasHTTPMCPServer, MCPToolSpec, build_atlas_mcp_server
from atlas.knowledge import KnowledgeConfig
from atlas.tui import app as app_mod
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionMetadata
from atlas.tui.slash import KNOWN_COMMANDS
from atlas.tui.usage import format_usage_bar, parse_agy_usage_json

_MINIMAL_YAML = """
roles:
  parser: [openrouter/test]
limits:
  max_parallel_calls: 2
  max_tokens: 100
  timeout_seconds: 10
  attempts_per_model: 1
"""


async def _async_val(val: Any) -> Any:
    return val


async def test_http_mcp_server_auth_tools_and_brain_handlers(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    brain_root = tmp_path / "open_brain"
    (brain_root / "wiki").mkdir(parents=True)
    note = brain_root / "wiki" / "auth-notes.md"
    note.write_text("# Auth Design\nBearer token rotation notes.\n", encoding="utf-8")

    cfg = KnowledgeConfig(brain_path=brain_root, qdrant_url="http://127.0.0.1:9")

    async def fake_sup(question: str, focus: str) -> str:
        return f"Supervisor consensus on {question} ({focus or 'general'})"

    async with build_atlas_mcp_server(
        knowledge_cfg=cfg, consult_supervisors_fn=fake_sup
    ) as srv:
        headers = {"Authorization": f"Bearer {srv.token}"}
        async with httpx.AsyncClient() as client:
            # 401 when bearer token is wrong or missing
            unauth = await client.post(
                srv.url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
            )
            assert unauth.status_code == 401

            bad_tok = await client.post(
                srv.url,
                headers={"Authorization": "Bearer wrong"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert bad_tok.status_code == 401

            # initialize + tools/list
            init = await client.post(
                srv.url,
                headers=headers,
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            )
            assert init.status_code == 200
            assert init.json()["result"]["serverInfo"]["name"] == "atlas_tools"

            listed = await client.post(
                srv.url,
                headers=headers,
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            )
            names = [t["name"] for t in listed.json()["result"]["tools"]]
            assert names == [
                "search_qdrant",
                "search_brain",
                "read_brain_note",
                "consult_supervisors",
            ]

            # tools/call: search_brain + read_brain_note + consult_supervisors
            sb = await client.post(
                srv.url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "search_brain", "arguments": {"query": "rotation"}},
                },
            )
            assert "auth-notes.md" in sb.json()["result"]["content"][0]["text"]

            rn = await client.post(
                srv.url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "read_brain_note",
                        "arguments": {"rel_path": "wiki/auth-notes.md"},
                    },
                },
            )
            assert "Bearer token rotation notes." in rn.json()["result"]["content"][0]["text"]

            sup = await client.post(
                srv.url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "consult_supervisors",
                        "arguments": {"question": "Use SQLite?", "focus": "concurrency"},
                    },
                },
            )
            assert "Supervisor consensus" in sup.json()["result"]["content"][0]["text"]

            # Unknown tool returns isError=True cleanly
            unknown = await client.post(
                srv.url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "nonexistent", "arguments": {}},
                },
            )
            assert unknown.json()["result"]["isError"] is True

        claude_entry = srv.claude_mcp_entry()
        assert claude_entry["type"] == "http"
        assert claude_entry["headers"]["Authorization"] == f"Bearer {srv.token}"
        acp_entry = srv.acp_mcp_entry()
        assert acp_entry["name"] == "atlas_tools"
        assert acp_entry["headers"][0]["value"] == f"Bearer {srv.token}"

    knowledge_only = build_atlas_mcp_server(knowledge_cfg=cfg, consult_supervisors_fn=None)
    assert knowledge_only.tool_names == ["search_qdrant", "search_brain", "read_brain_note"]


async def test_http_mcp_server_handler_error_and_approval_bridge_merge(tmp_path):
    async def boom(_args: dict[str, Any]) -> str:
        raise RuntimeError("boom!")

    srv = AtlasHTTPMCPServer(
        [
            MCPToolSpec(
                name="boom", description="fail", input_schema={"type": "object"}, handler=boom
            )
        ]
    )
    async with srv:
        async with httpx.AsyncClient() as client:
            res = await client.post(
                srv.url,
                headers={"Authorization": f"Bearer {srv.token}"},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "boom", "arguments": {}},
                },
            )
            assert res.json()["result"]["isError"] is True
            assert "boom!" in res.json()["result"]["content"][0]["text"]

        async def _deny(_req: ApprovalRequest) -> ApprovalDecision:
            return ApprovalDecision(False)

        async with ApprovalBridge(
            _deny, extra_mcp_servers={"atlas_tools": srv.claude_mcp_entry()}
        ) as bridge:
            assert bridge.config_path is not None
            cfg = json.loads(bridge.config_path.read_text(encoding="utf-8"))
            assert set(cfg["mcpServers"].keys()) == {"atlas", "atlas_tools"}


async def test_acp_client_live_permission_ui_events_and_resume_fallback(tmp_path):
    fake_agent = tmp_path / "fake_acp.py"
    fake_agent.write_text(
        """
import json, sys

def send(obj):
    print(json.dumps(obj), flush=True)

for raw in sys.stdin:
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}})
    elif method == "session/resume":
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32002, "message": "not found"}})
    elif method == "session/new":
        assert len(params.get("mcpServers") or []) == 1
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "acp-sess-99"}})
    elif method == "session/prompt":
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "tool_call",
                    "title": "Edit",
                    "rawInput": {"file_path": "a.py"},
                }
            },
        })
        send({
            "jsonrpc": "2.0",
            "id": 900,
            "method": "session/request_permission",
            "params": {
                "toolCall": {"title": "Bash", "rawInput": {"command": "pytest -q"}},
                "options": [
                    {"kind": "allow_once", "optionId": "opt-allow"},
                    {"kind": "reject_once", "optionId": "opt-deny"},
                ],
            },
        })
        ans = json.loads(sys.stdin.readline())
        choice = (ans.get("result") or {}).get("outcome", {}).get("optionId")
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"choice={choice}"},
                }
            },
        })
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
""",
        encoding="utf-8",
    )

    seen_reqs: list[ApprovalRequest] = []
    seen_events: list[dict[str, Any]] = []

    async def approver(req: ApprovalRequest) -> ApprovalDecision:
        seen_reqs.append(req)
        return ApprovalDecision(allow=True)

    client = ACPClient(
        [sys.executable, str(fake_agent)],
        cwd=tmp_path,
        env={"PATH": str(Path(sys.executable).parent)},
        allow_writes=True,
        sandbox=False,
        approver=approver,
        on_event=seen_events.append,
        mcp_servers=[{"type": "http", "name": "atlas_tools", "url": "http://127.0.0.1:9/mcp"}],
    )
    async with client:
        await client.initialize()
        out = await client.prompt("run it", model=None, timeout=10.0, session_id="stale-acp")
    assert out == "choice=opt-allow"
    assert client.last_session_id == "acp-sess-99"
    assert len(seen_reqs) == 1
    assert seen_reqs[0].tool_name == "Bash"
    assert seen_reqs[0].input["command"] == "pytest -q"
    assert any(e["type"] == "tool_use" and e["tool_name"] == "Edit" for e in seen_events)


def test_acp_contract_helpers_parse_events_and_permissions():
    assert update_tool_event(
        {"update": {"sessionUpdate": "subagent_start", "title": "Researcher"}}
    ) == {"type": "subagent", "tool_name": "Subagent", "summary": "Researcher", "status": ""}
    t, inp = permission_request_summary(
        {"toolCall": {"kind": "write", "rawInput": {"path": "x.py"}}}
    )
    assert t == "write"
    assert inp == {"path": "x.py"}
    # Keep encode_*/parse_line referenced cleanly
    msg = parse_line(encode_notification("x", {"a": 1}))
    assert msg and msg["method"] == "x"
    assert parse_line(encode_request(1, "m", {})) is not None
    assert parse_line(encode_response(1, result={})) is not None


async def test_claude_and_agy_stream_meta_events_forwarded(tmp_path, monkeypatch):
    # Parse Claude meta events directly
    init_ev = _parse_claude_stream_meta_event(
        json.dumps({"type": "system", "subtype": "init", "model": "sonnet", "tools": ["Read"]})
    )
    assert init_ev == {"type": "init", "model": "sonnet", "tools_count": 1, "mcp_servers": []}

    retry_ev = _parse_claude_stream_meta_event(
        json.dumps({"type": "system", "subtype": "api_retry", "attempt": 2, "error": "429"})
    )
    assert retry_ev and retry_ev["type"] == "api_retry" and retry_ev["attempt"] == 2

    rl_ev = _parse_claude_stream_meta_event(
        json.dumps(
            {
                "type": "rate_limit_event",
                "rate_limit_info": {"rateLimitType": "five_hour", "utilization": 0.42},
            }
        )
    )
    assert rl_ev == {"type": "rate_limit", "window": "five_hour", "pct": 42.0, "resets_at": ""}

    sub_ev = _parse_claude_stream_meta_event(
        json.dumps(
            {
                "type": "stream_event",
                "event": {
                    "type": "content_block_start",
                    "content_block": {
                        "type": "tool_use",
                        "name": "Agent",
                        "input": {"query": "find"},
                    },
                },
            }
        )
    )
    assert sub_ev and sub_ev["type"] == "subagent" and sub_ev["tool_name"] == "Agent"

    # Claude adapter wiring with extra_mcp_servers (without approver) + on_event
    fake_claude = tmp_path / "claude"
    fake_claude.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_claude) if n == "claude" else None)

    captured_cmd: list[str] = []

    async def fake_claude_stream(args, *, on_stdout_line=None, **_kw):
        captured_cmd[:] = list(args)
        assert "--mcp-config" in args
        lines = [
            json.dumps({"type": "system", "subtype": "init", "model": "sonnet", "tools": ["Read"]}),
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "tool_use", "name": "Read", "input": {"file_path": "a.py"}}
                        ]
                    },
                }
            ),
            json.dumps({"type": "result", "result": "All good", "session_id": "cs-1", "usage": {}}),
        ]
        for ln in lines:
            if on_stdout_line:
                on_stdout_line(ln)
        return 0, "\n".join(lines), ""

    monkeypatch.setattr("atlas.harnesses.claude_code.run_streaming_lines", fake_claude_stream)
    cad = ClaudeCodeAdapter()
    monkeypatch.setattr(cad, "_version", lambda _b, _e: _async_val("2.1.331"))
    claude_events: list[dict[str, Any]] = []
    txt, sid, _ = await cad.run_chat_turn(
        model="sonnet",
        prompt_text="check",
        cwd=tmp_path,
        on_text_delta=lambda _d: None,
        on_event=claude_events.append,
        extra_mcp_servers={"atlas_tools": {"type": "http", "url": "http://127.0.0.1:1/mcp"}},
    )
    assert txt == "All good" and sid == "cs-1"
    assert [e["type"] for e in claude_events] == ["init", "tool_use"]

    # AGY step_update event parsing & forwarding
    assert _extract_agy_stream_event(
        json.dumps({"type": "step_update", "tool_name": "edit_file", "tool_info": {"path": "x.py"}})
    ) == {"type": "tool_use", "tool_name": "edit_file", "summary": "x.py"}

    fake_agy = tmp_path / "agy"
    fake_agy.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_agy) if n == "agy" else None)
    monkeypatch.setattr(
        "atlas.harnesses.antigravity._agy_help_flags",
        lambda _b, _e: _async_val(frozenset({"stream-json"})),
    )

    async def fake_agy_stream(args, *, on_stdout_line=None, **_kw):
        lines = [
            json.dumps({"type": "step_update", "subagent_info": {"name": "Reviewer"}}),
            json.dumps({"type": "result", "status": "SUCCESS", "response": "AGY ok"}),
        ]
        for ln in lines:
            if on_stdout_line:
                on_stdout_line(ln)
        return 0, "\n".join(lines), ""

    monkeypatch.setattr("atlas.harnesses.antigravity.run_streaming_lines", fake_agy_stream)
    aad = AntigravityCLIAdapter()
    monkeypatch.setattr(aad, "_version", lambda _b: _async_val("1.5.20"))
    agy_events: list[dict[str, Any]] = []
    atxt, _, _ = await aad.run_chat_turn(
        model="gemini-4-neon-medium",
        prompt_text="check",
        cwd=tmp_path,
        stream_json=True,
        on_event=agy_events.append,
    )
    assert atxt == "AGY ok"
    assert agy_events == [{"type": "subagent", "tool_name": "Subagent", "summary": "Reviewer"}]


def test_usage_parsing_bars_cache_hit_and_render():
    assert "usage" in KNOWN_COMMANDS
    bar = format_usage_bar(50, width=10, unicode=False)
    assert bar == "#####-----  50.0%"

    windows = parse_agy_usage_json(
        json.dumps(
            {
                "quotas": [
                    {"model": "neon-medium", "used_percent": 35, "resetTime": "20:00Z"},
                    {"model": "opus", "remainingFraction": 0.1},
                ]
            }
        )
    )
    assert [w.label for w in windows] == ["neon-medium", "opus"]
    assert windows[0].pct == 35.0
    assert windows[1].pct == 90.0

    list_windows = parse_agy_usage_json(
        json.dumps([{"label": "flash", "used": 25, "limit": 100}])
    )
    assert len(list_windows) == 1 and list_windows[0].pct == 25.0

    meta = SessionMetadata(
        session_id="sess-usage-1",
        cwd="/tmp",
        driver="sonnet",
        created_at="2026-12-07T00:00:00Z",
        updated_at="2026-12-07T00:01:00Z",
        prompt_tokens=1000,
        cached_tokens=800,
        completion_tokens=200,
        total_tokens=1200,
    )
    buf = io.StringIO()
    renderer = TUIRenderer(BrandIdentity(), Console(file=buf, force_terminal=False, width=100))
    renderer.render_usage(meta, windows=windows)
    renderer.render_harness_event_row({"type": "tool_use", "tool_name": "Read", "summary": "a.py"})
    out = buf.getvalue()
    assert "80.0% (800 cached)" in out
    assert "agy:neon-medium" in out
    assert "resets 20:00Z" in out
    assert "Read a.py" in out


def test_run_headless_prompt_stream_json_emits_ndjson(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(_MINIMAL_YAML, encoding="utf-8")

    async def fake_turn(self, user_text: str):
        if self._stream_json_emit is not None:
            self._stream_json_emit({"type": "delta", "text": "Hello "})
            self._stream_json_emit({"type": "delta", "text": "stream"})
        self._record_turn(
            user_text,
            DriverTurnResult(
                text="Hello stream",
                driver="openrouter/test",
                model="openrouter/test",
                harness="litellm",
                prompt_tokens=20,
                completion_tokens=10,
                cached_tokens=5,
                total_tokens=30,
            ),
        )

    monkeypatch.setattr(app_mod.AtlasInteractiveSession, "handle_chat_turn", fake_turn)
    code = app_mod.run_headless_prompt(
        "hi",
        workspace=tmp_path,
        config_path=cfg,
        driver="openrouter/test",
        no_local_start=True,
        session_root=tmp_path / "sessions",
        output_format="stream-json",
    )
    assert code == 0
    lines = [json.loads(ln) for ln in capsys.readouterr().out.strip().splitlines()]
    assert [ln["type"] for ln in lines] == ["init", "delta", "delta", "result"]
    assert lines[-1]["text"] == "Hello stream"
    assert lines[-1]["tokens"]["cached_tokens"] == 5
