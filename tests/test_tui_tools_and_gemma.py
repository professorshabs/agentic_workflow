"""Offline tests for DIY workspace tools, permission gates, and LocalGemmaDriver."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
from typing import Any

from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.tui.drivers import LocalGemmaDriver
from atlas.tui.tools import WorkspaceToolkit


def _start_mock_openai(handler_fn: Any) -> tuple[str, Any, threading.Thread]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            status, chunks = handler_fn(payload)
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _Srv(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1", srv, th


def _sse_tool(call_id: str, name: str, args: dict[str, Any]) -> list[str]:
    c1 = {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }
    return [f"data: {json.dumps(c1)}\n\n", "data: [DONE]\n\n"]


def _sse_text(text: str) -> list[str]:
    c1 = {
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
    }
    return [f"data: {json.dumps(c1)}\n\n", "data: [DONE]\n\n"]


async def test_workspace_toolkit_permissions_and_sensitive_deny(tmp_path):
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    (tmp_path / "src.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    approvals: list[tuple[str, str]] = []

    async def approve(action: str, title: str, preview: str) -> str:
        approvals.append((action, title))
        if action == "read_sensitive":
            return "no"
        if action == "edit_file":
            return "yes"
        return "no"

    tk = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=approve)

    denied_env = await tk.dispatch("read_file", json.dumps({"path": ".env"}))
    assert "Denied:" in denied_env

    glob_out = await tk.dispatch("glob_files", json.dumps({"pattern": "*.py"}))
    assert "src.py" in glob_out

    grep_out = await tk.dispatch("grep_search", json.dumps({"pattern": "greet"}))
    assert "src.py" in grep_out

    edit_out = await tk.dispatch(
        "edit_file",
        json.dumps({"path": "src.py", "old_text": "'hi'", "new_text": "'hello'"}),
    )
    assert "Edited src.py" in edit_out
    assert "hello" in (tmp_path / "src.py").read_text(encoding="utf-8")

    ro_tk = WorkspaceToolkit(tmp_path, permission_mode="read-only")
    ro_out = await ro_tk.dispatch("write_file", json.dumps({"path": "x.txt", "content": "1"}))
    assert "Denied:" in ro_out


async def test_sensitive_aliases_are_filtered_from_read_and_search(tmp_path, monkeypatch):
    from atlas.tui import tools as tools_module

    (tmp_path / ".env").write_text("API_KEY=needle-secret\n", encoding="utf-8")
    (tmp_path / "secrets.json").write_text('{"token": "needle-secret"}\n', encoding="utf-8")
    (tmp_path / "safe.py").write_text("needle-safe\n", encoding="utf-8")
    (tmp_path / "alias.txt").symlink_to(tmp_path / ".env")

    approvals: list[tuple[str, str]] = []

    async def deny_sensitive(action: str, title: str, _preview: str) -> str:
        approvals.append((action, title))
        return "no"

    toolkit = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=deny_sensitive)
    read = await toolkit.dispatch("read_file", json.dumps({"path": "alias.txt"}))
    assert read.startswith("Denied:")
    assert approvals == [("read_sensitive", "Read sensitive file .env?")]

    async def search_with_rg() -> str:
        return await tools_module.grep_search_workspace(tmp_path, "needle")

    rg_result = await search_with_rg()
    assert "safe.py:1: needle-safe" in rg_result
    assert "needle-secret" not in rg_result
    assert "secrets.json" not in rg_result

    monkeypatch.setattr(tools_module.shutil, "which", lambda _name: None)
    fallback_result = await search_with_rg()
    assert "safe.py:1: needle-safe" in fallback_result
    assert "needle-secret" not in fallback_result
    assert "secrets.json" not in fallback_result

    alias_search = await tools_module.grep_search_workspace(tmp_path, "needle", path="alias.txt")
    assert "sensitive files are excluded" in alias_search


async def test_local_gemma_driver_streams_and_applies_edit(tmp_path):
    (tmp_path / "app.py").write_text("VAL = 1\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg)
    turn_idx = [0]

    def handler(payload: dict[str, Any]):
        del payload
        turn_idx[0] += 1
        if turn_idx[0] == 1:
            return 200, _sse_tool(
                "c1",
                "edit_file",
                {"path": "app.py", "old_text": "VAL = 1", "new_text": "VAL = 2"},
            )
        return 200, _sse_text("Updated VAL to 2.")

    base_url, srv, th = _start_mock_openai(handler)
    try:
        cand = LocalModelCandidate(
            provider="lm_studio",
            name="google/gemma-4-12b-qat",
            base_url=base_url,
            parameter_size_b=12.0,
            supports_tools=True,
        )
        driver = LocalGemmaDriver(candidate=cand, router=router)
        tk = WorkspaceToolkit(tmp_path, permission_mode="auto-edit", allow_shell=False)
        res = await driver.run_turn(
            user_text="Bump VAL to 2",
            history=[],
            toolkit=tk,
            notify=lambda _m: None,
        )
        assert res.text == "Updated VAL to 2."
        assert res.cost_source == "local_free"
        assert res.total_tokens == 72
        assert "VAL = 2" in (tmp_path / "app.py").read_text(encoding="utf-8")
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)
