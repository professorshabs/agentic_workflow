"""Regression tests for Round-2 Phase 2 code review findings (A–I)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

import atlas.tui.app as app_module
from atlas.harnesses.base import HarnessInvocationResult
from atlas.harnesses.mcp_http import AtlasHTTPMCPServer, MCPToolSpec
from atlas.harnesses.process_group import _pid_is_alive, run_streaming_lines
from atlas.installer import _assert_safe_purge_dir
from atlas.router import ModelRouter
from atlas.tui import usage as usage_module
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer, summarize_unified_diff
from atlas.tui.session import SessionStore
from atlas.tui.supervisors import ReviewedAnswer, ReviewerReport


def _make_session(
    tmp_path: Path, *, driver: str = "sonnet", supervisors: list[str] | None = None
) -> app_module.AtlasInteractiveSession:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    sup_yaml = json.dumps(supervisors or ["sonnet", "neon-medium"])
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        f"chat:\n  supervisors: {sup_yaml}\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions="ask")
    console = Console(record=True, width=120)
    return app_module.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )


# ---------------------------------------------------------------------------
# Finding B: consult_supervisors MCP gate, Claude-only filter, cap, telemetry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_consult_supervisors_gates_filters_caps_and_records_cost(tmp_path, monkeypatch):
    sess = _make_session(tmp_path, supervisors=["neon-medium"])
    # Only agy supervisor configured -> refused before prompting
    out_no_claude = await sess._consult_supervisors_for_mcp("Arch question?", "security")
    assert "No Claude Code supervisors" in out_no_claude

    # Now configure mixed [sonnet, neon-medium]
    sess.meta.supervisors = ["sonnet", "neon-medium"]
    reviewed_calls: list[dict[str, Any]] = []

    async def fake_review(**kwargs: Any) -> ReviewedAnswer:
        reviewed_calls.append(kwargs)
        usage = HarnessInvocationResult(
            text="{}",
            used_model="sonnet",
            harness="claude_code",
            auth_mode="subscription",
            prompt_tokens=120,
            completion_tokens=40,
            total_tokens=160,
            cost_usd=0.012,
            cost_source="subscription",
            usage_reported=True,
        )
        return ReviewedAnswer(
            problems=[],
            better_answer="Use explicit transactional outbox.",
            disagreements=[],
            consolidator="single_supervisor",
            reviewers=[
                ReviewerReport(
                    name="sonnet", model="sonnet", harness="claude_code", review=None, usage=usage
                )
            ],
            notices=[],
        )

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)

    # Declining confirmation skips execution
    async def decline(_msg: str) -> bool:
        return False

    monkeypatch.setattr(sess, "_confirm_yes_no", decline)
    declined = await sess._consult_supervisors_for_mcp("Use Kafka?", "design")
    assert "declined" in declined.lower()
    assert reviewed_calls == []

    # Approving executes ONLY Claude supervisors, disallows agy merge fallback, records usage
    async def approve(_msg: str) -> bool:
        return True

    monkeypatch.setattr(sess, "_confirm_yes_no", approve)
    res1 = await sess._consult_supervisors_for_mcp("Use Kafka?", "design")
    assert "transactional outbox" in res1
    assert len(reviewed_calls) == 1
    assert reviewed_calls[0]["supervisors"] == ["sonnet"]
    assert reviewed_calls[0]["allow_agy_merge_fallback"] is False
    assert len(sess.session_calls) == 1
    assert sess.meta.total_tokens == 160
    assert sess.meta.cost_usd == pytest.approx(0.012)

    # Second call succeeds; third hits the per-turn limit
    await sess._consult_supervisors_for_mcp("Second Q?", "check")
    limited = await sess._consult_supervisors_for_mcp("Third Q?", "check")
    assert "limit reached" in limited.lower()
    assert len(reviewed_calls) == 2


# ---------------------------------------------------------------------------
# Finding C: streaming callback errors kill child; CancelledError avoids 5s stall
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_streaming_lines_kills_child_when_callback_raises(tmp_path):
    pid_file = tmp_path / "child.pid"
    reg = tmp_path / "pids.jsonl"
    script = (
        "import os, pathlib, sys, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "print('boom-line', flush=True); "
        "time.sleep(30)"
    )

    def bad_cb(_line: str) -> None:
        raise RuntimeError("ui crash")

    with pytest.raises(RuntimeError, match="ui crash"):
        await run_streaming_lines(
            [sys.executable, "-c", script],
            env=os.environ,
            on_stdout_line=bad_cb,
            registry_path=reg,
        )

    child_pid = int(pid_file.read_text().strip())
    assert not _pid_is_alive(child_pid)


@pytest.mark.asyncio
async def test_run_streaming_lines_cancel_does_not_stall_on_stdout_flush(tmp_path):
    pid_file = tmp_path / "sigint_child.pid"
    reg = tmp_path / "pids.jsonl"
    script = (
        "import os, pathlib, signal, sys, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "def _on_int(signum, frame):\n"
        "    for i in range(400):\n"
        "        sys.stdout.write(('x' * 512) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, _on_int)\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    ready = asyncio.Event()

    def on_line(line: str) -> None:
        if line == "ready":
            ready.set()

    task = asyncio.create_task(
        run_streaming_lines(
            [sys.executable, "-c", script],
            env=os.environ,
            on_stdout_line=on_line,
            registry_path=reg,
        )
    )
    await asyncio.wait_for(ready.wait(), timeout=5.0)
    t0 = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0
    child_pid = int(pid_file.read_text().strip())
    assert not _pid_is_alive(child_pid)


# ---------------------------------------------------------------------------
# Finding D: MCP protocolVersion negotiation, non-ASCII auth, truncated body
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_http_echoes_protocol_and_handles_bad_auth_and_eof(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    async def noop(_args: dict[str, Any]) -> str:
        return "ok"

    srv = AtlasHTTPMCPServer([MCPToolSpec("ping_tool", "Ping", {"type": "object"}, noop)])
    async with srv:
        assert srv.port is not None
        async with httpx.AsyncClient() as client:
            init = await client.post(
                srv.url,
                headers={"Authorization": f"Bearer {srv.token}"},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                },
            )
            assert init.status_code == 200
            assert init.json()["result"]["protocolVersion"] == "2024-11-05"

        # Raw non-ASCII auth header must return 401 cleanly (no TypeError in hmac.compare_digest)
        reader, writer = await asyncio.open_connection("127.0.0.1", srv.port)
        writer.write(
            b"POST /mcp HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer \xe9\xe8\r\n"
            b"Content-Length: 2\r\n\r\n{}"
        )
        await writer.drain()
        resp = await reader.read()
        assert b"401 Unauthorized" in resp
        writer.close()

        # Truncated body before Content-Length must close cleanly with 400 (no crash)
        reader2, writer2 = await asyncio.open_connection("127.0.0.1", srv.port)
        writer2.write(
            f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {srv.token}\r\n"
            f"Content-Length: 500\r\n\r\n{{\"a\"".encode()
        )
        writer2.write_eof()
        await writer2.drain()
        resp2 = await reader2.read()
        assert b"400 Bad Request" in resp2
        writer2.close()


# ---------------------------------------------------------------------------
# Finding E: fetch_agy_usage uses scoped _antigravity_env()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_agy_usage_strips_provider_api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret")
    monkeypatch.setattr(usage_module.shutil, "which", lambda _name: "/fake/agy")

    captured_env: dict[str, str] = {}

    class _FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"[]", b""

    async def fake_exec(*_args: Any, **kwargs: Any) -> _FakeProc:
        captured_env.update(kwargs.get("env") or {})
        return _FakeProc()

    monkeypatch.setattr(usage_module.asyncio, "create_subprocess_exec", fake_exec)
    await usage_module.fetch_agy_usage()
    assert "ANTHROPIC_API_KEY" not in captured_env
    assert "OPENROUTER_API_KEY" not in captured_env
    assert "GEMINI_API_KEY" not in captured_env


# ---------------------------------------------------------------------------
# Finding F: summarize_unified_diff handles /dev/null deletions & -- / ++ lines
# ---------------------------------------------------------------------------


def test_summarize_unified_diff_handles_deletions_and_sql_cpp_hunk_lines():
    diff = "\n".join(
        [
            "diff --git a/old.sql b/old.sql",
            "deleted file mode 100644",
            "--- a/old.sql",
            "+++ /dev/null",
            "@@ -1,3 +0,0 @@",
            "--- sql comment that starts with --- inside hunk",
            "-SELECT 1;",
            "-SELECT 2;",
            "diff --git a/counter.cpp b/counter.cpp",
            "--- a/counter.cpp",
            "+++ b/counter.cpp",
            "@@ -1,2 +1,3 @@",
            " int x = 0;",
            "+++x; // added line starting with +++ inside hunk",
            "-return x;",
            "+return x + 1;",
        ]
    )
    assert summarize_unified_diff(diff) == [
        ("old.sql", 0, 3),
        ("counter.cpp", 2, 1),
    ]


# ---------------------------------------------------------------------------
# Finding H: config/harness.yaml drops removed antigravity_sdk mention
# ---------------------------------------------------------------------------


def test_config_harness_yaml_has_no_antigravity_sdk_reference():
    text = Path("config/harness.yaml").read_text(encoding="utf-8")
    assert "antigravity_sdk" not in text


# ---------------------------------------------------------------------------
# Finding I: _assert_safe_purge_dir rejects git repos & markerless dirs
# ---------------------------------------------------------------------------


def test_assert_safe_purge_dir_requires_markers_and_rejects_git_repos(tmp_path):
    # Repo directory named "atlas" containing .git must ALWAYS be rejected
    fake_repo = tmp_path / "atlas"
    (fake_repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="source repository"):
        _assert_safe_purge_dir(fake_repo)

    # Markerless folder named "my-atlas" must be rejected
    markerless = tmp_path / "my-atlas"
    markerless.mkdir()
    with pytest.raises(ValueError, match="does not look like an Atlas"):
        _assert_safe_purge_dir(markerless)

    # Actual Atlas home with install.json or runtime/ succeeds even without "atlas" in folder name
    real_home = tmp_path / "custom_home"
    real_home.mkdir()
    (real_home / "install.json").write_text('{"version": "0.1.0"}', encoding="utf-8")
    _assert_safe_purge_dir(real_home)
