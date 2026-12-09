"""Chat-turn time limits for Claude Code and agy.

A build turn used to be stopped after 5 minutes in total, and the timeout was reported as
"Could not start Claude Code CLI:" (Python's `TimeoutError` is an `OSError`). Now a turn may
run long while it keeps producing output; it is stopped after `chat.turn_idle_minutes` of
silence or `chat.turn_timeout_minutes` in all.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from atlas.harnesses import AntigravityCLIAdapter, ClaudeCodeAdapter, HarnessInvocationResult
from atlas.harnesses.base import HarnessError, HarnessUnavailableError
from atlas.harnesses.process_group import IdleTimeoutError, run_streaming_lines
from atlas.router import ModelRouter
from atlas.tui.drivers import HarnessChatDriver


async def _value(val: Any) -> Any:
    return val


async def test_a_silent_process_is_stopped_after_the_idle_limit(tmp_path):
    script = "import time; print('started', flush=True); time.sleep(20)"
    t0 = time.monotonic()
    with pytest.raises(IdleTimeoutError):
        await run_streaming_lines(
            [sys.executable, "-c", script],
            env=os.environ,
            timeout_seconds=30,
            idle_timeout_seconds=0.6,
            registry_path=tmp_path / "pids.jsonl",
        )
    assert time.monotonic() - t0 < 8


async def test_a_process_that_keeps_talking_runs_past_the_idle_limit(tmp_path):
    script = (
        "import time\n"
        "for i in range(8):\n"
        "    print(i, flush=True)\n"
        "    time.sleep(0.25)\n"
    )
    rc, out, _err = await run_streaming_lines(
        [sys.executable, "-c", script],
        env=os.environ,
        timeout_seconds=30,
        idle_timeout_seconds=0.8,  # the whole run takes ~2 s
        registry_path=tmp_path / "pids.jsonl",
    )
    assert rc == 0 and out.split() == [str(i) for i in range(8)]


@pytest.mark.parametrize(
    ("error", "expected"),
    [(TimeoutError(), "timed out"), (IdleTimeoutError(), "no output")],
)
async def test_claude_timeouts_are_not_reported_as_start_failures(
    tmp_path, monkeypatch, error, expected
):
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "claude" else None)

    async def stalls(*_a: Any, **_k: Any) -> Any:
        raise error

    monkeypatch.setattr("atlas.harnesses.claude_code.run_streaming_lines", stalls)
    adapter = ClaudeCodeAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b, _e: _value("2.1.331"))

    with pytest.raises(HarnessError) as exc:
        await adapter.run_chat_turn(
            model="opus", prompt_text="build", cwd=tmp_path, on_text_delta=lambda _t: None,
            idle_timeout_seconds=900,
        )
    assert not isinstance(exc.value, HarnessUnavailableError)
    assert expected in str(exc.value)


async def test_agy_timeouts_are_not_reported_as_start_failures(tmp_path, monkeypatch):
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "agy" else None)
    monkeypatch.setattr(
        "atlas.harnesses.antigravity._agy_help_flags",
        lambda _b, _e: _value(frozenset({"stream-json"})),
    )

    async def stalls(*_a: Any, **_k: Any) -> Any:
        raise TimeoutError

    monkeypatch.setattr("atlas.harnesses.antigravity.run_streaming_lines", stalls)
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b: _value("1.5.20"))

    with pytest.raises(HarnessError) as exc:
        await adapter.run_chat_turn(
            model="gemini-4-neon-medium", prompt_text="build", cwd=tmp_path,
            stream_json=True, on_text_delta=lambda _t: None,
        )
    assert not isinstance(exc.value, HarnessUnavailableError)
    assert "timed out" in str(exc.value)


class _Records:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    async def run_chat_turn(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        inv = HarnessInvocationResult(
            text="ok", used_model="opus", harness="claude_code", auth_mode="subscription"
        )
        return "ok", "sid", inv


def _router(tmp_path: Path, chat: str = "") -> ModelRouter:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        + (f"chat:\n{chat}" if chat else ""),
        encoding="utf-8",
    )
    return ModelRouter(cfg)


@pytest.mark.parametrize(
    ("chat", "total", "idle"),
    [
        ("", 120 * 60, 15 * 60),
        ("  turn_timeout_minutes: 30\n  turn_idle_minutes: 5\n", 30 * 60, 5 * 60),
    ],
)
async def test_chat_turns_get_the_configured_limits(tmp_path, chat, total, idle):
    ws = tmp_path / "ws"
    ws.mkdir()
    claude = _Records()
    driver = HarnessChatDriver(
        driver_name="opus", router=_router(tmp_path, chat), claude_adapter=claude  # type: ignore[arg-type]
    )
    await driver.run_turn(
        user_text="build", workspace=ws, permission_mode="auto-edit",
        session_workspace=tmp_path / "s" / "harness-workspaces" / "opus",
    )
    assert claude.kwargs["timeout_seconds"] == total
    assert claude.kwargs["idle_timeout_seconds"] == idle


def test_turn_limits_are_validated(tmp_path):
    with pytest.raises(ValueError, match="turn_idle_minutes"):
        _router(tmp_path, "  turn_idle_minutes: 0\n")
