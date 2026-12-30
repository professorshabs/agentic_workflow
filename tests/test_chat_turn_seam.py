"""TDD tests for Item #3 PR B: `ChatTurnRequest` and `ChatTurnDriver` seam."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from atlas.engine.secrets import SecretRegistry
from atlas.harnesses.base import HarnessError
from atlas.router import ModelRouter
from atlas.tui import drivers as drivers_module
from atlas.tui.chat_turn import (
    ChatTurnRequest,
    default_chat_driver_factory,
    execute_chat_turn,
)
from atlas.tui.drivers import DriverTurnResult
from atlas.tui.tools import WorkspaceToolkit


def _router(tmp_path: Path) -> ModelRouter:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n",
        encoding="utf-8",
    )
    return ModelRouter(cfg)


def _req(tmp_path: Path, driver_name: str, **overrides: Any) -> ChatTurnRequest:
    base: dict[str, Any] = {
        "driver_name": driver_name,
        "turn_prompt": "hello",
        "raw_user_text": "hello",
        "review_note": None,
        "knowledge_parts": [],
        "history": [],
        "toolkit": WorkspaceToolkit(tmp_path),
        "workspace": tmp_path,
        "permission_mode": "ask",
        "active_skills": [],
        "extra_dirs": [],
        "harness_session_id": None,
        "session_workspace": tmp_path / "sess_ws",
        "agy_settings": None,
        "direct": False,
        "effort": None,
        "claude_mcp_servers": None,
        "acp_mcp_servers": None,
        "approver_factory": None,
        "diff_approval_cb": None,
        "opt_in_openrouter_cb": None,
        "switch_profile_cb": None,
        "cancel_event": asyncio.Event(),
        "on_text_delta": lambda _c: None,
        "on_activity": lambda _a: None,
        "on_harness_event": lambda _e: None,
        "notify": lambda _m, _s: None,
        "on_working_start": lambda _l: None,
        "on_working_stop": lambda: None,
        "on_partial_response": lambda _s: None,
        "on_rate_limit": lambda _w: None,
        "bootstrap_candidate": object(),
        "router": _router(tmp_path),
        "supervisors": ["sonnet"],
        "consolidator_mode": "always_neon",
        "guidance_max_tokens": 2000,
        "handoff_order": ["sonnet"],
        "openrouter_fallback": "ask",
        "secrets": SecretRegistry(),
        "claude_live_manager": None,
        "acp_live_manager": None,
    }
    base.update(overrides)
    return ChatTurnRequest(**base)


async def test_execute_chat_turn_accepts_injected_driver_factory(tmp_path: Path) -> None:
    seen: list[str] = []

    class FakeDriver:
        async def run(self, req: ChatTurnRequest) -> DriverTurnResult:
            seen.append(req.driver_name)
            return DriverTurnResult(
                text="from fake",
                driver=req.driver_name,
                model=req.driver_name,
                harness="openrouter",
            )

    res = await execute_chat_turn(
        _req(tmp_path, "openrouter/openai/gpt-4o"),
        driver_factory=lambda _r: FakeDriver(),
    )
    assert res.text == "from fake"
    assert seen == ["openrouter/openai/gpt-4o"]


async def test_default_factory_dispatches_openrouter_and_handles_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []

    async def fake_cancel(self: Any, **_kw: Any) -> DriverTurnResult:
        raise asyncio.CancelledError()

    monkeypatch.setattr(drivers_module.OpenRouterChatDriver, "run_turn", fake_cancel)

    req = _req(
        tmp_path,
        "openrouter/openai/gpt-4o",
        on_working_start=lambda lbl: events.append(f"start:{lbl}"),
        on_working_stop=lambda: events.append("stop"),
        on_partial_response=lambda status: events.append(f"partial:{status}"),
    )
    with pytest.raises(asyncio.CancelledError):
        await execute_chat_turn(req, driver_factory=default_chat_driver_factory)

    assert "start:Working..." in events
    assert "stop" in events
    assert "partial:cancelled" in events


async def test_default_factory_harness_prefixes_review_note_and_parses_rate_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen_prompt: list[str] = []
    rate_windows: list[Any] = []

    async def fake_harness(self: Any, **kw: Any) -> DriverTurnResult:
        seen_prompt.append(kw["user_text"])
        raise HarnessError("429 rate limit exceeded, resets in 5m")

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_harness)

    req = _req(
        tmp_path,
        "sonnet",
        review_note="REVIEW NOTE",
        knowledge_parts=["K1"],
        on_rate_limit=rate_windows.append,
    )
    with pytest.raises(HarnessError):
        await execute_chat_turn(req)

    assert seen_prompt == ["REVIEW NOTE\n\nK1\n\nUSER REQUEST:\nhello"]
    assert len(rate_windows) == 1
    assert rate_windows[0].provider == "claude"
