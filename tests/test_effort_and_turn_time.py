"""Effort levels (like Claude Code's `/effort` and agy's "Gemini 4 Neon · high") and the time
each turn took. Medium is the default.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses import HarnessInvocationResult
from atlas.router import ModelRouter
from atlas.tui import drivers as drivers_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult, HarnessChatDriver
from atlas.tui.effort import (
    agy_model_for_effort,
    effort_label,
    effort_levels_for,
    format_duration,
)
from atlas.tui.pickers import PickerOption
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _session(tmp_path: Path, driver: str = "sonnet", cfg: str = CFG) -> tuple[Any, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(cfg, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions="ask")
    console = Console(record=True, width=200)
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg_path), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), console),
    )
    sess._interactive = False
    return sess, console


def _toolbar(sess: Any) -> str:
    # " · " in a Unicode terminal, " | " in the plain test console.
    return re.sub(r" [·|] ", " · ", sess._prompt_toolbar_text().splitlines()[-1])


# -- the rules --------------------------------------------------------------------------------


def test_which_models_have_effort_levels():
    assert effort_levels_for("sonnet") == ("low", "medium", "high", "xhigh", "max")
    assert effort_levels_for("neon-medium") == ("low", "medium", "high", "xhigh")
    assert effort_levels_for("carbon") == ("low", "medium", "high")
    assert effort_levels_for("orchestrator") == ()
    assert effort_levels_for("gemma") == ()
    assert effort_levels_for("openrouter/some-model") == ()


def test_agy_effort_picks_the_model_variant():
    assert agy_model_for_effort("neon-medium", "high") == "gemini-4-neon-high"
    assert agy_model_for_effort("gemini-4-hydrogen-high", "low") == "gemini-4-hydrogen-low"
    assert agy_model_for_effort("carbon", "xhigh") is None  # Carbon has no XHigh
    assert effort_label("gemini-4-neon-high", "medium") == "high"  # the model id decides
    assert effort_label("sonnet", None) == "medium"  # the default
    assert effort_label("gemma", "high") is None


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0.4, "0.4s"), (8.44, "8.4s"), (83.2, "1m 23s"), (600, "10m 00s"), (3725, "1h 02m")],
)
def test_turn_time_format(seconds, text):
    assert format_duration(seconds) == text


# -- the session --------------------------------------------------------------------------------


def test_medium_is_the_default_and_shows_next_to_the_model(tmp_path):
    sess, _ = _session(tmp_path)
    assert sess.chat_effort() == "medium"
    assert "Claude Sonnet 5.5 · medium" in _toolbar(sess)


def test_config_can_change_the_default(tmp_path):
    sess, _ = _session(tmp_path, cfg=CFG + "chat:\n  effort: high\n")
    assert sess.chat_effort() == "high"


def test_bad_effort_in_config_is_refused(tmp_path):
    with pytest.raises(ValueError, match="chat.effort"):
        _session(tmp_path, cfg=CFG + "chat:\n  effort: turbo\n")


async def test_effort_command_sets_and_shows_the_level(tmp_path):
    sess, console = _session(tmp_path)
    assert await sess.handle_slash("effort", ["xhigh"], "xhigh") == "continue"
    assert sess.meta.effort == "xhigh" and "Claude Sonnet 5.5 · xhigh" in _toolbar(sess)
    assert "Effort: xhigh" in console.export_text()

    await sess.handle_slash("effort", ["turbo"], "turbo")
    assert sess.meta.effort == "xhigh"
    assert "low | medium | high | xhigh | max" in console.export_text()


async def test_effort_follows_agy_models_through_their_variants(tmp_path):
    sess, _ = _session(tmp_path, driver="neon-medium")
    await sess.handle_slash("effort", ["high"], "high")
    assert sess.meta.driver == "gemini-4-neon-high"
    assert "Gemini 4 Neon · high" in _toolbar(sess)  # as agy shows it

    await sess.handle_slash("model", ["carbon-high"], "carbon-high")
    assert sess.chat_effort() == "high"
    await sess.handle_slash("effort", ["xhigh"], "xhigh")  # Carbon has no XHigh
    assert sess.meta.driver == "carbon-high"


async def test_gemma_has_no_effort(tmp_path):
    sess, console = _session(tmp_path, driver="gemma")
    await sess.handle_slash("effort", ["high"], "high")
    assert "has no effort levels" in console.export_text()
    assert "medium" not in _toolbar(sess)


async def test_model_picker_asks_for_effort_with_medium_selected(tmp_path, monkeypatch):
    sess, console = _session(tmp_path, driver="gemma")
    cards: list[dict[str, Any]] = []

    async def fake_pick(title: str, options: Any, **kwargs: Any) -> PickerOption:
        options = list(options)
        cards.append({"title": title, "values": [o.value for o in options], **kwargs})
        wanted = "opus" if len(cards) == 1 else kwargs.get("initial_value")
        return next(o for o in options if o.value == wanted)

    async def models(**_kw: Any) -> list[Any]:
        from atlas.tui.models import CLAUDE_CODE_MODELS

        return list(CLAUDE_CODE_MODELS)

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", models)
    monkeypatch.setattr(sess, "_pick_option", fake_pick)
    await sess.handle_slash("model", [], "")

    effort_card = cards[1]
    assert effort_card["values"] == ["low", "medium", "high", "xhigh", "max"]
    assert effort_card["initial_value"] == "medium"
    assert sess.meta.driver == "opus" and sess.chat_effort() == "medium"
    assert "Switched chat driver to 'Claude Opus 5.5' (medium effort)" in console.export_text()


async def test_model_name_with_an_effort(tmp_path):
    sess, _ = _session(tmp_path, driver="gemma")
    await sess.handle_slash("model", ["sonnet", "high"], "sonnet high")
    assert sess.meta.driver == "sonnet" and sess.chat_effort() == "high"


async def test_claude_turns_get_the_effort(tmp_path, monkeypatch):
    sess, _ = _session(tmp_path)
    seen: list[dict[str, Any]] = []

    async def fake_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        seen.append(kwargs)
        return DriverTurnResult(text="ok", driver="sonnet", model="sonnet", harness="claude_code")

    async def no_knowledge(_text: str) -> str:
        return ""

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_run_turn)
    monkeypatch.setattr(sess, "_auto_knowledge", no_knowledge)
    await sess.handle_chat_turn("hi")
    await sess.handle_slash("effort", ["max"], "max")
    await sess.handle_chat_turn("hi again")
    assert [s["effort"] for s in seen] == ["medium", "max"]


async def test_the_driver_passes_effort_to_claude_only(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()

    class _Records:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] = {}

        async def run_chat_turn(self, **kwargs: Any) -> Any:
            self.kwargs = kwargs
            inv = HarnessInvocationResult(text="ok", used_model="m", harness="h")
            return "ok", "sid", inv

    claude = _Records()
    await HarnessChatDriver(
        driver_name="sonnet", router=ModelRouter(cfg), claude_adapter=claude  # type: ignore[arg-type]
    ).run_turn(user_text="x", workspace=ws, permission_mode="auto-edit",
               session_workspace=tmp_path / "s" / "harness-workspaces" / "sonnet",
               effort="high")
    assert claude.kwargs["effort"] == "high"

    agy = _Records()
    await HarnessChatDriver(
        driver_name="neon-high", router=ModelRouter(cfg), agy_adapter=agy  # type: ignore[arg-type]
    ).run_turn(user_text="x", workspace=ws, permission_mode="auto-edit",
               session_workspace=tmp_path / "s" / "harness-workspaces" / "neon",
               effort="high")
    assert "effort" not in agy.kwargs  # the model id already says "high"


def test_status_line_shows_effort_and_time_taken(tmp_path):
    sess, _ = _session(tmp_path)
    buf = io.StringIO()
    renderer = TUIRenderer(BrandIdentity(), Console(file=buf, width=200, force_terminal=False))
    renderer.render_status_bar(sess.meta, effort="medium", elapsed_seconds=83.2)
    line = re.sub(r" [·|] ", " · ", buf.getvalue())
    assert "Claude Sonnet 5.5 · medium" in line
    assert "took 1m 23s" in line


async def test_each_turn_reports_how_long_it_took(tmp_path, monkeypatch):
    sess, console = _session(tmp_path)

    async def fake_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        return DriverTurnResult(text="ok", driver="sonnet", model="sonnet", harness="claude_code")

    async def no_knowledge(_text: str) -> str:
        return ""

    clock = iter([100.0, 107.5])
    sess._clock = lambda: next(clock, 107.5)  # the session's own clock, not asyncio's
    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_run_turn)
    monkeypatch.setattr(sess, "_auto_knowledge", no_knowledge)
    await sess.handle_chat_turn("hi")
    assert "took 7.5s" in console.export_text()
