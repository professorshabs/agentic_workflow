"""Tests for Milestone 2: interactive arrow-key pickers, palette, and approval cards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession, build_command_palette_options
from atlas.tui.branding import BrandIdentity
from atlas.tui.models import AGY_FALLBACK_MODELS, CLAUDE_CODE_MODELS
from atlas.tui.pickers import PickerOption, PickerState, select_option
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _session(tmp_path: Path, *, width: int = 100) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(record=True, width=width)
    renderer = TUIRenderer(BrandIdentity(), console)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=renderer,
    )
    return sess, console


@pytest.fixture(autouse=True)
def _offline_model_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """The `/model` picker lists the harness models (`agy models`): never run the real CLI."""

    async def fake_discover(**_kwargs: Any) -> list[Any]:
        return [*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS]

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", fake_discover)


def test_picker_state_navigation_filtering_and_hotkeys():
    opts = [
        PickerOption("gemma", "Gemma 4", "local LM Studio", "local"),
        PickerOption("sonnet", "Claude Sonnet", "Anthropic", "harness auth"),
        PickerOption("opus", "Claude Opus", "Deep reasoning", "harness auth"),
    ]
    st = PickerState(opts)
    assert st.current() == opts[0]
    st.move(-1)
    assert st.current() == opts[2]
    st.move(1)
    assert st.current() == opts[0]
    assert st.select_hotkey(2) == opts[1]

    # Filtering narrows rows across label/description/search_text and resets index
    for ch in "auth":
        st.append_char(ch)
    assert [o.value for o in st.filtered()] == ["sonnet", "opus"]
    assert st.current() == opts[1]
    st.backspace()
    st.backspace()
    st.backspace()
    st.backspace()
    assert len(st.filtered()) == 3


async def test_select_option_non_tty_fallback_number_exact_and_cancel():
    opts = [
        PickerOption("a", "Alpha", "first"),
        PickerOption("b", "Beta", "second"),
    ]
    console = Console(record=True, width=80)

    async def pick_num(_msg: str) -> str:
        return "2"

    chosen = await select_option(
        "Choose", opts, console=console, ask_fn=pick_num, interactive=False
    )
    assert chosen == opts[1]

    async def pick_exact(_msg: str) -> str:
        return "a"

    chosen2 = await select_option(
        "Choose", opts, console=console, ask_fn=pick_exact, interactive=False
    )
    assert chosen2 == opts[0]

    async def pick_cancel(_msg: str) -> str:
        return ""

    chosen3 = await select_option(
        "Choose", opts, console=console, ask_fn=pick_cancel, interactive=False
    )
    assert chosen3 is None


async def test_bare_model_and_resume_pickers_and_command_palette(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    # Seed another session for this workspace with transcript snippet
    s2 = sess.store.create_session(cwd=sess.workspace, driver="sonnet", permissions="ask")
    sess.store.append_event(s2.session_id, "user", text="Investigate collibra lineage bug")
    sess.store.append_event(s2.session_id, "assistant", text="Checked manifest parser.")

    picked_titles: list[str] = []
    seen_resume_opts: list[PickerOption] = []

    async def fake_pick(
        title: str,
        options: list[PickerOption],
        *,
        allow_filter: bool = True,
        allow_hotkeys: bool = True,
        **_kw: Any,  # the effort card after /model passes initial_value and shortcuts
    ) -> PickerOption | None:
        del allow_filter, allow_hotkeys
        picked_titles.append(title)
        if "session" in title.lower():
            seen_resume_opts.extend(options)
            return next(o for o in options if o.value == s2.session_id)
        if "model" in title.lower():
            return next(o for o in options if o.value == "sonnet")
        return None

    monkeypatch.setattr(sess, "_pick_option", fake_pick)

    await sess.handle_slash("model", [], "")
    assert sess.meta.driver == "sonnet"

    await sess.handle_slash("resume", [], "")
    assert sess.meta.session_id == s2.session_id
    match = next(o for o in seen_resume_opts if o.value == s2.session_id)
    assert "collibra" in match.search_text.lower()

    palette = build_command_palette_options()
    vals = {o.value for o in palette}
    assert "/plan" in vals and "/copy" in vals and "__action:cycle_mode__" in vals


async def test_bare_rewind_uses_picker_when_interactive_and_keeps_explicit_args(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path)
    sess.history = [
        {"role": "user", "content": "turn one"},
        {"role": "assistant", "content": "ans one"},
        {"role": "user", "content": "turn two"},
        {"role": "assistant", "content": "ans two"},
    ]
    e1 = sess.store.append_event(sess.meta.session_id, "user", text="turn one")
    sess.store.append_event(sess.meta.session_id, "assistant", text="ans one")
    e2 = sess.store.append_event(sess.meta.session_id, "user", text="turn two")
    sess.store.append_event(sess.meta.session_id, "assistant", text="ans two")
    assert e1 and e2

    monkeypatch.setattr(sess, "_use_interactive_picker", lambda: True)

    async def pick_turn(
        title: str, options: list[PickerOption], **_kw: Any
    ) -> PickerOption | None:
        assert "rewind" in title.lower()
        assert any("turn one" in o.label for o in options)
        return next(o for o in options if "turn two" in o.label)

    monkeypatch.setattr(sess, "_pick_option", pick_turn)
    await sess.handle_slash("rewind", [], "")
    assert [m["content"] for m in sess.history] == ["turn one", "ans one"]

    # Explicit `/rewind 1` stays direct without invoking the picker
    called = False

    async def boom(*_a: Any, **_kw: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(sess, "_pick_option", boom)
    await sess.handle_slash("rewind", ["1"], "1")
    assert called is False
    assert sess.history == []


async def test_interactive_approval_card_supports_auto_edit_and_expand(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    monkeypatch.setattr(sess, "_use_interactive_picker", lambda: True)
    choices = iter(["expand", "auto"])

    async def fake_pick(title: str, options: list[PickerOption], **_kw: Any) -> PickerOption | None:
        del title
        val = next(choices)
        return next(o for o in options if o.value == val)

    monkeypatch.setattr(sess, "_pick_option", fake_pick)
    verdict = await sess._approval_cb(
        "edit_file",
        "Edit foo.py",
        json.dumps({"diff": "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-x=1\n+x=2"}),
    )
    assert verdict == "auto"
    assert sess.meta.permissions == "auto-edit"
    assert "foo.py" in console.export_text()
