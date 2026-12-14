"""Model pickers, /model completion, and toolbar show actual model names without effort."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from prompt_toolkit.document import Document
from rich.console import Console

from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.completers import AtlasCompleter
from atlas.tui.effort import bar_model_label
from atlas.tui.models import (
    AGY_FALLBACK_MODELS,
    CLAUDE_CODE_MODELS,
    base_model_specs,
    format_model_display,
    resolve_harness_model,
)
from atlas.tui.pickers import PickerOption
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.supervisors import format_supervisors_label

CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)

_EFFORT_IN_NAME_RE = re.compile(r"\b(low|medium|high|xhigh|max)\b", re.IGNORECASE)


@pytest.fixture(autouse=True)
def _offline_model_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """`/model` may list the harness models (`agy models`): never run the real CLI here."""

    async def fake_discover(**_kwargs: Any) -> list[Any]:
        return [*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS]

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", fake_discover)


def _session(tmp_path: Path, driver: str = "gemma") -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions="ask")
    console = Console(record=True, width=200)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg_path),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    sess._interactive = False
    return sess, console


def _display_text(completion: Any) -> str:
    disp = completion.display
    if isinstance(disp, str):
        return disp
    return "".join(frag[1] for frag in disp)


def test_model_completion_shows_actual_names_without_effort(tmp_path: Path):
    comp = AtlasCompleter(tmp_path)
    doc = Document("/model ", len("/model "))
    items = list(comp.get_completions(doc, None))
    displays = [_display_text(c) for c in items]
    texts = [c.text for c in items]

    for expected in (
        "Gemma 4",
        "Claude Sonnet 5.5",
        "Claude Opus 5.5",
        "Claude Haiku 5.5",
        "Claude Fable 5.2",
        "Gemini 4 Neon",
        "Gemini 4 Carbon",
        "Gemini 4 Hydrogen",
        "Claude Opus 5.5 (agy)",
        "Claude Sonnet 5.5 (agy)",
    ):
        assert expected in displays

    # No effort suffix in either the visible name or the inserted argument.
    for disp, txt in zip(displays, texts, strict=True):
        assert not _EFFORT_IN_NAME_RE.search(disp), f"effort in display: {disp!r}"
        assert not _EFFORT_IN_NAME_RE.search(txt), f"effort in completion text: {txt!r}"

    # Matching works on both short IDs and actual display names.
    assert "neon" in [c.text for c in comp.get_completions(Document("/model ne", 9), None)]
    assert "neon" in [c.text for c in comp.get_completions(Document("/model gemini", 13), None)]
    assert "opus" in [c.text for c in comp.get_completions(Document("/model 5.5", 10), None)]
    assert "gemma" in [c.text for c in comp.get_completions(Document("/model gem", 10), None)]


def test_base_model_specs_collapses_agy_effort_variants():
    collapsed = base_model_specs([*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS])
    labels = [s.label for s in collapsed]

    # Each AGY family appears once without an effort level in its label.
    assert labels.count("Gemini 4 Neon") == 1
    assert labels.count("Gemini 4 Carbon") == 1
    assert labels.count("Gemini 4 Hydrogen") == 1
    assert labels.count("Claude Opus 5.5") == 1
    assert labels.count("Claude Opus 5.5 (agy)") == 1
    assert labels.count("Claude Sonnet 5.5") == 1
    assert labels.count("Claude Sonnet 5.5 (agy)") == 1
    assert "Claude Haiku 5.5" in labels
    assert "Claude Fable 5.2" in labels
    for spec in collapsed:
        assert not _EFFORT_IN_NAME_RE.search(spec.label), f"effort in label: {spec.label!r}"
        assert not _EFFORT_IN_NAME_RE.search(spec.id), f"effort in collapsed id: {spec.id!r}"


def test_bar_model_label_and_display_strip_effort_everywhere():
    assert bar_model_label("gemma") == "Gemma 4"
    assert bar_model_label("sonnet") == "Claude Sonnet 5.5"
    assert bar_model_label("opus") == "Claude Opus 5.5"
    assert bar_model_label("haiku") == "Claude Haiku 5.5"
    assert bar_model_label("fable") == "Claude Fable 5.2"
    assert bar_model_label("neon") == "Gemini 4 Neon"
    assert bar_model_label("neon-medium") == "Gemini 4 Neon"
    assert bar_model_label("carbon-high") == "Gemini 4 Carbon"
    assert bar_model_label("gemini-4-neon-high") == "Gemini 4 Neon"
    assert bar_model_label("claude-opus-5-5") == "Claude Opus 5.5"
    assert bar_model_label("claude-sonnet-5-5") == "Claude Sonnet 5.5"
    assert bar_model_label("agy:claude-opus-5-5") == "Claude Opus 5.5 (agy)"
    assert bar_model_label("agy:claude-sonnet-5-5") == "Claude Sonnet 5.5 (agy)"
    assert bar_model_label("claude-opus-5-5-high") == "Claude Opus 5.5 (agy)"

    # Display names for explicit effort IDs also omit the effort suffix.
    assert format_model_display("neon-medium") == "Gemini 4 Neon"
    assert format_model_display("carbon-high") == "Gemini 4 Carbon"
    assert format_model_display("gemini-4-carbon-high") == "Gemini 4 Carbon"
    assert format_model_display("claude-opus-5-5-high") == "Claude Opus 5.5 (agy)"
    # Claude Code Opus and AGY Opus stay distinct in supervisor labels.
    assert (
        format_supervisors_label(["opus", "agy:claude-opus-5-5"])
        == "Claude Opus 5.5 || Claude Opus 5.5 (agy, medium)"
    )


def test_plain_claude_model_ids_stay_on_claude_code_and_agy_uses_prefix():
    # Plain claude-* IDs belong to Claude Code, never silently routed to agy.
    assert resolve_harness_model("claude-opus-5-5") == (
        "claude_code",
        "claude-opus-5-5",
        "claude-opus-5-5",
    )
    assert resolve_harness_model("claude-sonnet-5-5") == (
        "claude_code",
        "claude-sonnet-5-5",
        "claude-sonnet-5-5",
    )
    # AGY Claude models use the explicit agy: prefix.
    assert resolve_harness_model("agy:claude-opus-5-5") == (
        "agy",
        "claude-opus-5-5-medium",
        "claude-opus-5-5-medium",
    )
    assert resolve_harness_model("agy:claude-sonnet-5-5") == (
        "agy",
        "claude-sonnet-5-5-medium",
        "claude-sonnet-5-5-medium",
    )
    # Collapsed picker specs for AGY Claude models also use agy: IDs.
    collapsed = base_model_specs([*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS])
    by_label = {s.label: s for s in collapsed}
    assert by_label["Claude Opus 5.5 (agy)"].id == "agy:claude-opus-5-5"
    assert by_label["Claude Sonnet 5.5 (agy)"].id == "agy:claude-sonnet-5-5"


async def test_model_picker_shows_actual_names_once_without_effort(
    tmp_path: Path, monkeypatch: Any
):
    sess, _ = _session(tmp_path, driver="gemma")
    seen_options: list[PickerOption] = []

    async def fake_pick(title: str, options: Any, **kwargs: Any) -> PickerOption | None:
        del title, kwargs
        if not seen_options:
            seen_options.extend(options)
        return None  # cancel

    async def fake_discover(**_kw: Any) -> list[Any]:
        return [*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS]

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", fake_discover)
    monkeypatch.setattr(sess, "_pick_option", fake_pick)
    await sess.handle_slash("model", [], "")

    labels = [o.label for o in seen_options]
    assert labels[0] == "Gemma 4"
    assert labels.count("Gemini 4 Neon") == 1
    assert labels.count("Claude Opus 5.5") == 1
    assert labels.count("Claude Opus 5.5 (agy)") == 1
    assert labels.count("Claude Sonnet 5.5") == 1
    assert labels.count("Claude Sonnet 5.5 (agy)") == 1
    assert len(labels) == len(set(labels)), f"duplicate labels in picker: {labels}"
    for lbl in labels:
        assert not _EFFORT_IN_NAME_RE.search(lbl), f"effort in picker label: {lbl!r}"
        assert "(gemini-4-" not in lbl


async def test_model_picker_preserves_current_effort_for_agy_models(
    tmp_path: Path, monkeypatch: Any
):
    sess, console = _session(tmp_path, driver="sonnet")
    await sess.handle_slash("effort", ["high"], "high")
    assert sess.chat_effort() == "high"

    cards: list[dict[str, Any]] = []

    async def fake_pick(title: str, options: Any, **kwargs: Any) -> PickerOption:
        opts = list(options)
        cards.append({"title": title, "options": opts, **kwargs})
        if len(cards) == 1:
            return next(o for o in opts if o.label == "Gemini 4 Neon")
        # Accept the pre-selected default effort.
        return next(o for o in opts if o.value == kwargs.get("initial_value"))

    async def fake_discover(**_kw: Any) -> list[Any]:
        return [*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS]

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", fake_discover)
    monkeypatch.setattr(sess, "_pick_option", fake_pick)
    await sess.handle_slash("model", [], "")

    assert cards[1]["title"] == "Effort for Gemini 4 Neon"
    assert cards[1]["initial_value"] == "high"
    assert sess.meta.driver == "gemini-4-neon-high"
    assert sess.chat_effort() == "high"
    assert "Switched chat driver to 'Gemini 4 Neon' (high effort)" in console.export_text()


async def test_effort_messages_use_effort_free_model_names(tmp_path: Path):
    sess, console = _session(tmp_path, driver="neon-medium")
    await sess.handle_slash("effort", ["max"], "max")
    out = console.export_text()
    assert "Gemini 4 Neon has no max level" in out
    assert "Neon Medium" not in out


async def test_switching_to_effort_free_agy_name_preserves_session_effort(tmp_path: Path):
    sess, console = _session(tmp_path, driver="sonnet")
    await sess.handle_slash("effort", ["high"], "high")
    assert sess.chat_effort() == "high"

    # Effort-free base name keeps the session's high effort.
    await sess.handle_slash("model", ["neon"], "neon")
    assert sess.meta.driver == "gemini-4-neon-high"
    assert sess.chat_effort() == "high"

    # Explicit effort in the name still overrides, and notice uses effort-free model name.
    await sess.handle_slash("model", ["neon-medium"], "neon-medium")
    assert sess.meta.driver == "neon-medium"
    assert sess.chat_effort() == "medium"
    out = console.export_text()
    assert "Switched chat driver to 'Gemini 4 Neon' (medium effort)" in out
    assert "Neon Medium" not in out

    await sess.handle_slash("model", ["carbon-low"], "carbon-low")
    assert sess.meta.driver == "carbon-low"
    assert sess.chat_effort() == "low"


async def test_switching_to_model_without_current_effort_picks_nearest(tmp_path: Path):
    sess, _ = _session(tmp_path, driver="opus")
    await sess.handle_slash("effort", ["max"], "max")
    assert sess.chat_effort() == "max"

    # Neon tops out at xhigh (closest to max, not medium).
    await sess.handle_slash("model", ["neon"], "neon")
    assert sess.meta.driver == "gemini-4-neon-xhigh"
    assert sess.chat_effort() == "xhigh"

    # Carbon tops out at high (closest to xhigh).
    await sess.handle_slash("model", ["carbon"], "carbon")
    assert sess.meta.driver == "gemini-4-carbon-high"
    assert sess.chat_effort() == "high"
