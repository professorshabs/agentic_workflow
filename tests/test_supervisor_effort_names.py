"""Supervisor (and merger) names show the effort level they run at.

`/effort` changes only the chat model, so a supervisor's level comes from its own name:
agy names it in the model id (`neon-medium`, `gemini-4-carbon-high`). Atlas sends Claude Code
supervisors no `--effort`, so Claude Code's own default applies and no level is shown.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prompt_toolkit.document import Document
from rich.console import Console

from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.completers import AtlasCompleter
from atlas.tui.models import (
    AGY_FALLBACK_MODELS,
    CLAUDE_CODE_MODELS,
    format_supervisor_display,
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


def _session(tmp_path: Path) -> AtlasInteractiveSession:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg_path),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True, width=200)),
    )
    sess._interactive = False
    return sess


def test_agy_supervisors_show_their_level_and_claude_code_ones_do_not():
    assert format_supervisor_display("neon-medium") == "Gemini 4 Neon (medium)"
    assert format_supervisor_display("neon") == "Gemini 4 Neon (medium)"
    assert format_supervisor_display("gemini-4-carbon-high") == "Gemini 4 Carbon (high)"
    assert format_supervisor_display("hydrogen-xhigh") == "Gemini 4 Hydrogen (xhigh)"
    assert format_supervisor_display("agy:claude-opus-5-5") == "Claude Opus 5.5 (agy, medium)"
    assert format_supervisor_display("claude-opus-5-5-high") == "Claude Opus 5.5 (agy, high)"
    # No level in the id (orchestrators) or no level sent (Claude Code): name only.
    assert format_supervisor_display("orchestrator-neon") == "Orchestrator (Neon)"
    assert format_supervisor_display("sonnet") == "Claude Sonnet 5.5"
    assert format_supervisor_display("claude-opus-5-5") == "Claude Opus 5.5"


def test_supervisor_panel_label_shows_levels_and_keeps_two_levels_apart():
    assert format_supervisors_label(["sonnet", "neon-medium"]) == (
        "Claude Sonnet 5.5 || Gemini 4 Neon (medium)"
    )
    assert format_supervisors_label(["neon-medium", "neon-high"]) == (
        "Gemini 4 Neon (medium) || Gemini 4 Neon (high)"
    )
    assert format_supervisors_label(None) == "Claude Sonnet 5.5 || Gemini 4 Neon (medium)"


def _completions(text: str) -> list[tuple[str, str]]:
    comp = AtlasCompleter(Path("."))
    out = []
    for c in comp.get_completions(Document(text, len(text)), None):
        disp = c.display if isinstance(c.display, str) else "".join(f[1] for f in c.display)
        out.append((c.text, disp))
    return out


def test_supervisor_completions_offer_each_level_with_its_name():
    for cmd in ("/supervisors ", "/supervise "):
        items = _completions(cmd)
        assert ("neon-medium", "Gemini 4 Neon (medium)") in items
        assert ("neon-high", "Gemini 4 Neon (high)") in items
        assert ("carbon-high", "Gemini 4 Carbon (high)") in items
        assert ("sonnet", "Claude Sonnet 5.5") in items
        assert ("agy:claude-opus-5-5-high", "Claude Opus 5.5 (agy, high)") in items
        assert ("orchestrator-neon", "Orchestrator (Neon)") in items
        for text, _disp in items:
            if not text.startswith("-") and text not in ("off", "reset"):
                assert resolve_harness_model(text) is not None, text
    # Typing a level narrows the list; the /model list stays effort-free.
    assert ("neon-xhigh", "Gemini 4 Neon (xhigh)") in _completions("/supervisors neon-x")
    assert all("(" not in d or d.endswith("(agy)") or d.startswith("Orchestrator")
               for _t, d in _completions("/model "))


async def test_supervisor_picker_rows_show_levels(tmp_path: Path, monkeypatch: Any):
    sess = _session(tmp_path)
    seen: list[PickerOption] = []

    async def fake_discover(**_kw: Any) -> list[Any]:
        return [*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS]

    async def fake_multi(title: str, options: Any, **_kw: Any) -> list[PickerOption] | None:
        del title
        seen.extend(options)
        return None

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", fake_discover)
    monkeypatch.setattr(sess, "_pick_multiple_options", fake_multi)
    await sess._select_supervisor_models()
    labels = {o.value: o.label for o in seen}
    assert labels["gemini-4-neon-high"] == "Gemini 4 Neon (high)"
    assert labels["gemini-4-neon-medium"] == "Gemini 4 Neon (medium)"
    assert labels["claude-opus-5-5-low"] == "Claude Opus 5.5 (agy, low)"
    assert labels["sonnet"] == "Claude Sonnet 5.5"
    assert len(set(labels.values())) == len(labels)


def test_supervisor_tool_rows_keep_one_pair_of_brackets():
    from atlas.tui.app import _with_role

    assert _with_role("Claude Opus 5.5") == "Claude Opus 5.5 (supervisor)"
    assert _with_role(format_supervisor_display("neon-high")) == (
        "Gemini 4 Neon (high, supervisor)"
    )
