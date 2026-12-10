"""Offline tests for full Claude Code + AGY model catalog, pickers, and supervisors."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses.antigravity import AntigravityCLIAdapter, parse_agy_models_output
from atlas.harnesses.base import HarnessInvocationResult
from atlas.router import ModelRouter
from atlas.schemas import WorkspaceBuildResult
from atlas.tui import models as models_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import HarnessChatDriver
from atlas.tui.handoff import run_scratch_handoff
from atlas.tui.models import (
    AGY_FALLBACK_MODELS,
    CLAUDE_CODE_MODELS,
    discover_available_harness_models,
    format_model_display,
    is_harness_model,
    resolve_harness_model,
)
from atlas.tui.pickers import (
    MultiPickerState,
    PickerOption,
    _render_multi_picker_fragments,
    select_multiple_options,
)
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.supervisors import (
    ConflictMergeOutput,
    SupervisorAdvice,
    consult_supervisors_parallel,
)

MIN_CFG = (
    "roles:\n  parser: [openrouter/m]\n  builder: [local-auto]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


@pytest.fixture(autouse=True)
def _reset_agy_cache():
    models_module._DISCOVERED_AGY_CACHE = None
    yield
    models_module._DISCOVERED_AGY_CACHE = None


def _session(tmp_path: Path) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(record=True, width=100)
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


# ---------------------------------------------------------------------------
# AGY CLI model parsing & discovery
# ---------------------------------------------------------------------------


def test_parse_agy_models_output_handles_ansi_spinners_and_dedup():
    raw = (
        "\r\x1b[2K⠋ Fetching available models...\r\x1b[2K"
        "Available models:\n"
        "  Model ID                       Display Name\n"
        "  -----------------------------  --------------------------\n"
        "  \x1b[32mgemini-4-neon-high\x1b[0m              Gemini 4 Neon (High)\n"
        "  gemini-4-carbon-high           Gemini 4 Carbon (High)\n"
        "  gemini-4-hydrogen-medium       Gemini 4 Hydrogen (Medium)\n"
        "  gemini-pro-orchestrator-neon   Orchestrator (Neon)\n"
        "  claude-opus-5-5-high           Claude Opus 5.5 (High)\n"
        "  gemini-4-neon-high             Gemini 4 Neon (High)\n"
    )
    parsed = parse_agy_models_output(raw)
    assert parsed == [
        ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
        ("gemini-4-carbon-high", "Gemini 4 Carbon (High)"),
        ("gemini-4-hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),
        ("gemini-pro-orchestrator-neon", "Orchestrator (Neon)"),
        ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
    ]


async def test_antigravity_list_models_success_failure_and_missing_binary(monkeypatch):
    class _FakeProc:
        def __init__(self, rc: int, out: bytes) -> None:
            self.returncode = rc
            self._out = out

        async def communicate(self):
            return self._out, b""

        def kill(self) -> None:
            return None

        async def wait(self) -> int:
            return self.returncode

    monkeypatch.setattr(AntigravityCLIAdapter, "_find_binary", lambda _self: "/usr/bin/agy")

    async def fake_exec_ok(*_args, **_kwargs):
        return _FakeProc(0, b"gemini-4-carbon-high  Gemini 4 Carbon (High)\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_ok)
    assert await AntigravityCLIAdapter().list_models() == [
        ("gemini-4-carbon-high", "Gemini 4 Carbon (High)")
    ]

    async def fake_exec_fail(*_args, **_kwargs):
        return _FakeProc(1, b"error")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_fail)
    assert await AntigravityCLIAdapter().list_models() == []

    monkeypatch.setattr(AntigravityCLIAdapter, "_find_binary", lambda _self: None)
    assert await AntigravityCLIAdapter().list_models() == []


# ---------------------------------------------------------------------------
# Unified Claude Code + AGY model catalog & resolver
# ---------------------------------------------------------------------------


def test_resolve_all_claude_and_agy_models_and_reject_non_harness():
    # All Claude Code models + explicit claude: prefix + claude-* IDs
    for mid in ("sonnet", "opus", "haiku", "fable"):
        resolved = resolve_harness_model(mid)
        assert resolved == ("claude_code", mid, mid)
    assert resolve_harness_model("claude-sonnet-4-5") == (
        "claude_code",
        "claude-sonnet-4-5",
        "claude-sonnet-4-5",
    )
    assert resolve_harness_model("claude:claude-opus-5-5-high") == (
        "claude_code",
        "claude-opus-5-5-high",
        "claude-opus-5-5-high",
    )

    # All 20 fallback AGY models + aliases + agy: prefix
    assert len(AGY_FALLBACK_MODELS) == 20
    assert len(CLAUDE_CODE_MODELS) == 4
    for spec in AGY_FALLBACK_MODELS:
        resolved = resolve_harness_model(spec.id)
        assert resolved == ("agy", spec.model, spec.id)
    assert resolve_harness_model("carbon-high") == ("agy", "gemini-4-carbon-high", "carbon-high")
    assert resolve_harness_model("hydrogen-xhigh") == (
        "agy",
        "gemini-4-hydrogen-xhigh",
        "hydrogen-xhigh",
    )
    assert resolve_harness_model("orchestrator") == (
        "agy",
        "gemini-pro-orchestrator",
        "gemini-pro-orchestrator",
    )
    assert resolve_harness_model("agy:custom-agy-model") == (
        "agy",
        "custom-agy-model",
        "custom-agy-model",
    )

    # Non-harness models stay False / None
    assert not is_harness_model("gemma")
    assert not is_harness_model("openrouter/anthropic/claude-opus-5.5")
    assert resolve_harness_model("") is None

    # Display labels
    assert format_model_display("fable") == "Claude Fable 5.2"
    assert format_model_display("gemini-4-carbon-high") == "Gemini 4 Carbon"
    assert "claude_code" in format_model_display("claude-custom-1")


async def test_discover_available_harness_models_merges_live_and_falls_back():
    class _LiveAgy:
        async def list_models(self):
            return [("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)"), ("new-agy", "New AGY")]

    specs = await discover_available_harness_models(agy_adapter=_LiveAgy(), refresh=True)  # type: ignore[arg-type]
    ids = [s.id for s in specs]
    assert ids[:4] == ["sonnet", "opus", "haiku", "fable"]
    assert "new-agy" in ids
    assert is_harness_model("new-agy")

    class _EmptyAgy:
        async def list_models(self):
            return []

    fallback_specs = await discover_available_harness_models(
        agy_adapter=_EmptyAgy(), refresh=True  # type: ignore[arg-type]
    )
    assert len(fallback_specs) == len(CLAUDE_CODE_MODELS) + len(AGY_FALLBACK_MODELS)


# ---------------------------------------------------------------------------
# Multi-select picker & consultation across 1, 2, 3+ supervisors
# ---------------------------------------------------------------------------


async def test_multi_picker_state_and_non_tty_selection():
    opts = [
        PickerOption("opus", "Opus", "Claude Opus"),
        PickerOption("fable", "Fable", "Claude Fable"),
        PickerOption("gemini-4-carbon-high", "Gemini 4 Carbon (High)", "AGY"),
        PickerOption("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)", "AGY"),
    ]
    st = MultiPickerState(opts, initial_values=["opus"])
    assert [o.value for o in st.chosen_options()] == ["opus"]

    st.move(1)  # fable
    st.toggle_current()
    assert [o.value for o in st.chosen_options()] == ["opus", "fable"]

    for ch in "carbon":
        st.append_char(ch)
    assert [o.value for o in st.filtered()] == ["gemini-4-carbon-high"]
    st.toggle_all_filtered()
    assert [o.value for o in st.chosen_options()] == ["opus", "fable", "gemini-4-carbon-high"]
    st.toggle_all_filtered()
    assert [o.value for o in st.chosen_options()] == ["opus", "fable"]

    frags = _render_multi_picker_fragments("Pick supervisors", st)
    assert any("Pick supervisors" in text for _style, text in frags)

    console = Console(record=True, width=80)

    async def pick_combo(_msg: str) -> str:
        return "2, gemini-4-carbon-high"

    chosen = await select_multiple_options(
        "Supervisors",
        opts,
        console=console,
        initial_values=["opus"],
        ask_fn=pick_combo,
        interactive=False,
    )
    assert chosen is not None
    assert [o.value for o in chosen] == ["fable", "gemini-4-carbon-high"]

    async def pick_empty(_msg: str) -> str:
        return ""

    assert (
        await select_multiple_options(
            "Supervisors", opts, console=console, ask_fn=pick_empty, interactive=False
        )
        is None
    )


async def test_consult_supervisors_parallel_supports_single_and_multi_panel(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    class _FakeClaude:
        def __init__(self) -> None:
            self.models: list[str] = []

        async def run_structured(self, **kwargs) -> HarnessInvocationResult:
            self.models.append(kwargs["model"])
            adv = SupervisorAdvice(
                root_cause=f"Root cause from {kwargs['model']}",
                recommended_steps=[f"Step by {kwargs['model']}"],
                target_files=["app.py"],
                commands_to_verify=["pytest"],
                risks=[],
            )
            return HarnessInvocationResult(
                text=adv.model_dump_json(),
                used_model=kwargs["model"],
                harness="claude_code",
                auth_mode="subscription",
                prompt_tokens=50,
                completion_tokens=20,
                total_tokens=70,
            )

    class _FakeAgy:
        def __init__(self) -> None:
            self.models: list[str] = []
            self.roles: list[str] = []

        async def run_structured(self, **kwargs) -> HarnessInvocationResult:
            self.models.append(kwargs["model"])
            self.roles.append(kwargs["role"])
            if kwargs["role"] == "chat_consolidator":
                merged = ConflictMergeOutput(
                    diagnosis="Combined multi-supervisor diagnosis",
                    steps=["Unified step 1", "Unified step 2"],
                    target_files=["app.py"],
                    commands_to_verify=["pytest"],
                    risks=["Check edge cases"],
                    disagreements=[],
                    chosen_approach="Merged all four advisors",
                )
                return HarnessInvocationResult(
                    text=merged.model_dump_json(),
                    used_model=kwargs["model"],
                    harness="agy",
                    auth_mode="cached_login",
                    prompt_tokens=60,
                    completion_tokens=25,
                    total_tokens=85,
                )
            adv = SupervisorAdvice(
                root_cause=f"Completely different issue in {kwargs['model']}",
                recommended_steps=[f"AGY fix for {kwargs['model']}"],
                target_files=["app.py"],
                commands_to_verify=["pytest"],
                risks=[],
            )
            return HarnessInvocationResult(
                text=adv.model_dump_json(),
                used_model=kwargs["model"],
                harness="agy",
                auth_mode="cached_login",
                prompt_tokens=45,
                completion_tokens=15,
                total_tokens=60,
            )

    # 3+ panel mixing multiple Claude Code + AGY models
    claude = _FakeClaude()
    agy = _FakeAgy()
    guidance = await consult_supervisors_parallel(
        question="Why is app broken?",
        workspace=tmp_path,
        supervisors=["opus", "fable", "gemini-4-carbon-high", "gemini-4-hydrogen-high"],
        consolidator_mode="always_neon",
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert guidance is not None
    assert {"opus", "fable"}.issubset(set(claude.models))
    assert "gemini-4-carbon-high" in agy.models
    assert "gemini-4-hydrogen-high" in agy.models
    assert "chat_consolidator" in agy.roles
    assert len(guidance.individual_reports) == 4
    assert guidance.diagnosis == "Combined multi-supervisor diagnosis"

    # Single supervisor fast-path skips arbiter even with always_neon
    agy2 = _FakeAgy()
    single = await consult_supervisors_parallel(
        question="Quick check",
        workspace=tmp_path,
        supervisors=["fable"],
        consolidator_mode="always_neon",
        claude_adapter=_FakeClaude(),  # type: ignore[arg-type]
        agy_adapter=agy2,  # type: ignore[arg-type]
    )
    assert single is not None
    assert single.consolidator == "single_supervisor"
    assert agy2.roles == []


# ---------------------------------------------------------------------------
# TUI /supervisors, /supervise --select/--models, /model, /handoff
# ---------------------------------------------------------------------------


async def test_tui_supervisors_supervise_model_and_handoff_all_models(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)

    # /supervisors <models...> updates active list and rejects invalid ones
    await sess.handle_slash(
        "supervisors", ["opus,fable,gemini-4-carbon-high"], "opus,fable,gemini-4-carbon-high"
    )
    assert sess.meta.supervisors == ["opus", "fable", "gemini-4-carbon-high"]

    await sess.handle_slash("supervisors", ["unknown-xyz"], "unknown-xyz")
    assert "Unknown supervisor model" in console.export_text()

    # /supervisors reset clears the session override, so the config default applies again
    await sess.handle_slash("supervisors", ["reset"], "reset")
    assert sess.meta.supervisors is None
    assert sess._active_supervisors() == list(
        sess.router.chat_config().get("supervisors") or ["sonnet", "neon-medium"]
    )

    # Interactive /supervisors with mocked discover + picker
    async def fake_discover(**_kwargs):
        return list(CLAUDE_CODE_MODELS) + list(AGY_FALLBACK_MODELS)

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", fake_discover)
    monkeypatch.setattr(
        sess,
        "_ask",
        lambda _p: asyncio.sleep(0, result="fable, gemini-4-neon-xhigh"),  # type: ignore[arg-type]
    )
    await sess.handle_slash("supervisors", [], "")
    assert sess.meta.supervisors == ["fable", "gemini-4-neon-xhigh"]

    # /supervise --models ... overrides for that review (it reviews the last answer)
    seen_supervisors: list[list[str]] = []

    async def fake_review(**kwargs):
        seen_supervisors.append(list(kwargs["supervisors"]))
        return None

    sess.history = [
        {"role": "user", "content": "why is login slow?"},
        {"role": "assistant", "content": "Probably the DB."},
    ]
    monkeypatch.setattr("atlas.tui.app.review_answer_parallel", fake_review)
    await sess.handle_slash(
        "supervise",
        ["--models", "haiku,gemini-4-hydrogen-high", "check", "races"],
        "--models haiku,gemini-4-hydrogen-high check races",
    )
    assert seen_supervisors[-1] == ["haiku", "gemini-4-hydrogen-high"]

    # /supervise --select picks models before consulting
    await sess.handle_slash("supervise", ["--select", "audit", "auth"], "--select audit auth")
    assert seen_supervisors[-1] == ["fable", "gemini-4-neon-xhigh"]

    # /model switches directly to arbitrary Claude Code or AGY model IDs
    await sess.handle_slash("model", ["fable"], "fable")
    assert sess.meta.driver == "fable"
    await sess.handle_slash("model", ["gemini-4-carbon-high"], "gemini-4-carbon-high")
    assert sess.meta.driver == "gemini-4-carbon-high"

    # HarnessChatDriver resolves full Claude Code + AGY models
    fable = HarnessChatDriver(driver_name="fable", router=sess.router)
    assert (fable.provider, fable.model) == ("claude_code", "fable")
    carbon = HarnessChatDriver(driver_name="gemini-4-carbon-high", router=sess.router)
    assert (carbon.provider, carbon.model) == ("agy", "gemini-4-carbon-high")

    # /handoff accepts arbitrary Claude Code / AGY models
    seen_handoff: list[dict[str, Any]] = []

    async def fake_handoff(**kwargs):
        seen_handoff.append(kwargs)
        return type(
            "HRes",
            (),
            {
                "applied": False,
                "harness": "agy",
                "model": "gemini-4-carbon-high",
                "diff_text": "",
                "summary": "no diff",
                "usage": None,
            },
        )()

    # `/handoff` imports `run_scratch_handoff` from `atlas.tui.handoff` when it runs.
    monkeypatch.setattr("atlas.tui.handoff.run_scratch_handoff", fake_handoff)
    await sess.handle_slash(
        "handoff", ["gemini-4-carbon-high", "fix", "it"], "gemini-4-carbon-high fix it"
    )
    assert seen_handoff[-1]["handoff_order"] == ["gemini-4-carbon-high"]
    assert seen_handoff[-1]["prompt_text"] == "fix it"


async def test_run_scratch_handoff_resolves_agy_and_claude_models(tmp_path):
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")

    class _FakeClaude:
        def __init__(self) -> None:
            self.seen_model = ""

        async def run_workspace_task(self, **kwargs):
            self.seen_model = kwargs["model"]
            return (
                WorkspaceBuildResult(
                    summary="done",
                    harness="claude_code",
                    model=kwargs["model"],
                    app_dir=str(kwargs["app_dir"]),
                ),
                HarnessInvocationResult(
                    text="done", used_model=kwargs["model"], harness="claude_code"
                ),
            )

    claude = _FakeClaude()
    res = await run_scratch_handoff(
        prompt_text="Inspect",
        workspace=tmp_path,
        handoff_order=["fable"],
        claude_adapter=claude,  # type: ignore[arg-type]
    )
    assert claude.seen_model == "fable"
    assert res.harness == "claude_code"
    assert res.model == "fable"
