"""Tests for Milestone 4: progressive block-streaming Markdown & chat.stream_markdown."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from rich.console import Console

from atlas.engine.secrets import SecretRegistry
from atlas.local_bootstrap import BootstrapResult
from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult, LocalGemmaDriver
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.streaming import LiveMarkdownStreamer, MarkdownStreamBuffer

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _ansi_console(width: int = 100) -> Console:
    return Console(
        record=True, width=width, height=40, force_terminal=True, color_system="truecolor"
    )


def _session(tmp_path: Path, *, cfg_extra: str = "") -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG + cfg_extra, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = _ansi_console(width=100)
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


def test_markdown_stream_buffer_paragraphs_fences_and_tables():
    buf = MarkdownStreamBuffer()
    # Partial first paragraph stays pending until blank line
    assert buf.feed("Hello **world**") == []
    assert buf.pending == "Hello **world**"

    flushed1 = buf.feed("\n\nNext ")
    assert flushed1 == ["Hello **world**"]
    assert buf.pending == "Next "

    # Four-backtick fence containing inner ``` and blank lines must NOT split early
    assert buf.feed("para\n\n````markdown\nline1\n\n```\ninner\n```\n") == ["Next para"]
    assert "line1" in buf.pending
    assert buf.pending_preview().endswith("\n````")

    flushed_fence = buf.feed("````\n\n")
    assert len(flushed_fence) == 1
    assert "```" in flushed_fence[0] and "inner" in flushed_fence[0]

    # Table stays together until trailing blank line
    assert buf.feed("| A | B |\n| --- | --- |\n| 1 | 2 |\n") == []
    assert buf.feed("\nTail line") == ["| A | B |\n| --- | --- |\n| 1 | 2 |"]
    assert buf.flush() == "Tail line"
    assert buf.flush() == ""


def test_live_markdown_streamer_masks_secrets_and_avoids_duplication(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    reg = SecretRegistry()
    reg.register("API", "secret-val-999")

    con = _ansi_console(width=100)
    renderer = TUIRenderer(BrandIdentity(), con)
    streamer = LiveMarkdownStreamer(renderer, mask_fn=reg.mask_text, live_enabled=False)

    streamer.feed("First **block** token=secret-")
    streamer.feed("val-999\n\nSecond paragraph")
    streamer.finish("First **block** token=secret-val-999\n\nSecond paragraph")

    out = con.export_text()
    assert out.count("ATLAS") == 1
    assert out.count("First block") == 1
    assert out.count("Second paragraph") == 1
    assert "[REDACTED:API]" in out
    assert "secret-val-999" not in out


def test_live_markdown_streamer_cancel_flushes_partial(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    con = _ansi_console(width=100)
    renderer = TUIRenderer(BrandIdentity(), con)
    streamer = LiveMarkdownStreamer(renderer, live_enabled=False)

    streamer.feed("Done block.\n\n```python\nx = 1")
    streamer.cancel("cancelled")

    out = con.export_text()
    assert "Done block." in out
    assert "ATLAS (partial, cancelled)" in out
    assert "x = 1" in out


def test_router_validates_stream_markdown_boolean(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(MIN_CFG + "chat:\n  stream_markdown: yes_please\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chat.stream_markdown"):
        ModelRouter(bad)

    good = tmp_path / "good.yaml"
    good.write_text(MIN_CFG + "chat:\n  stream_markdown: true\n", encoding="utf-8")
    router = ModelRouter(good)
    assert router.chat_config()["stream_markdown"] is True


async def test_session_stream_toggle_and_progressive_handle_chat_turn(monkeypatch, tmp_path):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    sess, console = _session(tmp_path)
    assert sess._stream_markdown is False  # off by default per owner sign-off

    await sess.handle_slash("stream", ["on"], "on")
    assert sess._stream_markdown is True
    sess._interactive = True

    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)

    async def fake_run_turn(self, **kwargs):
        cb = kwargs["on_text_delta"]
        cb("## Heading\n\nParagraph **one**.\n\nParagraph two.")
        return DriverTurnResult(
            text="## Heading\n\nParagraph **one**.\n\nParagraph two.",
            driver="gemma",
            model="lm_studio/google/gemma-4-12b-qat",
            harness="local_openai",
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
        )

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_run_turn)
    await sess.handle_chat_turn("stream test")
    out = console.export_text()
    assert out.count("Paragraph one.") == 1
    assert out.count("Paragraph two.") == 1
    assert "**one**" not in out

    # Cancel during streaming preserves partial text
    async def fake_cancel(self, **kwargs):
        kwargs["on_text_delta"]("Committed.\n\nPartial **tail**")
        raise asyncio.CancelledError()

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_cancel)
    with pytest.raises(asyncio.CancelledError):
        await sess.handle_chat_turn("cancel stream")
    out_c = console.export_text()
    assert "Committed." in out_c
    assert "Partial tail" in out_c
    assert "cancelled" in out_c
