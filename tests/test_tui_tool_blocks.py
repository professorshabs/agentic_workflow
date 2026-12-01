"""Tests for Milestone 3: structured tool blocks, live tool spinner, and indexed `/expand [n]`."""

from __future__ import annotations

import io
from pathlib import Path

from rich.console import Console

from atlas.engine.loop import TurnActivity
from atlas.engine.secrets import SecretRegistry
from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession, _WorkingStatus
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _ansi_console(width: int = 100) -> Console:
    return Console(
        record=True, width=width, height=40, force_terminal=True, color_system="truecolor"
    )


def _session(tmp_path: Path, *, width: int = 100) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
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


def test_render_tool_block_unicode_ascii_narrow_and_secret_masking(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    reg = SecretRegistry()
    reg.register("TOK", "super-secret-xyz")

    con = _ansi_console(width=60)
    renderer = TUIRenderer(BrandIdentity(), con)
    idx1 = renderer.render_tool_block(
        "read_file",
        "src/atlas/tui/app.py (120 lines)",
        preview_lines=["line 1: ok", "token=super-secret-xyz"],
        status="ok",
        elapsed_ms=42.0,
        detail="Full read with token super-secret-xyz",
        mask_fn=reg.mask_text,
    )
    assert idx1 == 1
    out = con.export_text()
    assert "● Read src/atlas/tui/app.py (120 lines)" in out
    assert "└ line 1: ok" in out
    assert "[REDACTED:TOK]" in out
    assert "super-secret-xyz" not in out
    assert max(len(line) for line in out.splitlines()) <= 60
    assert "#1" in out or "ctrl+o" in out.lower()

    # ASCII / NO_COLOR fallback
    buf = io.StringIO()
    plain_con = Console(file=buf, width=80, height=40, force_terminal=False, no_color=True)
    plain_ren = TUIRenderer(BrandIdentity(), plain_con)
    plain_ren.render_tool_block(
        "edit_file",
        "foo.py (+4 -1)",
        preview_lines=["- old", "+ new"],
        status="ok",
    )
    plain_out = buf.getvalue()
    assert "\x1b[" not in plain_out
    assert "* Edit foo.py (+4 -1)" in plain_out
    assert "`- - old" in plain_out


def test_render_activity_row_preserves_tokens_and_renders_optional_preview(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    con = _ansi_console(width=100)
    renderer = TUIRenderer(BrandIdentity(), con)
    renderer.begin_turn()

    class _ActWithPreview:
        timestamp = "12:00:01"
        turn = 1
        label = "read_file"
        tools = ("read_file",)
        prompt_tokens = 1200
        completion_tokens = 35
        finish_reason = "tool_calls"
        kind = "tool"
        preview_lines = ("first line", "second line")

    renderer.render_activity_row(_ActWithPreview())
    renderer.render_activity_row(
        TurnActivity(
            timestamp="12:00:05",
            turn=2,
            label="final response",
            tools=(),
            prompt_tokens=1500,
            completion_tokens=90,
            finish_reason="stop",
            kind="final",
        )
    )
    txt = con.export_text()
    assert txt.count("ACTIVITY") == 1
    assert "#1 read file" in txt
    assert "1,200 in · 35 out · tool call" in txt
    assert "└ first line" in txt
    assert "#2 final response" in txt


async def test_working_status_update_and_indexed_expand_command(tmp_path):
    sess, console = _session(tmp_path)
    ws = _WorkingStatus(sess.renderer)
    ws.update("Working · Read app.py")
    assert ws._label == "Working · Read app.py"

    sess.renderer.record_expandable("First Detail", "alpha detail", summary_line="First summary")
    sess.renderer.record_expandable("Second Detail", "beta detail", summary_line="Second summary")

    await sess.handle_slash("expand", ["1"], "1")
    out1 = console.export_text()
    assert "First Detail" in out1 and "alpha detail" in out1

    await sess.handle_slash("expand", ["9"], "9")
    err_out = console.export_text()
    assert "out of range" in err_out.lower() or "1..2" in err_out

    sess.renderer.show_expanded(2)
    out2 = console.export_text()
    assert "Second Detail" in out2 and "beta detail" in out2
