"""Tests for Milestone 1: framed composer, toolbar, mode cycle, stash, Esc Esc, $EDITOR, /ml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rich.console import Console

from atlas.router import ModelRouter
from atlas.tui import ergonomics as ergonomics_mod
from atlas.tui.app import (
    AtlasInteractiveSession,
    _read_git_branch,
    build_prompt_spec,
    format_bottom_toolbar,
)
from atlas.tui.branding import BrandIdentity
from atlas.tui.keys import InterruptWatcher
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.slash import canonical_command, parse_user_input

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
    console = Console(
        record=True, width=width, height=40, force_terminal=True, color_system="truecolor"
    )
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


def test_slash_recognizes_tier1_commands_and_aliases():
    assert canonical_command("ml") == "multiline"
    assert canonical_command("t") == "theme"
    for name in ("edit-prompt", "multiline", "expand", "copy", "export", "theme", "jobs", "stream"):
        parsed = parse_user_input(f"/{name}")
        assert parsed.kind == "slash" and parsed.name == name


def test_read_git_branch_handles_symbolic_and_detached_head(tmp_path):
    assert _read_git_branch(tmp_path) is None
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text("ref: refs/heads/feat/tui-tier1\n", encoding="utf-8")
    assert _read_git_branch(tmp_path) == "feat/tui-tier1"
    (git_dir / "HEAD").write_text("deadbeef1234567890abcdef\n", encoding="utf-8")
    assert _read_git_branch(tmp_path) == "deadbeef"


def test_format_bottom_toolbar_badges_and_narrow_compaction():
    full = format_bottom_toolbar(
        permissions="ask",
        plan_next=True,
        driver="gemma",
        ctx_pct=42,
        branch="main",
        stashed=True,
        bg_count=2,
        multiline=True,
        width=120,
        use_unicode=True,
    )
    assert "plan (next)" in full
    assert "gemma" in full
    assert "42% ctx" in full
    assert "main" in full
    assert "Stashed" in full
    assert "bg: 2" in full
    assert "multiline" in full
    assert "? shortcuts" in full

    narrow = format_bottom_toolbar(
        permissions="auto-edit",
        plan_next=False,
        driver="sonnet",
        ctx_pct=15,
        branch="very-long-branch-name",
        stashed=True,
        bg_count=1,
        multiline=False,
        width=60,
        use_unicode=False,
    )
    assert len(narrow) <= 60
    assert "auto-edit" in narrow
    assert "sonnet" in narrow
    assert "Stashed" in narrow


def test_build_prompt_spec_supports_plan_next_and_multiline():
    msg, style = build_prompt_spec(BrandIdentity(), interactive_color=True, plan_next=True)
    plain = "".join(t for _, t in msg)
    assert plain == "❯ "  # the toolbar shows "plan (next)"; the arrow turns the warn colour
    assert style is not None and BrandIdentity().accent_warn in str(style.style_rules)

    msg_plain, style_plain = build_prompt_spec(
        BrandIdentity(), interactive_color=False, plan_next=True, multiline=True
    )
    assert style_plain is None
    assert msg_plain == "(plan, ml) > "  # no toolbar in plain terminals


async def test_cycle_mode_includes_plan_and_dispatches_next_prompt_to_plan(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    assert (sess.meta.permissions, sess._plan_next_turn) == ("ask", False)

    assert sess.cycle_mode() == ("ask", True)
    assert sess.cycle_mode() == ("auto-edit", False)
    assert sess.cycle_mode() == ("read-only", False)
    assert sess.cycle_mode() == ("ask", False)
    assert sess.cycle_mode() == ("ask", True)

    seen: list[str] = []

    async def fake_plan(self_erg: Any, args: list[str], raw_arg: str) -> None:
        del self_erg, args
        seen.append(raw_arg)

    monkeypatch.setattr(ergonomics_mod.SessionErgonomics, "plan", fake_plan)
    await sess.dispatch_user_input("design the retry queue")
    assert seen == ["design the retry queue"]
    assert sess._plan_next_turn is False


def test_draft_stash_pop_and_idle_double_escape_with_grace_window(tmp_path):
    sess, _ = _session(tmp_path)
    # Stash non-empty, then pop on empty
    out, msg = sess.toggle_draft_stash("draft prompt text")
    assert out == ""
    assert "stashed" in (msg or "").lower()
    assert sess._stashed_draft == "draft prompt text"
    assert sess._stashed_auto_restore is True

    popped, msg2 = sess.toggle_draft_stash("")
    assert popped == "draft prompt text"
    assert sess._stashed_draft is None
    assert "Restored" in (msg2 or "")

    # Stashed draft auto-restores after next sent prompt
    sess.toggle_draft_stash("keep me")
    assert sess.consume_auto_restore_draft() == "keep me"
    assert sess._stashed_draft is None

    # Double-Esc within 800ms on non-empty draft clears & stashes without auto-restore
    act1, new1, hint1 = sess.handle_idle_escape("unsent line", now=10.0)
    assert act1 == "armed" and new1 == "unsent line" and "again" in (hint1 or "")
    act2, new2, hint2 = sess.handle_idle_escape("unsent line", now=10.4)
    assert act2 == "cleared" and new2 == ""
    assert sess._stashed_draft == "unsent line"
    assert sess._stashed_auto_restore is False
    assert sess.consume_auto_restore_draft() == ""

    # Double-Esc on empty prompt with no history is a no-op
    act_no_hist, _, _ = sess.handle_idle_escape("", now=20.0)
    assert act_no_hist == "noop"

    # With history, double-Esc within 1.0s post-turn grace window must NOT open rewind
    sess.history.append({"role": "user", "content": "hi"})
    sess.watcher.last_stopped_at = 30.0
    act_grace1, _, _ = sess.handle_idle_escape("", now=30.3)
    act_grace2, _, _ = sess.handle_idle_escape("", now=30.6)
    assert act_grace1 == "noop" and act_grace2 == "noop"

    # Past 1.0s grace window, double-Esc within 0.8s triggers rewind
    act_r1, _, _ = sess.handle_idle_escape("", now=32.0)
    act_r2, _, _ = sess.handle_idle_escape("", now=32.5)
    assert act_r1 == "armed_rewind" and act_r2 == "rewind"


def test_edit_draft_in_editor_uses_temp_file_and_cleans_up(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    seen_modes: list[int] = []
    seen_paths: list[Path] = []

    def fake_run(cmd: list[str], check: bool = False) -> Any:
        del check
        p = Path(cmd[-1])
        seen_paths.append(p)
        seen_modes.append(os.stat(p).st_mode & 0o777)
        assert p.read_text(encoding="utf-8") == "hello draft"
        p.write_text("edited line\nsecond line\n", encoding="utf-8")

        class _R:
            returncode = 0

        return _R()

    monkeypatch.setenv("VISUAL", "nano -w")
    monkeypatch.setattr("atlas.tui.app.subprocess.run", fake_run)
    edited = sess.edit_draft_in_editor("hello draft")
    assert edited == "edited line\nsecond line"
    assert seen_modes == [0o600]
    assert not seen_paths[0].exists()


async def test_multiline_slash_and_watcher_control_b_and_stop_timestamp(tmp_path):
    sess, console = _session(tmp_path)
    assert sess._multiline_mode is False
    await sess.handle_slash("ml", [], "")
    assert sess._multiline_mode is True
    assert "on" in console.export_text().lower()

    bg_calls: list[str] = []
    w = InterruptWatcher(
        lambda k: bg_calls.append(f"int:{k}"),
        on_background=lambda: bg_calls.append("bg"),
        enabled=False,
    )

    class _KP:
        def __init__(self, key: Any, data: str = "") -> None:
            self.key = key
            self.data = data

    from prompt_toolkit.keys import Keys

    w.handle_keys([_KP(Keys.ControlB)])
    assert bg_calls == ["bg"]
    w.stop()
    assert w.last_stopped_at > 0.0


def test_input_line_has_a_border_below_it_in_the_toolbar(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    # The border follows the renderer's character set: `─`, or `-` where Unicode is off
    # (some terminals, and some test consoles), so check both explicitly.
    for unicode_ok, char in ((True, "─"), (False, "-")):
        monkeypatch.setattr(sess.renderer, "_use_unicode", lambda ok=unicode_ok: ok)
        border, status = sess._prompt_toolbar_text().split("\n", 1)
        assert set(border) == {char} and len(border) >= 10
        assert "Gemma 4" in status and "?" in status


def test_menu_space_is_reserved_only_while_completions_are_open(tmp_path):
    from prompt_toolkit.buffer import CompletionState
    from prompt_toolkit.document import Document
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from atlas.tui.app import CompactPromptSession
    from atlas.tui.completers import AtlasCompleter

    with create_pipe_input() as pipe:
        session = CompactPromptSession(
            completer=AtlasCompleter(tmp_path), input=pipe, output=DummyOutput()
        )
        from prompt_toolkit.application.current import set_app

        with set_app(session.app):
            # Typing with no menu open: no blank gap between the input and the toolbar.
            assert session._get_default_buffer_control_height().min == 0
            session.default_buffer.complete_state = CompletionState(
                original_document=Document("/su")
            )
            assert session._get_default_buffer_control_height().min == (
                session.reserve_space_for_menu
            )
