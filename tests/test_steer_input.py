"""Typing a steer while a Claude Code turn runs (docs/STEER_INPUT_DESIGN.md, option (a)).

Keys are fed to `InterruptWatcher.handle_keys` directly; no terminal and no `claude` process.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from rich.console import Console

from atlas.harnesses.claude_live import ClaudeLiveSessionManager
from atlas.router import ModelRouter
from atlas.tui import app as app_mod
from atlas.tui.branding import BrandIdentity
from atlas.tui.keys import InterruptWatcher
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

ENTER = KeyPress(Keys.ControlM, "\r")


def typed(text: str) -> list[KeyPress]:
    return [KeyPress(ch, ch) for ch in text]


class Recorder:
    def __init__(self, accept: bool = True) -> None:
        self.accept = accept
        self.submitted: list[str] = []
        self.drafts: list[str] = []
        self.interrupts: list[str] = []

    def watcher(self) -> InterruptWatcher:
        return InterruptWatcher(
            self.interrupts.append,
            enabled=False,
            on_submit=self.submit,
            on_draft_change=self.drafts.append,
        )

    def submit(self, text: str) -> bool:
        self.submitted.append(text)
        return self.accept


def test_enter_sends_the_draft_and_clears_it() -> None:
    rec = Recorder()
    w = rec.watcher()
    w.handle_keys(typed("check edge"))
    w.handle_keys([KeyPress(Keys.ControlH, "\x7f")])
    w.handle_keys(typed("e"))
    w.handle_keys([ENTER])
    assert rec.submitted == ["check edge"]
    assert w.typed_ahead == ""
    assert rec.drafts[-2:] == ["check edge", ""]


def test_a_refused_draft_stays_for_the_next_prompt() -> None:
    rec = Recorder(accept=False)
    w = rec.watcher()
    w.handle_keys(typed("later"))
    w.handle_keys([ENTER])
    assert rec.submitted == ["later"]
    assert w.take_typed_ahead() == "later"


def test_enter_on_an_empty_draft_sends_nothing() -> None:
    rec = Recorder()
    w = rec.watcher()
    w.handle_keys([ENTER])
    w.handle_keys(typed("  "))
    w.handle_keys([ENTER])
    assert rec.submitted == []


def test_a_paste_joins_lines_and_never_sends() -> None:
    rec = Recorder()
    w = rec.watcher()
    w.handle_keys([KeyPress(Keys.BracketedPaste, "first line\r\nsecond\tline")])
    assert w.typed_ahead == "first line second line"
    # Without bracketed paste a pasted newline arrives with more text in the same batch.
    w.handle_keys([*typed(" x"), ENTER, *typed("y")])
    assert rec.submitted == []
    assert w.typed_ahead.endswith(" x y")


def test_crlf_submits_once_and_callback_errors_keep_the_draft() -> None:
    rec = Recorder()
    w = rec.watcher()
    w.handle_keys([*typed("a"), ENTER, KeyPress(Keys.ControlJ, "\n")])
    assert rec.submitted == ["a"]

    def boom(_text: str) -> Any:
        raise RuntimeError("callback failed")

    w2 = InterruptWatcher(lambda _k: None, enabled=False, on_submit=boom, on_draft_change=boom)
    w2.handle_keys([*typed("b"), ENTER])
    assert w2.typed_ahead == "b"


def test_esc_still_interrupts_and_keeps_the_draft() -> None:
    rec = Recorder()
    w = rec.watcher()
    w.handle_keys(typed("half"))
    w.handle_keys([KeyPress(Keys.Escape, "\x1b")])
    assert rec.interrupts == ["esc"]
    assert w.typed_ahead == "half"


MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _session(tmp_path: Path, driver: str) -> Any:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(
            BrandIdentity(), Console(file=io.StringIO(), no_color=True, width=200)
        ),
    )
    sess._busy = "turn"
    return sess


def test_a_live_claude_turn_takes_the_steer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session(tmp_path, "sonnet")
    sent: list[str] = []
    monkeypatch.setattr(sess._claude_live, "steer", lambda text: sent.append(text) or True)
    queued = [0]
    monkeypatch.setattr(
        ClaudeLiveSessionManager, "queued_steer_count", property(lambda _self: queued[0])
    )
    sess._working.start("Running sonnet...")
    sess.watcher.handle_keys(typed("check the edge cases"))
    assert "› check the edge cases" in sess._working.line_text()
    sess.watcher.handle_keys([ENTER])
    queued[0] = 1
    assert sent == ["check the edge cases"]
    assert sess.watcher.typed_ahead == ""
    assert "sent to Claude: check the edge cases" in sess.renderer.console.file.getvalue()
    assert "[queued]" in sess._working.line_text()
    assert "›" not in sess._working.line_text()


def test_without_a_live_turn_the_draft_is_kept_and_the_hint_shown_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session(tmp_path, "gemma")
    monkeypatch.setattr(sess._claude_live, "steer", lambda _text: False)
    for _ in range(2):
        sess.watcher.handle_keys([*typed("x"), ENTER])
    out = sess.renderer.console.file.getvalue()
    assert out.count("next prompt") == 1
    assert sess.watcher.take_typed_ahead() == "xx"
