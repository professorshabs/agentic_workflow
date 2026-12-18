"""Catch Esc / Ctrl+C while a chat turn or build runs, when no prompt is reading the keyboard."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import Any

from prompt_toolkit.input import Input, create_input
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys

InterruptFn = Callable[[str], None]  # receives "esc" or "ctrl-c"
SubmitFn = Callable[[str], bool]  # True: the draft was taken (cleared); False: keep it
DraftFn = Callable[[str], None]

_ENTER_KEYS = (Keys.ControlM, Keys.ControlJ)

# A lone Esc stays in the vt100 parser until flushed, because it may start an escape sequence
# (arrow keys etc.). prompt_toolkit's own default wait is about half a second; this is shorter.
_ESC_FLUSH_SECONDS = 0.08


class InterruptWatcher:
    """Put the terminal in raw mode and call `on_interrupt` when Esc or Ctrl+C is pressed.

    Without this, keys pressed while Atlas is working are only echoed by the terminal (Esc shows
    as `^[`) and never reach Atlas. Printable keys typed meanwhile make a draft that pre-fills
    the next prompt; Enter offers it to `on_submit` (a steer for a live Claude turn), which
    clears it by returning True. A paste joins the draft on one line and never submits.
    Use `paused()` around anything that reads the keyboard itself (approvals, clarifying
    questions).
    """

    def __init__(
        self,
        on_interrupt: InterruptFn,
        *,
        on_background: Callable[[], None] | None = None,
        enabled: bool | None = None,
        on_submit: SubmitFn | None = None,
        on_draft_change: DraftFn | None = None,
    ) -> None:
        self._on_interrupt = on_interrupt
        self._on_background = on_background
        self._on_submit = on_submit
        self._on_draft_change = on_draft_change
        self.enabled = sys.stdin.isatty() if enabled is None else enabled
        self._input: Input | None = None
        self._raw: AbstractContextManager[None] | None = None
        self._attached: AbstractContextManager[None] | None = None
        self._flush_handle: asyncio.TimerHandle | None = None
        self.typed_ahead = ""
        self.last_stopped_at: float = 0.0

    @property
    def active(self) -> bool:
        return self._input is not None

    def start(self) -> None:
        if not self.enabled or self._input is not None:
            return
        try:
            inp = create_input()
            raw = inp.raw_mode()
            raw.__enter__()
        except Exception:
            # No usable terminal: Ctrl+C still arrives as SIGINT and is handled there.
            self.enabled = False
            return
        try:
            attached = inp.attach(self._keys_ready)
            attached.__enter__()
        except Exception:
            with contextlib.suppress(Exception):
                raw.__exit__(None, None, None)
            self.enabled = False
            return
        self._input, self._raw, self._attached = inp, raw, attached
        _bracketed_paste(True)

    def stop(self) -> None:
        self.last_stopped_at = time.monotonic()
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None
        if self._input is None:
            return
        _bracketed_paste(False)
        if self._attached is not None:
            with contextlib.suppress(Exception):
                self._attached.__exit__(None, None, None)
        if self._raw is not None:
            with contextlib.suppress(Exception):
                self._raw.__exit__(None, None, None)
        self._input = self._raw = self._attached = None

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Hand the keyboard back (cooked mode) for a prompt, then resume watching."""
        was_active = self.active
        self.stop()
        try:
            yield
        finally:
            if was_active:
                self.start()

    def take_typed_ahead(self) -> str:
        text, self.typed_ahead = self.typed_ahead, ""
        return text

    def _set_draft(self, text: str) -> None:
        if text == self.typed_ahead:
            return
        self.typed_ahead = text
        if self._on_draft_change is not None:
            with contextlib.suppress(Exception):
                self._on_draft_change(text)

    def _submit(self) -> None:
        draft = self.typed_ahead.strip()
        if not draft or self._on_submit is None:
            return
        try:
            taken = self._on_submit(draft)
        except Exception:
            taken = False
        if taken:
            self._set_draft("")

    # -- key handling -------------------------------------------------------------------

    def _keys_ready(self) -> None:
        if self._input is None:
            return
        self.handle_keys(self._input.read_keys())
        if self._flush_handle is not None:
            self._flush_handle.cancel()
        self._flush_handle = asyncio.get_running_loop().call_later(
            _ESC_FLUSH_SECONDS, self._flush
        )

    def _flush(self) -> None:
        self._flush_handle = None
        if self._input is not None:
            self.handle_keys(self._input.flush_keys())

    def handle_keys(self, keys: list[KeyPress] | list[Any]) -> None:
        keys = list(keys)
        for idx, kp in enumerate(keys):
            key = kp.key
            if key == Keys.Escape:
                self._on_interrupt("esc")
            elif key == Keys.ControlC:
                self._on_interrupt("ctrl-c")
            elif key == Keys.ControlB and self._on_background is not None:
                self._on_background()
            elif key == Keys.ControlH:  # Backspace
                self._set_draft(self.typed_ahead[:-1])
            elif key == Keys.BracketedPaste:
                self._set_draft(self.typed_ahead + _one_line(str(kp.data)))
            elif key in _ENTER_KEYS:
                later = keys[idx + 1 :]
                if any(k.key not in _ENTER_KEYS for k in later):
                    # More text in the same read: a paste without bracketed-paste mode.
                    if self.typed_ahead and not self.typed_ahead.endswith(" "):
                        self._set_draft(self.typed_ahead + " ")
                elif not (key == Keys.ControlJ and idx and keys[idx - 1].key == Keys.ControlM):
                    self._submit()  # Enter (a "\r\n" pair counts once)
            elif not isinstance(key, Keys) and len(kp.data) == 1 and kp.data.isprintable():
                self._set_draft(self.typed_ahead + kp.data)


def _bracketed_paste(on: bool) -> None:
    """Ask the terminal to mark pastes, so a pasted line break isn't taken as Enter."""
    if not sys.stdout.isatty():
        return
    with contextlib.suppress(Exception):
        sys.stdout.write("\x1b[?2004h" if on else "\x1b[?2004l")
        sys.stdout.flush()


def _one_line(text: str) -> str:
    """Pasted text for the one-line draft: line breaks and tabs become spaces."""
    joined = " ".join(line.strip("\r") for line in text.splitlines())
    return "".join(ch if ch.isprintable() else " " for ch in joined)
