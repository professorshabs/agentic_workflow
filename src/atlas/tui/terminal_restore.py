"""Signal- and panic-safe terminal mode preservation for Atlas TUI."""

from __future__ import annotations

import atexit
import contextlib
import sys
from typing import Any


class TerminalGuard:
    """Capture terminal `termios` state on enter and restore it cleanly on exit."""

    def __init__(self) -> None:
        self._fd: int | None = None
        self._saved_attrs: Any = None
        self._registered = False

    def capture(self) -> None:
        if not sys.stdin.isatty():
            return
        with contextlib.suppress(Exception):
            import termios

            fd = sys.stdin.fileno()
            self._saved_attrs = termios.tcgetattr(fd)
            self._fd = fd

    def restore(self) -> None:
        """Idempotently restore saved `termios`, pop Kitty keyboard mode, and show cursor."""
        if self._fd is not None and self._saved_attrs is not None:
            with contextlib.suppress(Exception):
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_attrs)
        self._fd = None
        self._saved_attrs = None
        if sys.stdout.isatty():
            with contextlib.suppress(Exception):
                # Pop Kitty progressive keyboard enhancement, disable bracketed paste, show cursor.
                sys.stdout.write("\x1b[<u\x1b[?2004l\x1b[?25h")
                sys.stdout.flush()

    def __enter__(self) -> TerminalGuard:
        self.capture()
        if not self._registered:
            atexit.register(self.restore)
            self._registered = True
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.restore()
        if self._registered:
            with contextlib.suppress(Exception):
                atexit.unregister(self.restore)
            self._registered = False


__all__ = ["TerminalGuard"]
