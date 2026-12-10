"""Progressive block-streaming Markdown buffer and Rich.Live driver."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable

from rich.live import Live
from rich.text import Text

from .renderer import TUIRenderer

_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s")
# A partial line that may still turn into a list marker ("2", "2.", "-").
_MAYBE_LIST_START_RE = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)]?)$")


def _fence_open(line: str) -> tuple[str, int] | None:
    """`(char, length)` when `line` opens a code fence (CommonMark rules)."""
    m = _FENCE_RE.match(line)
    if not m:
        return None
    marker, info = m.group(2), m.group(3)
    if marker[0] == "`" and "`" in info:
        return None  # ```inline``` code on one line, not a fence
    return marker[0], len(marker)


def _fence_closes(line: str, fence: tuple[str, int]) -> bool:
    """A closing fence repeats the opening character at least as often, with no info string."""
    m = _FENCE_RE.match(line)
    if not m:
        return False
    marker, rest = m.group(2), m.group(3)
    return marker[0] == fence[0] and len(marker) >= fence[1] and not rest.strip()


def _open_fence_state(text: str) -> tuple[str, int]:
    """Return `(fence_char, fence_len)` if `text` ends inside an unclosed code fence."""
    fence: tuple[str, int] | None = None
    for line in text.split("\n"):
        if fence is None:
            fence = _fence_open(line)
        elif _fence_closes(line, fence):
            fence = None
    return fence if fence is not None else ("", 0)


def _continues(first_line: str, next_line: str) -> bool:
    """After a blank line inside a list (`first_line` is its first item), does `next_line`
    still belong to it? Indented lines continue an item, and a new item after a loose list's
    blank line is the same list, so neither may be committed as a separate block."""
    if next_line[:1] in (" ", "\t"):
        return True
    return bool(_LIST_ITEM_RE.match(first_line) and _LIST_ITEM_RE.match(next_line))


class MarkdownStreamBuffer:
    """Split incremental deltas into complete top-level Markdown blocks without breaking fences."""

    def __init__(self) -> None:
        self._buf: str = ""
        self.committed_blocks: list[str] = []

    @property
    def pending(self) -> str:
        return self._buf

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        # Only "\n" ends a line; a "\r\n" split across two deltas must not look like a
        # blank line.
        self._buf = (self._buf + delta).replace("\r\n", "\n")
        flushed: list[str] = []

        while True:
            last_nl = self._buf.rfind("\n")
            if last_nl == -1:
                break
            lines = self._buf[:last_nl].split("\n")
            remainder = self._buf[last_nl + 1 :]

            fence: tuple[str, int] | None = None
            split_idx: int | None = None
            first_line: str | None = None
            for idx, line in enumerate(lines):
                if fence is not None:
                    if _fence_closes(line, fence):
                        fence = None
                    continue
                opened = _fence_open(line)
                if opened is not None:
                    fence = opened
                    first_line = first_line if first_line is not None else line
                    continue
                if line.strip():
                    first_line = first_line if first_line is not None else line
                    continue
                if first_line is None:
                    continue  # leading blank lines
                if not _LIST_ITEM_RE.match(first_line):
                    split_idx = idx  # paragraphs, headings, tables, closed fences end here
                    break
                upcoming = next((ln for ln in lines[idx + 1 :] if ln.strip()), None)
                if upcoming is None:
                    # The next line is still arriving: decide from its start when that is
                    # enough, otherwise wait for more text.
                    if not remainder.strip() or (
                        _LIST_ITEM_RE.match(first_line) and _MAYBE_LIST_START_RE.match(remainder)
                    ):
                        break
                    upcoming = remainder
                if _continues(first_line, upcoming):
                    continue
                split_idx = idx
                break

            if split_idx is None:
                break

            block = "\n".join(lines[:split_idx]).strip("\n").rstrip()
            consumed = split_idx + 1
            while consumed < len(lines) and not lines[consumed].strip():
                consumed += 1
            rest = lines[consumed:]
            self._buf = ("\n".join(rest) + "\n" if rest else "") + remainder
            if block.strip():
                self.committed_blocks.append(block)
                flushed.append(block)

        return flushed

    def pending_preview(self, max_lines: int | None = None) -> str:
        """Buffered text with an unclosed fence closed, trimmed to its last `max_lines` lines."""
        txt = self._buf
        if not txt.strip():
            return ""
        fence_char, fence_len = _open_fence_state(txt)
        lines = txt.rstrip("\n").split("\n")
        if max_lines is not None and len(lines) > max_lines:
            keep = lines[-max(1, max_lines - 2) :]
            if fence_char:
                opener = next(
                    (ln for ln in reversed(lines[: -len(keep)]) if _fence_open(ln)), ""
                )
                lines = [opener, *keep] if opener else keep
            else:
                lines = ["…", *keep]
        body = "\n".join(lines)
        if fence_char:
            return f"{body}\n{fence_char * fence_len}"
        return body

    def flush(self) -> str:
        """Consume and return any remaining uncommitted text."""
        rem = self._buf.strip("\n").rstrip()
        self._buf = ""
        if rem.strip():
            self.committed_blocks.append(rem)
            return rem
        return ""


def _norm(text: str) -> str:
    return " ".join(text.split())


class LiveMarkdownStreamer:
    """Coordinate `MarkdownStreamBuffer` with `Rich.Live` and secret masking."""

    def __init__(
        self,
        renderer: TUIRenderer,
        *,
        mask_fn: Callable[[str], str] | None = None,
        label: str = "ATLAS",
        live_enabled: bool | None = None,
    ) -> None:
        self.renderer = renderer
        self._mask = mask_fn or (lambda s: s)
        self.label = label
        self._live_enabled = (
            (
                not renderer._is_plain()
                and bool(renderer.console.is_terminal)
                and not bool(getattr(renderer.console, "record", False))
            )
            if live_enabled is None
            else live_enabled
        )
        self.buffer = MarkdownStreamBuffer()
        self._header_printed = False
        self._live: Live | None = None
        self._raw_streamed: list[str] = []

    def _ensure_started(self) -> None:
        if not self._header_printed:
            self._header_printed = True
            plain = self.renderer._is_plain()
            self.renderer.console.print()
            accent = self.renderer.theme_accent_primary()
            self.renderer.console.print(
                Text(self.label, style="none" if plain else f"bold {accent}")
            )
        if self._live_enabled and self._live is None:
            self._live = Live(
                Text(""),
                console=self.renderer.console,
                transient=True,
                refresh_per_second=12,
            )
            self._live.start()

    def _stop_live(self) -> None:
        if self._live is not None:
            with contextlib.suppress(Exception):
                self._live.stop()
            self._live = None

    def _commit_block(self, raw_block: str) -> None:
        masked = self._mask(raw_block).strip()
        if not masked:
            return
        self._ensure_started()
        renderable = self.renderer.build_markdown_renderable(masked)
        if self._live is not None:
            self._live.console.print(renderable)
        else:
            self.renderer.console.print(renderable)

    def _preview_lines(self) -> int:
        """Lines the live region may use: a region taller than the screen hides its tail."""
        height = int(getattr(self.renderer.console.size, "height", 24) or 24)
        return max(4, height - 4)

    def feed(self, delta: str) -> None:
        if not delta:
            return
        self._raw_streamed.append(delta)
        blocks = self.buffer.feed(delta)
        if blocks or self.buffer.pending.strip():
            self._ensure_started()
        for blk in blocks:
            self._commit_block(blk)
        if self._live is not None:
            preview = self._mask(
                self.buffer.pending_preview(max_lines=self._preview_lines())
            ).strip()
            if preview:
                self._live.update(
                    self.renderer.build_markdown_renderable(preview, draw_diagrams=False)
                )
            else:
                self._live.update(Text(""))

    def break_block(self) -> None:
        """Commit the unfinished tail now: the model's turn ended (a tool runs, or a prompt
        is about to ask something). Its text stays above what comes next, and the next
        turn's text starts a new block instead of running into this one."""
        self._stop_live()
        rem = self.buffer.flush()
        if rem:
            self._commit_block(rem)

    def finish(self, final_text: str = "") -> None:
        """Flush remaining buffered content cleanly without duplicating committed blocks.

        When the turn's answer is not what was streamed (a hand-off to Sonnet after local
        Gemma got stuck, or a driver that never streamed), the answer is printed too.
        """
        self.break_block()
        final = _norm(self._mask(final_text))
        if not final:
            return
        shown = _norm(self._mask("".join(self._raw_streamed)))
        if final in shown:
            return
        label = f"{self.label} (final answer)" if shown else self.label
        self.renderer.render_assistant_response(self._mask(final_text), label=label)

    def cancel(self, status: str = "cancelled") -> None:
        """Stop live region and flush any partial tail marked as incomplete."""
        self._stop_live()
        rem = self.buffer.flush()
        if rem:
            masked = self._mask(rem)
            self.renderer.render_assistant_response(
                masked, label=f"{self.label} (partial, {status})"
            )
