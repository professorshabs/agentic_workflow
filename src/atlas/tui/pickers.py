"""Reusable inline arrow-key + fuzzy-filter selectors for Atlas TUI."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from prompt_toolkit.application import Application
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from rich.console import Console
from rich.text import Text

from .branding import TUITheme, rich_color_to_ptk


def picker_accent_style(theme: TUITheme | None) -> str:
    """Return a prompt_toolkit style string matching the active `TUITheme`."""
    if theme is None:
        return "bold ansigreen"
    if theme.name == "terminal":
        return "bold reverse"
    ptk = rich_color_to_ptk(theme.accent_primary)
    return f"bold {ptk}" if ptk else "bold"

AskFn = Callable[[str], Awaitable[str]]


@dataclass(frozen=True)
class PickerOption:
    """Selectable option displayed in an inline picker or fallback numbered menu."""

    value: str
    label: str
    description: str = ""
    search_text: str = ""


class PickerState:
    """Pure state machine for arrow navigation, multi-term filtering, and 1-9 hotkeys."""

    def __init__(
        self, options: Sequence[PickerOption], *, initial_value: str | None = None
    ) -> None:
        self.all_options: tuple[PickerOption, ...] = tuple(options)
        self.query: str = ""
        self.index: int = next(
            (i for i, o in enumerate(self.all_options) if o.value == initial_value), 0
        )

    def filtered(self) -> list[PickerOption]:
        if not self.query.strip():
            return list(self.all_options)
        tokens = [t for t in self.query.lower().split() if t]
        out: list[PickerOption] = []
        for opt in self.all_options:
            hay = f"{opt.label} {opt.description} {opt.search_text} {opt.value}".lower()
            if all(tok in hay for tok in tokens):
                out.append(opt)
        return out

    def move(self, delta: int) -> None:
        items = self.filtered()
        if not items:
            self.index = 0
            return
        self.index = (self.index + delta) % len(items)

    def append_char(self, ch: str) -> None:
        if not ch or not ch.isprintable():
            return
        self.query += ch
        self.index = 0

    def backspace(self) -> None:
        if self.query:
            self.query = self.query[:-1]
            self.index = 0

    def select_hotkey(self, num: int) -> PickerOption | None:
        items = self.filtered()
        if 1 <= num <= min(9, len(items)):
            return items[num - 1]
        return None

    def current(self) -> PickerOption | None:
        items = self.filtered()
        if not items:
            return None
        idx = max(0, min(self.index, len(items) - 1))
        return items[idx]


def _render_picker_fragments(
    title: str,
    state: PickerState,
    *,
    allow_filter: bool,
    allow_hotkeys: bool,
    max_visible: int = 12,
    shortcuts: Mapping[str, str] | None = None,
    accent_style: str | None = None,
) -> StyleAndTextTuples:
    items = state.filtered()
    out: StyleAndTextTuples = [("bold", f"{title}\n")]
    if allow_filter:
        filter_line = (
            state.query
            if state.query
            else "(type to filter, ↑/↓ move, Enter select, Esc cancel)"
        )
        out.append(("ansibrightblack", f"  Filter: {filter_line}\n"))
    if not items:
        out.append(("ansibrightblack", "  (no matches)\n"))
        return out

    idx = max(0, min(state.index, len(items) - 1))
    start = max(0, min(idx - max_visible // 2, len(items) - max_visible))
    end = min(len(items), start + max_visible)
    # With letter shortcuts, the letter comes first in its own column: "▸ b  Build it".
    has_keys = any(
        any(v == o.value for v in (shortcuts or {}).values()) for o in items[start:end]
    )
    for row_i in range(start, end):
        opt = items[row_i]
        selected = row_i == idx
        pointer = "▸ " if selected else "  "
        hotkey = f"{row_i + 1}. " if (allow_hotkeys and row_i < 9 and not state.query) else ""
        key = next((k for k, v in (shortcuts or {}).items() if v == opt.value), "")
        key_col = f"{key or ' '}  " if has_keys else ""
        row_style = (accent_style or "bold ansigreen") if selected else ""
        out.append((row_style, f"  {pointer}{hotkey}{key_col}{opt.label}"))
        if opt.description:
            desc_style = "bold" if selected else "ansibrightblack"
            out.append((desc_style, f"  —  {opt.description}"))
        out.append(("", "\n"))
    if len(items) > end:
        out.append(("ansibrightblack", f"  ... ({len(items) - end} more)\n"))
    return out


# The typed fallback lists at most this many numbered options.
_MAX_NUMBERED_OPTIONS = 20


def parse_picker_reply(
    raw: str,
    options: Sequence[PickerOption],
    *,
    shortcuts: Mapping[str, str] | None = None,
) -> PickerOption | None:
    """The option a typed picker reply names: a shortcut letter, a listed number, a value or
    a label (case-insensitive); None for an empty or unknown reply.

    The non-interactive picker and `ScriptedUI` (tests) both use this, so tests exercise the
    real parser.
    """
    reply = raw.strip()
    if not reply:
        return None
    keymap = {k.lower(): v for k, v in (shortcuts or {}).items() if len(k) == 1}
    by_value = {o.value: o for o in options}
    low = reply.lower()
    if low in keymap and keymap[low] in by_value:
        return by_value[keymap[low]]
    if reply.isdigit():
        pos = int(reply)
        if 1 <= pos <= min(_MAX_NUMBERED_OPTIONS, len(options)):
            return options[pos - 1]
        return None
    for opt in options:
        if opt.value.lower() == low or opt.label.lower() == low:
            return opt
    return None


def parse_multi_picker_reply(
    raw: str, options: Sequence[PickerOption]
) -> list[PickerOption] | None:
    """The options a typed multi-pick reply names (numbers, values or labels, separated by
    commas or spaces), in order and without repeats; None when it names none."""
    picked: list[PickerOption] = []
    seen_vals: set[str] = set()
    by_low = {o.value.lower(): o for o in options}
    by_label = {o.label.lower(): o for o in options}
    for tok in [t.strip() for t in raw.replace(" ", ",").split(",") if t.strip()]:
        chosen: PickerOption | None = None
        if tok.isdigit():
            pos = int(tok)
            if 1 <= pos <= len(options):
                chosen = options[pos - 1]
        else:
            chosen = by_low.get(tok.lower()) or by_label.get(tok.lower())
        if chosen is not None and chosen.value not in seen_vals:
            seen_vals.add(chosen.value)
            picked.append(chosen)
    return picked or None


async def select_option(
    title: str,
    options: Sequence[PickerOption],
    *,
    console: Console,
    ask_fn: AskFn | None = None,
    interactive: bool | None = None,
    allow_filter: bool = True,
    allow_hotkeys: bool = True,
    initial_value: str | None = None,
    shortcuts: Mapping[str, str] | None = None,
    theme: TUITheme | None = None,
) -> PickerOption | None:
    """Show an interactive arrow-key selector on TTYs, or a numbered prompt fallback.

    - `initial_value` is the option highlighted at start (what a bare Enter picks). Approval
      cards start on "Deny", so a stray Enter never approves anything.
    - `shortcuts` maps single letters to option values (`{"y": "yes", "n": "no"}`).
    - Digit hotkeys work only when filtering is off: with a filter, digits are filter text
      (session ids and model names often start with one).
    """
    if not options:
        return None
    keymap = {k.lower(): v for k, v in (shortcuts or {}).items() if len(k) == 1}
    by_value = {o.value: o for o in options}
    hotkeys_active = allow_hotkeys and not allow_filter
    is_interactive = (
        sys.stdin.isatty() and bool(console.is_terminal) and not bool(console.no_color)
        if interactive is None
        else interactive
    )
    if not is_interactive:
        console.print(Text(title, style="bold" if not console.no_color else "none"))
        for idx, opt in enumerate(options[:_MAX_NUMBERED_OPTIONS], 1):
            desc = f" — {opt.description}" if opt.description else ""
            key = next((k for k, v in keymap.items() if v == opt.value), "")
            # Labels can hold user text (session titles, prompts): never parse it as markup.
            console.print(Text(f"  {idx}. {opt.label}{desc}" + (f" [{key}]" if key else "")))
        if len(options) > _MAX_NUMBERED_OPTIONS:
            more = len(options) - _MAX_NUMBERED_OPTIONS
            console.print(Text(f"  ... {more} more: type a name to pick one"))
        if ask_fn is not None:
            raw = (await ask_fn("Select number (or Enter to cancel): ")).strip()
        else:
            try:
                raw = (
                    await asyncio.to_thread(input, "Select number (or Enter to cancel): ")
                ).strip()
            except EOFError:
                return None
        return parse_picker_reply(raw, options, shortcuts=shortcuts)

    state = PickerState(options, initial_value=initial_value)
    kb = KeyBindings()
    filter_enabled = Condition(lambda: allow_filter)

    @kb.add("up")
    @kb.add("s-tab")
    def _up(event: Any) -> None:
        state.move(-1)
        event.app.invalidate()

    @kb.add("down")
    @kb.add("tab")
    def _down(event: Any) -> None:
        state.move(1)
        event.app.invalidate()

    @kb.add("j", filter=~filter_enabled)
    def _down_j(event: Any) -> None:
        state.move(1)
        event.app.invalidate()

    @kb.add("k", filter=~filter_enabled)
    def _up_k(event: Any) -> None:
        state.move(-1)
        event.app.invalidate()

    @kb.add("enter")
    def _confirm(event: Any) -> None:
        event.app.exit(result=state.current())

    @kb.add("escape")
    @kb.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit(result=None)

    @kb.add("backspace")
    def _bksp(event: Any) -> None:
        if allow_filter:
            state.backspace()
            event.app.invalidate()

    @kb.add("<any>")
    def _on_key(event: Any) -> None:
        if not event.data or len(event.data) != 1 or not event.data.isprintable():
            return
        ch = event.data
        if not state.query and ch.lower() in keymap and keymap[ch.lower()] in by_value:
            event.app.exit(result=by_value[keymap[ch.lower()]])
            return
        if hotkeys_active and ch in "123456789":
            chosen = state.select_hotkey(int(ch))
            if chosen is not None:
                event.app.exit(result=chosen)
                return
        if allow_filter:
            state.append_char(ch)
            event.app.invalidate()

    sel_style = picker_accent_style(theme)
    control = FormattedTextControl(
        lambda: _render_picker_fragments(
            title,
            state,
            allow_filter=allow_filter,
            allow_hotkeys=hotkeys_active,
            shortcuts=keymap,
            accent_style=sel_style,
        ),
        focusable=True,
        show_cursor=False,
    )
    app: Application[PickerOption | None] = Application(
        layout=Layout(HSplit([Window(content=control, dont_extend_height=True)])),
        key_bindings=kb,
        full_screen=False,
    )
    return await app.run_async()


class MultiPickerState:
    """State machine for arrow navigation, fuzzy filtering, and multi-selection."""

    def __init__(
        self,
        options: Sequence[PickerOption],
        *,
        initial_values: Sequence[str] = (),
    ) -> None:
        self.all_options: tuple[PickerOption, ...] = tuple(options)
        self.query: str = ""
        self.index: int = 0
        self.selected: set[str] = {
            o.value for o in self.all_options if o.value in set(initial_values)
        }

    def filtered(self) -> list[PickerOption]:
        if not self.query.strip():
            return list(self.all_options)
        tokens = [t for t in self.query.lower().split() if t]
        out: list[PickerOption] = []
        for opt in self.all_options:
            hay = f"{opt.label} {opt.description} {opt.search_text} {opt.value}".lower()
            if all(tok in hay for tok in tokens):
                out.append(opt)
        return out

    def move(self, delta: int) -> None:
        items = self.filtered()
        if not items:
            self.index = 0
            return
        self.index = (self.index + delta) % len(items)

    def append_char(self, ch: str) -> None:
        if not ch or not ch.isprintable():
            return
        self.query += ch
        self.index = 0

    def backspace(self) -> None:
        if self.query:
            self.query = self.query[:-1]
            self.index = 0

    def toggle_current(self) -> None:
        items = self.filtered()
        if not items:
            return
        idx = max(0, min(self.index, len(items) - 1))
        val = items[idx].value
        if val in self.selected:
            self.selected.remove(val)
        else:
            self.selected.add(val)

    def toggle_all_filtered(self) -> None:
        items = self.filtered()
        if not items:
            return
        values = {o.value for o in items}
        if values.issubset(self.selected):
            self.selected -= values
        else:
            self.selected |= values

    def chosen_options(self) -> list[PickerOption]:
        return [o for o in self.all_options if o.value in self.selected]


def _render_multi_picker_fragments(
    title: str,
    state: MultiPickerState,
    *,
    max_visible: int = 14,
    accent_style: str | None = None,
) -> StyleAndTextTuples:
    items = state.filtered()
    count = len(state.selected)
    out: StyleAndTextTuples = [("bold", f"{title} ({count} selected)\n")]
    filter_line = (
        state.query
        if state.query
        else "(type to filter, ↑/↓ move, Space toggle, Enter confirm, Esc cancel)"
    )
    out.append(("ansibrightblack", f"  Filter: {filter_line}\n"))
    if not items:
        out.append(("ansibrightblack", "  (no matches)\n"))
        return out

    idx = max(0, min(state.index, len(items) - 1))
    start = max(0, min(idx - max_visible // 2, len(items) - max_visible))
    end = min(len(items), start + max_visible)
    for row_i in range(start, end):
        opt = items[row_i]
        focused = row_i == idx
        checked = opt.value in state.selected
        pointer = "▸ " if focused else "  "
        box = "[✓]" if checked else "[ ]"
        focused_style = accent_style or "bold ansigreen"
        checked_style = (
            ""
            if focused_style == "bold"
            else (focused_style.removeprefix("bold ").strip() or "ansigreen")
        )
        row_style = focused_style if focused else (checked_style if checked else "")
        out.append((row_style, f"  {pointer}{box} {opt.label}"))
        if opt.description:
            desc_style = "bold" if focused else "ansibrightblack"
            out.append((desc_style, f"  —  {opt.description}"))
        out.append(("", "\n"))
    if len(items) > end:
        out.append(("ansibrightblack", f"  ... ({len(items) - end} more)\n"))
    return out


async def select_multiple_options(
    title: str,
    options: Sequence[PickerOption],
    *,
    console: Console,
    initial_values: Sequence[str] = (),
    ask_fn: AskFn | None = None,
    interactive: bool | None = None,
    theme: TUITheme | None = None,
) -> list[PickerOption] | None:
    """Multi-select picker (Space to toggle, Enter to confirm, Esc to cancel)."""
    if not options:
        return None
    is_interactive = (
        sys.stdin.isatty() and bool(console.is_terminal) and not bool(console.no_color)
        if interactive is None
        else interactive
    )
    if not is_interactive:
        console.print(Text(title, style="bold" if not console.no_color else "none"))
        initial_set = set(initial_values)
        for idx, opt in enumerate(options, 1):
            mark = "x" if opt.value in initial_set else " "
            desc = f" — {opt.description}" if opt.description else ""
            console.print(Text(f"  {idx}. [{mark}] {opt.label}{desc}"))
        prompt_msg = "Select numbers/names separated by commas (or Enter to cancel): "
        if ask_fn is not None:
            raw = (await ask_fn(prompt_msg)).strip()
        else:
            try:
                raw = (await asyncio.to_thread(input, prompt_msg)).strip()
            except EOFError:
                return None
        return parse_multi_picker_reply(raw, options)

    state = MultiPickerState(options, initial_values=initial_values)
    kb = KeyBindings()

    @kb.add("up")
    @kb.add("s-tab")
    def _up(event: Any) -> None:
        state.move(-1)
        event.app.invalidate()

    @kb.add("down")
    @kb.add("tab")
    def _down(event: Any) -> None:
        state.move(1)
        event.app.invalidate()

    @kb.add(" ")
    def _toggle(event: Any) -> None:
        state.toggle_current()
        event.app.invalidate()

    @kb.add("enter")
    def _confirm(event: Any) -> None:
        event.app.exit(result=state.chosen_options())

    @kb.add("escape")
    @kb.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit(result=None)

    @kb.add("backspace")
    def _bksp(event: Any) -> None:
        state.backspace()
        event.app.invalidate()

    @kb.add("<any>")
    def _on_key(event: Any) -> None:
        if not event.data or len(event.data) != 1 or not event.data.isprintable():
            return
        state.append_char(event.data)
        event.app.invalidate()

    sel_style = picker_accent_style(theme)
    control = FormattedTextControl(
        lambda: _render_multi_picker_fragments(title, state, accent_style=sel_style),
        focusable=True,
        show_cursor=False,
    )
    app: Application[list[PickerOption] | None] = Application(
        layout=Layout(HSplit([Window(content=control, dont_extend_height=True)])),
        key_bindings=kb,
        full_screen=False,
    )
    return await app.run_async()
