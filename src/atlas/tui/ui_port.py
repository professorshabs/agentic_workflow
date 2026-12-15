"""Terminal interaction seam (`TerminalUI` port) with real-session and scripted test adapters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from .pickers import PickerOption

if TYPE_CHECKING:
    from .app import AtlasInteractiveSession


class TerminalUI(Protocol):
    """Port for interactive terminal prompts, pickers, and yes/no confirmations."""

    @property
    def interactive(self) -> bool: ...

    def use_interactive_picker(self) -> bool: ...

    async def confirm_yes_no(self, question: str) -> bool: ...

    async def ask(self, prompt: str, *, default: str = "") -> str: ...

    async def pick_option(
        self,
        title: str,
        options: Sequence[PickerOption],
        *,
        allow_filter: bool = True,
        allow_hotkeys: bool = True,
        initial_value: str | None = None,
        shortcuts: dict[str, str] | None = None,
    ) -> PickerOption | None: ...

    async def pick_multiple_options(
        self,
        title: str,
        options: Sequence[PickerOption],
        *,
        initial_values: Sequence[str] = (),
    ) -> list[PickerOption] | None: ...


class SessionTerminalUI:
    """Production `TerminalUI` adapter delegating to `AtlasInteractiveSession`'s terminal I/O."""

    def __init__(self, session: AtlasInteractiveSession) -> None:
        self._session = session

    @property
    def interactive(self) -> bool:
        return bool(self._session._interactive)

    def use_interactive_picker(self) -> bool:
        return bool(self._session._use_interactive_picker())

    async def confirm_yes_no(self, question: str) -> bool:
        return await self._session._confirm_yes_no(question)

    async def ask(self, prompt: str, *, default: str = "") -> str:
        return await self._session._ask(prompt, default=default)

    async def pick_option(
        self,
        title: str,
        options: Sequence[PickerOption],
        *,
        allow_filter: bool = True,
        allow_hotkeys: bool = True,
        initial_value: str | None = None,
        shortcuts: dict[str, str] | None = None,
    ) -> PickerOption | None:
        return await self._session._pick_option(
            title,
            list(options),
            allow_filter=allow_filter,
            allow_hotkeys=allow_hotkeys,
            initial_value=initial_value,
            shortcuts=shortcuts,
        )

    async def pick_multiple_options(
        self,
        title: str,
        options: Sequence[PickerOption],
        *,
        initial_values: Sequence[str] = (),
    ) -> list[PickerOption] | None:
        return await self._session._pick_multiple_options(
            title,
            list(options),
            initial_values=initial_values,
        )


def _match_picker_reply(
    raw: str,
    options: Sequence[PickerOption],
    shortcuts: dict[str, str] | None = None,
) -> PickerOption | None:
    token = raw.strip()
    if not token:
        return None
    low = token.lower()
    if shortcuts:
        mapped = shortcuts.get(low)
        if mapped is not None:
            for opt in options:
                if opt.value == mapped:
                    return opt
            return None
    if token.isdigit():
        idx = int(token) - 1
        if 0 <= idx < len(options):
            return options[idx]
    for opt in options:
        if (
            opt.value == token
            or opt.value.lower() == low
            or opt.label == token
            or opt.label.lower() == low
        ):
            return opt
    return None


class ScriptedUI:
    """Deterministic in-memory `TerminalUI` adapter for offline tests (zero monkeypatching)."""

    def __init__(
        self,
        *,
        picks: Sequence[str | None] = (),
        multi_picks: Sequence[Sequence[str] | None] = (),
        confirms: Sequence[bool] = (),
        answers: Sequence[str | Callable[[], Any]] = (),
        interactive: bool = True,
        interactive_picker: bool | None = None,
    ) -> None:
        self._picks: list[str | None] = list(picks)
        self._multi_picks: list[Sequence[str] | None] = list(multi_picks)
        self._confirms: list[bool] = list(confirms)
        self._answers: list[str | Callable[[], Any]] = list(answers)
        self._interactive = interactive
        self._interactive_picker = (
            interactive if interactive_picker is None else interactive_picker
        )
        self.pick_titles: list[str] = []
        self.confirm_questions: list[str] = []
        self.ask_prompts: list[str] = []
        self.prompts: list[str] = []

    @property
    def interactive(self) -> bool:
        return self._interactive

    def use_interactive_picker(self) -> bool:
        return self._interactive_picker

    def _pop_answer(self, default: str = "") -> str:
        if not self._answers:
            return default
        reply = self._answers.pop(0)
        if callable(reply):
            reply = reply()
        return str(reply)

    async def confirm_yes_no(self, question: str) -> bool:
        self.confirm_questions.append(question)
        self.prompts.append(question)
        return self._confirms.pop(0) if self._confirms else False

    async def ask(self, prompt: str, *, default: str = "") -> str:
        self.ask_prompts.append(prompt)
        self.prompts.append(prompt)
        return self._pop_answer(default)

    async def pick_option(
        self,
        title: str,
        options: Sequence[PickerOption],
        *,
        allow_filter: bool = True,
        allow_hotkeys: bool = True,
        initial_value: str | None = None,
        shortcuts: dict[str, str] | None = None,
    ) -> PickerOption | None:
        del allow_filter, allow_hotkeys, initial_value
        self.pick_titles.append(title)
        self.prompts.append(title)
        if self._picks:
            wanted = self._picks.pop(0)
            if wanted is None:
                return None
            return _match_picker_reply(wanted, options, shortcuts)
        if not self._interactive_picker and self._answers:
            return _match_picker_reply(self._pop_answer(""), options, shortcuts)
        return None

    async def pick_multiple_options(
        self,
        title: str,
        options: Sequence[PickerOption],
        *,
        initial_values: Sequence[str] = (),
    ) -> list[PickerOption] | None:
        del initial_values
        if not options:
            return None
        self.pick_titles.append(title)
        self.prompts.append(title)
        raw_tokens: list[str] | None = None
        if self._multi_picks:
            wanted = self._multi_picks.pop(0)
            if wanted is None:
                return None
            raw_tokens = list(wanted)
        elif not self._interactive_picker and self._answers:
            raw = self._pop_answer("").strip()
            if not raw:
                return None
            raw_tokens = raw.replace(",", " ").split()
        if not raw_tokens:
            return None
        chosen: list[PickerOption] = []
        seen_vals: set[str] = set()
        for part in raw_tokens:
            opt = _match_picker_reply(part, options)
            if opt is not None and opt.value not in seen_vals:
                seen_vals.add(opt.value)
                chosen.append(opt)
        return chosen or None


__all__ = ["ScriptedUI", "SessionTerminalUI", "TerminalUI"]
