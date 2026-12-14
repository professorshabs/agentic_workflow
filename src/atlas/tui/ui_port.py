"""Terminal interaction seam (`TerminalUI` port) with real-session and scripted test adapters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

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


class ScriptedUI:
    """Deterministic in-memory `TerminalUI` adapter for offline tests (zero monkeypatching)."""

    def __init__(
        self,
        *,
        picks: Sequence[str | None] = (),
        confirms: Sequence[bool] = (),
        answers: Sequence[str] = (),
        interactive: bool = True,
    ) -> None:
        self._picks: list[str | None] = list(picks)
        self._confirms: list[bool] = list(confirms)
        self._answers: list[str] = list(answers)
        self._interactive = interactive
        self.pick_titles: list[str] = []
        self.confirm_questions: list[str] = []
        self.ask_prompts: list[str] = []

    @property
    def interactive(self) -> bool:
        return self._interactive

    def use_interactive_picker(self) -> bool:
        return self._interactive

    async def confirm_yes_no(self, question: str) -> bool:
        self.confirm_questions.append(question)
        return self._confirms.pop(0) if self._confirms else False

    async def ask(self, prompt: str, *, default: str = "") -> str:
        self.ask_prompts.append(prompt)
        return self._answers.pop(0) if self._answers else default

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
        del allow_filter, allow_hotkeys, initial_value, shortcuts
        self.pick_titles.append(title)
        if not self._picks:
            return None
        wanted = self._picks.pop(0)
        if wanted is None:
            return None
        for opt in options:
            if opt.value == wanted or opt.label == wanted:
                return opt
        return PickerOption(wanted, wanted)


__all__ = ["ScriptedUI", "SessionTerminalUI", "TerminalUI"]
