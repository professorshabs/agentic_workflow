"""Extracted composer toolbar, prompt, status, and workspace helper utilities for Atlas TUI."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from rich.text import Text

from atlas.local_models import LocalModelCandidate

from .branding import BrandIdentity, TUITheme, rich_color_to_ptk
from .completers import SLASH_COMMANDS
from .drivers import invocation_to_call_dict
from .pickers import PickerOption
from .renderer import TUIRenderer
from .session import SessionMetadata
from .supervisors import ConsolidatedGuidance, ReviewedAnswer


def _extractive_history_summary(older: list[dict[str, Any]], *, max_chars: int = 1500) -> str:
    """Fallback deterministic summary when no local LLM is available to summarize `/compact`."""
    lines: list[str] = []
    for msg in older:
        role = str(msg.get("role") or "user")
        content = " ".join(str(msg.get("content") or "").split())
        if not content:
            continue
        snippet = content[:180] + ("..." if len(content) > 180 else "")
        prefix = "User" if role == "user" else ("Assistant" if role == "assistant" else "Note")
        lines.append(f"- {prefix}: {snippet}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[: max_chars - 16].rstrip() + "\n... [truncated]"
    return text or "- Prior discussion compacted."


def _driver_display(driver: str, candidate: LocalModelCandidate | None) -> str:
    if driver == "gemma":
        if candidate is not None:
            prov = "LM Studio" if candidate.provider == "lm_studio" else "Ollama"
            return f"Gemma 4 / {prov} ({candidate.name})"
        return "Gemma 4 (local unavailable)"
    return driver


def _read_git_branch(workspace: Path) -> str | None:
    """Read current git branch or short HEAD SHA from `.git/HEAD` without spawning subprocesses."""
    cur = workspace.resolve()
    git_dir: Path | None = None
    for parent in (cur, *cur.parents):
        cand = parent / ".git"
        if cand.is_dir():
            git_dir = cand
            break
        if cand.is_file():
            try:
                line = cand.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                break
            if line.lower().startswith("gitdir:"):
                target = Path(line.split(":", 1)[1].strip())
                git_dir = target if target.is_absolute() else (parent / target).resolve()
            break
    if git_dir is None:
        return None
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head = head_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        if ref.startswith("refs/heads/"):
            return ref[len("refs/heads/") :]
        return ref.rsplit("/", 1)[-1]
    return head[:8] if head else None


def format_bottom_toolbar(
    *,
    permissions: str,
    plan_next: bool,
    driver: str,
    ctx_pct: int | None,
    branch: str | None,
    stashed: bool,
    bg_count: int,
    multiline: bool,
    width: int = 100,
    use_unicode: bool = True,
    transient_hint: str | None = None,
    status_line_override: str | None = None,
    worktree: bool = False,
    sandbox: bool = False,
    folder: str | None = None,
    trusted: bool = False,
    effort: str | None = None,
    queued_steers: int = 0,
    quota_warning: str | None = None,
) -> str:
    """Render the single-line composer toolbar fitting `width`.

    Laid out like agy's footer: the folder and Atlas's badges on the left, and mode · model ·
    effort on their own at the right ("auto · Gemini 4 Neon · high"). A transient hint (mode
    changed, draft stashed) replaces the line briefly. A user status line follows Atlas's own
    badges, never instead of them, so the mode, the stash and running jobs stay visible.
    `queued_steers` (messages sent to a running Claude Code turn that it hasn't taken yet)
    shows as `[queued]`.
    """
    if transient_hint:
        return f"  {transient_hint}"[: max(width - 2, 20)]
    extra = ""
    if status_line_override:
        extra = "".join(
            ch for ch in " ".join(status_line_override.splitlines()) if ch.isprintable()
        ).strip()
    sep = " · " if use_unicode else " | "
    mode_lbl = "plan (next)" if plan_next else permissions
    right = sep.join(p for p in (mode_lbl, driver, effort) if p)
    # The folder Atlas works in comes first (Grok Build's status line starts with it too).
    folder_lbl = None
    if folder:
        name = folder if len(folder) <= 24 else folder[:23] + "…"
        folder_lbl = f"{name} (trusted)" if trusted else name
    wide = width >= 72
    queued_lbl = (
        None
        if queued_steers <= 0
        else ("[queued]" if queued_steers == 1 else f"[queued {queued_steers}]")
    )
    full = [
        queued_lbl,
        quota_warning,
        folder_lbl,
        "worktree" if worktree else None,
        "sandbox" if sandbox else None,
        f"{ctx_pct}% ctx" if ctx_pct is not None else None,
        branch if branch and wide else None,
        "Stashed" if stashed else None,
        f"bg: {bg_count}" if bg_count > 0 else None,
        "multiline" if multiline and wide else None,
        "? shortcuts" if wide else "?",
    ]
    compact = [
        queued_lbl,
        quota_warning,
        "wt" if worktree else None,
        "sandbox" if sandbox else None,
        "Stashed" if stashed else None,
        f"bg:{bg_count}" if bg_count else None,
        "?",
    ]
    usable = width - 1  # one column spare, so the terminal never wraps the bar

    def _join(parts: list[str | None]) -> str:
        return "  " + sep.join(p for p in parts if p)

    def _fit(left: str) -> str | None:
        gap = usable - get_cwidth(left) - get_cwidth(right)
        return left + " " * gap + right if gap >= 3 else None

    left = _join(full)
    if extra:
        room = usable - get_cwidth(left) - len(sep) - 3 - get_cwidth(right)
        if room >= 8:
            left += sep + (extra if get_cwidth(extra) <= room else extra[: room - 1] + "…")
    # Narrow terminals drop the optional badges first, then the folder.
    for candidate in (left, _join([folder_lbl, *compact]), _join(compact)):
        fitted = _fit(candidate)
        if fitted is not None:
            return fitted
    return ("  " + right)[: max(width, 20)]


# What the prompt returns when Ctrl+P opens the command palette.
_PALETTE_SENTINEL = "\x00atlas-palette\x00"
_HINT_SECONDS = 3.0


def build_command_palette_options() -> list[PickerOption]:
    """Return slash commands and quick actions for the `Ctrl+P` command palette."""
    actions = [
        PickerOption(
            "__action:cycle_mode__",
            "Cycle mode (Shift+Tab)",
            "ask -> plan -> auto-edit -> read-only",
        ),
        PickerOption("__action:toggle_multiline__", "Toggle multiline composer", "/multiline"),
        PickerOption("__action:toggle_stash__", "Stash / pop draft", "Ctrl+S"),
        PickerOption("__action:expand_last__", "Expand last detail", "Ctrl+O"),
        PickerOption("__action:copy_last__", "Copy last reply to clipboard", "/copy"),
    ]
    cmds = [PickerOption(cmd, cmd, desc) for cmd, desc in SLASH_COMMANDS]
    return [*actions, *cmds]


def build_prompt_spec(
    brand: BrandIdentity,
    *,
    interactive_color: bool,
    plan_next: bool = False,
    multiline: bool = False,
    theme: TUITheme | None = None,
) -> tuple[Any, Style | None]:
    """Return `(message, style)` for the `prompt_toolkit` REPL prompt.

    In colour the input line is just `❯ ` between two borders: the divider printed above
    it and the first line of the bottom toolbar below it; the toolbar also shows the mode
    (plan, multiline). Plain terminals have no toolbar, so the mode stays on the line.
    """
    if interactive_color:
        warn_color = rich_color_to_ptk(
            theme.accent_warn if theme is not None else brand.accent_warn
        )
        prompt_color = rich_color_to_ptk(
            theme.accent_prompt if theme is not None else brand.accent_prompt
        )
        chosen = warn_color if plan_next else prompt_color
        prompt_style = f"bold {chosen}" if chosen else "bold"
        msg = FormattedText([("class:prompt", "❯ ")])
        style = Style.from_dict(
            {
                "prompt": prompt_style,
                "bottom-toolbar": "noreverse ansibrightblack bg:default",
            }
        )
        return msg, style
    tags = [name for name, on in (("plan", plan_next), ("ml", multiline)) if on]
    tag_prefix = f"({', '.join(tags)}) " if tags else ""
    return f"{tag_prefix}> ", None


class CompactPromptSession(PromptSession[str]):
    """A `PromptSession` that keeps the bottom toolbar (and its border) right under the input."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        menu_closed = Condition(lambda: self.default_buffer.complete_state is None)
        for window in self.layout.find_all_windows():
            content = getattr(window, "content", None)
            if getattr(content, "buffer", None) is self.default_buffer:
                window.dont_extend_height = menu_closed

    def _get_default_buffer_control_height(self) -> Dimension:
        if (
            self.completer is not None
            and self.reserve_space_for_menu
            and self.default_buffer.complete_state is not None
            and not get_app().is_done
        ):
            return Dimension(min=self.reserve_space_for_menu)
        return Dimension()


class _WorkingLine:
    """The spinner's text, rendered on every refresh: the label plus `extra()` (the draft
    being typed and `[queued]` while a Claude turn runs)."""

    def __init__(self, owner: _WorkingStatus) -> None:
        self._owner = owner

    def __rich__(self) -> Text:
        line = Text.from_markup(f"[dim]{self._owner._label}[/]")
        line.append(self._owner.extra_text(), style="dim")
        return line


class _WorkingStatus:
    """Safely coordinates Rich working spinner around notices, activity rows, and prompts."""

    def __init__(self, renderer: TUIRenderer) -> None:
        self.renderer = renderer
        self._status: Any = None
        self._label = "Thinking..."
        # Text after the label, asked for on each refresh (set by the app).
        self.extra: Callable[[], str] | None = None
        self._enabled = (
            sys.stdin.isatty()
            and sys.stdout.isatty()
            and not renderer._is_plain()
            and bool(renderer.console.is_terminal)
        )

    def extra_text(self) -> str:
        if self.extra is None:
            return ""
        try:
            return self.extra()
        except Exception:
            return ""

    def line_text(self) -> str:
        """The working line as shown (without the spinner)."""
        return Text.from_markup(self._label).plain + self.extra_text()

    def start(self, label: str = "Thinking...") -> None:
        self._label = label
        if not self._enabled or self._status is not None:
            return
        self._status = self.renderer.console.status(
            _WorkingLine(self),
            spinner="dots",
            spinner_style=self.renderer.theme.accent_prompt,
        )
        self._status.start()

    def update(self, label: str) -> None:
        # The spinner re-reads the label on its next refresh (`_WorkingLine`).
        self._label = label

    def stop(self) -> None:
        if self._status is not None:
            with contextlib.suppress(Exception):
                self._status.stop()
            self._status = None

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        was_running = self._status is not None
        if was_running:
            self.stop()
        try:
            yield
        finally:
            if was_running:
                self.start(self._label)


async def _confirm_in_terminal(message: str) -> bool:
    """Yes/no question before the chat loop starts; no terminal means no."""
    if not sys.stdin.isatty():
        return False
    try:
        answer: str = await PromptSession().prompt_async(f"{message} [y/N]: ")
    except (KeyboardInterrupt, EOFError):
        return False
    return answer.strip().lower() in ("y", "yes")


def _guidance_calls(guidance: ConsolidatedGuidance, prices: dict[str, Any]) -> list[dict[str, Any]]:
    """Ledger entries for every supervisor / consolidator call behind `guidance`."""
    calls = [
        invocation_to_call_dict("chat_supervisor", rep.usage, prices)
        for rep in guidance.individual_reports
        if rep.usage is not None
    ]
    if guidance.arbiter_usage is not None:
        calls.append(invocation_to_call_dict("chat_consolidator", guidance.arbiter_usage, prices))
    return calls


def _review_calls(reviewed: ReviewedAnswer, prices: dict[str, Any]) -> list[dict[str, Any]]:
    """Ledger entries for every supervisor / merge call behind a `/supervise` answer."""
    calls = [
        invocation_to_call_dict("chat_supervisor", rep.usage, prices)
        for rep in reviewed.reviewers
        if rep.usage is not None
    ]
    if reviewed.arbiter_usage is not None:
        calls.append(invocation_to_call_dict("chat_consolidator", reviewed.arbiter_usage, prices))
    return calls


REVIEW_PROMPT_PREFIX = "Supervisor review ("


def _split_models(raw: str) -> list[str]:
    return [m.strip() for m in raw.split(",") if m.strip()]


def _validate_session_workspace(meta: SessionMetadata, workspace: Path) -> None:
    """Prevent a resumed transcript from being attached to a different project."""
    stored = Path(meta.cwd).expanduser().resolve()
    current = workspace.expanduser().resolve()
    if stored != current:
        raise ValueError(
            f"Session {meta.session_id} belongs to '{stored}', but the current folder is "
            f"'{current}'. Change to the saved folder and resume again."
        )


_PROTECTED_DIR_NAMES = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".docker",
        ".claude",
        ".gemini",
        ".atlas",
        ".password-store",
        "Keychains",
    }
)


def _added_dir_problem(path: Path, workspace: Path) -> str:
    """Why `path` can't be added with `/add-dir` ("" when it can)."""
    if not path.is_dir():
        return f"{path} is not a folder."
    home = Path.home().resolve()
    if path == Path(path.anchor) or path == home:
        return f"Adding {path} would expose too much; add a project folder instead."
    if any(part in _PROTECTED_DIR_NAMES for part in path.parts):
        return f"{path} holds credentials or app data; Atlas never adds it."
    ws = workspace.resolve()
    if path == ws or ws in path.parents:
        return f"{path} is already inside the project folder."
    if path in ws.parents:
        return f"{path} contains the project folder; start atlas there instead."
    return ""


__all__ = [
    "CompactPromptSession",
    "REVIEW_PROMPT_PREFIX",
    "_HINT_SECONDS",
    "_PALETTE_SENTINEL",
    "_PROTECTED_DIR_NAMES",
    "_WorkingStatus",
    "_added_dir_problem",
    "_confirm_in_terminal",
    "_driver_display",
    "_extractive_history_summary",
    "_guidance_calls",
    "_read_git_branch",
    "_review_calls",
    "_split_models",
    "_validate_session_workspace",
    "build_command_palette_options",
    "build_prompt_spec",
    "format_bottom_toolbar",
]
