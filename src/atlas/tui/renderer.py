"""Rich inline-scrollback terminal renderer for Atlas interactive mode."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from atlas import __version__

from .branding import (
    BrandIdentity,
    ColorDepth,
    TUITheme,
    detect_color_depth,
    quantize_rich_markup,
    resolve_theme,
)
from .diagrams import CAPTION as DIAGRAM_CAPTION
from .diagrams import CAPTION_ASCII as DIAGRAM_CAPTION_ASCII
from .diagrams import INSTALL_HINT as DIAGRAM_INSTALL_HINT
from .diagrams import draw_mermaid, split_mermaid_blocks, termaid_installed
from .session import SessionMetadata
from .usage import QuotaWindow, format_usage_bar

_TOOL_LABELS: dict[str, str] = {
    "search_brain": "brain search",
    "read_brain_note": "brain note",
    "search_qdrant": "Qdrant search",
    "read_file": "read file",
    "edit_file": "edit file",
    "write_file": "write file",
    "undo_edit": "undo edit",
    "list_files": "list files",
    "glob_files": "find files",
    "grep_search": "grep search",
    "run_command": "run command",
    "consult_supervisors": "supervisors",
    "ask_oracle": "ask oracle",
    "web_search": "web search",
    "ask_cloud": "ask cloud",
    "switch_llm": "switch model",
    "update_steps": "update steps",
    "update_focus": "update focus",
    "task_tracker": "task tracker",
    "lookup_repo_map": "repo map",
}

_FINISH_LABELS: dict[str, str] = {
    "tool_calls": "tool call",
    "repetition_loop": "repetition loop",
    "stop": "stop",
    "length": "length",
}

_TOOL_BLOCK_TITLES: dict[str, str] = {
    "read_file": "Read",
    "edit_file": "Edit",
    "write_file": "Write",
    "undo_edit": "Undo",
    "list_files": "List",
    "glob_files": "Find",
    "grep_search": "Search",
    "run_command": "Bash",
    "search_brain": "Brain",
    "read_brain_note": "Note",
    "search_qdrant": "Qdrant",
    "consult_supervisors": "Supervisors",
    "ask_oracle": "Oracle",
    "web_search": "Web search",
    "ask_cloud": "Ask cloud",
    "switch_llm": "Switch",
}

_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?(?:\s*\|\s*:?-{2,}:?)*\s*\|?\s*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)")


def _shorten_path(path: Path) -> str:
    try:
        home = Path.home()
        resolved = path.expanduser().resolve()
        if resolved == home:
            return "~"
        if resolved.is_relative_to(home):
            return f"~/{resolved.relative_to(home).as_posix()}"
    except Exception:
        pass
    return str(path)


def _split_table_row(line: str) -> list[str]:
    """Split a Markdown table row without treating escaped/code-span pipes as delimiters."""
    stripped = line.strip()
    cells: list[str] = []
    start = 0
    i = 0
    code_ticks = 0

    def has_matching_ticks(at: int, count: int) -> bool:
        cursor = at + count
        while cursor < len(stripped):
            if stripped[cursor] == "\\":
                cursor += 2
                continue
            if stripped[cursor] == "`":
                end = cursor + 1
                while end < len(stripped) and stripped[end] == "`":
                    end += 1
                if end - cursor == count:
                    return True
                cursor = end
                continue
            cursor += 1
        return False

    while i < len(stripped):
        char = stripped[i]
        if char == "\\":
            i += 2
            continue
        if char == "`":
            end = i + 1
            while end < len(stripped) and stripped[end] == "`":
                end += 1
            count = end - i
            if code_ticks:
                if count == code_ticks:
                    code_ticks = 0
            elif has_matching_ticks(i, count):
                code_ticks = count
            i = end
            continue
        if char == "|" and not code_ticks:
            cells.append(stripped[start:i].strip())
            start = i + 1
        i += 1

    cells.append(stripped[start:].strip())
    if stripped.startswith("|") and cells and not cells[0]:
        cells.pop(0)
    if stripped.endswith("|") and cells and not cells[-1]:
        cells.pop()
    return cells


def _adapt_wide_tables(markdown_text: str, width: int) -> str:
    """Convert wide pipe tables (outside fenced code) into wrapped key/value bullets."""
    max_table_width = max(int(width) - 4, 40)
    lines = markdown_text.splitlines()
    out: list[str] = []
    fence_char = ""
    fence_len = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        m = _FENCE_RE.match(line)
        if m:
            marker = m.group(1)
            if not fence_char:
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                fence_char = ""
                fence_len = 0
            out.append(line)
            i += 1
            continue

        if (
            not fence_char
            and "|" in line
            and i + 1 < len(lines)
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            headers = _split_table_row(line)
            j = i + 2
            rows: list[list[str]] = []
            raw_block = [line, lines[i + 1]]
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                raw_block.append(lines[j])
                rows.append(_split_table_row(lines[j]))
                j += 1
            if not rows:
                # Keep the headers from an empty table visible instead of dropping the block.
                out.append("**Table columns:**")
                out.extend(f"- {head}" for head in headers)
                i = j
                continue

            # Preserve malformed/extra cells by giving them explicit fallback column names.
            column_count = max([len(headers), *(len(row) for row in rows)])
            if column_count > len(headers):
                headers.extend(f"Column {idx + 1}" for idx in range(len(headers), column_count))
            rows = [row + [""] * (column_count - len(row)) for row in rows]
            col_widths = [len(h) for h in headers]
            for row in rows:
                for idx, cell in enumerate(row[: len(col_widths)]):
                    col_widths[idx] = max(col_widths[idx], len(cell))
            est_width = sum(col_widths) + 3 * max(1, len(col_widths)) + 4
            if headers and (
                est_width > max_table_width
                or any(len(raw) > max_table_width for raw in raw_block)
            ):
                for r_idx, row in enumerate(rows):
                    if r_idx > 0:
                        out.append("")
                    for c_idx, head in enumerate(headers):
                        val = row[c_idx] if c_idx < len(row) else ""
                        prefix = "- " if c_idx == 0 else "  - "
                        label = f"**{head}:**" if head else "**Column:**"
                        out.append(f"{prefix}{label} {val}".rstrip())
                i = j
                continue

        out.append(line)
        i += 1

    return "\n".join(out)


def _friendly_activity_label(raw_label: str, kind: str) -> str:
    if kind == "final" or raw_label == "final summary":
        return "final response"
    if not raw_label:
        return "turn"
    parts = []
    for item in raw_label.split(","):
        token = item.strip()
        if "(" in token and token.endswith(")"):
            name, _, rest = token.partition("(")
            mapped = _TOOL_LABELS.get(name.strip(), name.strip())
            parts.append(f"{mapped} ({rest}")
        else:
            parts.append(_TOOL_LABELS.get(token, token))
    return ", ".join(parts)


def _friendly_finish_reason(reason: str) -> str:
    norm = (reason or "stop").strip()
    return _FINISH_LABELS.get(norm, norm)


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _strip_diff_path(raw_path: str) -> str:
    header = raw_path.strip().split("\t", 1)[0]
    if header.startswith(("a/", "b/")):
        return header[2:]
    return header


def summarize_unified_diff(diff_text: str) -> list[tuple[str, int, int]]:
    """Return `[(path, additions, deletions), ...]` parsed from a unified diff."""
    stats: list[tuple[str, int, int]] = []
    cur_path: str | None = None
    prev_minus_path: str | None = None
    adds = 0
    dels = 0
    rem_old = 0
    rem_new = 0

    def _flush() -> None:
        if cur_path is not None:
            stats.append((cur_path, adds, dels))

    for raw in diff_text.splitlines():
        if rem_old > 0 or rem_new > 0:
            if raw.startswith("\\"):
                continue
            if raw.startswith("+"):
                adds += 1
                rem_new = max(0, rem_new - 1)
            elif raw.startswith("-"):
                dels += 1
                rem_old = max(0, rem_old - 1)
            else:
                rem_old = max(0, rem_old - 1)
                rem_new = max(0, rem_new - 1)
            continue

        m = _HUNK_HEADER_RE.match(raw)
        if m:
            rem_old = int(m.group(2)) if m.group(2) is not None else 1
            rem_new = int(m.group(4)) if m.group(4) is not None else 1
            continue
        if raw.startswith("--- "):
            minus_path = _strip_diff_path(raw[4:])
            prev_minus_path = None if minus_path == "/dev/null" else minus_path
            continue
        if raw.startswith("+++ "):
            _flush()
            header = _strip_diff_path(raw[4:])
            if header == "/dev/null" and prev_minus_path:
                cur_path = prev_minus_path
            else:
                cur_path = header
            prev_minus_path = None
            adds = 0
            dels = 0
            continue
        if cur_path is not None:
            if raw.startswith("+"):
                adds += 1
            elif raw.startswith("-"):
                dels += 1
    _flush()
    return stats


class TUIRenderer:
    """Inline scrollback UI renderer for Lungisi (Atlas) interactive mode."""

    def __init__(self, brand: BrandIdentity, console: Console | None = None) -> None:
        self.brand = brand
        self.console = console or Console()
        self.expandable_details: list[tuple[str, str]] = []
        self._activity_shown_in_turn = False
        # ```mermaid fences drawn as text diagrams (`chat.render_diagrams`,
        # docs/MERMAID_DIAGRAMS_DESIGN.md).
        self.render_diagrams = True
        self._diagram_install_hint_shown = False
        self.color_depth: ColorDepth = "none"
        self.theme_name = "lungisi-dark"
        self.theme: TUITheme = resolve_theme("lungisi-dark", brand, color_depth="none")
        self._pushed_theme = False
        self.apply_theme("lungisi-dark")

    def _effective_color_depth(self) -> ColorDepth:
        if self._is_plain():
            return "none"
        detected = detect_color_depth()
        if detected == "none":
            return "none"
        order: dict[ColorDepth, int] = {"none": 0, "16": 1, "256": 2, "truecolor": 3}
        console_sys = getattr(self.console, "color_system", None)
        sys_map: dict[str, ColorDepth] = {
            "standard": "16",
            "256": "256",
            "truecolor": "truecolor",
        }
        if isinstance(console_sys, str) and console_sys in sys_map:
            cap = sys_map[console_sys]
            if order[cap] < order[detected]:
                return cap
        return detected

    def apply_theme(self, name: str) -> TUITheme:
        """Apply a built-in theme (`lungisi-dark`, `lungisi-light`, `terminal`, `auto`)."""
        self.color_depth = self._effective_color_depth()
        resolved = resolve_theme(name, self.brand, color_depth=self.color_depth)
        self.theme_name = resolved.name
        self.theme = resolved
        if self._pushed_theme:
            self.console.pop_theme()
            self._pushed_theme = False
        if not self._is_plain():
            self.console.push_theme(
                Theme(
                    {
                        "markdown.h1": f"bold {resolved.accent_primary}",
                        "markdown.h2": f"bold {resolved.accent_secondary}",
                        "markdown.h3": f"bold {resolved.accent_supervisor}",
                        "markdown.h4": resolved.heading_h4,
                        "markdown.strong": "bold",
                        "markdown.code": f"bold {resolved.accent_secondary}",
                        "markdown.item.bullet": resolved.accent_primary,
                        "markdown.item.number": f"bold {resolved.accent_primary}",
                        "markdown.link": resolved.accent_prompt,
                        "markdown.link_url": f"dim {resolved.accent_prompt}",
                        "markdown.block_quote": "dim italic",
                    }
                )
            )
            self._pushed_theme = True
        return resolved

    @property
    def is_plain(self) -> bool:
        """True when ANSI styling is disabled (NO_COLOR, dumb terminal, or non-TTY)."""
        return self._is_plain()

    def _is_plain(self) -> bool:
        if os.environ.get("NO_COLOR") is not None:
            return True
        if (os.environ.get("TERM") or "").lower() == "dumb":
            return True
        return bool(self.console.no_color or not self.console.is_terminal)

    def _use_unicode(self) -> bool:
        if self._is_plain():
            return False
        enc = (
            getattr(self.console.file, "encoding", None)
            or getattr(sys.stdout, "encoding", None)
            or "utf-8"
        ).lower()
        return "utf" in enc

    def _rule(self) -> Rule:
        ch = "─" if self._use_unicode() else "-"
        return Rule(characters=ch, style="dim" if not self._is_plain() else "none")

    def begin_turn(self) -> None:
        """Reset per-turn activity header tracking before executing a model turn."""
        self._activity_shown_in_turn = False

    def render_banner(
        self,
        *,
        driver_label: str,
        config_path: str,
        cwd: Path,
        permissions: str,
        supervisors_label: str,
        session_id: str,
        history_enabled: bool = True,
        total_tokens: int = 0,
        api_cost_usd: float | None = None,
    ) -> None:
        plain = self._is_plain()
        unicode_ok = self._use_unicode()
        dot = " · " if unicode_ok else " | "
        short_cwd = _shorten_path(cwd)
        width = max(int(self.console.width or 80), 40)

        self.console.print()
        head_line = Text()
        head_line.append(
            self.brand.product_name,
            style="none" if plain else f"bold {self.theme.accent_primary}",
        )
        head_line.append(f" v{__version__}", style="none" if plain else "dim")

        meta_parts = [f"Permission: {permissions}", f"Supervisors: {supervisors_label}"]
        if total_tokens > 0:
            meta_parts.append(f"{total_tokens:,} session tokens")
        if api_cost_usd is not None and total_tokens > 0:
            approx = "≈" if unicode_ok else "~"
            meta_parts.append(f"API estimate {approx} ${api_cost_usd:.3f}")
        meta_line = Text(dot.join(meta_parts), style="none" if plain else "dim")
        cwd_line = Text(short_cwd, style="none" if plain else "dim")
        resume_line = Text(
            f"{config_path}{dot}Resume: {self.brand.cli_command} --resume {session_id} (-c)"
            if history_enabled
            else f"{config_path}{dot}History: off (ephemeral session)",
            style="none" if plain else "dim",
        )
        info_lines = [
            head_line,
            Text(driver_label, style="none" if plain else ""),
            meta_line,
            cwd_line,
            resume_line,
        ]

        if width >= 56:
            use_rich_logo = not plain and unicode_ok
            logo_rows = self.brand.logo_rows(unicode_color=use_rich_logo)
            grid = Table.grid(padding=(0, 2), expand=False)
            grid.add_column(no_wrap=True)
            grid.add_column(overflow="fold")
            count = max(len(logo_rows), len(info_lines))
            for idx in range(count):
                left = (
                    Text.from_markup(quantize_rich_markup(logo_rows[idx], self.color_depth))
                    if use_rich_logo and idx < len(logo_rows)
                    else Text(
                        logo_rows[idx] if idx < len(logo_rows) else "",
                        style="none" if plain else self.theme.accent_secondary,
                    )
                )
                right = info_lines[idx] if idx < len(info_lines) else Text("")
                grid.add_row(left, right)
            self.console.print(grid)
        else:
            for item in info_lines:
                self.console.print(item, overflow="fold")
        # No closing rule: the input line's top border follows (it used to print twice).

    def render_resume_hint(self, session_id: str) -> None:
        cmd = self.brand.cli_command
        plain = self._is_plain()
        self.console.print()
        self.console.print(
            Text(
                f"Resume with -c or: {cmd} --resume {session_id}",
                style="none" if plain else "dim",
            )
        )

    def render_bootstrap_line(self, message: str) -> None:
        style = "none" if self._is_plain() else "dim"
        self.console.print(Text(message, style=style), overflow="fold")

    def render_notice(self, message: str, *, style: str = "yellow") -> None:
        plain = self._is_plain()
        bullet = "*" if not self._use_unicode() else "●"
        out = Text()
        out.append(f"{bullet} ", style="none" if plain else style)
        out.append(message)
        self.console.print(out, overflow="fold")

    def render_error(self, message: str) -> None:
        plain = self._is_plain()
        mark = "FAIL" if plain or not self._use_unicode() else "✗"
        out = Text()
        out.append(f"{mark} ", style="none" if plain else "bold red")
        out.append(message)
        self.console.print(out, overflow="fold")

    def render_user_prompt(self, text: str) -> None:
        """Echo a sent message the way the input line looks: `❯ text` between borders."""
        plain = self._is_plain()
        marker = "❯ " if self._use_unicode() else "> "
        self.console.print()
        self.render_prompt_divider()
        line = Text()
        line.append(marker, style="none" if plain else f"bold {self.theme.accent_prompt}")
        line.append(text)
        self.console.print(line, overflow="fold")
        self.render_prompt_divider()

    def render_shell_result(
        self, command: str, output: str, *, exit_code: int | None = None
    ) -> None:
        """Render direct `!command` output in compact tree style matching `agy`."""
        plain = self._is_plain()
        uni = self._use_unicode()
        ok = exit_code in (None, 0)
        bullet = "*" if plain or not uni else "●"
        branch = "`-" if plain or not uni else "└"

        header = Text()
        header.append(f"{bullet} ", style="none" if plain else ("green" if ok else "red"))
        header.append(f"! {command}", style="none" if plain else "bold")
        if not ok:
            header.append(f"  [exit {exit_code}]", style="none" if plain else "red")
        self.console.print()
        self.console.print(header, overflow="fold")

        lines = output.splitlines()
        if not lines:
            self.console.print(
                Text(f"  {branch} (no output)", style="none" if plain else "dim"),
                overflow="fold",
            )
            return

        max_preview = 25
        shown = lines[:max_preview]
        for idx, row_txt in enumerate(shown):
            prefix = f"  {branch} " if idx == 0 else "    "
            row = Text()
            row.append(prefix, style="none" if plain else "dim")
            row.append(row_txt)
            self.console.print(row, overflow="fold")
        if len(lines) > max_preview:
            self.expandable_details.append((f"! {command}", output))
            rem = len(lines) - max_preview
            self.console.print(
                Text(
                    f"    ... ({rem} more line(s), ctrl+o to expand)",
                    style="none" if plain else "dim",
                ),
                overflow="fold",
            )

    def render_prompt_divider(self) -> None:
        """Render a subtle horizontal divider above an interactive composer."""
        if self._is_plain():
            return
        self.console.print(self._rule())

    def render_shortcuts(self) -> None:
        """Render a concise keyboard & prefix shortcuts reference for `?`."""
        plain = self._is_plain()
        rows = (
            ("!<command>", "Run a shell command directly in the workspace (e.g. !ls)"),
            ("Ctrl+B", "Background the running !command and inspect via /jobs"),
            ("Shift+Tab", "Cycle mode (ask -> plan (next) -> auto-edit -> read-only)"),
            ("Ctrl+P", "Open the command palette"),
            ("Ctrl+S / Alt+S", "Stash current draft or pop the stashed draft"),
            ("Esc Esc", "Clear+stash draft (non-empty) or /rewind picker (empty)"),
            ("Ctrl+G · /edit-prompt", "Edit draft prompt in $VISUAL / $EDITOR / vi"),
            ("/ml · Alt+Enter", "Toggle multiline mode or insert a newline"),
            ("/plan [topic]", "PLAN.md -> supervisor review -> build with a picked model"),
            ("/goal [--scope] ...", "Work iteratively until checks & ScopeCritic pass"),
            ("/rewind [n|id] [--files]", "Step conversation back (--files restores files too)"),
            ("/trust [on|off]", "Let Claude Code and agy work in this folder itself"),
            ("/effort [low|medium|high|xhigh|max]", "Chat model effort (default medium)"),
            ("/sandbox [diff|apply|discard]", "A /plan build waiting in its sandbox"),
            ("/model · /theme", "Switch chat driver or terminal color theme"),
            ("/copy · /export", "Copy latest reply to clipboard or export transcript"),
            ("/diff · /context", "Inspect uncommitted changes or token budget"),
            ("/stream [on|off]", "Toggle progressive Markdown streaming"),
            ("Ctrl+O · /expand [n]", "Expand latest or indexed supervisor/tool detail panel"),
            ("Esc / Ctrl+C", "Cancel the active turn"),
        )
        self.console.print()
        self.console.print(
            Text("Shortcuts", style="none" if plain else f"bold {self.theme.accent_primary}")
        )
        key_style = "none" if plain else f"bold {self.theme.accent_secondary}"
        for key, desc in rows:
            line = Text("  ")
            line.append(f"{key:<24}", style=key_style)
            line.append(desc, style="none" if plain else "dim")
            self.console.print(line, overflow="fold")

    def render_activity_row(self, activity: Any) -> None:
        plain = self._is_plain()
        dot = " · " if self._use_unicode() else " | "
        if not self._activity_shown_in_turn:
            self.console.print()
            self.console.print(Text("ACTIVITY", style="none" if plain else "dim bold"))
            self._activity_shown_in_turn = True

        ts = str(getattr(activity, "timestamp", "") or "--:--:--")
        raw_label = str(getattr(activity, "label", "") or "")
        kind = str(getattr(activity, "kind", "turn") or "turn")
        turn_number = getattr(activity, "turn", None)
        turn_prefix = f"#{int(turn_number)} " if turn_number is not None else ""
        label = f"{turn_prefix}{_friendly_activity_label(raw_label, kind)}"
        p_tok = getattr(activity, "prompt_tokens", None)
        c_tok = getattr(activity, "completion_tokens", None)
        finish = _friendly_finish_reason(str(getattr(activity, "finish_reason", "stop") or "stop"))

        tok_parts: list[str] = []
        if p_tok is not None and c_tok is not None:
            tok_parts.append(f"{int(p_tok):,} in{dot}{int(c_tok):,} out")
        elif p_tok is not None:
            tok_parts.append(f"{int(p_tok):,} in")
        tok_parts.append(finish)
        metrics_str = dot.join(tok_parts)

        width = max(int(self.console.width or 80), 40)
        style_muted = "none" if plain else "dim"
        style_label = "none" if plain else self.theme.accent_prompt

        if width >= 72 and len(label) <= 22:
            row = Text()
            row.append(f"  {ts}  ", style=style_muted)
            row.append(f"{label:<22}  ", style=style_label)
            row.append(metrics_str, style=style_muted)
            if len(row.plain) <= width:
                self.console.print(row, overflow="fold")
                self._render_tree_preview(getattr(activity, "preview_lines", ()) or ())
                return

        first = Text()
        first.append(f"  {ts}  ", style=style_muted)
        first.append(label, style=style_label)
        self.console.print(first, overflow="fold")
        self.console.print(Text(f"    {metrics_str}", style=style_muted), overflow="fold")
        self._render_tree_preview(getattr(activity, "preview_lines", ()) or ())

    def _render_tree_preview(
        self,
        preview_lines: Sequence[str],
        *,
        max_lines: int = 3,
        mask_fn: Callable[[str], str] | None = None,
    ) -> None:
        lines = [line for line in preview_lines if line is not None]
        if not lines:
            return
        plain = self._is_plain()
        uni = self._use_unicode()
        branch = "`-" if plain or not uni else "└"
        style_muted = "none" if plain else "dim"
        for idx, raw_line in enumerate(lines[:max_lines]):
            txt = mask_fn(str(raw_line)) if mask_fn is not None else str(raw_line)
            prefix = f"  {branch} " if idx == 0 else "    "
            row = Text()
            row.append(prefix, style=style_muted)
            row.append(txt)
            self.console.print(row, overflow="fold")

    def render_tool_block(
        self,
        tool_name: str,
        summary: str,
        *,
        preview_lines: Sequence[str] = (),
        status: str = "ok",
        elapsed_ms: float | None = None,
        detail: str | None = None,
        mask_fn: Callable[[str], str] | None = None,
    ) -> int | None:
        """Render structured tool block with optional tree preview and expandable detail."""
        plain = self._is_plain()
        uni = self._use_unicode()
        bullet = "*" if plain or not uni else "●"
        title = _TOOL_BLOCK_TITLES.get(tool_name, _TOOL_LABELS.get(tool_name, tool_name))
        safe_summary = mask_fn(summary) if mask_fn is not None else summary

        detail_idx: int | None = None
        if detail:
            safe_detail = mask_fn(detail) if mask_fn is not None else detail
            self.expandable_details.append((f"{title}: {safe_summary}", safe_detail))
            detail_idx = len(self.expandable_details)

        ok = status in ("ok", "passed", "success")
        dot_style = "none" if plain else (self.theme.accent_primary if ok else "red")
        header = Text()
        header.append(f"{bullet} ", style=dot_style)
        header.append(f"{title} ", style="none" if plain else "bold")
        header.append(safe_summary)
        meta_parts: list[str] = []
        if elapsed_ms is not None:
            meta_parts.append(f"{elapsed_ms:.0f}ms")
        if detail_idx is not None:
            meta_parts.append(f"#{detail_idx}")
        if meta_parts:
            header.append(f" ({' · '.join(meta_parts)})", style="none" if plain else "dim")
        self.console.print(header, overflow="fold")
        self._render_tree_preview(preview_lines, mask_fn=mask_fn)
        return detail_idx

    def theme_accent_primary(self) -> str:
        return self.theme.accent_primary

    def render_assistant_response(self, text: str, *, label: str = "ATLAS") -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        plain = self._is_plain()
        self.console.print()
        self.console.print(
            Text(label, style="none" if plain else f"bold {self.theme.accent_primary}")
        )
        self.render_markdown(cleaned)

    def build_markdown_renderable(self, text: str, *, draw_diagrams: bool = True) -> RenderableType:
        """Rich renderable for a reply's Markdown, with ```mermaid fences drawn as diagrams.

        `draw_diagrams=False` keeps them as code: the live streaming preview passes it, because
        it closes a still-open fence itself and its diagram is only half written.
        """
        width = max(int(self.console.width or 80), 40)
        adapted = _adapt_wide_tables(text.strip(), width)
        theme = "none" if self._is_plain() else self.theme.code_theme
        if not draw_diagrams or not self._draws_diagrams():
            return Markdown(adapted, code_theme=theme)
        parts = split_mermaid_blocks(adapted)
        if not any(part.is_mermaid for part in parts):
            return Markdown(adapted, code_theme=theme)
        renderables: list[RenderableType] = []
        for part in parts:
            if not part.is_mermaid:
                renderables.append(Markdown(part.text, code_theme=theme))
                continue
            drawing = self._draw_diagram(part.text, width)
            caption_style = "none" if self._is_plain() else "dim"
            if drawing is None:
                renderables.append(Markdown(part.raw, code_theme=theme))
                if not self._diagram_install_hint_shown and not termaid_installed():
                    self._diagram_install_hint_shown = True  # once per session
                    renderables.append(Text(DIAGRAM_INSTALL_HINT, style=caption_style))
                continue
            caption = DIAGRAM_CAPTION if self._use_unicode() else DIAGRAM_CAPTION_ASCII
            renderables.extend([Text(""), drawing, Text(caption, style=caption_style)])
            renderables.append(Text(""))
        return Group(*renderables)

    def _draws_diagrams(self) -> bool:
        """Draw Mermaid only for a terminal: piped and headless output keep the source."""
        return self.render_diagrams and bool(self.console.is_terminal)

    def _draw_diagram(self, source: str, width: int) -> Text | None:
        plain = self._is_plain()
        # termaid's colours suit dark backgrounds; light themes get the terminal's text colour.
        color = not plain and self.theme.code_theme != "ansi_light"
        return draw_mermaid(
            source, width=width - 2, use_ascii=not self._use_unicode(), color=color
        )

    def render_markdown(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self.console.print(self.build_markdown_renderable(cleaned))

    def render_diff(
        self,
        diff_text: str,
        *,
        title: str = "Proposed changes",
        max_inline_lines: int = 80,
    ) -> None:
        if not diff_text.strip():
            style = "none" if self._is_plain() else "dim"
            self.console.print(Text(f"(no file changes for {title})", style=style))
            return
        plain = self._is_plain()
        stats = summarize_unified_diff(diff_text)
        if stats:
            total_add = sum(a for _, a, _ in stats)
            total_del = sum(d for _, _, d in stats)
            noun = "file" if len(stats) == 1 else "files"
            summary = Text()
            summary.append(f"{len(stats)} {noun} · ", style="none" if plain else "bold")
            summary.append(f"+{total_add}", style="none" if plain else "green")
            summary.append(" / ", style="none" if plain else "dim")
            summary.append(f"-{total_del}", style="none" if plain else "red")
            if len(stats) <= 8:
                files_str = ", ".join(f"{p} (+{a} -{d})" for p, a, d in stats)
                summary.append(f"  ({files_str})", style="none" if plain else "dim")
            self.console.print(summary, overflow="fold")

        lines = diff_text.splitlines()
        truncated = len(lines) > max_inline_lines
        shown_text = "\n".join(lines[:max_inline_lines]) if truncated else diff_text
        syntax = Syntax(
            shown_text,
            "diff",
            theme="none" if plain else self.theme.code_theme,
            word_wrap=False,
        )
        self.console.print(
            Panel(
                syntax,
                title=title,
                border_style="none" if plain else self.theme.accent_primary,
                padding=(0, 1),
            )
        )
        if truncated:
            self.record_expandable(
                title,
                diff_text,
                summary_line=f"Full diff for {title} ({len(lines)} lines)",
            )

    def record_expandable(self, title: str, detail: str, *, summary_line: str) -> None:
        self.expandable_details.append((title, detail))
        plain = self._is_plain()
        bullet = "*" if not self._use_unicode() else "●"
        out = Text()
        out.append(f"{bullet} ", style="none" if plain else self.theme.accent_secondary)
        out.append(f"{summary_line} ")
        out.append("(ctrl+o to expand)", style="none" if plain else "dim")
        self.console.print(out, overflow="fold")

    def list_expandable(self) -> list[tuple[int, str]]:
        """Return 1-based `(index, title)` pairs for recorded expandable details."""
        return [(idx, title) for idx, (title, _detail) in enumerate(self.expandable_details, 1)]

    def show_expanded(self, index: int | None = None) -> None:
        """Print stored expandable detail `#index` (1-based), defaulting to latest."""
        if not self.expandable_details:
            style = "none" if self._is_plain() else "dim"
            self.console.print(Text("Nothing to expand yet.", style=style))
            return
        if index is None:
            pos = len(self.expandable_details) - 1
        elif 1 <= index <= len(self.expandable_details):
            pos = index - 1
        else:
            self.render_error(
                f"Expand index #{index} out of range (valid: 1..{len(self.expandable_details)})."
            )
            return
        title, detail = self.expandable_details[pos]
        self.console.print(
            Panel(
                Text(detail.strip() or "(empty)"),
                title=f"#{pos + 1} · {title}",
                border_style="none" if self._is_plain() else self.theme.accent_supervisor,
            )
        )

    def show_last_expanded(self) -> None:
        self.show_expanded(None)

    def render_session_recap(self, meta: SessionMetadata, entries: list[dict[str, Any]]) -> None:
        style = "none" if self._is_plain() else "dim"
        self.console.print(
            Text(
                f"Restored session {meta.session_id} ({meta.turn_count} earlier turn(s))",
                style=style,
            )
        )
        turns = [e for e in entries if e.get("kind") in ("user", "assistant")][-6:]
        for item in turns:
            role = "You" if item.get("kind") == "user" else meta.driver
            raw_txt = str(item.get("text") or "").strip()
            snippet = raw_txt.splitlines()[0][:110] if raw_txt else ""
            if snippet:
                self.console.print(Text(f"  {role}: {snippet}", style=style), overflow="fold")

    def render_status_bar(
        self,
        meta: SessionMetadata,
        *,
        local_provider: str | None = None,
        effort: str | None = None,
        elapsed_seconds: float | None = None,
        turn_tokens: int | None = None,
        turn_cost: float | None = None,
    ) -> None:
        """After a reply. `turn_tokens` / `turn_cost`: what this message used (every model
        call it made: chat model, tools that ask a model, supervisors), shown before the
        session totals."""
        plain = self._is_plain()
        unicode_ok = self._use_unicode()
        dot = " · " if unicode_ok else " | "
        sep = "  │  " if unicode_ok else "  |  "
        approx = "≈" if unicode_ok else "~"

        if meta.driver == "gemma":
            drv = f"Gemma 4{dot}{local_provider}" if local_provider else "Gemma 4"
        else:
            from .effort import bar_model_label

            drv = bar_model_label(meta.driver)
        if effort:
            drv = f"{drv}{dot}{effort}"

        parts = [drv, f"Permission: {meta.permissions}"]
        if turn_tokens is not None:
            this_turn = f"this turn {turn_tokens:,} tokens"
            if turn_cost is not None:
                this_turn += f" {approx} ${turn_cost:.4f}"
            parts += [this_turn, f"session {meta.total_tokens:,} tokens"]
        else:
            parts.append(f"{meta.total_tokens:,} tokens")
        if meta.cost_usd is not None and (meta.cost_usd > 0 or meta.driver != "gemma"):
            parts.append(f"billed ${meta.cost_usd:.4f}")
        if meta.api_cost_usd is not None:
            parts.append(f"API estimate {approx} ${meta.api_cost_usd:.3f}")
        elif meta.driver == "gemma":
            parts.append(f"API estimate {approx} $0.000")
        if elapsed_seconds is not None:
            from .effort import format_duration

            parts.append(f"took {format_duration(elapsed_seconds)}")

        self.console.print()
        self.console.print(self._rule())
        width = max(int(self.console.width or 80), 40)
        style = "none" if plain else "dim"
        full_line = sep.join(parts)
        if len(full_line) <= width:
            self.console.print(Text(full_line, style=style), overflow="fold")
            return

        # Wrap onto compact lines on narrow terminals so nothing clips horizontally.
        current = ""
        for part in parts:
            candidate = part if not current else f"{current}{sep}{part}"
            if len(candidate) <= width:
                current = candidate
            else:
                if current:
                    self.console.print(Text(current, style=style), overflow="fold")
                current = part
        if current:
            self.console.print(Text(current, style=style), overflow="fold")

    def render_command_usage(self, command: str, tokens: int, cost: float | None) -> None:
        """One dim line after a slash command that called a model: what it used."""
        approx = "≈" if self._use_unicode() else "~"
        line = f"{command} used {tokens:,} tokens"
        if cost is not None:
            line += f" ({approx} ${cost:.4f})"
        self.console.print(Text(line, style="none" if self._is_plain() else "dim"))

    def render_tokens(self, meta: SessionMetadata) -> None:
        table = Table(title=f"Session Usage ({meta.session_id[:8]})", show_header=False)
        table.add_column("Metric", style="none" if self._is_plain() else "bold")
        table.add_column("Value", justify="right")
        table.add_row("Driver", meta.driver)
        table.add_row("Calls", str(meta.total_calls))
        table.add_row("Prompt tokens", f"{meta.prompt_tokens:,}")
        if meta.prompt_tokens > 0 and meta.cached_tokens > 0:
            hit_pct = min(100.0, (meta.cached_tokens / meta.prompt_tokens) * 100.0)
            table.add_row("Cache hit", f"{hit_pct:.1f}% ({meta.cached_tokens:,} cached)")
        table.add_row("Completion tokens", f"{meta.completion_tokens:,}")
        table.add_row("Total tokens", f"{meta.total_tokens:,}")
        table.add_row("Billed USD", f"${meta.cost_usd:.6f}" if meta.cost_usd is not None else "n/a")
        approx = "≈" if self._use_unicode() else "~"
        table.add_row(
            "API-equivalent est.",
            f"{approx} ${meta.api_cost_usd:.4f}" if meta.api_cost_usd is not None else "n/a",
        )
        if meta.linked_runs:
            table.add_row("Linked builds", ", ".join(meta.linked_runs))
        self.console.print(table)

    def render_usage(
        self,
        meta: SessionMetadata,
        *,
        windows: Sequence[QuotaWindow] = (),
    ) -> None:
        """Render session token usage, cache-hit %, and provider quota progress bars."""
        self.render_tokens(meta)
        plain = self._is_plain()
        uni = self._use_unicode()
        if not windows:
            self.console.print(
                Text(
                    "(No provider quota windows recorded yet; limits appear when reported "
                    "by Claude or `agy usage --json`.)",
                    style="none" if plain else "dim",
                )
            )
            return
        self.console.print(
            Text(
                "Provider Quota Windows",
                style="none" if plain else f"bold {self.theme.accent_primary}",
            )
        )
        for win in windows:
            bar = format_usage_bar(win.pct, width=18, unicode=uni)
            color = "red" if win.pct >= 90.0 else ("yellow" if win.pct >= 70.0 else "green")
            row = Text("  ")
            row.append(f"{win.provider}:{win.label:<16} ", style="none" if plain else "bold")
            row.append(bar, style="none" if plain else color)
            if win.resets_at:
                row.append(f"  resets {win.resets_at}", style="none" if plain else "dim")
            elif win.detail:
                row.append(f"  ({win.detail})", style="none" if plain else "dim")
            self.console.print(row, overflow="fold")

    def render_harness_event_row(self, event: dict[str, Any]) -> None:
        """Render a compact streamed tool/subagent row during an external harness turn."""
        plain = self._is_plain()
        uni = self._use_unicode()
        bullet = "*" if plain or not uni else "●"
        etype = str(event.get("type") or "")
        name = str(event.get("tool_name") or ("Subagent" if etype == "subagent" else "tool"))
        summary = str(event.get("summary") or "").strip()
        row = Text()
        bullet_style = (
            "none"
            if plain
            else (self.theme.accent_supervisor if etype == "subagent" else "cyan")
        )
        row.append(f"{bullet} ", style=bullet_style)
        row.append(name, style="none" if plain else "bold")
        if summary:
            row.append(f" {summary}", style="none" if plain else "dim")
        self.console.print(row, overflow="fold")

    # -- Wave 4: live plan, focus and context breakdown -----------------------------------

    def render_steps(self, steps: list[dict[str, Any]]) -> None:
        """The model's live checklist (`update_steps`)."""
        plain = self._is_plain()
        uni = self._use_unicode()
        marks = (
            {"done": "✓", "in_progress": "▸", "failed": "✗", "skipped": "–", "pending": "○"}
            if uni
            else {"done": "x", "in_progress": ">", "failed": "!", "skipped": "-", "pending": " "}
        )
        styles = {"done": "green", "in_progress": f"bold {self.theme.accent_prompt}",
                  "failed": "red", "skipped": "dim", "pending": "dim"}
        done = sum(1 for s in steps if s.get("status") == "done")
        self.console.print(
            Text(f"STEPS {done}/{len(steps)}", style="none" if plain else "dim bold")
        )
        for step in steps:
            status = str(step.get("status") or "pending")
            mark = marks.get(status, marks["pending"])
            row = Text()
            row.append(f"  {mark if uni else f'[{mark}]'} ",
                       style="none" if plain else styles.get(status, "dim"))
            row.append(str(step.get("title") or ""),
                       style="none" if plain or status != "skipped" else "dim")
            self.console.print(row, overflow="fold")

    def render_focus(self, focus: str) -> None:
        """One-line "what the model is doing now" (`update_focus`)."""
        if not focus.strip():
            return
        plain = self._is_plain()
        arrow = "→" if self._use_unicode() else "->"
        row = Text()
        row.append(f"  {arrow} ", style="none" if plain else self.theme.accent_prompt)
        row.append(focus.strip(), style="none" if plain else "italic")
        self.console.print(row, overflow="fold")

    def render_context_breakdown(self, rows: list[tuple[str, int]], window: int) -> None:
        """`/context`: estimated tokens per part of the prompt against the window."""
        total = sum(n for _, n in rows)
        table = Table(title=f"Context ({total:,} of {window:,} tokens)", show_header=True)
        table.add_column("Part", style="none" if self._is_plain() else "bold")
        table.add_column("Tokens", justify="right")
        table.add_column("Share", justify="right")
        for label, count in rows:
            share = f"{(count / window * 100):.1f}%" if window else "-"
            table.add_row(label, f"{count:,}", share)
        free = max(0, window - total)
        table.add_row("Free", f"{free:,}", f"{(free / window * 100):.1f}%" if window else "-")
        self.console.print(table)
