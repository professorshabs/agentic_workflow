"""Summaries for the chat's tool blocks (`● Read app.py (120 lines)`), TUI Tier 1 Pillar 3.

`describe_tool_call` turns one finished tool call into the pieces `TUIRenderer.render_tool_block`
draws: a one-line summary, up to three preview lines, a status, and the full output kept
for `/expand <n>`. `describe_tool_start` gives the live spinner label while the tool runs.
Nothing here changes what the model sees.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any

from atlas.engine.agent_tools import AGENT_TOOL_NAMES
from atlas.engine.truncate import parse_command_exit_code, unwrap_untrusted_tool_result

MAX_DETAIL_CHARS = 20_000
_QUIET_TOOLS = frozenset(AGENT_TOOL_NAMES)  # they draw their own checklist / focus line
_TITLES = {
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
    "lookup_repo_map": "Repo map",
}


@dataclass(frozen=True)
class ToolBlock:
    tool_name: str
    summary: str
    status: str = "ok"  # ok | failed | denied
    preview_lines: tuple[str, ...] = field(default_factory=tuple)
    detail: str | None = None


def _clip(text: str, limit: int = 72) -> str:
    one = " ".join(text.split())
    return one if len(one) <= limit else one[: limit - 1] + "…"


def _arg(args: dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _content_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def describe_tool_start(name: str, args: dict[str, Any]) -> str | None:
    """Spinner label while the tool runs (`Bash pytest -q`), or None for silent tools."""
    if name in _QUIET_TOOLS:
        return None
    title = _TITLES.get(name, name)
    target = _arg(args, "command", "path", "pattern", "query", "note", "question")
    return f"{title} {_clip(target, 48)}".strip()


def describe_tool_call(name: str, args: dict[str, Any], output: str) -> ToolBlock | None:
    """The block for one finished call; None for the plan tools that render themselves."""
    if name in _QUIET_TOOLS:
        return None
    body = unwrap_untrusted_tool_result(output or "")
    status = "ok"
    if body.startswith("Denied"):
        status = "denied"
    elif body.startswith("Error"):
        status = "failed"
    detail = body[:MAX_DETAIL_CHARS] if body.strip() else None
    preview: tuple[str, ...] = ()

    if name == "read_file":
        n = len(body.splitlines())
        summary = f"{_arg(args, 'path')} ({n} lines)" if status == "ok" else _arg(args, "path")
    elif name == "write_file":
        n = len(str(args.get("content") or "").splitlines())
        summary = f"{_arg(args, 'path')} ({n} lines)"
        detail = None
    elif name == "edit_file":
        old = str(args.get("old_text") or "").splitlines()
        new = str(args.get("new_text") or "").splitlines()
        diff = list(difflib.ndiff(old, new))
        plus = sum(1 for d in diff if d.startswith("+ "))
        minus = sum(1 for d in diff if d.startswith("- "))
        summary = f"{_arg(args, 'path')} (+{plus} -{minus})"
        detail = None
    elif name == "grep_search":
        n = len(_content_lines(body)) if status == "ok" else 0
        summary = f'"{_clip(_arg(args, "pattern"), 48)}" ({n} matches)'
        preview = tuple(_clip(ln, 100) for ln in _content_lines(body)[:3])
    elif name in ("list_files", "glob_files"):
        n = len(_content_lines(body)) if status == "ok" else 0
        summary = f"{_arg(args, 'pattern', 'path') or '.'} ({n} entries)"
    elif name == "run_command":
        code = parse_command_exit_code(output or "")
        cmd = _clip(_arg(args, "command"), 60)
        summary = f"{cmd} (exit {code})" if code is not None else cmd
        if code not in (None, 0):
            status = "failed"
        lines = [
            ln for ln in _content_lines(body)
            if not ln.startswith(("exit_code=", "stdout:", "stderr:"))
        ]
        preview = tuple(_clip(ln, 100) for ln in lines[-3:])
    else:
        target = _arg(args, "query", "path", "note", "question", "pattern")
        summary = _clip(target, 60) if target else ""
    if status != "ok" and not preview:
        preview = (_clip(body.splitlines()[0] if body else status, 100),)
    return ToolBlock(
        tool_name=name, summary=summary, status=status, preview_lines=preview, detail=detail
    )


__all__ = ["MAX_DETAIL_CHARS", "ToolBlock", "describe_tool_call", "describe_tool_start"]
