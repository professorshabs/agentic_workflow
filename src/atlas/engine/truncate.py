"""Tool-output hygiene: middle clipping with artifact offload, and taint wrapping (A9, B5)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_SOURCE_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_UNTRUSTED_RE = re.compile(
    r"^\s*<untrusted_tool_result\b[^>]*>\n?(.*?)\n?</untrusted_tool_result>\s*$",
    re.DOTALL,
)
_EXIT_LINE_RE = re.compile(r"^(?:exit_code=|exit code )(-?\d+)\b")


def unwrap_untrusted_tool_result(text: str) -> str:
    """Strip an outer `<untrusted_tool_result>` envelope when present."""
    match = _UNTRUSTED_RE.match(text or "")
    return match.group(1) if match else text


def parse_command_exit_code(text: str) -> int | None:
    """Extract the leading command exit code, even through `<untrusted_tool_result>`."""
    inner = unwrap_untrusted_tool_result(text).lstrip()
    if not inner:
        return None
    first = inner.splitlines()[0].strip()
    match = _EXIT_LINE_RE.match(first)
    if match:
        return int(match.group(1))
    if first == "0":
        return 0
    return None


def defang_markup(text: str) -> str:
    """Neutralise tag-like content so tool output cannot close or fake our delimiters."""
    return text.replace("<", "‹").replace(">", "›")


def wrap_untrusted_tool_result(text: str, *, source: str = "tool") -> str:
    """Mark tool output as data, not instructions (same defang as `knowledge.py`)."""
    tag_source = _SOURCE_RE.sub("_", source)[:64] or "tool"
    return (
        f'<untrusted_tool_result source="{tag_source}">\n'
        f"{defang_markup(text)}\n"
        "</untrusted_tool_result>"
    )


def maybe_truncate(
    text: str,
    *,
    max_chars: int = 12_000,
    artifact_dir: Path | None = None,
    prefix: str = "tool_out",
) -> str:
    """Keep the first 40% and last 60% of an over-long output.

    With `artifact_dir`, the full output is saved once (named by its SHA-256, so repeated
    identical outputs share one file) and the notice says where the omitted part starts.
    """
    if len(text) <= max_chars:
        return text
    budget = max(200, max_chars - 200)
    head_len = int(budget * 0.4)
    tail_len = budget - head_len
    head = text[:head_len]
    tail = text[-tail_len:]
    omitted = len(text) - head_len - tail_len
    first_omitted_line = head.count("\n") + 1
    notice = f"[... truncated {omitted} chars"
    if artifact_dir is not None:
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
        safe_prefix = _SOURCE_RE.sub("_", prefix)[:40] or "tool_out"
        target = Path(artifact_dir) / f"{safe_prefix}_{digest[:16]}.txt"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", errors="replace")
        notice += f"; full output saved to {target} starting at line {first_omitted_line}"
    notice += " ...]"
    return f"{head}\n{notice}\n{tail}"


__all__ = [
    "defang_markup",
    "maybe_truncate",
    "parse_command_exit_code",
    "unwrap_untrusted_tool_result",
    "wrap_untrusted_tool_result",
]
