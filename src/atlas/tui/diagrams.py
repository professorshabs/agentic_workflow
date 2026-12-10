"""Mermaid fences drawn as text diagrams (termaid), for chat replies.

See docs/MERMAID_DIAGRAMS_DESIGN.md. `split_mermaid_blocks` finds closed ```` ```mermaid ````
fences in a reply; `draw_mermaid` turns one into a Rich `Text` drawing, or returns None so
the caller keeps the original code block.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rich.text import Text

# CommonMark fences: up to three spaces of indent, then 3+ backticks or tildes.
_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")

# Spacing tried in order (gap between nodes, padding inside boxes), then label widths.
_SPACING_STEPS: tuple[tuple[int, int], ...] = ((4, 4), (2, 4), (1, 4), (1, 2), (1, 0))
_LABEL_WIDTHS: tuple[int, ...] = (16, 12, 8)

CAPTION = "mermaid diagram · /copy has the source"
CAPTION_ASCII = "mermaid diagram | /copy has the source"
INSTALL_HINT = (
    "mermaid diagrams need termaid: run `pip install -e .` in the Atlas folder, then restart Atlas"
)

# termaid sometimes leaves a long vertical line between subgraphs (216 identical rows for one
# reply); identical rows next to each other can be dropped without breaking any line.
_MAX_SAME_ROWS = 3

# A flowchart node whose id or label still holds Mermaid syntax was parsed from broken
# source (a missing bracket, `—>` written for `-->`): termaid would draw boxes like
# `One] —— B[Two`.
_BROKEN_ID_RE = re.compile(r"[\s\[\](){}<>|\"\u2013\u2014]")
_CLOSERS = {"]": "[", ")": "(", "}": "{"}


@dataclass(frozen=True)
class MarkdownPart:
    """A run of Markdown, or one closed Mermaid fence.

    For a diagram, `text` is the Mermaid source (fence lines removed) and `raw` is the fenced
    block as written, kept for showing it unchanged when it can't be drawn.
    """

    text: str
    is_mermaid: bool = False
    raw: str = ""


def _fence_open(line: str) -> tuple[str, int, str] | None:
    """`(char, length, info)` when `line` opens a fence."""
    m = _FENCE_RE.match(line)
    if not m:
        return None
    marker, info = m.group(2), m.group(3)
    if marker[0] == "`" and "`" in info:
        return None  # ```inline``` code on one line, not a fence
    return marker[0], len(marker), info.strip()


def _fence_closes(line: str, char: str, length: int) -> bool:
    """A closing fence repeats the opening character at least as often, with no info string."""
    m = _FENCE_RE.match(line)
    if not m:
        return False
    marker, rest = m.group(2), m.group(3)
    return marker[0] == char and len(marker) >= length and not rest.strip()


def _is_mermaid_info(info: str) -> bool:
    words = info.split()
    return bool(words) and words[0].lower() == "mermaid"


def split_mermaid_blocks(text: str) -> list[MarkdownPart]:
    """Split Markdown into text parts and closed ```` ```mermaid ```` fences.

    Other fences are kept as text and not searched (a Mermaid example quoted inside a longer
    fence stays as it is). A Mermaid fence that never closes stays text, so a diagram that is
    still streaming shows as code until its closing fence arrives. Empty text parts are dropped.
    """
    lines = text.split("\n")
    parts: list[MarkdownPart] = []
    pending: list[str] = []

    def flush() -> None:
        chunk = "\n".join(pending)
        pending.clear()
        if chunk.strip():
            parts.append(MarkdownPart(chunk))

    i = 0
    while i < len(lines):
        opened = _fence_open(lines[i])
        if opened is None:
            pending.append(lines[i])
            i += 1
            continue
        char, length, info = opened
        end = next(
            (j for j in range(i + 1, len(lines)) if _fence_closes(lines[j], char, length)),
            None,
        )
        if end is None:
            pending.extend(lines[i:])  # unclosed: the rest is this fence's content
            break
        block = lines[i : end + 1]
        if _is_mermaid_info(info):
            flush()
            source = "\n".join(lines[i + 1 : end]).strip("\n")
            parts.append(MarkdownPart(source, is_mermaid=True, raw="\n".join(block)))
        else:
            pending.extend(block)
        i = end + 1
    flush()
    return parts


def _width(drawing: str) -> int:
    return max((len(line) for line in drawing.splitlines()), default=0)


def _diagram_keyword(source: str) -> str:
    """The diagram's type keyword (`graph`, `flowchart`, ...) after front matter and comments."""
    lines = source.strip().split("\n")
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
        lines = lines[end + 1 :]
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("%%"):
            return stripped.split()[0].rstrip(";").lower()
    return ""


def _brackets_unbalanced(label: str) -> bool:
    stack: list[str] = []
    for ch in label:
        if ch in "[({":
            stack.append(ch)
        elif ch in _CLOSERS and (not stack or stack.pop() != _CLOSERS[ch]):
            return True
    return bool(stack)


def _flowchart_looks_broken(termaid: Any, source: str) -> bool:
    """True when a flowchart's nodes still hold Mermaid syntax, i.e. termaid misread it.

    termaid never raises on bad Mermaid; it draws what it parsed. Only flowcharts are checked
    (`termaid.parse` reads other types as flowcharts too). A quoted label with an unpaired
    bracket (`A["a ] b"]`) is also caught; the code block is shown for it, which is safe.
    """
    if _diagram_keyword(source) not in ("graph", "flowchart"):
        return False
    nodes = getattr(termaid.parse(source), "nodes", None) or {}
    return any(
        _BROKEN_ID_RE.search(str(node_id)) or _brackets_unbalanced(str(getattr(node, "label", "")))
        for node_id, node in nodes.items()
    )


def termaid_installed() -> bool:
    """Whether termaid can be imported (it is a dependency, but an older .venv may lack it)."""
    try:
        import termaid  # noqa: F401
    except ImportError:
        return False
    return True


def _keep_rows(rows: list[str]) -> list[int]:
    """Indexes of the rows to keep: at most `_MAX_SAME_ROWS` identical rows in a row."""
    keep: list[int] = []
    run = 0
    for i, row in enumerate(rows):
        run = run + 1 if i and row == rows[i - 1] else 1
        if run <= _MAX_SAME_ROWS:
            keep.append(i)
    return keep


def _squeeze_text(drawing: str) -> str:
    rows = drawing.split("\n")
    return "\n".join(rows[i] for i in _keep_rows(rows))


def _squeeze_rich(styled: Text) -> Text:
    rows = styled.split("\n", allow_blank=True)
    keep = _keep_rows([row.plain for row in rows])
    if len(keep) == len(rows):
        return styled
    return Text("\n").join(rows[i] for i in keep)


@lru_cache(maxsize=64)
def _draw_cached(source: str, width: int, use_ascii: bool, color: bool) -> Text | None:
    try:
        import termaid
    except ImportError:
        return None
    try:
        if not source.strip() or termaid.type_problem(source) is not None:
            return None
        if _flowchart_looks_broken(termaid, source):
            return None
        attempts: list[tuple[int, int, int | None]] = [
            (gap, pad, None) for gap, pad in _SPACING_STEPS
        ]
        attempts += [(1, 0, label_width) for label_width in _LABEL_WIDTHS]
        for gap, pad, label_width in attempts:
            drawing = termaid.render(
                source, use_ascii=use_ascii, gap=gap, padding_x=pad, max_label_width=label_width
            )
            if not drawing.strip():
                return None
            if _width(drawing) > width:
                continue
            if color:
                styled = termaid.render_rich(
                    source,
                    use_ascii=use_ascii,
                    gap=gap,
                    padding_x=pad,
                    max_label_width=label_width,
                )
                if isinstance(styled, Text) and styled.plain.strip():
                    lead = len(styled.plain) - len(styled.plain.lstrip("\n"))
                    styled = _squeeze_rich(styled[lead:])
                    styled.rstrip()
                    styled.no_wrap = True
                    return styled
            return Text(_squeeze_text(drawing.strip("\n")), no_wrap=True)
    except Exception:  # termaid is best-effort: a bad diagram must never break a reply
        return None
    return None


def draw_mermaid(source: str, *, width: int, use_ascii: bool, color: bool) -> Text | None:
    """The diagram drawn to fit `width` columns, or None when it can't be drawn.

    None means: termaid isn't installed, the diagram type is unknown, a flowchart's syntax is
    broken (termaid would draw leftover syntax as boxes), termaid failed or drew nothing, or
    the drawing is wider than `width` even with tighter spacing and wrapped labels.
    """
    drawn = _draw_cached(source, int(width), bool(use_ascii), bool(color))
    return drawn.copy() if drawn is not None else None


def clear_cache() -> None:
    """Forget cached drawings (tests swap termaid's functions)."""
    _draw_cached.cache_clear()
