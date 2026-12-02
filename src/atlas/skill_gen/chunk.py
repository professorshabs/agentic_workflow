"""Token- and byte-bounded block-aware chunking with deterministic IDs."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import tiktoken

from atlas.engine.truncate import defang_markup, wrap_untrusted_tool_result

from .schemas import Chunk, SourceUnit

_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def estimate_tokens(text: str) -> int:
    """Estimate token count using `tiktoken` (`cl100k_base`) with byte/char fallback."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is None:
        return max(1, len(text) // 4)
    return max(1, len(enc.encode(text, disallowed_special=())))


def parse_sections_spec(spec: str, max_index: int) -> set[int]:
    """Parse `--sections 2,4-6` into 1-based unit indices."""
    raw = spec.strip()
    if not raw:
        raise ValueError("--sections specification cannot be empty.")
    selected: set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            a_str, b_str = item.split("-", 1)
            if not (a_str.strip().isdigit() and b_str.strip().isdigit()):
                raise ValueError(f"Invalid range '{item}' in --sections.")
            start, end = int(a_str), int(b_str)
            if start < 1 or end < start or end > max_index:
                raise ValueError(
                    f"Section range '{item}' out of bounds (available: 1..{max_index})."
                )
            selected.update(range(start, end + 1))
        else:
            if not item.isdigit():
                raise ValueError(f"Invalid section number '{item}' in --sections.")
            num = int(item)
            if num < 1 or num > max_index:
                raise ValueError(
                    f"Section {num} out of bounds (available: 1..{max_index})."
                )
            selected.add(num)
    if not selected:
        raise ValueError(f"No sections selected by --sections '{spec}'.")
    return selected


def select_units(units: list[SourceUnit], sections_spec: str | None) -> list[SourceUnit]:
    """Filter `units` by `--sections` if provided."""
    if sections_spec is None:
        return units
    chosen = parse_sections_spec(sections_spec, len(units))
    return [u for u in units if u.index in chosen]


# PDF units mark each page as `[p. <label>]` on its own line (see `extract_pdf`).
_PAGE_MARKER_RE = re.compile(r"^\[p\. ([^\]\n]+)\]", re.MULTILINE)


def _page_range(start: str, end: str) -> str:
    return f"(p. {start})" if start == end else f"(p. {start}\u2013{end})"


def make_chunk_id(source_path: str, provenance: str, text: str) -> str:
    """Return a deterministic 12-char SHA-256 ID for a chunk."""
    payload = f"{source_path}\0{provenance}\0{text}".encode()
    return hashlib.sha256(payload).hexdigest()[:12]


def measure_prompt_bytes(
    chunk_text: str,
    *,
    source_label: str,
    system_prompt_bytes: int = 4_096,
) -> int:
    """Measure UTF-8 byte length of the wrapped, defanged chunk plus system prompt."""
    wrapped = wrap_untrusted_tool_result(defang_markup(chunk_text), source=source_label)
    return len(wrapped.encode("utf-8")) + system_prompt_bytes


def _split_atomic_blocks(text: str) -> list[tuple[str, bool]]:
    """Split text into `(block_text, is_heading)` keeping code fences and pipe tables atomic."""
    lines = text.splitlines()
    blocks: list[tuple[str, bool]] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        # 1. Fenced code block (atomic).
        m_fence = _FENCE_OPEN_RE.match(line)
        if m_fence:
            fence_char = m_fence.group(1)[0]
            fence_len = len(m_fence.group(1))
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                stripped = lines[i].lstrip()
                if stripped.startswith(fence_char * fence_len) and stripped.strip(fence_char) == "":
                    i += 1
                    break
                i += 1
            blocks.append(("\n".join(buf), False))
            continue

        # 2. Markdown pipe table (atomic when 2+ lines with `|`).
        if "|" in line and i + 1 < n and "|" in lines[i + 1] and "---" in lines[i + 1]:
            buf = [line]
            i += 1
            while i < n and lines[i].strip() and "|" in lines[i]:
                buf.append(lines[i])
                i += 1
            blocks.append(("\n".join(buf), False))
            continue

        # 3. Heading line starts its own boundary block.
        if _HEADING_RE.match(line):
            blocks.append((line, True))
            i += 1
            continue

        # 4. Regular paragraph until blank line, fence, heading, or table.
        buf = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            if not nxt.strip():
                break
            if _FENCE_OPEN_RE.match(nxt) or _HEADING_RE.match(nxt):
                break
            if "|" in nxt and i + 1 < n and "|" in lines[i + 1] and "---" in lines[i + 1]:
                break
            buf.append(nxt)
            i += 1
        blocks.append(("\n".join(buf), False))

    return blocks


def _hard_split_oversized_block(
    block: str,
    *,
    source_label: str,
    chunk_tokens: int,
    chunk_max_bytes: int,
    system_prompt_bytes: int,
) -> list[str]:
    """Split a single oversized block by lines (closing/reopening fences if fenced)."""
    lines = block.splitlines()
    m_fence = _FENCE_OPEN_RE.match(lines[0]) if lines else None
    open_fence = lines[0] if m_fence else None
    close_fence = (m_fence.group(1)[0] * len(m_fence.group(1))) if m_fence else None

    if open_fence and close_fence and len(lines) >= 2 and lines[-1].strip() == close_fence:
        inner_lines = lines[1:-1]
    else:
        open_fence = None
        close_fence = None
        inner_lines = lines

    pieces: list[str] = []
    cur: list[str] = []

    def _wrap_piece(body_lines: list[str]) -> str:
        if open_fence and close_fence:
            return "\n".join([open_fence, *body_lines, close_fence])
        return "\n".join(body_lines)

    for ln in inner_lines:
        candidate = _wrap_piece([*cur, ln])
        if cur and (
            estimate_tokens(candidate) > chunk_tokens
            or measure_prompt_bytes(
                candidate, source_label=source_label, system_prompt_bytes=system_prompt_bytes
            )
            > chunk_max_bytes
        ):
            pieces.append(_wrap_piece(cur))
            cur = [ln]
        else:
            cur.append(ln)

        # If a single line itself exceeds the byte/token budget, slice by UTF-8 characters.
        single = _wrap_piece(cur)
        if (
            len(cur) == 1
            and measure_prompt_bytes(
                single, source_label=source_label, system_prompt_bytes=system_prompt_bytes
            )
            > chunk_max_bytes
        ):
            raw_line = cur.pop()
            step = max(128, len(raw_line) // 2)
            pos = 0
            while pos < len(raw_line):
                end = min(len(raw_line), pos + step)
                sub = _wrap_piece([raw_line[pos:end]])
                while (
                    end > pos + 1
                    and (
                        estimate_tokens(sub) > chunk_tokens
                        or measure_prompt_bytes(
                            sub,
                            source_label=source_label,
                            system_prompt_bytes=system_prompt_bytes,
                        )
                        > chunk_max_bytes
                    )
                ):
                    end = pos + max(1, (end - pos) // 2)
                    sub = _wrap_piece([raw_line[pos:end]])
                pieces.append(sub)
                pos = end

    if cur:
        pieces.append(_wrap_piece(cur))
    return [p for p in pieces if p.strip()]


def chunk_units(
    units: list[SourceUnit],
    *,
    chunk_tokens: int,
    chunk_max_bytes: int,
    system_prompt_bytes: int = 4_096,
) -> list[Chunk]:
    """Split `SourceUnit`s into token- and byte-bounded `Chunk`s with deterministic IDs."""
    chunks: list[Chunk] = []

    for unit in units:
        source_label = f"{unit.source_path} {unit.provenance}".strip()
        blocks = _split_atomic_blocks(unit.text)
        if not blocks:
            continue

        raw_chunks: list[str] = []
        current_blocks: list[str] = []

        def _fits(candidate_text: str, *, label: str = source_label) -> bool:
            return (
                estimate_tokens(candidate_text) <= chunk_tokens
                and measure_prompt_bytes(
                    candidate_text,
                    source_label=label,
                    system_prompt_bytes=system_prompt_bytes,
                )
                <= chunk_max_bytes
            )

        for block_text, is_heading in blocks:
            candidate = "\n\n".join([*current_blocks, block_text]) if current_blocks else block_text
            if current_blocks and not _fits(candidate):
                # Start a new chunk before the overflowing block.
                raw_chunks.append("\n\n".join(current_blocks))
                current_blocks = []

            if _fits(block_text):
                if current_blocks:
                    # Keep a trailing heading attached to its following paragraph when possible.
                    if is_heading and estimate_tokens("\n\n".join(current_blocks)) > int(
                        chunk_tokens * 0.7
                    ):
                        raw_chunks.append("\n\n".join(current_blocks))
                        current_blocks = [block_text]
                    else:
                        current_blocks.append(block_text)
                else:
                    current_blocks = [block_text]
            else:
                if current_blocks:
                    raw_chunks.append("\n\n".join(current_blocks))
                    current_blocks = []
                raw_chunks.extend(
                    _hard_split_oversized_block(
                        block_text,
                        source_label=source_label,
                        chunk_tokens=chunk_tokens,
                        chunk_max_bytes=chunk_max_bytes,
                        system_prompt_bytes=system_prompt_bytes,
                    )
                )

        if current_blocks:
            raw_chunks.append("\n\n".join(current_blocks))

        # PDF chunks cite the pages they hold, not the whole unit: a chunk that starts
        # mid-page starts on the page carried over from the previous chunk.
        page_in_effect = unit.page_labels[0] if unit.page_labels else None
        for c_idx, raw_chunk_text in enumerate(raw_chunks, start=1):
            chunk_text = raw_chunk_text.strip()
            if not chunk_text:
                continue
            chunk_provenance = unit.provenance
            if page_in_effect is not None:
                markers = _PAGE_MARKER_RE.findall(chunk_text)
                start = markers[0] if markers and chunk_text.startswith("[p. ") else page_in_effect
                end = markers[-1] if markers else start
                chunk_provenance = _page_range(start, end)
                page_in_effect = end
            tok = estimate_tokens(chunk_text)
            p_bytes = measure_prompt_bytes(
                chunk_text,
                source_label=source_label,
                system_prompt_bytes=system_prompt_bytes,
            )
            cid = make_chunk_id(unit.source_path, unit.provenance, chunk_text)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    unit_id=unit.unit_id,
                    unit_index=unit.index,
                    chunk_index=c_idx,
                    title=unit.title,
                    source_path=unit.source_path,
                    provenance=chunk_provenance,
                    text=chunk_text,
                    estimated_tokens=tok,
                    prompt_bytes=p_bytes,
                )
            )

    return chunks
