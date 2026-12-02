"""Deterministic PDF extraction, bookmark/ToC validation, and `--pages` selection."""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

from .schemas import PageSpan, SourceDoc, SourceUnit

_EMPTY_PAGE_MIN_CHARS = 40
_FORMULA_SYMBOL_RATIO = 0.06
_FALLBACK_GROUP_PAGES = 15

# Book sections with nothing to distil into a skill. Matched against the whole title, so a
# chapter such as "Indexes and Partitioning" or "Contents of a Data Contract" is kept.
_FRONT_BACK_MATTER_RE = re.compile(
    r"(?:front|back)\s+cover|cover(?:\s+page)?|(?:half[\s-]+)?title(?:\s+page)?|"
    r"copyright(?:\s+page)?|dedication|(?:table\s+of\s+)?contents|brief\s+contents|"
    r"(?:subject\s+|author\s+)?index|about\s+the\s+authors?|colophon|"
    r"acknowledg(?:e)?ments?|also\s+by\b.*|praise\s+for\b.*|(?:front|back)\s+matter",
    re.IGNORECASE,
)


def is_front_back_matter(title: str) -> bool:
    """True for cover, copyright, contents, index, colophon and similar book sections."""
    cleaned = unicodedata.normalize("NFKC", title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .:-\u2013\u2014")
    return bool(cleaned) and _FRONT_BACK_MATTER_RE.fullmatch(cleaned) is not None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_title(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw).replace("\u00a0", " ")
    return " ".join(text.split()).strip()


def _page_quality_metrics(text: str) -> tuple[int, float, int]:
    """Return `(non_ws_chars, symbol_ratio, bad_glyph_count)` for one extracted page."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0, 0.0, 0
    bad_glyphs = 0
    symbols = 0
    for ch in non_ws:
        if ch == "\ufffd" or unicodedata.category(ch) == "Co":
            bad_glyphs += 1
        elif unicodedata.category(ch) in {"Sm", "Sk", "So"}:
            symbols += 1
    return len(non_ws), symbols / len(non_ws), bad_glyphs


_PART_CONTAINER_RE = re.compile(r"^part\s+(?:[ivxlcdm]+|\d+)\b", re.IGNORECASE)


def _dest_entry(reader: Any, item: Any) -> tuple[str, int] | None:
    if isinstance(item, list):
        return None
    raw_title = getattr(item, "title", None)
    if not isinstance(raw_title, str):
        return None
    title = _normalize_title(raw_title)
    if not title:
        return None
    try:
        page_idx = int(reader.get_destination_page_number(item))
    except Exception:
        return None
    return (title, page_idx) if page_idx >= 0 else None


def _flatten_outline_level(
    reader: Any,
    items: list[Any],
    *,
    descend_single_root: bool = True,
) -> list[tuple[str, int]]:
    """Extract chapter/section `(title, 0-based page_index)` entries from PDF outline."""
    # pypdf represents children as a list immediately following a Destination item.
    top_dests = [item for item in items if not isinstance(item, list)]
    child_lists = [item for item in items if isinstance(item, list)]
    if descend_single_root and len(top_dests) == 1 and len(child_lists) == 1:
        return _flatten_outline_level(reader, child_lists[0], descend_single_root=True)

    entries: list[tuple[str, int]] = []
    for idx, item in enumerate(items):
        entry = _dest_entry(reader, item)
        if entry is None:
            continue
        title, _ = entry
        if (
            _PART_CONTAINER_RE.match(title)
            and idx + 1 < len(items)
            and isinstance(items[idx + 1], list)
        ):
            child_entries = [
                ce for c in items[idx + 1] if (ce := _dest_entry(reader, c)) is not None
            ]
            if len(child_entries) >= 2:
                entries.extend(child_entries)
                continue
        entries.append(entry)
    return entries


def _evaluate_bookmarks(
    reader: Any,
    page_count: int,
) -> tuple[list[tuple[str, int]], str, str | None]:
    """Return `(accepted_entries, status, reason)` applying §6.1 bookmark heuristics."""
    try:
        raw_outline = getattr(reader, "outline", None) or []
    except Exception as exc:
        return [], "rejected", f"could not read PDF outline ({exc})"

    if not raw_outline:
        return [], "none", "no PDF bookmarks present"

    entries = _flatten_outline_level(reader, list(raw_outline))
    if len(entries) < 2:
        return [], "rejected", f"only {len(entries)} bookmark entry found"

    if page_count >= 12 and len(entries) >= max(10, int(0.85 * page_count)):
        return (
            [],
            "rejected",
            f"too many bookmarks ({len(entries)} entries for {page_count} pages)",
        )

    lowered_titles = [title.lower() for title, _ in entries]
    unique_count = len(set(lowered_titles))
    if len(lowered_titles) >= 4 and (unique_count / len(lowered_titles)) < 0.5:
        return (
            [],
            "rejected",
            f"most bookmark titles repeat ({unique_count} unique of {len(lowered_titles)})",
        )

    # Sort by page index while preserving outline order on ties, deduplicating identical page/title.
    ordered = sorted(entries, key=lambda item: item[1])
    deduped: list[tuple[str, int]] = []
    for title, idx in ordered:
        if deduped and deduped[-1][1] == idx and deduped[-1][0].lower() == title.lower():
            continue
        deduped.append((title, idx))

    if len(deduped) < 2:
        return [], "rejected", "fewer than 2 distinct bookmark sections remain"

    return deduped, "used", f"{len(deduped)} top-level bookmarks accepted"


def parse_page_selection(spec: str, page_spans: list[PageSpan]) -> list[int]:
    """Parse `--pages 120-340,350` against printed labels first, else 1-based physical pages."""
    raw = spec.strip()
    if not raw:
        raise ValueError("--pages specification cannot be empty.")

    label_to_indices: dict[str, list[int]] = {}
    for span in page_spans:
        label_to_indices.setdefault(span.page_label.strip().lower(), []).append(span.page_index)

    def _resolve_token(token: str) -> int:
        cleaned = token.strip()
        if not cleaned:
            raise ValueError(f"Invalid page token in --pages: '{spec}'")
        hits = label_to_indices.get(cleaned.lower())
        if hits:
            return hits[0]
        if re.fullmatch(r"\d+", cleaned):
            phys = int(cleaned) - 1
            if 0 <= phys < len(page_spans):
                return phys
        raise ValueError(
            f"Page '{cleaned}' in --pages did not match any printed label or physical page "
            f"(1..{len(page_spans)})."
        )

    selected: set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            pieces = item.split("-", 1)
            start_idx = _resolve_token(pieces[0])
            end_idx = _resolve_token(pieces[1])
            if end_idx < start_idx:
                raise ValueError(f"Invalid descending page range '{item}' in --pages.")
            selected.update(range(start_idx, end_idx + 1))
        else:
            selected.add(_resolve_token(item))

    if not selected:
        raise ValueError(f"No pages selected by --pages '{spec}'.")
    return sorted(selected)


def _format_page_provenance(labels: list[str]) -> str:
    if not labels:
        return "(p. ?)"
    if len(labels) == 1 or labels[0] == labels[-1]:
        return f"(p. {labels[0]})"
    return f"(p. {labels[0]}–{labels[-1]})"


def extract_pdf(
    pdf_path: Path,
    *,
    display_path: str | None = None,
    pages_spec: str | None = None,
    min_pdf_coverage: float = 0.8,
) -> tuple[SourceDoc, list[PageSpan], list[SourceUnit], bool, list[str]]:
    """Extract PDF pages, bookmarks, quality metrics, and initial units.

    Returns `(doc, selected_pages, units, needs_outline_fallback, warnings)`.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF extraction requires `pypdf` (install with `uv pip install -e '.[pdf]'`)."
        ) from exc

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    resolved = pdf_path.resolve()
    reader = PdfReader(str(resolved))
    total_pages = len(reader.pages)

    raw_labels: list[str] = []
    try:
        labels_seq = list(reader.page_labels or [])
        if len(labels_seq) == total_pages:
            raw_labels = [
                _normalize_title(str(lbl)) or str(i + 1) for i, lbl in enumerate(labels_seq)
            ]
    except Exception:
        raw_labels = []
    if len(raw_labels) != total_pages:
        raw_labels = [str(i + 1) for i in range(total_pages)]

    all_pages: list[PageSpan] = []
    for idx, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        char_count, symbol_ratio, bad_glyphs = _page_quality_metrics(text)
        is_empty = char_count < _EMPTY_PAGE_MIN_CHARS
        is_formula_heavy = bad_glyphs > 0 or (
            char_count >= _EMPTY_PAGE_MIN_CHARS and symbol_ratio > _FORMULA_SYMBOL_RATIO
        )
        all_pages.append(
            PageSpan(
                page_index=idx,
                page_label=raw_labels[idx],
                text=text.strip(),
                char_count=char_count,
                symbol_ratio=round(symbol_ratio, 4),
                bad_glyphs=bad_glyphs,
                is_empty=is_empty,
                is_formula_heavy=is_formula_heavy,
            )
        )

    selected_indices = (
        parse_page_selection(pages_spec, all_pages)
        if pages_spec is not None
        else list(range(total_pages))
    )
    selected_pages = [all_pages[i] for i in selected_indices]
    selected_set = set(selected_indices)

    usable_pages = sum(1 for p in selected_pages if not p.is_empty)
    coverage = round(usable_pages / len(selected_pages), 4) if selected_pages else 0.0
    formula_heavy_labels = [p.page_label for p in selected_pages if p.is_formula_heavy]

    meta = reader.metadata
    raw_title = getattr(meta, "title", None) if meta is not None else None
    raw_author = getattr(meta, "author", None) if meta is not None else None
    title = (
        _normalize_title(raw_title) if isinstance(raw_title, str) and raw_title.strip() else None
    )
    author = (
        _normalize_title(raw_author)
        if isinstance(raw_author, str) and raw_author.strip()
        else None
    )

    bookmarks, bm_status, bm_reason = _evaluate_bookmarks(reader, total_pages)
    shown_path = display_path or resolved.name
    doc = SourceDoc(
        path=str(resolved),
        display_path=shown_path,
        kind="pdf",
        sha256=_sha256_file(resolved),
        title=title,
        author=author,
        page_count=len(selected_pages),
        usable_pages=usable_pages,
        coverage=coverage,
        bookmark_status=bm_status,  # type: ignore[arg-type]
        bookmark_reason=bm_reason,
        formula_heavy_pages=formula_heavy_labels,
    )

    warnings: list[str] = []
    if formula_heavy_labels:
        sample = ", ".join(formula_heavy_labels[:8])
        more = f" (+{len(formula_heavy_labels) - 8} more)" if len(formula_heavy_labels) > 8 else ""
        warnings.append(
            f"{len(formula_heavy_labels)} formula-heavy or symbol-garbled page(s) "
            f"({sample}{more}): equations may be garbled; the later `docling` extra handles "
            "these better."
        )

    units: list[SourceUnit] = []
    needs_outline_fallback = False

    if bm_status == "used":
        ranges: list[tuple[str, int, int]] = []
        for idx, (bm_title, start_pg) in enumerate(bookmarks):
            end_pg = (
                bookmarks[idx + 1][1] - 1 if idx + 1 < len(bookmarks) else total_pages - 1
            )
            if end_pg < start_pg:
                end_pg = start_pg
            ranges.append((bm_title, start_pg, end_pg))

        # Bookmarked cover, copyright, contents, index, colophon... are not distilled. Only
        # bookmark titles are checked: the leading pages below keep their M1 behaviour.
        first_bm_start = ranges[0][1]
        skipped_matter = [title for title, _s, _e in ranges if is_front_back_matter(title)]
        ranges = [r for r in ranges if not is_front_back_matter(r[0])]
        if skipped_matter:
            warnings.append(
                "Skipped front/back matter (not distilled): " + ", ".join(skipped_matter) + "."
            )

        # Include any leading pages before first bookmark if non-empty and selected.
        if first_bm_start > 0:
            lead_indices = [i for i in range(0, first_bm_start) if i in selected_set]
            if any(not all_pages[i].is_empty for i in lead_indices):
                ranges.insert(0, ("Front Matter", 0, first_bm_start - 1))

        unit_num = 0
        for sec_title, start_pg, end_pg in ranges:
            span_pages = [
                all_pages[i]
                for i in range(start_pg, min(end_pg + 1, total_pages))
                if i in selected_set and not all_pages[i].is_empty
            ]
            if not span_pages:
                continue
            unit_num += 1
            labels = [p.page_label for p in span_pages]
            prov = _format_page_provenance(labels)
            body = "\n\n".join(f"[p. {p.page_label}]\n{p.text}" for p in span_pages)
            uid = hashlib.sha256(f"{resolved}:{unit_num}:{sec_title}".encode()).hexdigest()[:12]
            units.append(
                SourceUnit(
                    unit_id=uid,
                    index=unit_num,
                    title=sec_title,
                    source_path=shown_path,
                    provenance=prov,
                    text=body,
                    page_labels=labels,
                    author=author,
                )
            )
    else:
        needs_outline_fallback = True
        non_empty = [p for p in selected_pages if not p.is_empty]
        for group_idx in range(0, len(non_empty), _FALLBACK_GROUP_PAGES):
            group = non_empty[group_idx : group_idx + _FALLBACK_GROUP_PAGES]
            unit_num = (group_idx // _FALLBACK_GROUP_PAGES) + 1
            labels = [p.page_label for p in group]
            prov = _format_page_provenance(labels)
            sec_title = (
                f"Pages {labels[0]}–{labels[-1]}" if len(labels) > 1 else f"Page {labels[0]}"
            )
            body = "\n\n".join(f"[p. {p.page_label}]\n{p.text}" for p in group)
            uid = hashlib.sha256(f"{resolved}:{unit_num}:{sec_title}".encode()).hexdigest()[:12]
            units.append(
                SourceUnit(
                    unit_id=uid,
                    index=unit_num,
                    title=sec_title,
                    source_path=shown_path,
                    provenance=prov,
                    text=body,
                    page_labels=labels,
                    author=author,
                )
            )

    if selected_pages and coverage < min_pdf_coverage:
        warnings.append(
            f"PDF text coverage is {coverage:.0%} ({usable_pages}/{len(selected_pages)} "
            f"usable pages), below min_pdf_coverage={min_pdf_coverage:.0%}."
        )

    return doc, selected_pages, units, needs_outline_fallback, warnings
