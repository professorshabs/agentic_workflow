"""Deterministic Markdown/TXT extraction, nav ordering, and Obsidian cleanup."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import yaml
from markdown_it import MarkdownIt

from atlas.harnesses.base import _WORKSPACE_IGNORED_DIRS

from .schemas import SourceDoc, SourceUnit

_MARKDOWN_EXTS = frozenset({".md", ".markdown", ".txt"})
_EXCLUDED_DIRS = frozenset(_WORKSPACE_IGNORED_DIRS | {"build", "dist", "site", "_build"})
_MD_PARSER = MarkdownIt("commonmark")
_WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\[\]]+?)\]\]")
_EMBED_RE = re.compile(r"!\[\[([^\[\]]+?)\]\]")
_CALLOUT_RE = re.compile(r"^(\s*>\s*)\[![A-Za-z0-9_-]+\](?:\s*(.*))?$")
_HIGHLIGHT_RE = re.compile(r"==([^=\n]+?)==")
_SUMMARY_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#?\s]+)\)")
_TINY_MERGE_CHARS = 800  # ~200 tokens


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_within_root(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, raw
    try:
        meta = yaml.safe_load("\n".join(lines[1:end_idx])) or {}
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def clean_obsidian_markdown(text: str) -> tuple[str, list[str]]:
    """Normalize Obsidian wikilinks, embeds, callouts, and highlights outside code fences."""
    dropped_embeds: list[str] = []
    out_lines: list[str] = []
    fence_marker: str | None = None

    for line in text.splitlines():
        stripped = line.lstrip()
        if fence_marker is None:
            m_open = re.match(r"^(`{3,}|~{3,})", stripped)
            if m_open:
                fence_marker = m_open.group(1)[0] * len(m_open.group(1))
                out_lines.append(line)
                continue
        else:
            if stripped.startswith(fence_marker[0] * len(fence_marker)) and stripped.strip(
                fence_marker[0]
            ) == "":
                fence_marker = None
            out_lines.append(line)
            continue

        def _replace_embed(match: re.Match[str]) -> str:
            target = match.group(1).split("|", 1)[0].strip()
            if target:
                dropped_embeds.append(target)
            return ""

        updated = _EMBED_RE.sub(_replace_embed, line)

        def _replace_wikilink(match: re.Match[str]) -> str:
            inner = match.group(1).strip()
            if "|" in inner:
                return inner.split("|", 1)[1].strip()
            return inner.split("#", 1)[0].strip() or inner

        updated = _WIKILINK_RE.sub(_replace_wikilink, updated)
        m_callout = _CALLOUT_RE.match(updated)
        if m_callout:
            prefix, title = m_callout.group(1), (m_callout.group(2) or "").strip()
            updated = f"{prefix}{title}" if title else prefix.rstrip()
        updated = _HIGHLIGHT_RE.sub(r"\1", updated)
        out_lines.append(updated)

    return "\n".join(out_lines), dropped_embeds


def _extract_mkdocs_nav_paths(nav_obj: Any, base_dir: Path) -> list[str]:
    paths: list[str] = []
    if isinstance(nav_obj, str):
        paths.append((base_dir / nav_obj).as_posix())
    elif isinstance(nav_obj, list):
        for item in nav_obj:
            paths.extend(_extract_mkdocs_nav_paths(item, base_dir))
    elif isinstance(nav_obj, dict):
        for val in nav_obj.values():
            paths.extend(_extract_mkdocs_nav_paths(val, base_dir))
    return paths


_NUMBER_RE = re.compile(r"(\d+)")


def _natural_key(rel_posix: str) -> tuple[tuple[tuple[int, int, str], ...], ...]:
    """Natural sort key: `2. Basics.md` before `10. Review.md`, `part-2/` before `part-10/`."""
    return tuple(
        tuple(
            (0, int(tok), "") if tok.isdigit() else (1, 0, tok.casefold())
            for tok in _NUMBER_RE.split(part)
            if tok
        )
        for part in rel_posix.split("/")
    )


def _detect_nav_order(root: Path, discovered: list[Path]) -> tuple[list[Path], str | None]:
    """Order Markdown files using `mkdocs.yml` or `SUMMARY.md` when present."""
    by_rel = {p.relative_to(root).as_posix(): p for p in discovered}
    nav_file: str | None = None
    ordered_rels: list[str] = []

    mkdocs_yml = root / "mkdocs.yml"
    if mkdocs_yml.is_file():
        try:
            cfg = yaml.safe_load(mkdocs_yml.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            cfg = {}
        if isinstance(cfg, dict) and "nav" in cfg:
            nav_file = "mkdocs.yml"
            explicit_docs_dir = cfg.get("docs_dir")
            candidate_bases: list[Path] = []
            if isinstance(explicit_docs_dir, str) and explicit_docs_dir.strip():
                candidate_bases.append(Path(explicit_docs_dir.strip()))
            else:
                if (root / "docs").is_dir():
                    candidate_bases.append(Path("docs"))
                candidate_bases.append(Path("."))
            for base_rel in candidate_bases:
                for raw_rel in _extract_mkdocs_nav_paths(cfg["nav"], base_rel):
                    norm = Path(raw_rel).as_posix().lstrip("./")
                    if norm in by_rel:
                        ordered_rels.append(norm)

    if nav_file is None:
        for summary_cand in (root / "SUMMARY.md", root / "docs" / "SUMMARY.md"):
            if summary_cand.is_file():
                nav_file = summary_cand.relative_to(root).as_posix()
                try:
                    content = summary_cand.read_text(encoding="utf-8")
                except OSError:
                    content = ""
                for match in _SUMMARY_LINK_RE.finditer(content):
                    target = (summary_cand.parent / match.group(1)).resolve()
                    if _is_within_root(target, root):
                        rel = target.relative_to(root).as_posix()
                        if rel in by_rel:
                            ordered_rels.append(rel)
                break

    seen: set[str] = set()
    ordered: list[Path] = []
    for rel in ordered_rels:
        if rel not in seen:
            seen.add(rel)
            ordered.append(by_rel[rel])
    for rel in sorted(by_rel, key=lambda r: (_natural_key(r), r)):
        if rel not in seen:
            ordered.append(by_rel[rel])
    return ordered, nav_file


def _collect_markdown_files(source_path: Path) -> tuple[Path, list[Path], str | None]:
    resolved = source_path.resolve()
    if resolved.is_file():
        return resolved.parent, [resolved], None

    discovered: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d not in _EXCLUDED_DIRS
            and _is_within_root(current / d, resolved)
        )
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = current / fname
            if fpath.is_symlink():
                if not _is_within_root(fpath, resolved):
                    raise ValueError(f"Symlink escapes Markdown source root '{resolved}': {fpath}")
                continue
            if fpath.suffix.lower() in _MARKDOWN_EXTS:
                discovered.append(fpath)

    ordered, nav_file = _detect_nav_order(resolved, discovered)
    return resolved, ordered, nav_file


def _split_markdown_by_h2(body: str) -> list[tuple[str | None, str]]:
    """Split Markdown at H2 (`##`) boundaries using `markdown-it-py` (ignores code fences)."""
    tokens = _MD_PARSER.parse(body)
    lines = body.splitlines()
    h2_starts: list[tuple[int, str]] = []

    for idx, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag == "h2" and tok.map:
            heading_text = ""
            if idx + 1 < len(tokens) and tokens[idx + 1].type == "inline":
                heading_text = tokens[idx + 1].content.strip()
            h2_starts.append((tok.map[0], heading_text))

    if len(h2_starts) <= 1:
        return [(None, body)]

    sections: list[tuple[str | None, str]] = []
    first_line = h2_starts[0][0]
    if first_line > 0:
        preamble = "\n".join(lines[:first_line]).strip()
        if preamble:
            sections.append((None, preamble))

    for i, (start_line, heading) in enumerate(h2_starts):
        end_line = h2_starts[i + 1][0] if i + 1 < len(h2_starts) else len(lines)
        chunk = "\n".join(lines[start_line:end_line]).strip()
        if chunk:
            sections.append((heading or None, chunk))

    return sections or [(None, body)]


def _first_h1(body: str) -> str | None:
    tokens = _MD_PARSER.parse(body)
    for idx, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag == "h1":
            if idx + 1 < len(tokens) and tokens[idx + 1].type == "inline":
                txt = tokens[idx + 1].content.strip()
                if txt:
                    return txt
    return None


def _format_md_provenance(rel_path: str, heading: str | None, source_url: str | None) -> str:
    base = f"{rel_path} › {heading}" if heading else rel_path
    if source_url:
        return f"({base}; source: {source_url})"
    return f"({base})"


def extract_markdown(
    source_path: Path,
    *,
    chunk_chars_threshold: int = 40_000,
) -> tuple[list[SourceDoc], list[SourceUnit], list[str]]:
    """Extract Markdown/TXT file or tree into `SourceDoc`s and `SourceUnit`s."""
    root, files, nav_file = _collect_markdown_files(source_path)
    if not files:
        raise ValueError(f"No Markdown or text files found under {source_path}")

    docs: list[SourceDoc] = []
    raw_units: list[tuple[Path, SourceUnit]] = []
    all_embeds: list[str] = []

    for fpath in files:
        raw_bytes = fpath.read_bytes()
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        meta, body_raw = _parse_frontmatter(raw_text)
        body_clean, dropped_embeds = clean_obsidian_markdown(body_raw)
        all_embeds.extend(dropped_embeds)

        rel_path = fpath.name if source_path.is_file() else fpath.relative_to(root).as_posix()
        title = str(meta.get("title") or "").strip() or _first_h1(body_clean) or fpath.stem
        author = str(meta.get("author") or "").strip() or None
        source_url = str(meta.get("source") or "").strip() or None

        docs.append(
            SourceDoc(
                path=str(fpath),
                display_path=rel_path,
                kind="markdown",
                sha256=_sha256_bytes(raw_bytes),
                title=title,
                author=author,
                source_url=source_url,
                nav_file=nav_file,
                dropped_embeds=dropped_embeds,
            )
        )

        cleaned_stripped = body_clean.strip()
        if not cleaned_stripped:
            continue

        if len(cleaned_stripped) > chunk_chars_threshold:
            parts = _split_markdown_by_h2(cleaned_stripped)
        else:
            parts = [(None, cleaned_stripped)]

        for heading, text_part in parts:
            unit_title = f"{title} — {heading}" if heading else title
            prov = _format_md_provenance(rel_path, heading or title, source_url)
            uid = hashlib.sha256(f"{rel_path}:{unit_title}:{text_part}".encode()).hexdigest()[:12]
            raw_units.append(
                (
                    fpath.parent,
                    SourceUnit(
                        unit_id=uid,
                        index=0,
                        title=unit_title,
                        source_path=rel_path,
                        provenance=prov,
                        text=text_part,
                        heading=heading or title,
                        source_url=source_url,
                        author=author,
                    ),
                )
            )

    # Merge tiny adjacent files in the same folder when no explicit nav file separates them.
    merged_units: list[SourceUnit] = []
    if nav_file is None and len(raw_units) > 1:
        buf_dir: Path | None = None
        buf_unit: SourceUnit | None = None
        for parent_dir, unit in raw_units:
            if (
                buf_unit is not None
                and buf_dir == parent_dir
                and len(buf_unit.text) < _TINY_MERGE_CHARS
                and len(unit.text) < _TINY_MERGE_CHARS
                and (len(buf_unit.text) + len(unit.text)) <= chunk_chars_threshold
            ):
                combined_text = f"{buf_unit.text}\n\n---\n\n{unit.text}"
                combined_title = f"{buf_unit.title}; {unit.title}"
                uid = hashlib.sha256(
                    f"{buf_unit.source_path}+{unit.source_path}:{combined_text}".encode()
                ).hexdigest()[:12]
                buf_unit = SourceUnit(
                    unit_id=uid,
                    index=0,
                    title=combined_title,
                    source_path=buf_unit.source_path,
                    provenance=buf_unit.provenance,
                    text=combined_text,
                    heading=buf_unit.heading,
                    source_url=buf_unit.source_url or unit.source_url,
                    author=buf_unit.author or unit.author,
                )
            else:
                if buf_unit is not None:
                    merged_units.append(buf_unit)
                buf_dir = parent_dir
                buf_unit = unit
        if buf_unit is not None:
            merged_units.append(buf_unit)
    else:
        merged_units = [u for _, u in raw_units]

    indexed_units = [
        u.model_copy(update={"index": idx + 1}) for idx, u in enumerate(merged_units)
    ]

    warnings: list[str] = []
    if all_embeds:
        sample = ", ".join(all_embeds[:6])
        more = f" (+{len(all_embeds) - 6} more)" if len(all_embeds) > 6 else ""
        warnings.append(
            f"Dropped {len(all_embeds)} Obsidian embed(s) ({sample}{more})."
        )

    return docs, indexed_units, warnings
