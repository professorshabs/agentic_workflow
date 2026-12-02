"""Deterministic renderer turning `PipelineResult` into an Agent Skill directory."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from atlas.engine.edit import atomic_write_text

from .chunk import estimate_tokens
from .resolve import normalize_slug
from .schemas import (
    ManifestChunkEntry,
    ManifestSource,
    PipelineResult,
    SectionNotes,
    SkillGenManifest,
    SourceDoc,
    SourceUnit,
)


def _sanitize_home_paths(text: str) -> str:
    """Replace local user home paths with `~` so generated skills stay portable."""
    out = text
    for home_variant in {str(Path.home()), str(Path.home().resolve())}:
        if home_variant and home_variant != "/":
            out = out.replace(home_variant, "~")
    return out


def _combined_source_sha256(docs: list[SourceDoc]) -> str:
    if not docs:
        return hashlib.sha256(b"empty").hexdigest()
    if len(docs) == 1:
        return docs[0].sha256
    joined = "\n".join(sorted(d.sha256 for d in docs)).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def _format_refs(refs: list[str], chunk_map: dict[str, ManifestChunkEntry]) -> str:
    provs: list[str] = []
    for cid in refs:
        entry = chunk_map.get(cid)
        if entry and entry.provenance not in provs:
            provs.append(entry.provenance)
    return " ".join(provs)


def _render_section_markdown(
    unit: SourceUnit,
    notes_list: list[SectionNotes],
    chunk_map: dict[str, ManifestChunkEntry],
    *,
    max_tokens: int,
) -> str:
    """Render one `references/sections/NN-<slug>.md` file deterministically."""
    title = _sanitize_home_paths(unit.title)
    header = [f"# {title}", "", f"> Source: {_sanitize_home_paths(unit.provenance)}", ""]

    summaries = [n.summary.strip() for n in notes_list if n.summary.strip()]
    concepts = [c for n in notes_list for c in n.concepts]
    procedures = [p for n in notes_list for p in n.procedures]
    rules = [r for n in notes_list for r in n.decision_rules]
    pitfalls = [pf for n in notes_list for pf in n.pitfalls]
    examples = [ex for n in notes_list for ex in n.examples]
    uncertain = [u for n in notes_list for u in n.uncertain]

    def _build_body(
        *,
        include_examples: bool = True,
        include_uncertain: bool = True,
        max_items: int | None = None,
    ) -> list[str]:
        sections: list[str] = []
        headings_present: list[str] = []

        if summaries:
            headings_present.append("Summary")
            sections.extend(["## Summary", "", _sanitize_home_paths(" ".join(summaries)), ""])

        if concepts:
            headings_present.append("Concepts")
            sections.extend(["## Concepts", ""])
            for c in concepts[:max_items]:
                ref_str = _format_refs(c.refs, chunk_map)
                suffix = f" {ref_str}" if ref_str else ""
                sections.append(
                    f"- **{_sanitize_home_paths(c.term)}:** "
                    f"{_sanitize_home_paths(c.definition)}{suffix}"
                )
            sections.append("")

        if procedures:
            headings_present.append("Procedures")
            sections.extend(["## Procedures", ""])
            for proc in procedures[:max_items]:
                ref_str = _format_refs(proc.refs, chunk_map)
                suffix = f" {ref_str}" if ref_str else ""
                sections.append(f"### {_sanitize_home_paths(proc.name)}{suffix}")
                for idx, step in enumerate(proc.steps, start=1):
                    sections.append(f"{idx}. {_sanitize_home_paths(step)}")
                sections.append("")

        if rules:
            headings_present.append("Decision Rules")
            sections.extend(["## Decision Rules", ""])
            for rule in rules[:max_items]:
                ref_str = _format_refs(rule.refs, chunk_map)
                suffix = f" {ref_str}" if ref_str else ""
                sections.append(
                    f"- **When** {_sanitize_home_paths(rule.when)} → "
                    f"**do** {_sanitize_home_paths(rule.do)} "
                    f"*(because {_sanitize_home_paths(rule.because)})*{suffix}"
                )
            sections.append("")

        if pitfalls:
            headings_present.append("Pitfalls")
            sections.extend(["## Pitfalls", ""])
            for pf in pitfalls[:max_items]:
                ref_str = _format_refs(pf.refs, chunk_map)
                suffix = f" {ref_str}" if ref_str else ""
                sections.append(f"- {_sanitize_home_paths(pf.text)}{suffix}")
            sections.append("")

        if include_examples and examples:
            headings_present.append("Examples")
            sections.extend(["## Examples", ""])
            for ex in examples[:max_items]:
                ref_str = _format_refs(ex.refs, chunk_map)
                suffix = f" {ref_str}" if ref_str else ""
                ex_body = _sanitize_home_paths(ex.text.strip())
                if ex.kind == "code":
                    # Clamp code examples to <= 30 lines cleanly.
                    code_lines = ex_body.splitlines()[:30]
                    sections.append("```")
                    sections.extend(code_lines)
                    sections.append("```")
                    if suffix:
                        sections.append(f"Source:{suffix}")
                else:
                    sections.append(f"- {ex_body}{suffix}")
                sections.append("")

        if include_uncertain and uncertain:
            headings_present.append("Uncertain")
            sections.extend(["## Uncertain", ""])
            for item in uncertain[:max_items]:
                sections.append(f"- {_sanitize_home_paths(item)}")
            sections.append("")

        toc: list[str] = []
        if len(header) + len(sections) > 100 and headings_present:
            toc = ["## Contents", *[f"- {h}" for h in headings_present], ""]

        return [*header, *toc, *sections]

    lines = _build_body()
    rendered = "\n".join(lines).rstrip() + "\n"
    if estimate_tokens(rendered) <= max_tokens:
        return rendered

    # Deterministic trim if section exceeds `max_section_tokens`.
    for max_items in (None, 8, 4, 2):
        trimmed_lines = _build_body(
            include_examples=False, include_uncertain=False, max_items=max_items
        )
        trimmed_lines.append("_(Condensed to stay within the per-section token budget.)_")
        candidate = "\n".join(trimmed_lines).rstrip() + "\n"
        if estimate_tokens(candidate) <= max_tokens:
            return candidate

    # Last-resort prose clamp on summary if still over budget.
    words = " ".join(summaries).split()[: max(40, max_tokens // 2)]
    fallback_lines = [*header, "## Summary", "", _sanitize_home_paths(" ".join(words)), ""]
    return "\n".join(fallback_lines)


def render_skill(
    result: PipelineResult,
    target_dir: Path,
    *,
    max_skill_tokens: int = 5_000,
    max_section_tokens: int = 2_000,
) -> SkillGenManifest:
    """Render `SKILL.md`, `references/`, and `source-manifest.json` into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = target_dir / "references"
    sections_dir = refs_dir / "sections"
    sections_dir.mkdir(parents=True, exist_ok=True)

    preview = result.preview
    slug = preview.suggested_slug
    units = preview.units
    chunks = preview.chunks

    # 1. Assign deterministic section filenames for each unit.
    used_filenames: set[str] = set()
    unit_files: dict[str, str] = {}
    for unit in units:
        sec_slug = normalize_slug(unit.title) or f"section-{unit.index:02d}"
        sec_slug = sec_slug[:48].rstrip("-")
        fname = f"{unit.index:02d}-{sec_slug}.md"
        if fname in used_filenames:
            fname = f"{unit.index:02d}-{sec_slug}-{unit.unit_id[:4]}.md"
        used_filenames.add(fname)
        unit_files[unit.unit_id] = f"references/sections/{fname}"

    # 2. Map chunk IDs to `(unit_id, provenance, section_file)` and group notes by unit.
    chunk_map: dict[str, ManifestChunkEntry] = {}
    chunk_to_unit: dict[str, str] = {}
    for ch in chunks:
        sec_file = unit_files.get(ch.unit_id, "references/overview.md")
        chunk_map[ch.chunk_id] = ManifestChunkEntry(
            unit_id=ch.unit_id,
            provenance=_sanitize_home_paths(ch.provenance),
            section_file=sec_file,
        )
        chunk_to_unit[ch.chunk_id] = ch.unit_id

    notes_by_unit: dict[str, list[SectionNotes]] = {u.unit_id: [] for u in units}
    for note in result.section_notes:
        target_units: list[str] = []
        for cid in note.chunk_ids:
            uid = chunk_to_unit.get(cid)
            if uid and uid not in target_units:
                target_units.append(uid)
        for uid in target_units:
            notes_by_unit.setdefault(uid, []).append(note)

    # 3. Render per-section Markdown files.
    for unit in units:
        rel_sec = unit_files[unit.unit_id]
        sec_text = _render_section_markdown(
            unit,
            notes_by_unit.get(unit.unit_id, []),
            chunk_map,
            max_tokens=max_section_tokens,
        )
        atomic_write_text(target_dir / rel_sec, sec_text)

    # 4. Render `references/glossary.md` alphabetically from merged concepts.
    glossary_entries: dict[str, tuple[str, str, str, str]] = {}
    for unit in units:
        sec_rel = unit_files[unit.unit_id]
        sec_link = f"./sections/{Path(sec_rel).name}"
        for note in notes_by_unit.get(unit.unit_id, []):
            for concept in note.concepts:
                key = concept.term.strip().lower()
                if not key or key in glossary_entries:
                    continue
                prov = _format_refs(concept.refs, chunk_map) or _sanitize_home_paths(
                    unit.provenance
                )
                glossary_entries[key] = (
                    _sanitize_home_paths(concept.term.strip()),
                    _sanitize_home_paths(concept.definition.strip()),
                    f"[{_sanitize_home_paths(unit.title)}]({sec_link})",
                    _sanitize_home_paths(prov),
                )

    glossary_lines = ["# Glossary", ""]
    if glossary_entries:
        for key in sorted(glossary_entries):
            term, definition, sec_md_link, prov = glossary_entries[key]
            glossary_lines.append(f"- **{term}:** {definition} ({sec_md_link} {prov})")
    else:
        glossary_lines.append("No distinct glossary terms extracted.")
    glossary_lines.append("")
    atomic_write_text(refs_dir / "glossary.md", "\n".join(glossary_lines))

    # 5. Render `references/overview.md`.
    overview_body = _sanitize_home_paths(result.draft.overview_markdown.strip())
    if not overview_body.startswith("#"):
        overview_body = f"# Overview\n\n{overview_body}"
    atomic_write_text(refs_dir / "overview.md", overview_body.rstrip() + "\n")

    # 6. Render `SKILL.md` with Agent Skills YAML frontmatter + direct reference links.
    source_sha = _combined_source_sha256(preview.docs)
    run_id = Path(result.run_dir).name
    desc = _sanitize_home_paths(" ".join(result.draft.description.split()))
    if len(desc) > 1024:
        desc = desc[:1021].rstrip() + "..."
    if not desc:
        desc = f"Reference skill generated from {slug}."

    fm_data = {
        "name": slug,
        "description": desc,
        "metadata": {
            "generated-by": "atlas generate-skill",
            "source-sha256": source_sha,
            "atlas-run": run_id,
        },
    }
    fm_yaml = yaml.safe_dump(fm_data, sort_keys=False, allow_unicode=True).strip()

    human_title = " ".join(part.capitalize() for part in slug.split("-"))
    draft = result.draft

    def _build_skill_body(*, max_list: int | None = None) -> str:
        body: list[str] = [f"# {human_title}", ""]
        if draft.when_to_use:
            body.extend(["## When to Use", ""])
            body.extend(f"- {_sanitize_home_paths(x)}" for x in draft.when_to_use[:max_list])
            body.append("")
        if draft.core_ideas:
            body.extend(["## Core Ideas", ""])
            body.extend(f"- {_sanitize_home_paths(x)}" for x in draft.core_ideas[:max_list])
            body.append("")
        if draft.decision_rules:
            body.extend(["## Decision Rules", ""])
            body.extend(f"- {_sanitize_home_paths(x)}" for x in draft.decision_rules[:max_list])
            body.append("")
        if draft.workflow:
            body.extend(["## Workflow", ""])
            for idx, step in enumerate(draft.workflow[:max_list], start=1):
                body.append(f"{idx}. {_sanitize_home_paths(step)}")
            body.append("")
        if draft.pitfalls:
            body.extend(["## Pitfalls", ""])
            body.extend(f"- {_sanitize_home_paths(x)}" for x in draft.pitfalls[:max_list])
            body.append("")

        body.extend(
            [
                "## References",
                "",
                "- [Overview](references/overview.md) — how the parts connect",
                "- [Glossary](references/glossary.md) — key terms and definitions",
            ]
        )
        for unit in units:
            rel_sec = unit_files[unit.unit_id]
            blurb = draft.section_blurbs.get(unit.unit_id) or unit.provenance
            body.append(
                f"- [{unit.index}. {_sanitize_home_paths(unit.title)}]({rel_sec}) — "
                f"{_sanitize_home_paths(blurb)}"
            )
        body.append("")
        return "\n".join(body)

    skill_body = _build_skill_body()
    if estimate_tokens(skill_body) > max_skill_tokens:
        for cap in (8, 5, 3):
            candidate = _build_skill_body(max_list=cap)
            if estimate_tokens(candidate) <= max_skill_tokens:
                skill_body = candidate
                break

    skill_md_content = f"---\n{fm_yaml}\n---\n\n{skill_body}"
    atomic_write_text(target_dir / "SKILL.md", skill_md_content)

    # 7. Write `source-manifest.json` (no absolute user home paths).
    manifest_sources = [
        ManifestSource(
            display_path=_sanitize_home_paths(d.display_path),
            kind=d.kind,
            sha256=d.sha256,
            title=_sanitize_home_paths(d.title) if d.title else None,
            author=_sanitize_home_paths(d.author) if d.author else None,
            source_url=d.source_url,
            page_count=d.page_count,
            usable_pages=d.usable_pages,
            coverage=d.coverage,
        )
        for d in preview.docs
    ]
    manifest = SkillGenManifest(
        slug=slug,
        atlas_run=run_id,
        source_kind=preview.source_kind,
        source_sha256=source_sha,
        sources=manifest_sources,
        extraction_stats={
            "files": len(preview.docs),
            "units": len(units),
            "chunks": len(chunks),
            "total_source_tokens": preview.total_source_tokens,
        },
        chunk_map=chunk_map,
        models_used=list(result.models_used),
        spend=result.spend,
    )
    atomic_write_text(target_dir / "source-manifest.json", manifest.model_dump_json(indent=2))
    return manifest
