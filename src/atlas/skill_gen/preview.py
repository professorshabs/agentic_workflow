"""Pre-flight extraction and preview formatter for `atlas generate-skill` (zero model calls)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .chunk import chunk_units, estimate_tokens, select_units
from .config import load_skill_gen_config
from .extract_md import extract_markdown
from .extract_pdf import extract_pdf
from .pipeline import load_prior_spend
from .resolve import (
    check_destination,
    detect_atlas_install_root,
    normalize_slug,
    propose_slug,
    resolve_source,
    validate_slug,
)
from .schemas import PreviewReport, SourceDoc, SourceUnit

_ATLAS_REPO_ROOT = detect_atlas_install_root(Path(__file__))


def _describe_route(cfg: dict[str, Any], role: str, default_primary: str) -> str:
    backends = cfg.get("backends") or {}
    bcfg = backends.get(role) if isinstance(backends, dict) else None
    roles = cfg.get("roles") or {}
    fallback_models = roles.get(role) if isinstance(roles, dict) else None
    fb_label = (
        str(fallback_models[0])
        if isinstance(fallback_models, list) and fallback_models
        else "openrouter fallback"
    )
    if isinstance(bcfg, dict) and bcfg.get("type") == "harness":
        prov = str(bcfg.get("provider") or "harness")
        model = str(bcfg.get("model") or default_primary)
        par = f" x{bcfg['max_parallel']}" if bcfg.get("max_parallel") else ""
        return f"{prov}/{model}{par} -> {fb_label}"
    if isinstance(fallback_models, list) and fallback_models:
        return str(fallback_models[0])
    return default_primary


# Cost model calibrated on the two M5 runs (usage/ledger.jsonl, 2026-12-01): llm-evals
# (74,436 source tokens, 11 chunks, $2.09 API-equivalent) and Fundamentals of Data
# Engineering (214,831 tokens, 30 chunks + 3 reduce calls, $5.14). The midpoint lands within
# about 12% of both; the band is -25% / +30%.
_PROMPT_TOKENS_PER_CALL = 1_500  # Atlas system prompt and wrapper
_HARNESS_CALL_OVERHEAD_TOKENS = 15_000  # context `agy` / `claude` add to every call
_DISTILL_OUTPUT_PER_CHUNK = 5_000  # notes JSON plus reasoning
_NOTES_TOKENS_PER_CHUNK = 3_000
_REDUCE_GROUP_TOKENS = 30_000
_REDUCE_OUTPUT_TOKENS = 10_000
_SYNTH_EXTRA_INPUT_TOKENS = 5_000
_SYNTH_OUTPUT_TOKENS = 12_000


def _price(
    pricing: dict[str, Any] | None, key: str, default: tuple[float, float]
) -> tuple[float, float]:
    entry = (pricing or {}).get(key)
    if not isinstance(entry, dict):
        return default
    return float(entry.get("input", default[0])), float(entry.get("output", default[1]))


def _estimate_api_cost_range(
    *,
    total_tokens: int,
    chunk_count: int,
    needs_outline_fallback: bool,
    harness_overhead_tokens: int = 0,
    synth_input_tokens: int = 60_000,
    pricing: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """API-equivalent `(low_usd, high_usd)` at list prices for the configured routes.

    `harness_overhead_tokens` is the context a harness CLI adds to each distill call
    (`_HARNESS_CALL_OVERHEAD_TOKENS` for `agy`/`claude`, 0 for OpenRouter). Prices come from the
    config's `pricing` table (`gemini-4-neon` for distill, `opus` for synth) when present.
    """
    if total_tokens <= 0 or chunk_count <= 0:
        return 0.0, 0.0
    d_in, d_out = _price(pricing, "gemini-4-neon", (3.0, 15.0))
    s_in, s_out = _price(pricing, "opus", (4.0, 20.0))
    per_call = _PROMPT_TOKENS_PER_CALL + max(0, harness_overhead_tokens)
    notes = chunk_count * _NOTES_TOKENS_PER_CHUNK
    reduce_calls = math.ceil(notes / _REDUCE_GROUP_TOKENS) if notes > synth_input_tokens else 0
    distill_calls = chunk_count + reduce_calls
    distill_in = total_tokens + reduce_calls * _REDUCE_GROUP_TOKENS + distill_calls * per_call
    distill_out = chunk_count * _DISTILL_OUTPUT_PER_CHUNK + reduce_calls * _REDUCE_OUTPUT_TOKENS
    synth_in = min(notes, synth_input_tokens) + _SYNTH_EXTRA_INPUT_TOKENS
    mid = (
        distill_in * d_in + distill_out * d_out + synth_in * s_in + _SYNTH_OUTPUT_TOKENS * s_out
    ) / 1_000_000
    if needs_outline_fallback:
        mid += ((20_000 + per_call) * d_in + 4_000 * d_out) / 1_000_000
    return round(mid * 0.75, 2), round(mid * 1.3, 2)


def source_display_path(resolved: Path, library_root: Path | None) -> str:
    """How a source is shown in previews and the ledger: relative to its library, else `~/...`."""
    return _display_path_for(resolved, library_root)


def _display_path_for(resolved: Path, library_root: Path | None) -> str:
    if library_root is not None:
        try:
            return resolved.relative_to(library_root.resolve()).as_posix()
        except ValueError:
            pass
    try:
        return "~/" + resolved.relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def build_preview(
    query: str,
    *,
    router_cfg: dict[str, Any],
    config_path: Path,
    skills_cfg: dict[str, Any] | None = None,
    name_override: str | None = None,
    out_dir: Path | None = None,
    pages: str | None = None,
    sections: str | None = None,
    from_run: Path | None = None,
    atlas_repo_root: Path | None = None,
) -> PreviewReport:
    """Resolve source(s), extract text, detect structure, chunk, and build `PreviewReport`."""
    sg_cfg, cfg_warnings = load_skill_gen_config(router_cfg)
    warnings = list(cfg_warnings)
    blocking: list[str] = []
    repo_root = atlas_repo_root or _ATLAS_REPO_ROOT
    active_skills_cfg = (
        skills_cfg if skills_cfg is not None else dict(router_cfg.get("skills") or {})
    )

    routes = {
        "skill_outline": _describe_route(
            router_cfg, "skill_outline", "antigravity/gemini-4-neon-medium"
        ),
        "skill_distill": _describe_route(
            router_cfg, "skill_distill", "antigravity/gemini-4-neon-medium x3"
        ),
        "skill_synth": _describe_route(router_cfg, "skill_synth", "claude_code/opus"),
    }

    res = resolve_source(query, sg_cfg.library_dirs)
    if res.kind in {"not_found", "ambiguous", "pdf_folder"} or res.path is None:
        blocking.append(res.message or f"Could not resolve source: {query}")
        return PreviewReport(
            config_path=str(config_path),
            source_query=query,
            warnings=warnings,
            blocking_errors=blocking,
            routes=routes,
            max_cost_usd=sg_cfg.max_cost_usd,
        )

    source_path = res.path
    docs: list[SourceDoc] = []
    units: list[SourceUnit] = []
    needs_outline_fallback = False

    try:
        if res.kind == "pdf":
            if sections is not None:
                # Extract first, then filter units by `--sections`.
                doc, _pages, units, needs_outline_fallback, ext_warns = extract_pdf(
                    source_path,
                    display_path=_display_path_for(source_path, res.library_root),
                    pages_spec=None,
                    min_pdf_coverage=sg_cfg.min_pdf_coverage,
                )
            else:
                doc, _pages, units, needs_outline_fallback, ext_warns = extract_pdf(
                    source_path,
                    display_path=_display_path_for(source_path, res.library_root),
                    pages_spec=pages,
                    min_pdf_coverage=sg_cfg.min_pdf_coverage,
                )
            docs = [doc]
            warnings.extend(ext_warns)

            if doc.coverage is not None and doc.coverage < sg_cfg.min_pdf_coverage:
                blocking.append(
                    f"PDF coverage {doc.coverage:.0%} is below {sg_cfg.min_pdf_coverage:.0%}; "
                    f"this PDF needs OCR first (for example `ocrmypdf in.pdf out.pdf`)."
                )
        else:
            if pages is not None:
                blocking.append("`--pages` is only supported for PDF sources.")
            docs, units, ext_warns = extract_markdown(
                source_path,
                chunk_chars_threshold=sg_cfg.chunk_tokens * 4,
            )
            warnings.extend(ext_warns)
    except (RuntimeError, ValueError, OSError) as exc:
        blocking.append(str(exc))
        return PreviewReport(
            config_path=str(config_path),
            source_query=query,
            resolved_paths=[str(source_path)],
            source_kind="pdf" if res.kind == "pdf" else "markdown",
            docs=docs,
            warnings=warnings,
            blocking_errors=blocking,
            routes=routes,
            max_cost_usd=sg_cfg.max_cost_usd,
        )

    selection_summary: str | None = None
    if pages is not None:
        selection_summary = f"--pages {pages}"
    if sections is not None:
        try:
            units = select_units(units, sections)
            selection_summary = f"--sections {sections}"
        except ValueError as exc:
            blocking.append(str(exc))

    units_with_tokens = [
        u.model_copy(update={"estimated_tokens": estimate_tokens(u.text)}) for u in units
    ]
    chunks = chunk_units(
        units_with_tokens,
        chunk_tokens=sg_cfg.chunk_tokens,
        chunk_max_bytes=sg_cfg.chunk_max_bytes,
    )
    total_tokens = sum(c.estimated_tokens for c in chunks)

    if total_tokens == 0 or not chunks:
        blocking.append("No usable text extracted after filtering; nothing to generate.")
    if total_tokens > sg_cfg.max_source_tokens:
        blocking.append(
            f"Selected source is ~{total_tokens:,} tokens, exceeding max_source_tokens="
            f"{sg_cfg.max_source_tokens:,}. Pass `--pages A-B` or `--sections ...` to select "
            "a smaller range."
        )

    slug_err: str | None = None
    if name_override is not None:
        slug = name_override.strip()
        if "_" in slug:
            suggested_alt = normalize_slug(slug)
            slug_err = (
                f"Invalid skill slug '{slug}': underscores are not allowed "
                f"(try `--name {suggested_alt}`)."
            )
        else:
            slug_err = validate_slug(slug)
    else:
        fallback = source_path.stem if source_path.is_file() else source_path.name
        slug, slug_warns = propose_slug(docs, fallback)
        warnings.extend(slug_warns)
        slug_err = validate_slug(slug)

    if slug_err:
        blocking.append(slug_err)

    dest_path, dest_warns, dest_errs = check_destination(
        slug or "invalid",
        out_dir=out_dir,
        skill_gen_cfg=sg_cfg,
        skills_cfg=active_skills_cfg,
        source_path=source_path,
        atlas_repo_root=repo_root,
    )
    warnings.extend(dest_warns)
    blocking.extend(dest_errs)

    distill_backend = (router_cfg.get("backends") or {}).get("skill_distill")
    harness_distill = isinstance(distill_backend, dict) and distill_backend.get("type") == "harness"
    raw_pricing = router_cfg.get("pricing")
    cost_low, cost_high = _estimate_api_cost_range(
        total_tokens=total_tokens,
        chunk_count=len(chunks),
        needs_outline_fallback=needs_outline_fallback,
        harness_overhead_tokens=_HARNESS_CALL_OVERHEAD_TOKENS if harness_distill else 0,
        synth_input_tokens=sg_cfg.synth_input_tokens,
        pricing=raw_pricing if isinstance(raw_pricing, dict) else None,
    )
    prior_spend = load_prior_spend(from_run)
    remaining_cap = (
        max(0.0, round(sg_cfg.max_cost_usd - prior_spend.billed_cost_usd, 6))
        if from_run is not None
        else None
    )

    return PreviewReport(
        config_path=str(config_path),
        source_query=query,
        resolved_paths=[d.display_path for d in docs] or [str(source_path)],
        source_kind="pdf" if res.kind == "pdf" else "markdown",
        docs=docs,
        units=units_with_tokens,
        chunks=chunks,
        total_source_tokens=total_tokens,
        suggested_slug=slug,
        destination=str(dest_path),
        warnings=warnings,
        blocking_errors=blocking,
        selection_summary=selection_summary,
        routes=routes,
        max_cost_usd=sg_cfg.max_cost_usd,
        prior_billed_cost_usd=prior_spend.billed_cost_usd,
        remaining_cost_usd=remaining_cap,
        estimated_api_cost_low_usd=cost_low,
        estimated_api_cost_high_usd=cost_high,
        needs_outline_fallback=needs_outline_fallback,
    )


def format_preview(report: PreviewReport) -> str:
    """Render a clean human-readable preview of `PreviewReport` for CLI/TUI output."""
    lines: list[str] = [
        f"Config: {report.config_path}",
        f"Query:  {report.source_query}",
        f"Files:  {len(report.docs)} ({report.source_kind})",
    ]
    if report.selection_summary:
        lines.append(f"Selection: {report.selection_summary}")

    if report.source_kind == "pdf" and report.docs:
        doc = report.docs[0]
        cov = f"{doc.coverage:.0%}" if doc.coverage is not None else "n/a"
        lines.append(
            f"PDF:    {doc.usable_pages}/{doc.page_count} usable pages ({cov}) · "
            f"bookmarks: {doc.bookmark_status}"
            + (f" ({doc.bookmark_reason})" if doc.bookmark_reason else "")
        )
        if doc.formula_heavy_pages:
            lines.append(f"Formula-heavy pages: {len(doc.formula_heavy_pages)}")
    elif report.source_kind == "markdown":
        nav = next((d.nav_file for d in report.docs if d.nav_file), None)
        lines.append(
            f"Markdown: {len(report.docs)} file(s), {len(report.units)} unit(s)"
            + (f", nav: {nav}" if nav else "")
        )

    lines.append(
        f"Chunks: {len(report.chunks)} across {len(report.units)} unit(s) · "
        f"~{report.total_source_tokens:,} tokens"
    )
    if report.units:
        lines.append("Structure:")
        for unit in report.units[:25]:
            lines.append(
                f"  {unit.index:>2}. {unit.title} {unit.provenance} "
                f"(~{unit.estimated_tokens:,} tok)"
            )
        if len(report.units) > 25:
            lines.append(f"  ... (+{len(report.units) - 25} more units)")

    lines.append(
        f"Routes: outline={report.routes.get('skill_outline', '')} | "
        f"distill={report.routes.get('skill_distill', '')} | "
        f"synth={report.routes.get('skill_synth', '')}"
    )
    cost_line = (
        f"Cost:   est. API-equivalent ${report.estimated_api_cost_low_usd:.2f}–"
        f"${report.estimated_api_cost_high_usd:.2f} (cap: ${report.max_cost_usd:.2f}"
    )
    if report.remaining_cost_usd is not None:
        cost_line += (
            f"; spent: ${report.prior_billed_cost_usd:.2f}, "
            f"remaining: ${report.remaining_cost_usd:.2f}"
        )
    cost_line += ")"
    lines.append(cost_line)
    lines.append(f"Slug:   {report.suggested_slug or '(invalid)'}")
    lines.append(f"Target: {report.destination or '(none)'}")

    for warn in report.warnings:
        lines.append(f"WARN:   {warn}")
    for err in report.blocking_errors:
        lines.append(f"ERROR:  {err}")

    return "\n".join(lines)
