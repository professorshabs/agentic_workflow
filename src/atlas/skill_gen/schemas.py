"""Strict Pydantic contracts for Atlas's document-to-skill generator (`skill_gen`)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from atlas.schemas import StrictModel


class PageSpan(StrictModel):
    """Extracted text and quality metrics for one physical PDF page."""

    page_index: int  # 0-based physical index
    page_label: str  # printed label when available, else 1-based str
    text: str
    char_count: int
    symbol_ratio: float
    bad_glyphs: int
    is_empty: bool
    is_formula_heavy: bool


class SourceDoc(StrictModel):
    """Metadata and extraction summary for one resolved input document."""

    path: str
    display_path: str
    kind: Literal["pdf", "markdown"]
    sha256: str
    title: str | None = None
    author: str | None = None
    source_url: str | None = None
    page_count: int | None = None
    usable_pages: int | None = None
    coverage: float | None = None
    bookmark_status: Literal["used", "rejected", "none"] = "none"
    bookmark_reason: str | None = None
    formula_heavy_pages: list[str] = Field(default_factory=list)
    nav_file: str | None = None
    dropped_embeds: list[str] = Field(default_factory=list)


class SourceUnit(StrictModel):
    """Logical section/chapter/file unit before prompt-sized chunk splitting."""

    unit_id: str
    index: int  # 1-based display index for `--sections`
    title: str
    source_path: str
    provenance: str
    text: str
    page_labels: list[str] = Field(default_factory=list)
    heading: str | None = None
    source_url: str | None = None
    author: str | None = None
    estimated_tokens: int = 0


class Chunk(StrictModel):
    """Prompt-sized piece of a `SourceUnit` bounded by tokens and UTF-8 bytes."""

    chunk_id: str
    unit_id: str
    unit_index: int
    chunk_index: int
    title: str
    source_path: str
    provenance: str
    text: str
    estimated_tokens: int
    prompt_bytes: int


class PreviewReport(StrictModel):
    """Dry-run / pre-flight summary produced before any LLM call."""

    config_path: str
    source_query: str
    resolved_paths: list[str] = Field(default_factory=list)
    source_kind: Literal["pdf", "markdown"] = "markdown"
    docs: list[SourceDoc] = Field(default_factory=list)
    units: list[SourceUnit] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    total_source_tokens: int = 0
    suggested_slug: str = ""
    destination: str = ""
    warnings: list[str] = Field(default_factory=list)
    blocking_errors: list[str] = Field(default_factory=list)
    selection_summary: str | None = None
    routes: dict[str, str] = Field(default_factory=dict)
    max_cost_usd: float = 5.0
    prior_billed_cost_usd: float = 0.0
    remaining_cost_usd: float | None = None
    estimated_api_cost_low_usd: float = 0.0
    estimated_api_cost_high_usd: float = 0.0
    needs_outline_fallback: bool = False


class OutlineSection(StrictModel):
    """One section/chapter boundary inferred when bookmarks are missing/rejected."""

    title: str
    start_page: int
    end_page: int


class Outline(StrictModel):
    """Structured outline returned by `skill_outline`."""

    sections: list[OutlineSection] = Field(default_factory=list)


class ConceptNote(StrictModel):
    """Distilled concept/definition grounded to chunk IDs."""

    term: str
    definition: str
    refs: list[str] = Field(default_factory=list)


class ProcedureNote(StrictModel):
    """Distilled step-by-step procedure grounded to chunk IDs."""

    name: str
    steps: list[str] = Field(default_factory=list)
    refs: list[str] = Field(default_factory=list)


class DecisionRuleNote(StrictModel):
    """Actionable heuristic (`when X -> do Y because Z`) grounded to chunk IDs."""

    when: str
    do: str
    because: str
    refs: list[str] = Field(default_factory=list)


class PitfallNote(StrictModel):
    """Failure mode or anti-pattern grounded to chunk IDs."""

    text: str
    refs: list[str] = Field(default_factory=list)


class ExampleNote(StrictModel):
    """Short code (<= 30 lines) or prose example grounded to chunk IDs."""

    kind: Literal["code", "prose"]
    text: str
    refs: list[str] = Field(default_factory=list)


class SectionNotes(StrictModel):
    """Structured distillation output for one chunk or reduced group."""

    chunk_ids: list[str] = Field(default_factory=list)
    title: str
    summary: str
    concepts: list[ConceptNote] = Field(default_factory=list)
    procedures: list[ProcedureNote] = Field(default_factory=list)
    decision_rules: list[DecisionRuleNote] = Field(default_factory=list)
    pitfalls: list[PitfallNote] = Field(default_factory=list)
    examples: list[ExampleNote] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)


class GroupDigest(StrictModel):
    """Reduced chapter/folder group notes saved when raw notes exceed `synth_input_tokens`."""

    group_id: str
    title: str
    unit_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    prompt_sha256: str = ""
    notes_sha256: str = ""
    notes: SectionNotes


class SkillDraft(StrictModel):
    """Top-level `SKILL.md` fields and overview synthesized by `skill_synth`."""

    description: str
    when_to_use: list[str] = Field(default_factory=list)
    core_ideas: list[str] = Field(default_factory=list)
    decision_rules: list[str] = Field(default_factory=list)
    workflow: list[str] = Field(default_factory=list)
    pitfalls: list[str] = Field(default_factory=list)
    section_blurbs: dict[str, str] = Field(default_factory=dict)
    overview_markdown: str


class ChunkRecord(StrictModel):
    """Cached per-chunk distillation record persisted under `runs/<run-id>/skill_gen/chunks/`."""

    chunk_id: str
    unit_id: str
    prompt_sha256: str
    role: str
    used_model: str
    notes: SectionNotes


class SkillGenSpend(StrictModel):
    """Cumulative spend recorded across run attempts (`--from-run` deducts `billed_cost_usd`)."""

    billed_cost_usd: float = 0.0
    api_equivalent_cost_usd: float = 0.0
    call_count: int = 0


class PipelineResult(StrictModel):
    """Output of M2 model stages ready for M3 rendering, validation, and installation."""

    run_dir: str
    preview: PreviewReport
    outline: Outline | None = None
    section_notes: list[SectionNotes] = Field(default_factory=list)
    group_digests: list[GroupDigest] = Field(default_factory=list)
    draft: SkillDraft
    spend: SkillGenSpend
    resumed_chunks: int = 0
    new_chunks: int = 0
    models_used: list[str] = Field(default_factory=list)
    usage_summary: dict[str, Any] = Field(default_factory=dict)


class ValidationIssue(StrictModel):
    """Single validation finding emitted by `validate_skill_dir`."""

    severity: Literal["error", "warning"]
    code: str
    path: str
    message: str


class ValidationReport(StrictModel):
    """Result of validating a rendered skill directory against Agent Skills & safety rules."""

    passed: bool
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)


class ManifestSource(StrictModel):
    """Sanitized source record inside `source-manifest.json` (no absolute home paths)."""

    display_path: str
    kind: Literal["pdf", "markdown"]
    sha256: str
    title: str | None = None
    author: str | None = None
    source_url: str | None = None
    page_count: int | None = None
    usable_pages: int | None = None
    coverage: float | None = None


class ManifestChunkEntry(StrictModel):
    """Chunk provenance entry stored inside `source-manifest.json`."""

    unit_id: str
    provenance: str
    section_file: str


class SkillGenManifest(StrictModel):
    """Provenance manifest (`source-manifest.json`) written beside `SKILL.md`."""

    slug: str
    generated_by: str = "atlas generate-skill"
    atlas_run: str
    source_kind: Literal["pdf", "markdown"]
    source_sha256: str
    sources: list[ManifestSource] = Field(default_factory=list)
    extraction_stats: dict[str, int | float | str | None] = Field(default_factory=dict)
    chunk_map: dict[str, ManifestChunkEntry] = Field(default_factory=dict)
    models_used: list[str] = Field(default_factory=list)
    spend: SkillGenSpend = Field(default_factory=SkillGenSpend)
