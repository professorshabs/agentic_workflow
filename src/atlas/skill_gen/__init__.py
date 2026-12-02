"""Document-to-skill generator package (`atlas generate-skill`)."""

from __future__ import annotations

from .config import SkillGenConfig, load_skill_gen_config, validate_skill_gen_config
from .install import cleanup_stale_staging, format_activation_yaml, install_skill
from .pipeline import load_prior_spend, make_skill_gen_router, run_skill_gen_pipeline
from .preview import build_preview, format_preview, source_display_path
from .render import render_skill
from .resolve import ResolveResult, resolve_source
from .schemas import (
    Chunk,
    GroupDigest,
    Outline,
    PageSpan,
    PipelineResult,
    PreviewReport,
    SectionNotes,
    SkillDraft,
    SkillGenManifest,
    SkillGenSpend,
    SourceDoc,
    SourceUnit,
    ValidationIssue,
    ValidationReport,
)
from .validate import validate_skill_dir

__all__ = [
    "Chunk",
    "GroupDigest",
    "Outline",
    "PageSpan",
    "PipelineResult",
    "PreviewReport",
    "ResolveResult",
    "SectionNotes",
    "SkillDraft",
    "SkillGenConfig",
    "SkillGenManifest",
    "SkillGenSpend",
    "SourceDoc",
    "SourceUnit",
    "ValidationIssue",
    "ValidationReport",
    "build_preview",
    "cleanup_stale_staging",
    "format_activation_yaml",
    "format_preview",
    "source_display_path",
    "install_skill",
    "load_prior_spend",
    "load_skill_gen_config",
    "make_skill_gen_router",
    "render_skill",
    "resolve_source",
    "run_skill_gen_pipeline",
    "validate_skill_dir",
    "validate_skill_gen_config",
]
