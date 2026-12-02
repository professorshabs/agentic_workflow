"""Configuration loading and validation for `skill_gen`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field, field_validator

from atlas.schemas import StrictModel


def _check_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"skill_gen.{name} must be an integer >= {minimum}")
    if value < minimum:
        raise ValueError(f"skill_gen.{name} must be >= {minimum}")
    return value


def _check_float(value: Any, name: str, *, minimum: float, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"skill_gen.{name} must be a number")
    num = float(value)
    if num < minimum or (maximum is not None and num > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"skill_gen.{name} must be in {bound}")
    return num


class SkillGenConfig(StrictModel):
    """Validated settings from the top-level `skill_gen:` YAML block."""

    library_dirs: list[str] = Field(default_factory=list)
    output_dir: str = "~/Documents/skills"
    max_source_tokens: int = 400_000
    min_pdf_coverage: float = 0.8
    chunk_tokens: int = 12_000
    chunk_max_bytes: int = 98_304
    synth_input_tokens: int = 60_000
    max_cost_usd: float = 5.0
    verbatim_max_words: int = 25

    @field_validator("library_dirs", mode="before")
    @classmethod
    def _validate_library_dirs(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if not isinstance(v, list) or not all(isinstance(item, str) and item.strip() for item in v):
            raise ValueError("skill_gen.library_dirs must be a list of non-empty path strings")
        return [item.strip() for item in v]

    @field_validator("output_dir", mode="before")
    @classmethod
    def _validate_output_dir(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("skill_gen.output_dir must be a non-empty directory string")
        return v.strip()

    @field_validator("max_source_tokens", mode="before")
    @classmethod
    def _val_max_source_tokens(cls, v: Any) -> int:
        return _check_int(v, "max_source_tokens", minimum=1_000)

    @field_validator("min_pdf_coverage", mode="before")
    @classmethod
    def _val_min_pdf_coverage(cls, v: Any) -> float:
        num = _check_float(v, "min_pdf_coverage", minimum=0.0, maximum=1.0)
        if num <= 0.0:
            raise ValueError("skill_gen.min_pdf_coverage must be > 0.0 and <= 1.0")
        return num

    @field_validator("chunk_tokens", mode="before")
    @classmethod
    def _val_chunk_tokens(cls, v: Any) -> int:
        return _check_int(v, "chunk_tokens", minimum=200)

    @field_validator("chunk_max_bytes", mode="before")
    @classmethod
    def _val_chunk_max_bytes(cls, v: Any) -> int:
        return _check_int(v, "chunk_max_bytes", minimum=4_096)

    @field_validator("synth_input_tokens", mode="before")
    @classmethod
    def _val_synth_input_tokens(cls, v: Any) -> int:
        return _check_int(v, "synth_input_tokens", minimum=1_000)

    @field_validator("max_cost_usd", mode="before")
    @classmethod
    def _val_max_cost_usd(cls, v: Any) -> float:
        num = _check_float(v, "max_cost_usd", minimum=0.0)
        if num <= 0.0:
            raise ValueError("skill_gen.max_cost_usd must be > 0")
        return num

    @field_validator("verbatim_max_words", mode="before")
    @classmethod
    def _val_verbatim_max_words(cls, v: Any) -> int:
        return _check_int(v, "verbatim_max_words", minimum=5)


def validate_skill_gen_config(raw: Any) -> tuple[SkillGenConfig, list[str]]:
    """Validate `skill_gen` mapping and return `(config, non_fatal_warnings)`."""
    if not isinstance(raw, dict):
        raise ValueError("'skill_gen' must be a mapping")
    parsed = SkillGenConfig.model_validate(raw)
    warnings: list[str] = []
    for raw_dir in parsed.library_dirs:
        expanded = Path(raw_dir).expanduser()
        if not expanded.is_dir():
            warnings.append(f"skill_gen.library_dirs folder not found: {raw_dir}")
    return parsed, warnings


def load_skill_gen_config(cfg: dict[str, Any]) -> tuple[SkillGenConfig, list[str]]:
    """Load `skill_gen` from a full Atlas YAML config dict (with defaults when omitted)."""
    raw = cfg.get("skill_gen")
    if raw is None:
        return SkillGenConfig(), []
    return validate_skill_gen_config(raw)
