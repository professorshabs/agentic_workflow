"""Effort levels for the chat model, and how long a turn took.

Claude Code takes `--effort low|medium|high|xhigh|max` (its `/effort` command and status bar
show the level). agy names the level in the model id (`gemini-4-neon-high`) and shows it next
to the model ("Gemini 4 Neon · high"), so for agy a level picks the model variant. Gemma and
OpenRouter models have no effort levels here. Atlas's default is `medium` (`chat.effort`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .models import AGY_FALLBACK_MODELS, resolve_harness_model

EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
_AGY_LEVEL_RE = re.compile(r"^(?P<base>.+)-(?P<level>low|medium|high|xhigh|max)$")


def _known_agy_ids() -> set[str]:
    from .models import _DISCOVERED_AGY_CACHE

    ids = {m.id for m in AGY_FALLBACK_MODELS}
    ids.update(m.id for m in _DISCOVERED_AGY_CACHE or [])
    return ids


def _agy_parts(driver: str) -> tuple[str, str] | None:
    """`(base id, level)` for an agy model whose id ends in a level, else None."""
    spec = resolve_harness_model(driver)
    if spec is None or spec[0] != "agy":
        return None
    match = _AGY_LEVEL_RE.match(spec[1])
    return (match["base"], match["level"]) if match else None


def agy_level(driver: str) -> str | None:
    """The level an agy model's id names (`carbon-high` -> high), else None."""
    parts = _agy_parts(driver)
    return parts[1] if parts is not None else None


def explicit_agy_level(driver: str) -> str | None:
    """The effort level only when `driver` itself ends with `-low|-medium|-high|-xhigh|-max`
    (so `carbon-high` -> `high`, while effort-free `neon` or `claude-opus-5-5` -> None)."""
    if _agy_parts(driver) is None:
        return None
    match = _AGY_LEVEL_RE.match(driver.strip().lower())
    return match["level"] if match else None


def bar_model_label(driver: str) -> str:
    """The actual model name shown next to its effort level, without any effort tag
    ("Gemma 4", "Claude Sonnet 5.5", "Gemini 4 Neon", ...)."""
    from .models import GEMMA_LABEL, format_model_display, strip_effort_from_label

    cleaned = driver.strip()
    if cleaned.lower() == "gemma":
        return GEMMA_LABEL
    if resolve_harness_model(cleaned) is None:
        return cleaned
    return strip_effort_from_label(format_model_display(cleaned))


def effort_levels_for(driver: str) -> tuple[str, ...]:
    """The effort levels `driver` offers (empty: it has none)."""
    spec = resolve_harness_model(driver)
    if spec is None:
        return ()
    if spec[0] == "claude_code":
        return EFFORT_LEVELS
    parts = _agy_parts(driver)
    if parts is None:
        return ()
    known = _known_agy_ids()
    return tuple(level for level in EFFORT_LEVELS if f"{parts[0]}-{level}" in known)


def agy_model_for_effort(driver: str, level: str) -> str | None:
    """The agy model id for `driver` at `level`, or None when there is no such variant."""
    parts = _agy_parts(driver)
    if parts is None:
        return None
    candidate = f"{parts[0]}-{level}"
    return candidate if candidate in _known_agy_ids() else None


def nearest_effort(target: str, offered: Sequence[str]) -> str:
    """`target` if `offered` supports it, else the closest level in `offered` along
    `EFFORT_LEVELS` (e.g. `max` -> `xhigh` on Neon, `xhigh` -> `high` on Carbon); `target`
    unchanged when nothing is offered."""
    if target in offered or not offered:
        return target
    if target in EFFORT_LEVELS:
        target_idx = EFFORT_LEVELS.index(target)
        ranked = sorted(
            (lvl for lvl in offered if lvl in EFFORT_LEVELS),
            key=lambda lvl: (abs(EFFORT_LEVELS.index(lvl) - target_idx), EFFORT_LEVELS.index(lvl)),
        )
        if ranked:
            return ranked[0]
    return DEFAULT_EFFORT if DEFAULT_EFFORT in offered else offered[0]


def effort_label(driver: str, effort: str | None) -> str | None:
    """The level to show for `driver`: an agy model's own level, the session's for Claude
    Code (default medium), None for models without levels."""
    parts = _agy_parts(driver)
    if parts is not None:
        return parts[1]
    if effort_levels_for(driver):
        return effort or DEFAULT_EFFORT
    return None


def format_duration(seconds: float) -> str:
    """8.4s, 1m 23s, 1h 02m."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    whole = int(round(seconds))
    if whole < 3600:
        return f"{whole // 60}m {whole % 60:02d}s"
    return f"{whole // 3600}h {(whole % 3600) // 60:02d}m"


__all__ = [
    "DEFAULT_EFFORT",
    "EFFORT_LEVELS",
    "agy_level",
    "bar_model_label",
    "agy_model_for_effort",
    "effort_label",
    "effort_levels_for",
    "explicit_agy_level",
    "format_duration",
    "nearest_effort",
]
