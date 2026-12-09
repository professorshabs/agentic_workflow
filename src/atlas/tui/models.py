"""Unified Claude Code and Antigravity (AGY) model catalog and resolver for Atlas TUI."""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from atlas.harnesses import AntigravityCLIAdapter


@dataclass(frozen=True)
class HarnessModelSpec:
    """Descriptor for one selectable Claude Code or AGY model."""

    id: str
    provider: Literal["claude_code", "agy"]
    model: str
    label: str
    description: str = ""


CLAUDE_CODE_MODELS: tuple[HarnessModelSpec, ...] = (
    HarnessModelSpec("sonnet", "claude_code", "sonnet", "Sonnet", "Claude Sonnet (claude CLI)"),
    HarnessModelSpec("opus", "claude_code", "opus", "Opus", "Claude Opus (claude CLI)"),
    HarnessModelSpec("haiku", "claude_code", "haiku", "Haiku", "Claude Haiku (claude CLI)"),
    HarnessModelSpec("fable", "claude_code", "fable", "Fable", "Claude Fable (claude CLI)"),
)

def _agy(mid: str, label: str) -> HarnessModelSpec:
    return HarnessModelSpec(mid, "agy", mid, label, "Antigravity CLI (agy)")


AGY_FALLBACK_MODELS: tuple[HarnessModelSpec, ...] = (
    _agy("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
    _agy("gemini-4-neon-high", "Gemini 4 Neon (High)"),
    _agy("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)"),
    _agy("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
    _agy("gemini-4-carbon-medium", "Gemini 4 Carbon (Medium)"),
    _agy("gemini-4-carbon-high", "Gemini 4 Carbon (High)"),
    _agy("gemini-4-carbon-low", "Gemini 4 Carbon (Low)"),
    _agy("gemini-4-hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),
    _agy("gemini-4-hydrogen-high", "Gemini 4 Hydrogen (High)"),
    _agy("gemini-4-hydrogen-xhigh", "Gemini 4 Hydrogen (XHigh)"),
    _agy("gemini-4-hydrogen-low", "Gemini 4 Hydrogen (Low)"),
    _agy("gemini-pro-orchestrator-neon", "Orchestrator (Neon)"),
    _agy("gemini-pro-orchestrator", "Orchestrator (Carbon)"),
    _agy("gemini-pro-orchestrator-argon", "Orchestrator (Argon)"),
    _agy("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
    _agy("claude-opus-5-5-medium", "Claude Opus 5.5 (Medium)"),
    _agy("claude-opus-5-5-low", "Claude Opus 5.5 (Low)"),
    _agy("claude-sonnet-5-5-high", "Claude Sonnet 5.5 (High)"),
    _agy("claude-sonnet-5-5-medium", "Claude Sonnet 5.5 (Medium)"),
    _agy("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)"),
)

_ALIAS_TO_SPEC: dict[str, tuple[str, str, str]] = {
    # Claude Code aliases
    "sonnet": ("claude_code", "sonnet", "sonnet"),
    "opus": ("claude_code", "opus", "opus"),
    "haiku": ("claude_code", "haiku", "haiku"),
    "fable": ("claude_code", "fable", "fable"),
    # AGY short aliases
    "neon": ("agy", "gemini-4-neon-medium", "neon-medium"),
    "neon-low": ("agy", "gemini-4-neon-low", "neon-low"),
    "neon-medium": ("agy", "gemini-4-neon-medium", "neon-medium"),
    "neon-high": ("agy", "gemini-4-neon-high", "neon-high"),
    "neon-xhigh": ("agy", "gemini-4-neon-xhigh", "neon-xhigh"),
    "carbon": ("agy", "gemini-4-carbon-medium", "carbon-medium"),
    "carbon-low": ("agy", "gemini-4-carbon-low", "carbon-low"),
    "carbon-medium": ("agy", "gemini-4-carbon-medium", "carbon-medium"),
    "carbon-high": ("agy", "gemini-4-carbon-high", "carbon-high"),
    "hydrogen": ("agy", "gemini-4-hydrogen-medium", "hydrogen-medium"),
    "hydrogen-low": ("agy", "gemini-4-hydrogen-low", "hydrogen-low"),
    "hydrogen-medium": ("agy", "gemini-4-hydrogen-medium", "hydrogen-medium"),
    "hydrogen-high": ("agy", "gemini-4-hydrogen-high", "hydrogen-high"),
    "hydrogen-xhigh": ("agy", "gemini-4-hydrogen-xhigh", "hydrogen-xhigh"),
    "orchestrator": ("agy", "gemini-pro-orchestrator", "gemini-pro-orchestrator"),
    "orchestrator-carbon": ("agy", "gemini-pro-orchestrator", "gemini-pro-orchestrator"),
    "orchestrator-neon": ("agy", "gemini-pro-orchestrator-neon", "gemini-pro-orchestrator-neon"),
    "orchestrator-argon": ("agy", "gemini-pro-orchestrator-argon", "gemini-pro-orchestrator-argon"),
}

_STATIC_AGY_BY_ID: dict[str, HarnessModelSpec] = {m.id: m for m in AGY_FALLBACK_MODELS}
_STATIC_CLAUDE_BY_ID: dict[str, HarnessModelSpec] = {m.id: m for m in CLAUDE_CODE_MODELS}

_DISPLAY_LABELS: dict[str, str] = {
    **{m.id: m.label for m in CLAUDE_CODE_MODELS},
    **{m.id: m.label for m in AGY_FALLBACK_MODELS},
    "neon": "Neon Medium",
    "neon-low": "Neon Low",
    "neon-medium": "Neon Medium",
    "neon-high": "Neon High",
    "neon-xhigh": "Neon XHigh",
    "carbon": "Carbon Medium",
    "carbon-low": "Carbon Low",
    "carbon-medium": "Carbon Medium",
    "carbon-high": "Carbon High",
    "hydrogen": "Hydrogen Medium",
    "hydrogen-low": "Hydrogen Low",
    "hydrogen-medium": "Hydrogen Medium",
    "hydrogen-high": "Hydrogen High",
    "hydrogen-xhigh": "Hydrogen XHigh",
    "orchestrator": "Orchestrator (Carbon)",
    "orchestrator-carbon": "Orchestrator (Carbon)",
    "orchestrator-neon": "Orchestrator (Neon)",
    "orchestrator-argon": "Orchestrator (Argon)",
}

_DISCOVERED_AGY_CACHE: list[HarnessModelSpec] | None = None


def resolve_harness_model(
    raw: str,
    *,
    extra_agy_models: Sequence[str] = (),
) -> tuple[str, str, str] | None:
    """Resolve a user/config model name to `(provider, model_id, canonical_name)`.

    Returns `None` for non-harness IDs (such as `gemma`, `openrouter/...`, or empty strings).
    """
    cleaned = raw.strip()
    if not cleaned:
        return None
    low = cleaned.lower()

    if low.startswith(("claude:", "claude_code:")):
        _, _, model_id = cleaned.partition(":")
        model_id = model_id.strip()
        return ("claude_code", model_id, model_id) if model_id else None
    if low.startswith(("agy:", "antigravity:")):
        _, _, model_id = cleaned.partition(":")
        model_id = model_id.strip()
        return ("agy", model_id, model_id) if model_id else None
    if low.startswith("acp:"):
        from atlas.harnesses.acp_contracts import ACP_PRESETS

        _, _, preset = cleaned.partition(":")
        preset_id = preset.strip().lower()
        return ("acp", preset_id, f"acp:{preset_id}") if preset_id in ACP_PRESETS else None

    if low in _ALIAS_TO_SPEC:
        return _ALIAS_TO_SPEC[low]

    if low in _STATIC_AGY_BY_ID:
        spec = _STATIC_AGY_BY_ID[low]
        return ("agy", spec.model, spec.id)

    extra_set = {m.strip().lower() for m in extra_agy_models if m.strip()}
    if _DISCOVERED_AGY_CACHE:
        extra_set.update(m.id.lower() for m in _DISCOVERED_AGY_CACHE)
    if low in extra_set or low.startswith(("gemini-", "gemini_")):
        return ("agy", low, low)

    # Reject OpenRouter/LiteLLM paths like `anthropic/claude-...`.
    if "/" in cleaned:
        return None

    if low.startswith("claude-"):
        return ("claude_code", cleaned, cleaned)

    return None


OPENROUTER_PREFIX = "openrouter/"


def known_model_names(extra_agy_models: Sequence[str] = ()) -> list[str]:
    """Every chat model name Atlas knows without asking `agy`: Gemma, the Claude Code and agy
    aliases, the built-in agy ids, and whatever `agy models` listed so far."""
    names = ["gemma", *_ALIAS_TO_SPEC, *_STATIC_AGY_BY_ID]
    if _DISCOVERED_AGY_CACHE:
        names.extend(m.id for m in _DISCOVERED_AGY_CACHE)
    names.extend(m.strip() for m in extra_agy_models if m.strip())
    return list(dict.fromkeys(n.lower() for n in names))


def _close_model_names(low: str, extra_agy_models: Sequence[str]) -> list[str]:
    names = known_model_names(extra_agy_models)
    starts = [n for n in names if n.startswith(low)]
    if starts:
        return sorted(starts, key=len)[:3]
    return difflib.get_close_matches(low, names, n=3, cutoff=0.6)


def unknown_model_message(raw: str, *, extra_agy_models: Sequence[str] = ()) -> str | None:
    """None when `raw` names a chat model Atlas can run (`gemma`, a Claude Code or agy model,
    or an `openrouter/...` id); otherwise what to tell the user, with the closest names."""
    name = raw.strip()
    low = name.lower()
    if not name:
        return "Give a model name, or run `/model` to pick one from the list."
    if low == "gemma":
        return None
    if low.startswith(OPENROUTER_PREFIX):
        if name[len(OPENROUTER_PREFIX) :].strip("/ "):
            return None
        return (
            "An OpenRouter model needs its id after `openrouter/`, "
            "e.g. `openrouter/anthropic/claude-sonnet-5.5`."
        )
    if resolve_harness_model(name, extra_agy_models=extra_agy_models) is not None:
        return None
    if "/" in name and ":" not in name:
        hint = (
            " OpenRouter models start with `openrouter/`: "
            f"did you mean `{OPENROUTER_PREFIX}{name}`?"
        )
    else:
        close = _close_model_names(low, extra_agy_models)
        hint = f" Did you mean {' or '.join(f'`{c}`' for c in close)}?" if close else ""
    return f"Atlas has no model called `{name}`.{hint} Run `/model` to pick one from the list."


def is_harness_model(raw: str, *, extra_agy_models: Sequence[str] = ()) -> bool:
    """True when `raw` resolves to a Claude Code or Antigravity CLI harness model."""
    return resolve_harness_model(raw, extra_agy_models=extra_agy_models) is not None


def format_model_display(raw: str) -> str:
    """Human-friendly display name for a supervisor or harness model identifier."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in _DISPLAY_LABELS:
        return _DISPLAY_LABELS[low]
    if _DISCOVERED_AGY_CACHE:
        for spec in _DISCOVERED_AGY_CACHE:
            if spec.id.lower() == low:
                return spec.label
    resolved = resolve_harness_model(cleaned)
    if resolved is not None:
        prov, model_id, _ = resolved
        if model_id.lower() in _DISPLAY_LABELS:
            return _DISPLAY_LABELS[model_id.lower()]
        return f"{model_id} ({prov})"
    return cleaned


async def discover_available_harness_models(
    agy_adapter: AntigravityCLIAdapter | None = None,
    *,
    refresh: bool = False,
) -> list[HarnessModelSpec]:
    """Return all selectable Claude Code + AGY models, merging live `agy models` output."""
    global _DISCOVERED_AGY_CACHE
    if refresh or _DISCOVERED_AGY_CACHE is None:
        adapter = agy_adapter or AntigravityCLIAdapter()
        live_pairs = await adapter.list_models()
        if live_pairs:
            _DISCOVERED_AGY_CACHE = [
                HarnessModelSpec(
                    id=mid,
                    provider="agy",
                    model=mid,
                    label=label,
                    description="Antigravity CLI (agy)",
                )
                for mid, label in live_pairs
            ]
        else:
            _DISCOVERED_AGY_CACHE = [
                HarnessModelSpec(
                    id=m.id,
                    provider=m.provider,
                    model=m.model,
                    label=m.label,
                    description="Antigravity CLI (agy)",
                )
                for m in AGY_FALLBACK_MODELS
            ]
    return [*CLAUDE_CODE_MODELS, *_DISCOVERED_AGY_CACHE]
