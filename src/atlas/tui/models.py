"""Unified Claude Code and Antigravity (AGY) model catalog and resolver for Atlas TUI."""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from atlas.harnesses import AntigravityCLIAdapter


@dataclass(frozen=True)
class HarnessModelSpec:
    """Descriptor for one selectable Claude Code or AGY model."""

    id: str
    provider: Literal["claude_code", "agy"]
    model: str
    label: str
    description: str = ""


GEMMA_LABEL = "Gemma 4"
GEMMA_DESCRIPTION = "Local (LM Studio / Ollama)"

CLAUDE_CODE_MODELS: tuple[HarnessModelSpec, ...] = (
    HarnessModelSpec("sonnet", "claude_code", "sonnet", "Claude Sonnet 5.5", "Claude Code"),
    HarnessModelSpec("opus", "claude_code", "opus", "Claude Opus 5.5", "Claude Code"),
    HarnessModelSpec("haiku", "claude_code", "haiku", "Claude Haiku 5.5", "Claude Code"),
    HarnessModelSpec("fable", "claude_code", "fable", "Claude Fable 5.2", "Claude Code"),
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

EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
EFFORT_SUFFIX_RE = re.compile(
    r"^(?P<base>.+)-(?P<level>low|medium|high|xhigh|max)$", re.IGNORECASE
)
_EFFORT_SUFFIX_RE = EFFORT_SUFFIX_RE
_LEVEL_ORDER = EFFORT_LEVELS
_LABEL_EFFORT_RE = re.compile(
    r"(?:\s*\((?:low|medium|high|xhigh|max)\)|\s+(?:low|medium|high|xhigh|max))$",
    re.IGNORECASE,
)


def append_display_tag(name: str, tag: str) -> str:
    """Append `tag` in parentheses, merging inside existing trailing parentheses."""
    if name.endswith(")"):
        return f"{name[:-1]}, {tag})"
    return f"{name} ({tag})"

_AGY_BASE_ALIASES: dict[str, str] = {
    "gemini-4-neon": "neon",
    "gemini-4-carbon": "carbon",
    "gemini-4-hydrogen": "hydrogen",
    "gemini-pro-orchestrator-neon": "orchestrator-neon",
    "gemini-pro-orchestrator": "orchestrator-carbon",
    "gemini-pro-orchestrator-argon": "orchestrator-argon",
    "claude-opus-5-5": "agy:claude-opus-5-5",
    "claude-sonnet-5-5": "agy:claude-sonnet-5-5",
}


def strip_effort_from_label(label: str) -> str:
    """Drop a trailing effort tag (`(High)` or `High`) from a model's display label."""
    return _LABEL_EFFORT_RE.sub("", label).strip()


def _clean_agy_display(label: str) -> str:
    """Effort-free AGY display label, disambiguating Claude models run via agy."""
    cleaned = strip_effort_from_label(label)
    if cleaned.lower().startswith("claude ") and not cleaned.lower().endswith("(agy)"):
        return f"{cleaned} (agy)"
    return cleaned


_DISPLAY_LABELS: dict[str, str] = {
    "gemma": GEMMA_LABEL,
    **{m.id: m.label for m in CLAUDE_CODE_MODELS},
    **{m.id: _clean_agy_display(m.label) for m in AGY_FALLBACK_MODELS},
    "neon": "Gemini 4 Neon",
    "neon-low": "Gemini 4 Neon",
    "neon-medium": "Gemini 4 Neon",
    "neon-high": "Gemini 4 Neon",
    "neon-xhigh": "Gemini 4 Neon",
    "carbon": "Gemini 4 Carbon",
    "carbon-low": "Gemini 4 Carbon",
    "carbon-medium": "Gemini 4 Carbon",
    "carbon-high": "Gemini 4 Carbon",
    "hydrogen": "Gemini 4 Hydrogen",
    "hydrogen-low": "Gemini 4 Hydrogen",
    "hydrogen-medium": "Gemini 4 Hydrogen",
    "hydrogen-high": "Gemini 4 Hydrogen",
    "hydrogen-xhigh": "Gemini 4 Hydrogen",
    "orchestrator": "Orchestrator (Carbon)",
    "orchestrator-carbon": "Orchestrator (Carbon)",
    "orchestrator-neon": "Orchestrator (Neon)",
    "orchestrator-argon": "Orchestrator (Argon)",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "agy:claude-opus-5-5": "Claude Opus 5.5 (agy)",
    "agy:claude-sonnet-5-5": "Claude Sonnet 5.5 (agy)",
}


def base_model_specs(specs: Sequence[HarnessModelSpec]) -> list[HarnessModelSpec]:
    """Collapse AGY effort variants (`-low`, `-medium`, `-high`, ...) into one entry per model
    with an effort-free ID and display label (backed by `medium` when available)."""
    ordered_keys: list[str] = []
    chosen: dict[str, HarnessModelSpec] = {}
    for spec in specs:
        if spec.provider != "agy":
            key = f"{spec.provider}:{spec.id.lower()}"
            if key not in chosen:
                ordered_keys.append(key)
                chosen[key] = spec
            continue
        match = _EFFORT_SUFFIX_RE.match(spec.id)
        base_id = match["base"].lower() if match else spec.id.lower()
        key = f"agy:{base_id}"
        default_id = f"agy:{base_id}" if base_id.startswith("claude-") else base_id
        canonical_id = _AGY_BASE_ALIASES.get(base_id, default_id)
        clean_spec = HarnessModelSpec(
            id=canonical_id,
            provider=spec.provider,
            model=spec.model,
            label=_clean_agy_display(spec.label),
            description=spec.description,
        )
        if key not in chosen:
            ordered_keys.append(key)
            chosen[key] = clean_spec
        elif match and match["level"].lower() == "medium":
            chosen[key] = clean_spec
    return [chosen[k] for k in ordered_keys]


def harness_completion_choices() -> tuple[tuple[str, str, str], ...]:
    """Single source of truth for `(arg, display_label, description)` harness model completions."""
    return tuple(
        (spec.id, spec.label, spec.description)
        for spec in base_model_specs([*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS])
    )


def model_completion_choices() -> tuple[tuple[str, str, str], ...]:
    """Single source of truth for `/model ` completions: Gemma 4, harness models, OpenRouter."""
    return (
        ("gemma", GEMMA_LABEL, GEMMA_DESCRIPTION),
        *harness_completion_choices(),
        ("openrouter/", "OpenRouter...", "OpenRouter model id"),
    )

_DISCOVERED_AGY_CACHE: list[HarnessModelSpec] | None = None


class ModelIdentity(NamedTuple):
    """Typed `(provider, model, canonical)` identity returned by model resolvers."""

    provider: str
    model: str
    canonical: str

    @property
    def is_claude(self) -> bool:
        return self.provider == "claude_code"

    @property
    def is_agy(self) -> bool:
        return self.provider in ("agy", "antigravity")

    @property
    def is_acp(self) -> bool:
        return self.provider == "acp"

    @property
    def is_gemma(self) -> bool:
        return self.provider == "gemma"

    @property
    def is_openrouter(self) -> bool:
        return self.provider == "openrouter"

    @property
    def is_harness(self) -> bool:
        return self.provider in ("claude_code", "agy", "antigravity", "acp")


def resolve_harness_model(
    raw: str,
    *,
    extra_agy_models: Sequence[str] = (),
) -> ModelIdentity | None:
    """Resolve a user/config model name to `ModelIdentity(provider, model_id, canonical_name)`.

    Returns `None` for non-harness IDs (such as `gemma`, `openrouter/...`, or empty strings).
    """
    cleaned = raw.strip()
    if not cleaned:
        return None
    low = cleaned.lower()

    extra_set = {m.strip().lower() for m in extra_agy_models if m.strip()}
    if _DISCOVERED_AGY_CACHE:
        extra_set.update(m.id.lower() for m in _DISCOVERED_AGY_CACHE)

    if low.startswith(("claude:", "claude_code:")):
        _, _, model_id = cleaned.partition(":")
        model_id = model_id.strip()
        return ModelIdentity("claude_code", model_id, model_id) if model_id else None
    if low.startswith(("agy:", "antigravity:")):
        _, _, model_id = cleaned.partition(":")
        model_id = model_id.strip()
        if not model_id:
            return None
        mid_low = model_id.lower()
        if mid_low not in _STATIC_AGY_BY_ID and mid_low not in extra_set:
            for level in ("medium", "high", "low", "xhigh", "max"):
                candidate = f"{mid_low}-{level}"
                if candidate in extra_set or candidate in _STATIC_AGY_BY_ID:
                    return ModelIdentity("agy", candidate, candidate)
        return ModelIdentity("agy", model_id, model_id)
    if low.startswith("acp:"):
        from atlas.harnesses.acp_contracts import ACP_PRESETS

        _, _, preset = cleaned.partition(":")
        preset_id = preset.strip().lower()
        return (
            ModelIdentity("acp", preset_id, f"acp:{preset_id}")
            if preset_id in ACP_PRESETS
            else None
        )

    if low in _ALIAS_TO_SPEC:
        return ModelIdentity(*_ALIAS_TO_SPEC[low])

    if low in _STATIC_AGY_BY_ID:
        spec = _STATIC_AGY_BY_ID[low]
        return ModelIdentity("agy", spec.model, spec.id)

    if low in extra_set:
        return ModelIdentity("agy", low, low)

    # Reject OpenRouter/LiteLLM paths like `anthropic/claude-...`.
    if "/" in cleaned:
        return None

    # Other plain `claude-*` names belong to Claude Code (use `agy:claude-*` for AGY). The
    # level ids agy lists for its Claude models (`claude-opus-5-5-high`) matched above.
    if low.startswith("claude-"):
        return ModelIdentity("claude_code", cleaned, cleaned)

    for level in ("medium", "high", "low", "xhigh", "max"):
        candidate = f"{low}-{level}"
        if candidate in extra_set or candidate in _STATIC_AGY_BY_ID:
            return ModelIdentity("agy", candidate, candidate)
    if low.startswith(("gemini-", "gemini_")):
        return ModelIdentity("agy", low, low)

    return None


def resolve_model_identity(
    raw: str,
    *,
    extra_agy_models: Sequence[str] = (),
) -> ModelIdentity | None:
    """Resolve any Atlas chat model (`gemma`, `openrouter/...`, or harness model)."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low == "gemma":
        return ModelIdentity("gemma", "gemma", "gemma")
    if low.startswith(OPENROUTER_PREFIX):
        if cleaned[len(OPENROUTER_PREFIX) :].strip("/ "):
            return ModelIdentity("openrouter", cleaned, cleaned)
        return None
    return resolve_harness_model(cleaned, extra_agy_models=extra_agy_models)


OPENROUTER_PREFIX = "openrouter/"


def provider_uses_effort_flag(provider: str) -> bool:
    """Whether `provider` accepts a CLI `--effort` flag (agy encodes effort in the model id)."""
    return provider == "claude_code"


def provider_needs_readonly_hash_guard(provider: str) -> bool:
    """Whether read-only calls on `provider` require before/after workspace hash checks."""
    return provider in ("agy", "antigravity")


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
                return _clean_agy_display(spec.label)
    resolved = resolve_harness_model(cleaned)
    if resolved is not None:
        prov, model_id, _ = resolved
        if model_id.lower() in _DISPLAY_LABELS:
            return _DISPLAY_LABELS[model_id.lower()]
        if _DISCOVERED_AGY_CACHE:
            for spec in _DISCOVERED_AGY_CACHE:
                if spec.id.lower() == model_id.lower():
                    return _clean_agy_display(spec.label)
        return f"{model_id} ({prov})"
    return cleaned



def harness_qualified_name(name: str, harness: str) -> str:
    """`name` as a supervisor id that resolves to `harness` again: bare when it already does,
    else prefixed `agy:` / `claude:`. A reply records the bare model name, and an agy-run
    `claude-opus-6-high` would otherwise go to Claude Code when asked again."""
    spec = resolve_harness_model(name)
    if spec is not None and spec[0] == harness:
        return name
    prefix = {"agy": "agy", "claude_code": "claude"}.get(harness)
    return f"{prefix}:{name}" if prefix else name


def format_supervisor_display(raw: str) -> str:
    """A supervisor's (or merger's) name with the effort level it runs at.

    `/effort` changes only the chat model, so a supervisor's level is part of its name: agy
    names it in the model id (`neon-medium` -> "Gemini 4 Neon (medium)", an agy-run Claude
    model -> "Claude Opus 5.5 (agy, high)"). Atlas sends Claude Code supervisors no `--effort`,
    so Claude Code's own default applies and no level is shown.
    """
    name = format_model_display(raw)
    spec = resolve_harness_model(raw)
    if spec is None or spec[0] != "agy":
        return name
    match = _EFFORT_SUFFIX_RE.match(spec[1])
    if match is None:
        return name
    level = match["level"].lower()
    base = strip_effort_from_label(name)
    return append_display_tag(base, level)


def _supervisor_arg(model_id: str) -> str:
    """The short name to type for an agy model as a supervisor (`neon-high`, `orchestrator-neon`,
    `agy:claude-opus-5-5-high`)."""
    match = _EFFORT_SUFFIX_RE.match(model_id)
    base = (match["base"] if match else model_id).lower()
    short = _AGY_BASE_ALIASES.get(base)
    if short is not None and not short.startswith("agy:"):
        alias = f"{short}-{match['level'].lower()}" if match else short
        if alias in _ALIAS_TO_SPEC and _ALIAS_TO_SPEC[alias][1] == model_id:
            return alias
    if base.startswith("claude-"):
        return f"agy:{model_id}"
    return model_id


def supervisor_completion_choices() -> tuple[tuple[str, str, str], ...]:
    """`(arg, display, description)` for `/supervise` and `/supervisors`: every effort level
    of each agy model, since supervisors take their level from their name."""
    choices: list[tuple[str, str, str]] = [
        (m.id, m.label, m.description) for m in CLAUDE_CODE_MODELS
    ]
    families: dict[str, list[HarnessModelSpec]] = {}
    for spec in AGY_FALLBACK_MODELS:
        match = _EFFORT_SUFFIX_RE.match(spec.id)
        families.setdefault((match["base"] if match else spec.id).lower(), []).append(spec)

    def rank(spec: HarnessModelSpec) -> int:
        match = _EFFORT_SUFFIX_RE.match(spec.id)
        level = match["level"].lower() if match else ""
        return _LEVEL_ORDER.index(level) if level in _LEVEL_ORDER else -1

    for specs in families.values():
        for spec in sorted(specs, key=rank):
            arg = _supervisor_arg(spec.id)
            choices.append((arg, format_supervisor_display(arg), spec.description))
    return tuple(choices)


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
