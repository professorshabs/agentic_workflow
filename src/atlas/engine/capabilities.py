"""What each model accepts and how its errors read (ADR 0002 A8).

One table instead of scattered special cases: which models reject `temperature`, which
want `max_completion_tokens`, which keep `reasoning_content`, which get local argument
aliases, and how to recognise context-overflow, transient and budget errors across
OpenAI, Anthropic, Gemini, Ollama, LM Studio and llama.cpp.
"""

from __future__ import annotations

import re
from typing import Literal

from atlas.engine.base import EngineModel

LOCAL_PROVIDERS = frozenset(
    {"ollama", "ollama_chat", "lm_studio", "hosted_vllm", "llamafile", "local", "mlx"}
)

# Context-window overflow messages, lower-cased substrings.
LONG_PROMPT_PATTERNS: tuple[str, ...] = (
    # OpenAI / OpenRouter / LiteLLM
    "context_length_exceeded",
    "maximum context length",
    "contextwindowexceedederror",
    "context window exceeded",
    "reduce the length of the messages",
    # Anthropic
    "prompt is too long",
    "input length and `max_tokens` exceed context limit",
    # Gemini
    "exceeds the maximum number of tokens",
    "input token count",
    "request payload size exceeds",
    # Ollama / LM Studio / llama.cpp
    "exceeds the context length",
    "exceeds the available context size",
    "context size has been exceeded",
    "context overflow",
    "trying to keep the first",
    "n_keep",
    "too many tokens",
)

# Anthropic refuses `cache_control` on a block below its minimum cacheable size.
PROMPT_CACHE_TOO_SMALL_PATTERNS: tuple[str, ...] = (
    "minimum cacheable",
    "too short to cache",
    "cache_control cannot be set",
)

_BUDGET_PATTERNS: tuple[str, ...] = (
    "budget exceeded",
    "budgetexceedederror",
    "max budget",
    "max_budget",
    "insufficient_quota",
    "exceeded your current quota",
    "credit balance is too low",
    "insufficient credits",
    "payment required",
)

_TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
_TRANSIENT_PATTERNS: tuple[str, ...] = (
    "rate limit",
    "rate_limit",
    "ratelimiterror",
    "overloaded",
    "temporarily unavailable",
    "service unavailable",
    "timed out",
    "timeout",
    "connection reset",
    "econnreset",
    "remoteprotocolerror",
    "server disconnected",
    "bad gateway",
    "gateway timeout",
)

# OpenAI reasoning models reject any temperature other than the default and expect
# `max_completion_tokens`.
_OPENAI_REASONING_RE = re.compile(r"(?:^|[/:])(?:o1|o3|o4)(?:[-.:]|$)|(?:^|[/:])gpt-5")
_MAX_COMPLETION_RE = re.compile(r"(?:^|[/:])(?:o1|o3|o4)(?:[-.:]|$)|(?:^|[/:])gpt-(?:4\.1|5)")
# Open-weight models that emit `reasoning_content` and want it kept across turns.
_THINKING_RE = re.compile(
    r"deepseek-r1|deepseek-reasoner|qwq|qwen3|magistral|kimi-k2|thinking|reasoner|gpt-oss"
)
_VISION_RE = re.compile(
    r"gpt-4o|gpt-4\.1|gpt-5|claude|gemini|gemma-?3|gemma-?4|gemma3|gemma4|llava|vision|"
    r"qwen2\.5-vl|qwen-vl|pixtral"
)
_OPEN_WEIGHT_RE = re.compile(
    r"gemma|qwen|llama|mistral|mixtral|deepseek|phi-?\d|granite|olmo|smollm|gpt-oss"
)


_CLOUD_API_PROVIDERS = frozenset(
    {"openai", "anthropic", "gemini", "vertex_ai", "openrouter", "azure", "bedrock"}
)


class ModelCapabilities(EngineModel):
    model_id: str
    is_thinking_model: bool = False
    omit_temperature: bool = False
    default_temperature: float | None = 0.2
    uses_max_completion_tokens: bool = False  # o1/o3/o4, gpt-4.1, gpt-5.x
    preserve_reasoning_content: bool = False
    supports_vision: bool = False
    native_tool_calling: bool = True
    apply_local_arg_aliases: bool = False  # True for local/open models; False for Claude
    apply_anthropic_cache_control: bool = False
    edit_cascade_tier: Literal["exact", "fuzzy4"] = "fuzzy4"
    truncate_after_chars: int = 12_000  # 12k local vs 40k cloud
    max_context_tokens: int = 49_152

    @property
    def is_local(self) -> bool:
        return self.apply_local_arg_aliases

    def token_limit_kwargs(self, limit: int) -> dict[str, int]:
        """`max_completion_tokens` or `max_tokens`, whichever this model accepts."""
        key = "max_completion_tokens" if self.uses_max_completion_tokens else "max_tokens"
        return {key: int(limit)}

    def sampling_kwargs(self, temperature: float | None = None) -> dict[str, float]:
        """`{"temperature": t}` unless the model rejects it (or no value applies)."""
        if self.omit_temperature:
            return {}
        value = self.default_temperature if temperature is None else temperature
        return {} if value is None else {"temperature": float(value)}


def _split_provider(model_id: str, provider: str) -> tuple[str, str]:
    name = model_id.strip().lower()
    prov = provider.strip().lower()
    if "/" in name:
        head, rest = name.split("/", 1)
        if not prov:
            prov = head
        if head in LOCAL_PROVIDERS or head in {
            "openrouter", "anthropic", "openai", "gemini", "google", "vertex_ai", "azure"
        }:
            name = rest
    return name, prov


def resolve_model_capabilities(model_id: str, *, provider: str = "") -> ModelCapabilities:
    """Look up what `model_id` accepts. Unknown models get conservative defaults."""
    name, prov = _split_provider(model_id, provider)
    is_claude = "claude" in name
    is_gemini_cloud = name.startswith("gemini") or "/gemini" in name
    # LM Studio ids look like `google/gemma-4-12b-qat`: a vendor prefix on a local model.
    local = prov in LOCAL_PROVIDERS or (
        bool(_OPEN_WEIGHT_RE.search(name))
        and not is_claude
        and prov not in _CLOUD_API_PROVIDERS
    )
    openai_reasoning = bool(_OPENAI_REASONING_RE.search(name))
    thinking = openai_reasoning or bool(_THINKING_RE.search(name))
    if is_claude:
        max_ctx = 200_000
    elif is_gemini_cloud:
        max_ctx = 1_000_000
    elif local:
        max_ctx = 49_152
    else:
        max_ctx = 128_000
    return ModelCapabilities(
        model_id=model_id,
        is_thinking_model=thinking,
        omit_temperature=openai_reasoning,
        default_temperature=None if openai_reasoning else 0.2,
        uses_max_completion_tokens=bool(_MAX_COMPLETION_RE.search(name)),
        preserve_reasoning_content=bool(_THINKING_RE.search(name)) or (local and thinking),
        supports_vision=bool(_VISION_RE.search(name)),
        native_tool_calling=True,
        apply_local_arg_aliases=local and not is_claude,
        # Only first-party Anthropic: OpenRouter and other Anthropic-compatible gateways
        # either ignore the field or reject it.
        apply_anthropic_cache_control=is_claude and prov == "anthropic",
        edit_cascade_tier="fuzzy4",
        truncate_after_chars=12_000 if local else 40_000,
        max_context_tokens=max_ctx,
    )


def _text(err: BaseException | str) -> str:
    if isinstance(err, BaseException):
        return f"{type(err).__name__}: {err}".lower()
    return str(err).lower()


def is_context_window_exceeded(err: BaseException | str) -> bool:
    text = _text(err)
    return any(p in text for p in LONG_PROMPT_PATTERNS)


def is_prompt_cache_too_small(err: BaseException | str) -> bool:
    text = _text(err)
    return any(p in text for p in PROMPT_CACHE_TOO_SMALL_PATTERNS)


def is_transient_http_error(status_code: int | None, err: BaseException | str = "") -> bool:
    if status_code is not None and status_code in _TRANSIENT_STATUS:
        return True
    if status_code is not None and 400 <= status_code < 500:
        return False
    text = _text(err)
    if is_context_window_exceeded(text) or is_budget_exceeded_error(text):
        return False
    return any(p in text for p in _TRANSIENT_PATTERNS)


def is_budget_exceeded_error(err: BaseException | str) -> bool:
    text = _text(err)
    return any(p in text for p in _BUDGET_PATTERNS)


def get_ollama_api_url(base_url: str, path: str) -> str:
    """Native Ollama API URL from an OpenAI-compatible base (`…/v1` or the server root)."""
    root = base_url.strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    clean = path.strip().lstrip("/")
    if not clean.startswith("api/"):
        clean = f"api/{clean}"
    return f"{root}/{clean}"


_OOM_MARKERS = (
    "out of memory",
    "failed to allocate",
    "insufficient memory",
    "cudamalloc",
    "requires more system memory",
    "model requires more",
)


def translate_ollama_error(err: BaseException, *, model: str = "", base_url: str = "") -> str:
    """Turn a raw Ollama/HTTP failure into one actionable sentence."""
    text = str(err)
    lowered = _text(err)
    where = base_url or "the local server"
    pull_name = model.split("/", 1)[-1] if model else "<model>"
    if any(m in lowered for m in ("econnrefused", "connection refused", "connecterror",
                                  "all connection attempts failed")):
        return (
            f"Cannot reach Ollama at {where}. Start it with `ollama serve` "
            "(or open the Ollama app) and try again."
        )
    if ("not found" in lowered and "model" in lowered) or "try pulling it first" in lowered:
        return f"Model '{pull_name}' is not available locally. Run `ollama pull {pull_name}`."
    if any(m in lowered for m in _OOM_MARKERS):
        return (
            f"Ollama ran out of memory loading '{pull_name}'. Unload other models "
            "(`ollama stop <model>`), lower the context length, or use a smaller quant."
        )
    if is_context_window_exceeded(lowered):
        return (
            f"The prompt is larger than '{pull_name}''s context window. Restart Ollama with a "
            "larger `OLLAMA_CONTEXT_LENGTH` or shorten the conversation."
        )
    if is_transient_http_error(None, lowered):
        return f"Ollama at {where} timed out or was busy ({text[:160]}). Retrying may help."
    return f"Ollama error: {text[:300]}"


__all__ = [
    "LOCAL_PROVIDERS",
    "LONG_PROMPT_PATTERNS",
    "PROMPT_CACHE_TOO_SMALL_PATTERNS",
    "ModelCapabilities",
    "get_ollama_api_url",
    "is_budget_exceeded_error",
    "is_context_window_exceeded",
    "is_prompt_cache_too_small",
    "is_transient_http_error",
    "resolve_model_capabilities",
    "translate_ollama_error",
]
