"""Centralized LiteLLM access with role-specific fallback, timeout, telemetry and concurrency."""

import asyncio
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atlas.config_loader import (
    DEFAULT_CONFIG,
    ChatSettings,
    _user_config_path,
    _validate_chat_config,
    _validate_knowledge_config,
    load_config_dict,
)
from atlas.config_loader import (
    _base_default_config_path as _loader_base_default_config_path,
)
from atlas.config_loader import (
    resolve_chat_config as _loader_resolve_chat_config,
)
from atlas.config_loader import (
    resolve_default_config as _loader_resolve_default_config,
)
from atlas.engine.capabilities import resolve_model_capabilities
from atlas.engine.prompts import apply_anthropic_cache_control
from atlas.harnesses.acp_contracts import ACP_PRESETS
from atlas.schemas import TokenUsageSummary
from atlas.telemetry import api_equivalent_cost, extract_usage_metrics, summarize_usage

logger = logging.getLogger("atlas.router")


def _load_litellm() -> Any:
    import litellm as _litellm

    # LiteLLM prints a "Provider List" banner after every failed call; Atlas logs failures itself.
    _litellm.suppress_debug_info = True
    globals()["litellm"] = _litellm
    return _litellm


def _get_litellm() -> Any:
    mod = globals().get("litellm")
    return mod if mod is not None else _load_litellm()


def __getattr__(name: str) -> Any:
    if name == "litellm":
        return _load_litellm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class TokenBudgetExceededError(RuntimeError):
    """Raised when a configured token or cost limit has been reached."""


class OutputTruncatedError(RuntimeError):
    """Raised when a model stops at the max_tokens limit, so its output is incomplete."""


_TRUNCATED_FINISH_REASONS = {"length", "max_tokens"}
# A bad key (401) or no credit left (402) fails for every model of that provider.
_PROVIDER_DOWN_STATUSES = {401, 402}
# Not allowed (403) or unknown model (404): skip that model for the rest of the run.
_MODEL_DOWN_STATUSES = {403, 404}
# Client errors that the same request will hit again: do not retry the same model.
_NO_RETRY_STATUSES = {400, 401, 402, 403, 404, 422}
_ALLOWED_BACKEND_TYPES = {"openrouter", "litellm", "harness", "local_harness"}
_ALLOWED_HARNESS_PROVIDERS = {"antigravity", "claude_code", "acp"}
_DEPRECATED_GEMINI_RE = re.compile(r"gemini-(?:1\.0|1\.5|2\.0|2\.5)-")
_ALLOWED_LOCAL_HARNESSES = {"local_openai"}
_ALLOWED_LOCAL_PROVIDERS = {"ollama", "lm_studio"}
_ALLOWED_AUTH_MODES = {"subscription", "oauth_token", "api"}
_ALLOWED_READONLY_TOOLS = {"Read", "Grep", "Glob"}
_ALLOWED_EFFORT_LEVELS = {"low", "medium", "high", "xhigh", "max"}


def _cache_marked_messages(model: str, system: str, user: str) -> list[dict[str, Any]]:
    """System + user messages; first-party Anthropic models get prompt-cache breakpoints."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    caps = resolve_model_capabilities(model)
    if not caps.apply_anthropic_cache_control:
        return messages
    marked = apply_anthropic_cache_control({"messages": messages}, caps)
    return list(marked["messages"])


def _validate_harness_fields(
    label: str, cfg: dict[str, Any], *, allow_workspace: bool = False
) -> None:
    prov = cfg.get("provider")
    if prov not in _ALLOWED_HARNESS_PROVIDERS:
        raise ValueError(
            f"{label}.provider must be one of {sorted(_ALLOWED_HARNESS_PROVIDERS)}"
        )
    if prov == "acp":
        command = cfg.get("command")
        preset = cfg.get("preset")
        allow_network = cfg.get("allow_network")
        if allow_network is not None and not isinstance(allow_network, bool):
            raise ValueError(f"{label}.allow_network must be true or false")
        if command is not None and (
            not isinstance(command, list)
            or not command
            or not all(isinstance(c, str) and c.strip() for c in command)
        ):
            raise ValueError(f"{label}.command must be a non-empty list of strings")
        if command is None and preset not in ACP_PRESETS:
            raise ValueError(
                f"{label}: acp backends need `command: [...]` or `preset` in {sorted(ACP_PRESETS)}"
            )
    if prov == "claude_code" and not allow_workspace and cfg.get("read_only") is False:
        raise ValueError(f"{label}: claude_code backend is strictly read-only")
    if prov == "claude_code" and not allow_workspace and cfg.get("tools") is not None:
        tools = cfg["tools"]
        if not isinstance(tools, list) or any(
            t not in _ALLOWED_READONLY_TOOLS for t in tools
        ):
            raise ValueError(
                f"{label}.tools must be a subset of {sorted(_ALLOWED_READONLY_TOOLS)}"
            )
    auth_val = cfg.get("auth")
    if auth_val is not None and auth_val not in _ALLOWED_AUTH_MODES:
        raise ValueError(f"{label}.auth must be one of {sorted(_ALLOWED_AUTH_MODES)}")
    effort = cfg.get("effort")
    if effort is not None and (
        not isinstance(effort, str) or effort not in _ALLOWED_EFFORT_LEVELS
    ):
        raise ValueError(
            f"{label}.effort must be one of {sorted(_ALLOWED_EFFORT_LEVELS)}"
        )
    fb_mode = cfg.get("fallback")
    if fb_mode is not None and fb_mode != "router":
        raise ValueError(f"{label}.fallback must be 'router' or null")
    if cfg.get("max_parallel") is not None and int(cfg["max_parallel"]) < 1:
        raise ValueError(f"{label}.max_parallel must be >= 1")
    if cfg.get("max_budget_usd") is not None and float(cfg["max_budget_usd"]) <= 0:
        raise ValueError(f"{label}.max_budget_usd must be > 0")
    if cfg.get("timeout_seconds") is not None and (
        isinstance(cfg["timeout_seconds"], bool) or float(cfg["timeout_seconds"]) <= 0
    ):
        raise ValueError(f"{label}.timeout_seconds must be > 0")
    if cfg.get("router_model") is not None and (
        not isinstance(cfg["router_model"], str) or not cfg["router_model"].strip()
    ):
        raise ValueError(f"{label}.router_model must be a non-empty string")


def _status_code(exc: BaseException) -> int | None:
    for obj in (exc, getattr(exc, "response", None)):
        code = getattr(obj, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    text = str(exc).lower()
    if "requires more credits" in text or '"code":402' in text.replace(" ", ""):
        return 402
    return None


def _provider(model: str) -> str:
    return model.split("/", 1)[0] if "/" in model else model


def _base_default_config_path() -> Path:
    return _loader_base_default_config_path(default_config=DEFAULT_CONFIG)


def resolve_default_config() -> Path:
    """Resolve config path from ATLAS_CONFIG env var, CWD, repo config, or packaged default."""
    return _loader_resolve_default_config(default_config=DEFAULT_CONFIG)


def resolve_chat_config(explicit: Path | None = None) -> Path:
    """Resolve interactive chat config: explicit -> ATLAS_CONFIG -> cwd -> ~/.atlas -> defaults."""
    return _loader_resolve_chat_config(explicit, default_config=DEFAULT_CONFIG)


class ModelRouter:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else resolve_default_config()
        self.cfg: dict[str, Any] = load_config_dict(
            self.path, default_config=DEFAULT_CONFIG
        )
        self._validate_config()
        self._semaphores: dict[int, asyncio.Semaphore] = {}
        self.call_log: list[dict[str, Any]] = []
        # Models or whole providers ("openrouter/*") that failed in a way retrying cannot fix.
        self._unavailable: dict[str, str] = {}
        self._active_api_keys: dict[str, str] = {}
        self._used_fallback_keys: set[str] = set()

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        sem = self._semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(int(self.cfg["limits"]["max_parallel_calls"]))
            self._semaphores[loop_id] = sem
        return sem

    def _get_role_semaphore(self, role: str | None) -> asyncio.Semaphore:
        backend = self.backend_for(role)
        max_parallel = backend.get("max_parallel")
        if max_parallel is None:
            return self._get_semaphore()
        limit = int(max_parallel)
        loop_id = id(asyncio.get_running_loop())
        role_map = self.__dict__.setdefault("_role_semaphores", {})
        key = (loop_id, role or "")
        sem = role_map.get(key)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            role_map[key] = sem
        return sem

    def deprecated_model_warnings(self) -> list[str]:
        """Gemini 1.x/2.0/2.5 model ids that are retired or being retired (C8)."""
        found: set[str] = set()
        for models in (self.cfg.get("roles") or {}).values():
            for model in models if isinstance(models, list) else []:
                if isinstance(model, str) and _DEPRECATED_GEMINI_RE.search(model):
                    found.add(model)
        for backend in (self.cfg.get("backends") or {}).values():
            if not isinstance(backend, dict):
                continue
            for key in ("model", "router_model", "fallback_model"):
                value = backend.get(key)
                if isinstance(value, str) and _DEPRECATED_GEMINI_RE.search(value):
                    found.add(value)
        return [
            f"Model '{m}' is an older Gemini generation; move to a current Gemini model."
            for m in sorted(found)
        ]

    def _validate_config(self) -> None:
        for key in ("roles", "limits"):
            if key not in self.cfg or not isinstance(self.cfg[key], dict):
                raise ValueError(f"Missing or invalid '{key}' mapping in {self.path}")

        pricing = self.cfg.get("pricing")
        if pricing is not None:
            if not isinstance(pricing, dict):
                raise ValueError("pricing must map model names to {input, output} USD per 1M")
            for name, row in pricing.items():
                values = [row.get(k) for k in ("input", "output")] if isinstance(row, dict) else []
                if not values or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 for v in values
                ):
                    raise ValueError(
                        f"pricing['{name}'] needs numeric input and output prices (USD per 1M)"
                    )
                cache = row.get("cache_read")
                if cache is not None and (
                    isinstance(cache, bool) or not isinstance(cache, (int, float)) or cache < 0
                ):
                    raise ValueError(f"pricing['{name}'].cache_read must be a number >= 0")

        if not self.cfg["roles"]:
            raise ValueError(f"'roles' must define at least one role in {self.path}")

        for role, models in self.cfg["roles"].items():
            if not isinstance(models, list) or not models or not all(
                isinstance(m, str) and m.strip() for m in models
            ):
                raise ValueError(f"Role '{role}' must be a non-empty list of model strings")

        role_fallbacks = self.cfg.get("role_fallbacks", {})
        if not isinstance(role_fallbacks, dict):
            raise ValueError("'role_fallbacks' must be a mapping")
        for role, models in role_fallbacks.items():
            if not isinstance(models, list) or not all(
                isinstance(m, str) and m.strip() for m in models
            ):
                raise ValueError(f"role_fallbacks['{role}'] must be a list of model strings")

        fallbacks = self.cfg.get("fallbacks", [])
        if not isinstance(fallbacks, list) or not all(
            isinstance(m, str) and m.strip() for m in fallbacks
        ):
            raise ValueError("'fallbacks' must be a list of model strings")

        limits = self.cfg["limits"]
        if int(limits.get("max_parallel_calls", 0)) < 1:
            raise ValueError("limits.max_parallel_calls must be >= 1")
        if int(limits.get("max_tokens", 0)) < 1:
            raise ValueError("limits.max_tokens must be >= 1")
        if float(limits.get("timeout_seconds", 0)) <= 0:
            raise ValueError("limits.timeout_seconds must be > 0")
        if int(limits.get("attempts_per_model", 1)) < 1:
            raise ValueError("limits.attempts_per_model must be >= 1")
        if int(limits.get("repair_attempts", 1)) < 0:
            raise ValueError("limits.repair_attempts must be >= 0")
        max_total_tokens = limits.get("max_total_tokens")
        if max_total_tokens is not None and int(max_total_tokens) < 1:
            raise ValueError("limits.max_total_tokens must be >= 1")
        max_cost_usd = limits.get("max_cost_usd")
        if max_cost_usd is not None and float(max_cost_usd) <= 0:
            raise ValueError("limits.max_cost_usd must be > 0")
        by_role = limits.get("max_tokens_by_role") or {}
        if not isinstance(by_role, dict):
            raise ValueError("limits.max_tokens_by_role must be a mapping of role -> tokens")
        for role, value in by_role.items():
            if isinstance(value, bool) or int(value) < 1:
                raise ValueError(f"limits.max_tokens_by_role['{role}'] must be >= 1")
        timeouts_by_role = limits.get("timeout_seconds_by_role") or {}
        if not isinstance(timeouts_by_role, dict):
            raise ValueError("limits.timeout_seconds_by_role must be a mapping of role -> seconds")
        for role, value in timeouts_by_role.items():
            if isinstance(value, bool) or float(value) <= 0:
                raise ValueError(f"limits.timeout_seconds_by_role['{role}'] must be > 0")

        backends = self.cfg.get("backends")
        if backends is not None:
            if not isinstance(backends, dict):
                raise ValueError("'backends' must be a mapping of role -> config")
            for role, bcfg in backends.items():
                if not isinstance(bcfg, dict):
                    raise ValueError(f"backends['{role}'] must be a mapping")
                btype = str(bcfg.get("type", "openrouter")).strip()
                if btype not in _ALLOWED_BACKEND_TYPES:
                    raise ValueError(
                        f"backends['{role}'].type '{btype}' must be one of "
                        f"{sorted(_ALLOWED_BACKEND_TYPES)}"
                    )
                if btype == "harness":
                    _validate_harness_fields(
                        f"backends['{role}']", bcfg, allow_workspace=(role == "builder")
                    )
                elif btype == "local_harness":
                    if bcfg.get("allow_cloud_fallback"):
                        raise ValueError(
                            f"backends['{role}'] is strictly local-only "
                            "(allow_cloud_fallback must be false)"
                        )
                    lh = bcfg.get("local_harness", "local_openai")
                    if lh not in _ALLOWED_LOCAL_HARNESSES:
                        raise ValueError(
                            f"backends['{role}'].local_harness must be one of "
                            f"{sorted(_ALLOWED_LOCAL_HARNESSES)}"
                        )
                    for flag in (
                        "allow_shell", "sandbox", "sandbox_allow_localhost", "repo_map",
                        "agent_tools",
                    ):
                        if bcfg.get(flag) is not None and not isinstance(bcfg.get(flag), bool):
                            raise ValueError(f"backends['{role}'].{flag} must be true or false")
                    for key in ("stall_seconds", "smoke_timeout_seconds", "max_parameter_size_b"):
                        val = bcfg.get(key)
                        if val is not None and (isinstance(val, bool) or float(val) <= 0):
                            raise ValueError(f"backends['{role}'].{key} must be > 0")
                    effort = bcfg.get("reasoning_effort")
                    if effort is not None and (
                        not isinstance(effort, str)
                        or effort not in {"none", "low", "medium", "high"}
                    ):
                        raise ValueError(
                            f"backends['{role}'].reasoning_effort must be one of "
                            "['none', 'low', 'medium', 'high']"
                        )
                    max_comp = bcfg.get("max_completion_tokens")
                    if max_comp is not None and (
                        isinstance(max_comp, bool)
                        or not isinstance(max_comp, int)
                        or max_comp < 1
                    ):
                        raise ValueError(
                            f"backends['{role}'].max_completion_tokens must be an integer >= 1"
                        )
                    max_turns = bcfg.get("max_turns")
                    if max_turns is not None and (
                        isinstance(max_turns, bool)
                        or not isinstance(max_turns, int)
                        or max_turns < 1
                    ):
                        raise ValueError(
                            f"backends['{role}'].max_turns must be an integer >= 1"
                        )
                    lp = bcfg.get("local_providers", ["ollama", "lm_studio"])
                    if isinstance(lp, dict):
                        if not lp or any(k not in _ALLOWED_LOCAL_PROVIDERS for k in lp):
                            raise ValueError(
                                f"backends['{role}'].local_providers keys must be in "
                                f"{sorted(_ALLOWED_LOCAL_PROVIDERS)}"
                            )
                    elif not isinstance(lp, list) or not lp or any(
                        p not in _ALLOWED_LOCAL_PROVIDERS for p in lp
                    ):
                        raise ValueError(
                            f"backends['{role}'].local_providers must be a non-empty dict or "
                            f"list of {sorted(_ALLOWED_LOCAL_PROVIDERS)}"
                        )

        limits_extra = self.cfg.get("limits_extra")
        if limits_extra is not None:
            if not isinstance(limits_extra, dict):
                raise ValueError("'limits_extra' must be a mapping")
            max_run_tok = limits_extra.get("max_total_tokens_per_run")
            if max_run_tok is not None and (
                isinstance(max_run_tok, bool) or int(max_run_tok) < 1
            ):
                raise ValueError("limits_extra.max_total_tokens_per_run must be >= 1")

        skills = self.cfg.get("skills")
        if skills is not None:
            if not isinstance(skills, dict):
                raise ValueError("'skills' must be a mapping")
            sources = skills.get("sources", [])
            if not isinstance(sources, list) or not all(
                isinstance(s, str) and s.strip() for s in sources
            ):
                raise ValueError("skills.sources must be a list of directory strings")
            allowlist = skills.get("allowlist")
            if allowlist is not None:
                if not isinstance(allowlist, list) or not all(
                    isinstance(a, str) and a.strip() for a in allowlist
                ):
                    raise ValueError("skills.allowlist must be a list of skill names")
            by_role = skills.get("by_role", {})
            if not isinstance(by_role, dict):
                raise ValueError("skills.by_role must be a mapping of role -> skill names")
            allowed_set = set(allowlist) if allowlist is not None else None
            for role, names in by_role.items():
                if not isinstance(names, list) or not all(
                    isinstance(n, str) and n.strip() for n in names
                ):
                    raise ValueError(f"skills.by_role['{role}'] must be a list of skill names")
                if allowed_set is not None:
                    disallowed = [n for n in names if n not in allowed_set]
                    if disallowed:
                        raise ValueError(
                            f"skills.by_role['{role}'] references non-allowlisted skill(s): "
                            f"{disallowed}"
                        )
            packs = skills.get("packs")
            if packs is not None:
                if not isinstance(packs, list):
                    raise ValueError("skills.packs must be a list of pack mappings")
                for idx, entry in enumerate(packs):
                    if not isinstance(entry, dict):
                        raise ValueError(f"skills.packs[{idx}] must be a mapping")
                    pname = entry.get("name")
                    psrc = entry.get("source") or entry.get("repo")
                    pref = entry.get("ref")
                    if not isinstance(pname, str) or not pname.strip():
                        raise ValueError(f"skills.packs[{idx}].name must be a non-empty string")
                    if not isinstance(psrc, str) or not psrc.strip():
                        raise ValueError(
                            f"skills.packs[{idx}] must define a non-empty 'source' or 'repo'"
                        )
                    if pref is not None and (not isinstance(pref, str) or not pref.strip()):
                        raise ValueError(f"skills.packs[{idx}].ref must be a non-empty string")

        chat_cfg = self.cfg.get("chat")
        if chat_cfg is not None:
            _validate_chat_config(
                chat_cfg,
                allow_status_line_command=(
                    self.path.resolve() == _user_config_path().resolve()
                ),
            )

        knowledge_cfg = self.cfg.get("knowledge")
        if knowledge_cfg is not None:
            _validate_knowledge_config(knowledge_cfg)

        self._skill_gen_warnings: list[str] = []
        skill_gen_cfg = self.cfg.get("skill_gen")
        if skill_gen_cfg is not None:
            from atlas.skill_gen.config import validate_skill_gen_config

            _, self._skill_gen_warnings = validate_skill_gen_config(skill_gen_cfg)

    def skill_gen_warnings(self) -> list[str]:
        """Return non-fatal warnings from `skill_gen` config validation (e.g. missing dirs)."""
        return list(getattr(self, "_skill_gen_warnings", []))

    @property
    def repair_attempts(self) -> int:
        return int(self.cfg["limits"].get("repair_attempts", 1))

    @property
    def max_total_tokens(self) -> int | None:
        extra = (self.cfg.get("limits_extra") or {}).get("max_total_tokens_per_run")
        if extra is not None:
            return int(extra)
        val = self.cfg["limits"].get("max_total_tokens")
        return int(val) if val is not None else None

    @property
    def max_cost_usd(self) -> float | None:
        val = self.cfg["limits"].get("max_cost_usd")
        return float(val) if val is not None else None

    def max_tokens_for(self, role: str | None) -> int:
        """Output token limit for a role: limits.max_tokens_by_role, else limits.max_tokens."""
        by_role = self.cfg["limits"].get("max_tokens_by_role") or {}
        if role is not None and role in by_role:
            return int(by_role[role])
        return int(self.cfg["limits"]["max_tokens"])

    def timeout_for(self, role: str | None) -> float:
        """Per-call timeout: limits.timeout_seconds_by_role, else limits.timeout_seconds."""
        by_role = self.cfg["limits"].get("timeout_seconds_by_role") or {}
        if role is not None and role in by_role:
            return float(by_role[role])
        return float(self.cfg["limits"].get("timeout_seconds", 90))

    def models_for(self, role: str, *, fallback_role: str | None = None) -> list[str]:
        if role in self.cfg["roles"]:
            return list(self.cfg["roles"][role])
        if fallback_role is not None and fallback_role in self.cfg["roles"]:
            return list(self.cfg["roles"][fallback_role])
        raise ValueError(f"Unknown model role: {role}")

    def usage_summary(self) -> TokenUsageSummary:
        return summarize_usage(self.call_log)

    def _check_budget(self) -> None:
        token_cap = self.max_total_tokens
        cost_cap = self.max_cost_usd
        if token_cap is None and cost_cap is None:
            return
        summary = self.usage_summary()
        if token_cap is not None and summary.total_tokens >= token_cap:
            raise TokenBudgetExceededError(
                f"Token budget exceeded ({summary.total_tokens} >= {token_cap})"
            )
        if cost_cap is not None and summary.cost_usd is not None and summary.cost_usd >= cost_cap:
            raise TokenBudgetExceededError(
                f"Cost budget exceeded (${summary.cost_usd:.6f} >= ${cost_cap:.6f})"
            )

    def unavailable_reason(self, model: str) -> str | None:
        """Why `model` is skipped for the rest of this run, or None if it can be used."""
        blocked: dict[str, str] = getattr(self, "_unavailable", {})
        return blocked.get(model) or blocked.get(f"{_provider(model)}/*")

    def first_available(self, model: str, role: str | None = None) -> str:
        """The model a call for `model` would actually reach right now (skips blocked ones)."""
        for candidate in self.candidates_for(model, role=role):
            if self.unavailable_reason(candidate) is None:
                return candidate
        return model

    def _mark_unavailable(self, model: str, status: int, exc: BaseException) -> None:
        blocked = self.__dict__.setdefault("_unavailable", {})
        key = f"{_provider(model)}/*" if status in _PROVIDER_DOWN_STATUSES else model
        if key not in blocked:
            blocked[key] = f"HTTP {status}: {type(exc).__name__}: {str(exc)[:300]}"
            what = "no credit or bad key" if status in _PROVIDER_DOWN_STATUSES else "not usable"
            logger.warning("Skipping %s for the rest of this run (HTTP %s, %s).", key, status, what)

    def _switch_to_fallback_key(self, model: str, status: int) -> bool:
        prov = _provider(model)
        used_fallback: set[str] = self.__dict__.setdefault("_used_fallback_keys", set())
        if prov in used_fallback:
            return False
        env_name = f"{prov.upper()}_API_KEY_FALLBACK"
        fallback_key = os.environ.get(env_name, "").strip()
        primary_key = os.environ.get(f"{prov.upper()}_API_KEY", "").strip()
        if fallback_key and fallback_key != primary_key:
            used_fallback.add(prov)
            self.__dict__.setdefault("_active_api_keys", {})[prov] = fallback_key
            logger.warning(
                "Provider '%s' returned HTTP %s; switching to %s for the rest of this run.",
                prov,
                status,
                env_name,
            )
            return True
        return False

    def candidates_for(self, model: str, role: str | None = None) -> list[str]:
        """Return deduplicated candidates: requested model -> role fallbacks -> global fallbacks."""
        role_fb = self.cfg.get("role_fallbacks", {}).get(role, []) if role else []
        global_fb = self.cfg.get("fallbacks", [])
        return list(dict.fromkeys([model, *role_fb, *global_fb]))

    def backend_for(self, role: str | None) -> dict[str, Any]:
        """Return backend config for `role`, defaulting safely to OpenRouter/LiteLLM."""
        backends = self.cfg.get("backends") or {}
        if role is not None and isinstance(backends.get(role), dict):
            return dict(backends[role])
        return {"type": "openrouter"}

    def skills_config(self) -> dict[str, Any]:
        """Return parsed `skills` configuration mapping, or empty dict when omitted."""
        skills = self.cfg.get("skills")
        return dict(skills) if isinstance(skills, dict) else {}

    def chat_config(self) -> dict[str, Any]:
        """Return parsed `chat` configuration mapping, or empty dict when omitted."""
        chat = self.cfg.get("chat")
        return dict(chat) if isinstance(chat, dict) else {}

    def chat_settings(self) -> ChatSettings:
        """Return typed `ChatSettings` view computed from the current `chat` block."""
        return ChatSettings.from_dict(self.chat_config())

    def knowledge_config(self) -> dict[str, Any]:
        """Return parsed `knowledge` configuration mapping, or empty dict when omitted."""
        knowledge = self.cfg.get("knowledge")
        return dict(knowledge) if isinstance(knowledge, dict) else {}

    def pricing(self) -> dict[str, Any]:
        """Optional `pricing` table (USD per 1M tokens) for the API-equivalent estimate."""
        table = self.cfg.get("pricing")
        return dict(table) if isinstance(table, dict) else {}

    def _append_call(self, entry: dict[str, Any]) -> None:
        """Record one billed (or free) model call."""
        entry["api_cost_usd"], entry["api_cost_source"] = api_equivalent_cost(
            entry, self.pricing()
        )
        self.call_log.append(entry)

    def record_harness_call(
        self,
        *,
        role: str,
        requested_model: str,
        used_model: str,
        harness: str,
        harness_version: str | None,
        elapsed_ms: float,
        auth_mode: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        total_tokens: int = 0,
        cost_usd: float | None = None,
        cost_source: str = "unavailable",
        usage_reported: bool = False,
        error: str | None = None,
        api_cost_usd: float | None = None,
    ) -> None:
        """Append one harness invocation's honest telemetry into `call_log`."""
        self._append_call(
            {
                "role": role,
                "requested_model": requested_model,
                "used_model": used_model,
                "harness": harness,
                "harness_version": harness_version,
                **({"auth_mode": auth_mode} if auth_mode else {}),
                "attempts": 1,
                "elapsed_ms": round(float(elapsed_ms), 1),
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "cached_tokens": int(cached_tokens),
                "reasoning_tokens": int(reasoning_tokens),
                "total_tokens": int(total_tokens),
                "cost_usd": cost_usd,
                "cost_source": cost_source,
                **({"api_cost_usd": api_cost_usd} if api_cost_usd is not None else {}),
                "usage_reported": usage_reported,
                "timestamp": datetime.now(UTC).isoformat(),
                **({"error": error} if error else {}),
            }
        )

    async def _complete_with_harness(
        self,
        backend: dict[str, Any],
        model: str,
        system: str,
        user: str,
        *,
        role: str | None,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        from atlas.harnesses import HarnessError, get_harness_adapter

        provider = str(backend["provider"])
        target_model = str(backend.get("model") or model)
        timeout = float(backend.get("timeout_seconds") or self.timeout_for(role))
        sem = self._get_role_semaphore(role)
        started = time.monotonic()
        adapter = (
            get_harness_adapter(provider, backend)
            if provider == "acp"
            else get_harness_adapter(provider)
        )
        extra_kwargs: dict[str, Any] = {}
        if backend.get("effort") is not None:
            extra_kwargs["effort"] = str(backend["effort"])
        try:
            async with sem:
                self._check_budget()
                result = await adapter.run_structured(
                    role=role or "unknown",
                    model=target_model,
                    system=system,
                    user=user,
                    json_schema=json_schema,
                    timeout_seconds=timeout,
                    auth=backend.get("auth"),
                    max_budget_usd=(
                        float(backend["max_budget_usd"])
                        if backend.get("max_budget_usd") is not None
                        else None
                    ),
                    tools=list(backend["tools"]) if backend.get("tools") is not None else None,
                    **extra_kwargs,
                )
            self.record_harness_call(
                role=role or "unknown",
                requested_model=target_model,
                used_model=result.used_model,
                harness=result.harness,
                harness_version=result.harness_version,
                auth_mode=result.auth_mode,
                elapsed_ms=result.elapsed_ms,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                cached_tokens=result.cached_tokens,
                reasoning_tokens=result.reasoning_tokens,
                total_tokens=result.total_tokens,
                cost_usd=result.cost_usd,
                cost_source=result.cost_source,
                usage_reported=result.usage_reported,
                api_cost_usd=result.api_cost_usd,
            )
            return result.used_model, result.text
        except TokenBudgetExceededError:
            raise
        except Exception as exc:
            # A failed run may still have been billed (e.g. Claude Code stopped by
            # --max-budget-usd); adapters attach what the harness reported.
            failed_usage: dict[str, Any] = dict(getattr(exc, "usage", None) or {})
            self.record_harness_call(
                role=role or "unknown",
                requested_model=target_model,
                used_model=target_model,
                harness=provider,
                harness_version=None,
                elapsed_ms=round((time.monotonic() - started) * 1000, 1),
                prompt_tokens=int(failed_usage.get("prompt_tokens") or 0),
                completion_tokens=int(failed_usage.get("completion_tokens") or 0),
                cached_tokens=int(failed_usage.get("cached_tokens") or 0),
                reasoning_tokens=int(failed_usage.get("reasoning_tokens") or 0),
                total_tokens=int(failed_usage.get("total_tokens") or 0),
                cost_usd=failed_usage.get("cost_usd"),
                cost_source=str(failed_usage.get("cost_source") or "unavailable"),
                usage_reported=bool(failed_usage.get("usage_reported")),
                api_cost_usd=failed_usage.get("api_cost_usd"),
                error=f"{type(exc).__name__}: {exc}",
            )
            if isinstance(exc, HarnessError) and backend.get("fallback") == "router":
                fallback_model = str(backend.get("router_model") or model)
                logger.warning(
                    "Harness failed for role '%s' (%s); falling back to LiteLLM ModelRouter (%s).",
                    role,
                    exc,
                    fallback_model,
                )
                return await self._complete_litellm(fallback_model, system, user, role=role)
            raise

    async def complete_structured(
        self,
        model: str,
        system: str,
        user: str,
        *,
        role: str | None = None,
        json_schema: dict[str, Any] | None = None,
        use_harness: bool = True,
        backend_override: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Dispatch structured JSON request with optional JSON Schema enforcement for harnesses."""
        backend = dict(backend_override) if backend_override is not None else self.backend_for(role)
        if use_harness and backend.get("type") == "harness":
            return await self._complete_with_harness(
                backend, model, system, user, role=role, json_schema=json_schema
            )
        return await self._complete_litellm(model, system, user, role=role)

    async def complete(
        self, model: str, system: str, user: str, role: str | None = None
    ) -> tuple[str, str]:
        """Try the configured backend (harness or LiteLLM model + fallbacks)."""
        backend = self.backend_for(role)
        if backend.get("type") == "harness":
            return await self._complete_with_harness(backend, model, system, user, role=role)
        return await self._complete_litellm(model, system, user, role=role)

    async def _complete_litellm(
        self, model: str, system: str, user: str, role: str | None = None
    ) -> tuple[str, str]:
        last_err: Exception | None = None
        attempts = int(self.cfg["limits"].get("attempts_per_model", 1))
        timeout = self.timeout_for(role)
        candidates = self.candidates_for(model, role=role)
        max_tokens = self.max_tokens_for(role)
        sem = self._get_semaphore()
        total_attempts = 0
        started = time.monotonic()

        def record(response: Any, candidate: str, error: str | None = None) -> None:
            # Every response the provider returned is logged, including unusable ones:
            # they are normally billed, so leaving them out would under-report spend.
            self._append_call(
                {
                    "role": role,
                    "requested_model": model,
                    "used_model": candidate,
                    "attempts": total_attempts,
                    "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                    "timestamp": datetime.now(UTC).isoformat(),
                    **extract_usage_metrics(response),
                    **({"error": error} if error else {}),
                }
            )

        for candidate in candidates:
            skip_reason = self.unavailable_reason(candidate)
            if skip_reason is not None:
                last_err = last_err or RuntimeError(f"{candidate} skipped earlier: {skip_reason}")
                continue
            switched_for_candidate = False
            attempt = 0
            while attempt < attempts:
                total_attempts += 1
                response: Any = None
                extra_kwargs: dict[str, Any] = {}
                active_key = self.__dict__.get("_active_api_keys", {}).get(_provider(candidate))
                if active_key:
                    extra_kwargs["api_key"] = active_key
                try:
                    async with sem:
                        # Checked here, not when the call is queued: parallel calls (research,
                        # judge) all queue at once, before any of them has spent anything.
                        self._check_budget()
                        response = await asyncio.wait_for(
                            _get_litellm().acompletion(
                                model=candidate,
                                max_tokens=max_tokens,
                                timeout=timeout,
                                messages=_cache_marked_messages(candidate, system, user),
                                **extra_kwargs,
                            ),
                            timeout=timeout + 5,
                        )
                    choices = getattr(response, "choices", None)
                    if not choices:
                        raise ValueError(f"Model {candidate} returned no choices")
                    if getattr(choices[0], "finish_reason", None) in _TRUNCATED_FINISH_REASONS:
                        raise OutputTruncatedError(
                            f"Model {candidate} stopped at the output limit of {max_tokens} "
                            f"tokens for role '{role}', so its answer is incomplete. Raise "
                            f"limits.max_tokens_by_role.{role} in the model config, or ask "
                            "for less output. Fallback models were not tried: they share the "
                            "same limit and prompt, so each would be cut off and billed too."
                        )
                    content = getattr(choices[0].message, "content", None)
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError(f"Model {candidate} returned empty content")

                    record(response, candidate)
                    return candidate, content.strip()
                except TokenBudgetExceededError:
                    raise  # a spending cap is not a model failure: do not try fallbacks
                except OutputTruncatedError as exc:
                    record(response, candidate, error=str(exc))
                    raise exc from None
                except Exception as exc:  # model/provider failures are isolated here
                    last_err = exc
                    if response is not None:
                        record(response, candidate, error=f"{type(exc).__name__}: {exc}")
                    status = _status_code(exc)
                    if (
                        status in _PROVIDER_DOWN_STATUSES
                        and not switched_for_candidate
                        and self._switch_to_fallback_key(candidate, status)
                    ):
                        switched_for_candidate = True
                        continue
                    if status in _PROVIDER_DOWN_STATUSES | _MODEL_DOWN_STATUSES:
                        self._mark_unavailable(candidate, status, exc)
                    logger.warning(
                        "Model call failed (role=%s, candidate=%s, attempt=%d/%d): %s: %s",
                        role,
                        candidate,
                        attempt + 1,
                        attempts,
                        type(exc).__name__,
                        exc,
                    )
                    if status in _NO_RETRY_STATUSES:
                        break  # the same request would fail the same way; try the next model
                    attempt += 1
                    if attempt < attempts:
                        await asyncio.sleep(min(2 ** (attempt - 1), 8))

        raise RuntimeError(
            f"All configured models failed for role request '{model}'. "
            f"Last error: {type(last_err).__name__}: {last_err}"
        ) from last_err
