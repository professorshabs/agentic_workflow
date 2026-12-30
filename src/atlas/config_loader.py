"""Pure YAML configuration discovery, deep-merge, and schema validation (zero LLM imports)."""

from __future__ import annotations

import importlib.resources
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"

_ALLOWED_LOCAL_PROVIDERS = {"ollama", "lm_studio"}
_ALLOWED_CHAT_PERMISSIONS = {"ask", "auto-edit", "read-only"}
_ALLOWED_CHAT_CONSOLIDATORS = {"on_conflict", "always_neon", "always_hydrogen"}
_ALLOWED_CHAT_OPENROUTER_FALLBACK = {"ask", "never"}
_CHAT_THEMES = frozenset(
    {
        "lungisi-dark",
        "lungisi-light",
        "terminal",
        "auto",
        "dark",
        "light",
        "native",
        "transparent",
        "terminal-default",
        "system",
    }
)


def _user_config_path() -> Path:
    return Path.home() / ".atlas" / "config.yaml"


def _packaged_default_config(filename: str) -> Path:
    return Path(str(importlib.resources.files("atlas.defaults").joinpath(filename)))


def _deep_merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` over `base` without mutating either mapping."""
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(val, dict):
            merged[key] = _deep_merge_config(existing, val)
        else:
            merged[key] = val
    return merged


def _base_default_config_path(*, default_config: Path | None = None) -> Path:
    """Return the base config used beneath partial `~/.atlas/config.yaml` overlays."""
    base_def = default_config or DEFAULT_CONFIG
    pkg_harness = base_def.parent / "harness.yaml"
    if pkg_harness.is_file():
        return pkg_harness
    if base_def.is_file():
        return base_def
    packaged_harness = _packaged_default_config("harness.yaml")
    if packaged_harness.is_file():
        return packaged_harness
    return _packaged_default_config("models.yaml")


def resolve_default_config(*, default_config: Path | None = None) -> Path:
    """Resolve config path from ATLAS_CONFIG env var, CWD, repo config, or packaged default."""
    base_def = default_config or DEFAULT_CONFIG
    env_path = os.environ.get("ATLAS_CONFIG")
    if env_path:
        return Path(env_path)
    cwd_candidate = Path.cwd() / "config" / "models.yaml"
    if cwd_candidate.is_file():
        return cwd_candidate
    if base_def.is_file():
        return base_def
    return _packaged_default_config("models.yaml")


def resolve_chat_config(
    explicit: Path | None = None,
    *,
    default_config: Path | None = None,
) -> Path:
    """Resolve interactive chat config: explicit -> ATLAS_CONFIG -> cwd -> ~/.atlas -> defaults."""
    base_def = default_config or DEFAULT_CONFIG
    if explicit is not None:
        return Path(explicit)
    env_path = os.environ.get("ATLAS_CONFIG")
    if env_path:
        return Path(env_path)
    cwd_harness = Path.cwd() / "config" / "harness.yaml"
    if cwd_harness.is_file():
        return cwd_harness
    cwd_models = Path.cwd() / "config" / "models.yaml"
    if cwd_models.is_file():
        return cwd_models
    user_cfg = _user_config_path()
    if user_cfg.is_file():
        return user_cfg
    pkg_harness = base_def.parent / "harness.yaml"
    if pkg_harness.is_file():
        return pkg_harness
    if base_def.is_file():
        return base_def
    packaged_harness = _packaged_default_config("harness.yaml")
    if packaged_harness.is_file():
        return packaged_harness
    return _packaged_default_config("models.yaml")


def load_config_dict(path: Path, *, default_config: Path | None = None) -> dict[str, Any]:
    """Load `path` as YAML mapping, merging partial `~/.atlas/config.yaml` over base defaults."""
    if not path.is_file():
        raise FileNotFoundError(f"Model config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    is_user_cfg = path.resolve() == _user_config_path().resolve()
    if raw is None and is_user_cfg:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Model config must be a YAML mapping: {path}")
    if is_user_cfg and ("roles" not in raw or "limits" not in raw):
        base_path = _base_default_config_path(default_config=default_config)
        base_raw = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        if not isinstance(base_raw, dict):
            raise ValueError(f"Base model config must be a YAML mapping: {base_path}")
        return _deep_merge_config(base_raw, raw)
    return raw


def _validate_chat_config(chat: Any, *, allow_status_line_command: bool = False) -> None:
    """Validate optional `chat:` configuration block."""
    if not isinstance(chat, dict):
        raise ValueError("'chat' must be a mapping")
    driver = chat.get("driver")
    if driver is not None and (not isinstance(driver, str) or not driver.strip()):
        raise ValueError("chat.driver must be a non-empty string")
    perms = chat.get("permissions")
    if perms is not None and perms not in _ALLOWED_CHAT_PERMISSIONS:
        raise ValueError(
            f"chat.permissions must be one of {sorted(_ALLOWED_CHAT_PERMISSIONS)}"
        )
    plan_review = chat.get("plan_review")
    if plan_review is not None and not isinstance(plan_review, bool):
        raise ValueError("chat.plan_review must be true or false")
    live = chat.get("claude_live_session")
    if live is not None and not isinstance(live, bool):
        raise ValueError("chat.claude_live_session must be true or false")
    acp_live = chat.get("acp_live_session")
    if acp_live is not None and not isinstance(acp_live, bool):
        raise ValueError("chat.acp_live_session must be true or false")
    agy_transport = chat.get("agy_chat_transport")
    if agy_transport is not None and agy_transport not in ("cli", "acp"):
        raise ValueError("chat.agy_chat_transport must be 'cli' or 'acp'")
    gemma_reviews = chat.get("gemma_reviews")
    if gemma_reviews is not None and gemma_reviews not in ("on_request", "auto"):
        raise ValueError(
            "chat.gemma_reviews must be 'on_request' (cloud reviewers only when you type "
            "/review, /supervise or /handoff) or 'auto' (Gemma may consult and hand off)"
        )
    lookups = chat.get("lookups")
    if lookups is not None and not isinstance(lookups, bool):
        raise ValueError(
            "chat.lookups must be true or false (Gemma's web_search and ask_cloud tools)"
        )
    lookup_model = chat.get("lookup_model")
    if lookup_model is not None and (
        not isinstance(lookup_model, str) or not lookup_model.strip()
    ):
        raise ValueError(
            "chat.lookup_model must be a Claude Code model name such as haiku "
            "(the model behind Gemma's web_search and ask_cloud)"
        )
    review_model = chat.get("review_model")
    if review_model is not None and (
        not isinstance(review_model, str) or not review_model.strip()
    ):
        raise ValueError(
            "chat.review_model must be a model name such as haiku (the model /review uses)"
        )
    plan_verify = chat.get("plan_verify")
    if plan_verify is not None and not isinstance(plan_verify, bool):
        raise ValueError("chat.plan_verify must be true or false")
    lenses = chat.get("plan_review_lenses")
    if lenses is not None and (
        isinstance(lenses, bool) or not isinstance(lenses, int) or lenses < 0
    ):
        raise ValueError("chat.plan_review_lenses must be an integer >= 0 (0 = no lenses)")
    plan_model = chat.get("plan_model")
    if plan_model is not None and (not isinstance(plan_model, str) or not plan_model.strip()):
        raise ValueError(
            "chat.plan_model must be a model name such as sonnet (leave it out to plan with "
            "the current chat model)"
        )
    plan_escalate = chat.get("plan_escalate_model")
    if plan_escalate is not None and (
        not isinstance(plan_escalate, str) or not plan_escalate.strip()
    ):
        raise ValueError(
            "chat.plan_escalate_model must be a model name such as sonnet (leave it out to "
            "disable escalation on stalled gate revisions)"
        )
    effort = chat.get("effort")
    if effort is not None and effort not in ("low", "medium", "high", "xhigh", "max"):
        raise ValueError("chat.effort must be one of low, medium, high, xhigh, max")
    attempts = chat.get("plan_build_attempts")
    if attempts is not None and (
        isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1
    ):
        raise ValueError("chat.plan_build_attempts must be an integer >= 1")
    agy_allow = chat.get("agy_allow_commands")
    if agy_allow is not None:
        if not isinstance(agy_allow, list):
            raise ValueError("chat.agy_allow_commands must be a list of commands")
        for cmd in agy_allow:
            words = cmd.split() if isinstance(cmd, str) else []
            if (
                not words
                or cmd.strip() == "*"
                or any(ch in cmd for ch in "$`;|&<>")
                or words[0] in ("sudo", "doas", "rm")
            ):
                raise ValueError(
                    "chat.agy_allow_commands entries must be plain commands such as "
                    f"`brain context` (not {cmd!r})"
                )
    for minutes_key in ("turn_timeout_minutes", "turn_idle_minutes", "plan_check_minutes"):
        minutes = chat.get(minutes_key)
        if minutes is not None and (
            isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or minutes <= 0
        ):
            raise ValueError(f"chat.{minutes_key} must be a number of minutes > 0")
    plan_skills = chat.get("plan_skills")
    if plan_skills is not None and (
        isinstance(plan_skills, bool) or not isinstance(plan_skills, int) or plan_skills < 0
    ):
        raise ValueError("chat.plan_skills must be an integer >= 0 (0 = don't pick skills)")
    min_score = chat.get("plan_skill_min_score")
    if min_score is not None and (
        isinstance(min_score, bool)
        or not isinstance(min_score, (int, float))
        or not 0 <= float(min_score) <= 1
    ):
        raise ValueError("chat.plan_skill_min_score must be a number from 0 to 1")
    merger = chat.get("review_merger")
    if merger is not None and (not isinstance(merger, str) or not merger.strip()):
        raise ValueError(
            "chat.review_merger must be a Claude Code or agy model name (e.g. sonnet)"
        )
    access = chat.get("supervise_access")
    if access is not None and access not in ("full", "read-only"):
        raise ValueError("chat.supervise_access must be 'full' or 'read-only'")
    consolidator = chat.get("consolidator")
    if consolidator is not None and consolidator not in _ALLOWED_CHAT_CONSOLIDATORS:
        raise ValueError(
            f"chat.consolidator must be one of {sorted(_ALLOWED_CHAT_CONSOLIDATORS)}"
        )
    gmax = chat.get("guidance_max_tokens")
    if gmax is not None and (isinstance(gmax, bool) or not isinstance(gmax, int) or gmax < 200):
        raise ValueError("chat.guidance_max_tokens must be an integer >= 200")
    or_fb = chat.get("openrouter_fallback")
    if or_fb is not None and or_fb not in _ALLOWED_CHAT_OPENROUTER_FALLBACK:
        raise ValueError(
            f"chat.openrouter_fallback must be one of {sorted(_ALLOWED_CHAT_OPENROUTER_FALLBACK)}"
        )
    if "status_line_command" in chat:
        if not allow_status_line_command:
            raise ValueError(
                "chat.status_line_command is only allowed in ~/.atlas/config.yaml or "
                "ATLAS_STATUS_LINE_CMD"
            )
        slc = chat.get("status_line_command")
        if slc is not None and (not isinstance(slc, str) or not slc.strip()):
            raise ValueError("chat.status_line_command must be a non-empty string")
    for flag in (
        "agent_tools",
        "ask_oracle",
        "switch_llm",
        "verify_on_stop",
        "stream_markdown",
        "render_diagrams",
        "shell_sandbox",
    ):
        if chat.get(flag) is not None and not isinstance(chat.get(flag), bool):
            raise ValueError(f"chat.{flag} must be true or false")
    theme = chat.get("theme")
    if theme is not None and (
        not isinstance(theme, str) or theme.strip().lower() not in _CHAT_THEMES
    ):
        raise ValueError(f"chat.theme must be one of: {', '.join(sorted(_CHAT_THEMES))}")
    for list_key in ("supervisors", "handoff"):
        vals = chat.get(list_key)
        if vals is not None and (
            not isinstance(vals, list) or not all(isinstance(v, str) and v.strip() for v in vals)
        ):
            raise ValueError(f"chat.{list_key} must be a list of non-empty strings")
    sup_fb = chat.get("supervisor_fallbacks")
    if sup_fb is not None:
        if not isinstance(sup_fb, dict):
            raise ValueError(
                "chat.supervisor_fallbacks must be a mapping of supervisor name to fallback list"
            )
        for key, targets in sup_fb.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("chat.supervisor_fallbacks keys must be non-empty strings")
            if (
                not isinstance(targets, list)
                or not all(isinstance(t, str) and t.strip() for t in targets)
            ):
                raise ValueError(
                    f"chat.supervisor_fallbacks[{key!r}] must be a list of non-empty model names"
                )

    lb = chat.get("local_bootstrap")
    if lb is not None:
        if not isinstance(lb, dict):
            raise ValueError("chat.local_bootstrap must be a mapping")
        enabled = lb.get("enabled")
        if enabled is not None and not isinstance(enabled, bool):
            raise ValueError("chat.local_bootstrap.enabled must be true or false")
        order = lb.get("order")
        if order is not None and (
            not isinstance(order, list)
            or not order
            or any(p not in _ALLOWED_LOCAL_PROVIDERS for p in order)
        ):
            raise ValueError(
                f"chat.local_bootstrap.order must be a non-empty subset of "
                f"{sorted(_ALLOWED_LOCAL_PROVIDERS)}"
            )
        for ctx_key in ("lm_studio_context", "ollama_context"):
            ctx_val = lb.get(ctx_key)
            if ctx_val is not None and (
                isinstance(ctx_val, bool) or not isinstance(ctx_val, int) or ctx_val < 1024
            ):
                raise ValueError(f"chat.local_bootstrap.{ctx_key} must be an integer >= 1024")
        ttl = lb.get("lm_studio_ttl_seconds")
        if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 0):
            raise ValueError("chat.local_bootstrap.lm_studio_ttl_seconds must be an integer >= 0")
        keep_alive = lb.get("ollama_keep_alive")
        if keep_alive is not None and (not isinstance(keep_alive, str) or not keep_alive.strip()):
            raise ValueError("chat.local_bootstrap.ollama_keep_alive must be a non-empty string")

    esc = chat.get("escalation")
    if esc is not None:
        if not isinstance(esc, dict):
            raise ValueError("chat.escalation must be a mapping")
        for key in (
            "tool_error_streak",
            "repeat_failure",
            "idle_seconds",
            "request_timeout_seconds",
        ):
            val = esc.get(key)
            if val is not None and (isinstance(val, bool) or float(val) <= 0):
                raise ValueError(f"chat.escalation.{key} must be > 0")


def _validate_knowledge_config(knowledge: Any) -> None:
    """Validate optional `knowledge:` configuration block (Qdrant + Obsidian brain)."""
    if not isinstance(knowledge, dict):
        raise ValueError("'knowledge' must be a mapping")
    for str_key in ("qdrant_url", "embedding_model", "brain_path"):
        val = knowledge.get(str_key)
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise ValueError(f"knowledge.{str_key} must be a non-empty string")
    cols = knowledge.get("qdrant_collections")
    if cols is not None and (
        not isinstance(cols, list) or not all(isinstance(c, str) and c.strip() for c in cols)
    ):
        raise ValueError("knowledge.qdrant_collections must be a list of non-empty strings")
    playbooks = knowledge.get("playbook_collections")
    if playbooks is not None and (
        not isinstance(playbooks, list)
        or not all(isinstance(c, str) and c.strip() for c in playbooks)
    ):
        raise ValueError("knowledge.playbook_collections must be a list of non-empty strings")
    for int_key in ("embedding_dim", "max_results"):
        ival = knowledge.get(int_key)
        if ival is not None and (isinstance(ival, bool) or not isinstance(ival, int) or ival < 1):
            raise ValueError(f"knowledge.{int_key} must be an integer >= 1")
    auto_ctx = knowledge.get("auto_context")
    if (
        auto_ctx is not None
        and not isinstance(auto_ctx, bool)
        and str(auto_ctx).strip().lower() not in ("always", "keywords", "off")
    ):
        raise ValueError(
            "knowledge.auto_context must be always, keywords or off (true = keywords, "
            "false = off)"
        )
    timeout = knowledge.get("timeout_seconds")
    if timeout is not None and (isinstance(timeout, bool) or float(timeout) <= 0):
        raise ValueError("knowledge.timeout_seconds must be > 0")


@dataclass(frozen=True)
class ChatSettings:
    """Typed view of scalar/list `chat:` settings with defaults defined in one place.

    Nested sub-configs (`escalation`, `local_bootstrap`) stay in their dedicated helpers.
    """

    driver: str = "gemma"
    permissions: str = "ask"
    effort: str = "medium"
    supervisors: tuple[str, ...] = ("sonnet", "neon-medium")
    supervisor_fallbacks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    consolidator: str = "always_neon"
    review_merger: str = "sonnet"
    supervise_access: str = "full"
    guidance_max_tokens: int = 2000
    handoff: tuple[str, ...] = ("sonnet", "neon-medium")
    openrouter_fallback: str = "ask"
    turn_timeout_minutes: float = 120.0
    turn_idle_minutes: float = 15.0
    claude_live_session: bool = True
    acp_live_session: bool = True
    agy_chat_transport: str = "cli"
    gemma_reviews: str = "on_request"
    review_model: str = "haiku"
    lookups: bool = True
    lookup_model: str = "haiku"
    plan_review: bool = True
    plan_verify: bool = True
    plan_review_lenses: int = 7
    plan_model: str = ""
    plan_escalate_model: str = ""
    plan_build_attempts: int = 3
    plan_check_minutes: float = 20.0
    plan_skills: int = 2
    plan_skill_min_score: float = 0.6
    agy_allow_commands: tuple[str, ...] = ()
    agent_tools: bool = True
    stream_markdown: bool = False
    render_diagrams: bool = True
    shell_sandbox: bool = False
    theme: str | None = None
    worktree: bool = False
    verify_on_stop: bool = True
    reasoning_effort: str | None = "none"
    ask_oracle: bool = False
    switch_llm: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> ChatSettings:
        cfg = raw if isinstance(raw, Mapping) else {}

        def _str(key: str, default: str) -> str:
            val = cfg.get(key)
            return str(val).strip() if val is not None and str(val).strip() else default

        def _opt_str(key: str) -> str:
            val = cfg.get(key)
            return str(val).strip() if val is not None else ""

        def _str_tuple(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
            val = cfg.get(key)
            if isinstance(val, (list, tuple)):
                return tuple(str(x).strip() for x in val if str(x).strip()) or default
            return default

        def _float(key: str, default: float) -> float:
            val = cfg.get(key)
            return float(val) if val is not None else default

        def _int(key: str, default: int) -> int:
            val = cfg.get(key)
            return int(val) if val is not None else default

        def _bool(key: str, default: bool) -> bool:
            val = cfg.get(key)
            return bool(val) if val is not None else default

        raw_fb = cfg.get("supervisor_fallbacks")
        sup_fb: dict[str, tuple[str, ...]] = {}
        if isinstance(raw_fb, Mapping):
            for k, v in raw_fb.items():
                if isinstance(v, (list, tuple)):
                    sup_fb[str(k).strip()] = tuple(str(x).strip() for x in v if str(x).strip())

        if "reasoning_effort" in cfg:
            raw_re = cfg["reasoning_effort"]
            reasoning_effort: str | None = str(raw_re) if raw_re is not None else None
        else:
            reasoning_effort = "none"

        raw_theme = cfg.get("theme")
        theme = str(raw_theme).strip() if isinstance(raw_theme, str) and raw_theme.strip() else None

        raw_allow = cfg.get("agy_allow_commands")
        allow_cmds = (
            tuple(str(x) for x in raw_allow if str(x).strip())
            if isinstance(raw_allow, (list, tuple))
            else ()
        )

        return cls(
            driver=_str("driver", "gemma"),
            permissions=_str("permissions", "ask"),
            effort=_str("effort", "medium"),
            supervisors=_str_tuple("supervisors", ("sonnet", "neon-medium")),
            supervisor_fallbacks=sup_fb,
            consolidator=_str("consolidator", "always_neon"),
            review_merger=_str("review_merger", "sonnet"),
            supervise_access=_str("supervise_access", "full").lower(),
            guidance_max_tokens=int(cfg.get("guidance_max_tokens") or 2000),
            handoff=_str_tuple("handoff", ("sonnet", "neon-medium")),
            openrouter_fallback=_str("openrouter_fallback", "ask"),
            turn_timeout_minutes=_float("turn_timeout_minutes", 120.0),
            turn_idle_minutes=_float("turn_idle_minutes", 15.0),
            claude_live_session=_bool("claude_live_session", True),
            acp_live_session=_bool("acp_live_session", True),
            agy_chat_transport=_str("agy_chat_transport", "cli").lower(),
            gemma_reviews=_str("gemma_reviews", "on_request"),
            review_model=_str("review_model", "haiku"),
            lookups=_bool("lookups", True),
            lookup_model=_str("lookup_model", "haiku"),
            plan_review=_bool("plan_review", True),
            plan_verify=_bool("plan_verify", True),
            plan_review_lenses=_int("plan_review_lenses", 7),
            plan_model=_opt_str("plan_model"),
            plan_escalate_model=_opt_str("plan_escalate_model"),
            plan_build_attempts=max(1, _int("plan_build_attempts", 3)),
            plan_check_minutes=_float("plan_check_minutes", 20.0),
            plan_skills=_int("plan_skills", 2),
            plan_skill_min_score=_float("plan_skill_min_score", 0.6),
            agy_allow_commands=allow_cmds,
            agent_tools=_bool("agent_tools", True),
            stream_markdown=_bool("stream_markdown", False),
            render_diagrams=_bool("render_diagrams", True),
            shell_sandbox=_bool("shell_sandbox", False),
            theme=theme,
            worktree=_bool("worktree", False),
            verify_on_stop=_bool("verify_on_stop", True),
            reasoning_effort=reasoning_effort,
            ask_oracle=_bool("ask_oracle", False),
            switch_llm=_bool("switch_llm", False),
        )


__all__ = [
    "DEFAULT_CONFIG",
    "ChatSettings",
    "_base_default_config_path",
    "_deep_merge_config",
    "_packaged_default_config",
    "_user_config_path",
    "_validate_chat_config",
    "_validate_knowledge_config",
    "load_config_dict",
    "resolve_chat_config",
    "resolve_default_config",
]
