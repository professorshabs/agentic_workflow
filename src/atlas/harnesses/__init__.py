"""Agentic harness adapters and pre-flight doctor diagnostics."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from atlas.local_models import (
    DEFAULT_LM_STUDIO_URL,
    DEFAULT_OLLAMA_URL,
    local_resolution_kwargs,
    resolve_local_model,
)
from atlas.skills import discover_skills

from .acp import ACPAdapter
from .antigravity import AntigravityCLIAdapter
from .base import (
    AuthStatus,
    HarnessAdapter,
    HarnessAuthError,
    HarnessError,
    HarnessInvocationResult,
    HarnessUnavailableError,
    env_credential_source,
)
from .claude_code import ClaudeCodeAdapter
from .dispatcher import HarnessDispatcher
from .local_openai import LocalOpenAIAdapter

if TYPE_CHECKING:
    from atlas.router import ModelRouter


def get_harness_adapter(provider: str, backend: dict[str, Any] | None = None) -> HarnessAdapter:
    """Return the configured CLI harness adapter by provider name."""
    if provider == "antigravity":
        return AntigravityCLIAdapter()
    if provider == "claude_code":
        return ClaudeCodeAdapter()
    if provider == "acp":
        return ACPAdapter.from_config(backend)
    raise ValueError(f"Unsupported harness provider: {provider}")


def get_local_harness_adapter(name: str) -> LocalOpenAIAdapter:
    """Return the configured local builder harness adapter."""
    if name == "local_openai":
        return LocalOpenAIAdapter()
    raise ValueError(f"Unsupported local harness: {name}")


_API_KEY_ENVS_BY_PROVIDER: dict[str, tuple[str, ...]] = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


# LiteLLM prefixes for models served on this machine: they need no API key.
_LOCAL_MODEL_PROVIDERS = frozenset(
    {"ollama", "ollama_chat", "lm_studio", "hosted_vllm", "llamafile", "local"}
)


def _cloud_provider_for_model(model: str, default_type: str) -> str:
    prefix = model.split("/", 1)[0].strip().lower() if "/" in model else ""
    if default_type == "openrouter" and prefix in ("", "openrouter"):
        return "openrouter"
    return prefix or default_type or "openrouter"


def _env_override_warning(env_names: tuple[str, ...]) -> str | None:
    """Warn when two credential variables for the same provider are both set."""
    present = [n for n in env_names if os.environ.get(n, "").strip()]
    if len(present) < 2:
        return None
    if set(present) >= {"GEMINI_API_KEY", "GOOGLE_API_KEY"}:
        return (
            "Both GEMINI_API_KEY and GOOGLE_API_KEY are set. Atlas reads GEMINI_API_KEY "
            "first, but the google-genai SDK prefers GOOGLE_API_KEY, so different tools can "
            "bill different keys. Unset one."
        )
    return f"{' and '.join(present)} are all set; the first one found ({present[0]}) is used."


def credential_whoami(environ: Mapping[str, str] | None = None) -> list[dict[str, str]]:
    """Every known credential variable that is set, masked. Values are never returned."""
    env = os.environ if environ is None else environ
    names: list[str] = []
    for candidates in _API_KEY_ENVS_BY_PROVIDER.values():
        names.extend(candidates)
    names.extend(["ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "QDRANT_API_KEY"])
    out: list[dict[str, str]] = []
    for name in dict.fromkeys(names):
        source = env_credential_source(name, env)
        if source:
            out.append({"name": name, "source": source})
    return out


def detect_terminal_diagnostics() -> dict[str, Any]:
    """Inspect terminal emulator, color depth, Unicode, clipboard route, and editor."""
    from atlas.tui.clipboard import detect_clipboard_route

    term = os.environ.get("TERM") or ""
    colorterm = (os.environ.get("COLORTERM") or "").lower()
    no_color = os.environ.get("NO_COLOR") is not None
    if no_color or term.lower() == "dumb":
        color_depth = "monochrome"
    elif "truecolor" in colorterm or "24bit" in colorterm:
        color_depth = "truecolor"
    elif "256color" in term.lower():
        color_depth = "256color"
    else:
        color_depth = "16color"
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    in_tmux = bool(os.environ.get("TMUX"))
    hints: list[str] = []
    if in_tmux and color_depth != "truecolor":
        hints.append("In tmux, enable truecolor with `set -as terminal-features ',*:RGB'`.")
    if no_color:
        hints.append("NO_COLOR is set; themes render in plain monochrome.")
    return {
        "term_program": os.environ.get("TERM_PROGRAM") or None,
        "term": term or None,
        "color_depth": color_depth,
        "no_color": no_color,
        "unicode": "utf" in enc,
        "clipboard": detect_clipboard_route(),
        "editor": os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi",
        "tmux": in_tmux,
        "hints": hints,
    }


async def run_doctor(
    router: ModelRouter,
    *,
    live: bool = False,
    conformance: bool = False,
) -> dict[str, Any]:
    """Run live pre-flight checks for configured harnesses, local daemons, API keys, and skills."""
    backends = router.cfg.get("backends") or {}
    harness_configs: dict[tuple[str, str | None], None] = {}
    acp_backends: dict[str, dict[str, Any]] = {}
    harness_models: dict[str, tuple[str, str | None]] = {}
    cloud_providers: set[str] = set()
    local_harnesses: set[str] = set()

    def _collect_backend_deps(cfg: dict[str, Any], *, role_name: str | None = None) -> None:
        btype = str(cfg.get("type", "openrouter") or "openrouter")
        if btype == "harness":
            prov = str(cfg.get("provider") or "")
            if prov == "acp":
                command_text = " ".join(cfg.get("command") or [])
                key = str(cfg.get("name") or cfg.get("preset") or command_text)
                acp_backends[key] = cfg
                if cfg.get("model"):
                    harness_models.setdefault(f"acp:{key}", (str(cfg["model"]), cfg.get("auth")))
            elif prov:
                auth_val = str(cfg["auth"]) if cfg.get("auth") is not None else None
                harness_configs[(prov, auth_val)] = None
                if cfg.get("model"):
                    harness_models.setdefault(prov, (str(cfg["model"]), auth_val))
        elif btype == "local_harness":
            local_harnesses.add(str(cfg.get("local_harness") or "local_openai"))
        elif btype in ("openrouter", "litellm"):
            explicit_model = str(cfg.get("model") or "").strip()
            if explicit_model:
                cloud_providers.add(_cloud_provider_for_model(explicit_model, btype))
            elif role_name and role_name in (router.cfg.get("roles") or {}):
                for m in router.models_for(role_name):
                    cloud_providers.add(_cloud_provider_for_model(m, btype))
            else:
                cloud_providers.add("openrouter" if btype == "openrouter" else "litellm")
        if cfg.get("fallback") == "router":
            fb_model = str(cfg.get("router_model") or cfg.get("fallback_model") or "").strip()
            if fb_model:
                cloud_providers.add(_cloud_provider_for_model(fb_model, "openrouter"))
            else:
                cloud_providers.add("openrouter")

    if not backends:
        cloud_providers.add("openrouter")
    else:
        for role_name, role_cfg in backends.items():
            if not isinstance(role_cfg, dict):
                continue
            _collect_backend_deps(role_cfg, role_name=role_name)

    checks: list[dict[str, Any]] = []
    all_ok = True

    for provider, auth_cfg in sorted(harness_configs, key=lambda item: (item[0], item[1] or "")):
        status = await get_harness_adapter(provider).check_auth(auth=auth_cfg)
        status_dump = status.model_dump(mode="json")
        if provider == "claude_code" and status.available and status.binary_path:
            from .claude_code import _claude_env, role_isolation_args

            flags = await role_isolation_args(status.binary_path, _claude_env(auth_cfg))
            status_dump["role_isolation"] = " ".join(flags) or None
        if status.available:
            from .process_group import check_version_floor

            ver_warn = check_version_floor(provider, status.version)
            if ver_warn:
                status_dump["version_warning"] = ver_warn
        checks.append(status_dump)
        if not (status.available and status.authenticated):
            all_ok = False

    for _key, acp_cfg in sorted(acp_backends.items()):
        acp_status = await ACPAdapter.from_config(acp_cfg).check_auth(auth=acp_cfg.get("auth"))
        acp_dump = acp_status.model_dump(mode="json")
        if acp_status.available:
            from .process_group import check_version_floor

            ver_warn = check_version_floor(f"acp:{_key}", acp_status.version)
            if ver_warn:
                acp_dump["version_warning"] = ver_warn
        checks.append(acp_dump)
        if not (acp_status.available and acp_status.authenticated):
            all_ok = False

    if local_harnesses:
        for lh_name in sorted(local_harnesses):
            lh_status = await get_local_harness_adapter(lh_name).check_auth()
            checks.append(lh_status.model_dump(mode="json"))
            if not (lh_status.available and lh_status.authenticated):
                all_ok = False

        builder_cfg = backends.get("builder") or {}
        providers = builder_cfg.get("local_providers") or {
            "ollama": DEFAULT_OLLAMA_URL,
            "lm_studio": DEFAULT_LM_STUDIO_URL,
        }
        local_res = await resolve_local_model(
            explicit_model=builder_cfg.get("local_model"),
            providers=providers,
            require_tool_smoke_check=live,
            **local_resolution_kwargs(builder_cfg),
        )
        local_ok = local_res.selected is not None
        if not local_ok:
            all_ok = False
        checks.append(
            {
                "provider": "local_model_daemon",
                "available": bool(local_res.candidates),
                "authenticated": True,
                "auth_mode": "local",
                "ready": local_ok,
                "selected_model": local_res.selected.name if local_res.selected else None,
                "candidates_count": len(local_res.candidates),
                "rejected": local_res.rejected,
                "details": local_res.reason,
            }
        )

    for prov in sorted(cloud_providers):
        if prov in _LOCAL_MODEL_PROVIDERS:
            checks.append(
                {
                    "provider": prov,
                    "available": True,
                    "authenticated": True,
                    "auth_mode": "local",
                    "details": "Model served on this machine; no API key needed.",
                    "login_hint": "",
                }
            )
            continue
        env_candidates = _API_KEY_ENVS_BY_PROVIDER.get(prov, (f"{prov.upper()}_API_KEY",))
        found_var = next((v for v in env_candidates if os.environ.get(v, "").strip()), None)
        has_key = found_var is not None
        if not has_key:
            all_ok = False
        env_hint = " or ".join(env_candidates)
        checks.append(
            {
                "provider": prov,
                "available": True,
                "authenticated": has_key,
                "auth_mode": "api_key",
                "details": (
                    f"{found_var} is set."
                    if found_var is not None
                    else f"{env_hint} is missing from environment."
                ),
                "login_hint": "" if has_key else f"Export {env_hint} in `.env` or shell.",
                "auth_source": env_credential_source(found_var) if found_var else None,
                "env_override_warning": _env_override_warning(env_candidates),
            }
        )

    skills_cfg = router.skills_config()
    skills_summary: dict[str, Any] = {"configured": bool(skills_cfg), "resolved": []}
    if skills_cfg:
        from atlas.skill_packs import pack_sync_status
        from atlas.skills import check_skill_requires

        discovered = discover_skills(
            list(skills_cfg.get("sources") or []),
            allowlist=list(skills_cfg["allowlist"]) if "allowlist" in skills_cfg else None,
        )
        skills_summary["resolved"] = sorted(discovered.keys())
        packs_cfg = skills_cfg.get("packs") or []
        if packs_cfg:
            skills_summary["packs_status"] = pack_sync_status(packs_cfg)
        missing_req = check_skill_requires(discovered)
        if missing_req:
            skills_summary["missing_requires"] = missing_req

    report: dict[str, Any] = {
        "healthy": all_ok,
        "checks": checks,
        "skills": skills_summary,
        "whoami": credential_whoami(),
        "terminal": detect_terminal_diagnostics(),
    }
    try:
        import contextlib

        from atlas.tui.usage import fetch_agy_usage

        with contextlib.suppress(Exception):
            agy_windows = await fetch_agy_usage(timeout=2.0)
            if agy_windows:
                report["usage_windows"] = [
                    {
                        "provider": w.provider,
                        "label": w.label,
                        "pct": w.pct,
                        "resets_at": w.resets_at,
                        "detail": w.detail,
                    }
                    for w in agy_windows
                ]
    except Exception:
        pass
    if conformance:
        report["conformance"] = await _run_conformance(harness_models, acp_backends)
        if any(
            not probe["passed"] for probes in report["conformance"].values() for probe in probes
        ):
            report["healthy"] = False
    return report


async def _run_conformance(
    harness_models: dict[str, tuple[str, str | None]],
    acp_backends: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Live probes for each configured harness that names a model (C2)."""
    import tempfile
    from pathlib import Path

    from .conformance import run_adapter_conformance

    out: dict[str, list[dict[str, Any]]] = {}
    for name, (model, auth) in sorted(harness_models.items()):
        if name.startswith("acp:"):
            adapter: HarnessAdapter = ACPAdapter.from_config(acp_backends[name[4:]])
        else:
            adapter = get_harness_adapter(name)
        with tempfile.TemporaryDirectory(prefix="atlas-conformance-") as tmp:
            results = await run_adapter_conformance(
                adapter, model=model, work_dir=Path(tmp), auth=auth
            )
        out[name] = [r.model_dump(mode="json") for r in results]
    return out


__all__ = [
    "ACPAdapter",
    "AntigravityCLIAdapter",
    "AuthStatus",
    "ClaudeCodeAdapter",
    "HarnessAdapter",
    "HarnessAuthError",
    "HarnessDispatcher",
    "HarnessError",
    "HarnessInvocationResult",
    "HarnessUnavailableError",
    "LocalOpenAIAdapter",
    "detect_terminal_diagnostics",
    "get_harness_adapter",
    "get_local_harness_adapter",
    "run_doctor",
]
