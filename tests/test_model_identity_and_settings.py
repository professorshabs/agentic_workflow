"""TDD tests for Item #3 PR A: typed `ModelIdentity` and `ChatSettings`."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.config_loader import ChatSettings
from atlas.router import ModelRouter
from atlas.tui.models import (
    ModelIdentity,
    resolve_harness_model,
    resolve_model_identity,
)


def test_model_identity_tuple_compat_and_properties() -> None:
    ident = ModelIdentity("claude_code", "sonnet", "sonnet")
    assert isinstance(ident, tuple)
    assert ident == ("claude_code", "sonnet", "sonnet")
    prov, model, canon = ident
    assert (prov, model, canon) == ("claude_code", "sonnet", "sonnet")
    assert ident.is_claude is True
    assert ident.is_agy is False
    assert ident.is_acp is False
    assert ident.is_gemma is False
    assert ident.is_openrouter is False
    assert ident.is_harness is True

    agy = ModelIdentity("agy", "gemini-4-neon-medium", "neon-medium")
    assert agy.is_agy is True and agy.is_harness is True and agy.is_claude is False

    antigrav = ModelIdentity("antigravity", "gemini-4-neon-medium", "neon-medium")
    assert antigrav.is_agy is True and antigrav.is_harness is True

    acp = ModelIdentity("acp", "agy", "acp:agy")
    assert acp.is_acp is True and acp.is_harness is True

    gemma = ModelIdentity("gemma", "gemma", "gemma")
    assert gemma.is_gemma is True and gemma.is_harness is False

    or_mod = ModelIdentity("openrouter", "openrouter/openai/gpt-4o", "openrouter/openai/gpt-4o")
    assert or_mod.is_openrouter is True and or_mod.is_harness is False


def test_resolve_harness_model_and_resolve_model_identity() -> None:
    sonnet = resolve_harness_model("sonnet")
    assert isinstance(sonnet, ModelIdentity)
    assert sonnet == ("claude_code", "sonnet", "sonnet")

    opus = resolve_harness_model("claude:opus")
    assert isinstance(opus, ModelIdentity) and opus.is_claude and opus.model == "opus"

    neon = resolve_harness_model("neon")
    assert isinstance(neon, ModelIdentity) and neon.is_agy and neon.model == "gemini-4-neon-medium"

    agy_claude = resolve_harness_model("agy:claude-opus-5-5")
    assert isinstance(agy_claude, ModelIdentity) and agy_claude.is_agy

    acp_agy = resolve_harness_model("acp:agy")
    assert isinstance(acp_agy, ModelIdentity) and acp_agy.is_acp and acp_agy.canonical == "acp:agy"

    assert resolve_harness_model("gemma") is None
    assert resolve_harness_model("openrouter/foo/bar") is None
    assert resolve_harness_model("") is None

    # resolve_model_identity covers ALL chat drivers
    g = resolve_model_identity("gemma")
    assert g is not None and g.is_gemma and g.model == "gemma"

    o = resolve_model_identity("openrouter/anthropic/claude-sonnet-5.5")
    assert o is not None and o.is_openrouter
    assert o.canonical == "openrouter/anthropic/claude-sonnet-5.5"

    assert resolve_model_identity("openrouter/") is None
    assert resolve_model_identity("") is None
    assert resolve_model_identity("sonnet") == sonnet


def test_chat_settings_defaults_explicit_null_and_overrides() -> None:
    for empty in (None, {}):
        s = ChatSettings.from_dict(empty)
        assert s.driver == "gemma"
        assert s.permissions == "ask"
        assert s.effort == "medium"
        assert s.supervisors == ("sonnet", "neon-medium")
        assert s.handoff == ("sonnet", "neon-medium")
        assert s.supervisor_fallbacks == {}
        assert s.consolidator == "always_neon"
        assert s.review_merger == "sonnet"
        assert s.supervise_access == "full"
        assert s.guidance_max_tokens == 2000
        assert s.openrouter_fallback == "ask"
        assert s.turn_timeout_minutes == 120.0
        assert s.turn_idle_minutes == 15.0
        assert s.claude_live_session is True
        assert s.acp_live_session is True
        assert s.agy_chat_transport == "cli"
        assert s.gemma_reviews == "on_request"
        assert s.review_model == "haiku"
        assert s.lookups is True
        assert s.lookup_model == "haiku"
        assert s.plan_review is True
        assert s.plan_verify is True
        assert s.plan_review_lenses == 7
        assert s.plan_model == ""
        assert s.plan_escalate_model == ""
        assert s.plan_build_attempts == 3
        assert s.plan_check_minutes == 20.0
        assert s.plan_skills == 2
        assert s.plan_skill_min_score == 0.6
        assert s.agy_allow_commands == ()
        assert s.agent_tools is True
        assert s.stream_markdown is False
        assert s.render_diagrams is True
        assert s.shell_sandbox is False
        assert s.theme is None
        assert s.worktree is False
        assert s.verify_on_stop is True
        assert s.reasoning_effort == "none"
        assert s.ask_oracle is False
        assert s.switch_llm is False

    # Explicit null overrides default "none"
    explicit_null = ChatSettings.from_dict({"reasoning_effort": None})
    assert explicit_null.reasoning_effort is None

    # Empty/null boolean YAML keys preserve their defaults (explicit False turns them off)
    null_bools = ChatSettings.from_dict(
        {"lookups": None, "plan_review": None, "verify_on_stop": None, "stream_markdown": None}
    )
    assert null_bools.lookups is True
    assert null_bools.plan_review is True
    assert null_bools.verify_on_stop is True
    assert null_bools.stream_markdown is False
    assert ChatSettings.from_dict({"lookups": False}).lookups is False

    # Custom overrides
    custom = ChatSettings.from_dict(
        {
            "supervisors": ["opus"],
            "supervisor_fallbacks": {"opus": ["neon-medium", "sonnet"]},
            "agy_allow_commands": ["brain context"],
            "plan_model": "sonnet",
            "plan_escalate_model": "opus",
            "agy_chat_transport": "acp",
            "plan_check_minutes": 30,
            "stream_markdown": True,
            "theme": "lungisi-light",
            "reasoning_effort": "low",
        }
    )
    assert custom.supervisors == ("opus",)
    assert custom.supervisor_fallbacks == {"opus": ("neon-medium", "sonnet")}
    assert custom.agy_allow_commands == ("brain context",)
    assert custom.plan_model == "sonnet"
    assert custom.plan_escalate_model == "opus"
    assert custom.agy_chat_transport == "acp"
    assert custom.plan_check_minutes == 30.0
    assert custom.stream_markdown is True
    assert custom.theme == "lungisi-light"
    assert custom.reasoning_effort == "low"

    # Frozen
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        custom.effort = "high"  # type: ignore[misc]


def test_model_router_chat_settings_reflects_live_mutations(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n"
        "chat:\n  effort: low\n  plan_review: true\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg)
    assert router.chat_settings().effort == "low"
    assert router.chat_settings().plan_review is True

    # Live mutation (used by tests) reflects immediately
    router.cfg["chat"]["effort"] = "high"
    router.cfg["chat"]["plan_review"] = False
    assert router.chat_settings().effort == "high"
    assert router.chat_settings().plan_review is False
