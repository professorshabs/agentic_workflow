"""`ModelRouter` config validation: the shipped configs load, and each bad value is rejected
with a message naming the offending key (so `atlas validate-config` / `doctor` fail early)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from atlas.router import ModelRouter

REPO = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((REPO / "config" / "harness.yaml").read_text(encoding="utf-8"))

CASES: list[tuple[str, Any, str]] = [
    ("roles", {}, "must define at least one role"),
    ("roles.skill_outline", [], "Role 'skill_outline' must be a non-empty list"),
    ("role_fallbacks", ["x"], "'role_fallbacks' must be a mapping"),
    ("role_fallbacks.skill_outline", "x", r"role_fallbacks\['skill_outline'\] must be a list"),
    ("fallbacks", "x", "'fallbacks' must be a list"),
    ("limits.max_parallel_calls", 0, "max_parallel_calls must be >= 1"),
    ("limits.max_tokens", 0, "max_tokens must be >= 1"),
    ("limits.timeout_seconds", 0, r"limits.timeout_seconds must be > 0"),
    ("limits.attempts_per_model", 0, "attempts_per_model must be >= 1"),
    ("limits.repair_attempts", -1, "repair_attempts must be >= 0"),
    ("limits.max_total_tokens", 0, "max_total_tokens must be >= 1"),
    ("limits.max_cost_usd", 0, "max_cost_usd must be > 0"),
    ("limits.max_tokens_by_role", ["skill_synth"], "max_tokens_by_role must be a mapping"),
    (
        "limits.max_tokens_by_role",
        {"skill_synth": 0},
        r"max_tokens_by_role\['skill_synth'\] must be >= 1",
    ),
    (
        "limits.timeout_seconds_by_role",
        ["skill_synth"],
        "timeout_seconds_by_role must be a mapping",
    ),
    ("limits.timeout_seconds_by_role", {"skill_synth": 0}, r"\['skill_synth'\] must be > 0"),
    ("backends", ["x"], "'backends' must be a mapping"),
    ("backends.skill_outline", "x", r"backends\['skill_outline'\] must be a mapping"),
    ("backends.skill_outline.type", "magic", "type 'magic' must be one of"),
    ("backends.skill_outline.provider", "codex", "provider must be one of"),
    ("backends.skill_synth.read_only", False, "strictly read-only"),
    ("backends.skill_synth.tools", ["Bash"], "tools must be a subset"),
    ("backends.skill_synth.auth", "password", "auth must be one of"),
    ("backends.skill_outline.fallback", "openrouter", "fallback must be 'router'"),
    ("backends.skill_distill.max_parallel", 0, "max_parallel must be >= 1"),
    ("backends.skill_synth.max_budget_usd", 0, "max_budget_usd must be > 0"),
    ("backends.skill_outline.timeout_seconds", 0, "timeout_seconds must be > 0"),
    ("backends.skill_outline.router_model", " ", "router_model must be a non-empty string"),
    ("backends.builder.local_harness", "ollama_cli", "local_harness must be one of"),
    ("backends.builder.local_providers", {"vllm": "http://x"}, "keys must be in"),
    ("backends.builder.local_providers", [], "must be a non-empty dict or list"),
    ("limits_extra", ["x"], "'limits_extra' must be a mapping"),
    ("limits_extra.max_total_tokens_per_run", 0, "max_total_tokens_per_run must be >= 1"),
    ("skills", ["x"], "'skills' must be a mapping"),
    ("skills.sources", "x", "skills.sources must be a list"),
    ("skills.allowlist", "x", "skills.allowlist must be a list"),
    ("skills.by_role", ["x"], "skills.by_role must be a mapping"),
    ("skills.by_role.chat", "x", r"by_role\['chat'\] must be a list"),
    ("skills.by_role.chat", ["not-allowlisted"], "non-allowlisted skill"),
]


def _with(path: str, value: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(BASE)
    *parents, leaf = path.split(".")
    node = cfg
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value
    return cfg


def _load(tmp_path: Path, cfg: Any) -> ModelRouter:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return ModelRouter(path)


@pytest.mark.parametrize("name", ["models.yaml", "harness.yaml"])
def test_shipped_configs_are_valid(name):
    router = ModelRouter(REPO / "config" / name)
    assert router.cfg["roles"]


def test_every_harness_stage_falls_back_to_openrouter():
    """User rule: run on the local harnesses first, then fall back to OpenRouter."""
    router = ModelRouter(REPO / "config" / "harness.yaml")
    backends = router.cfg["backends"]
    for role, cfg in backends.items():
        if cfg.get("type") == "harness":
            assert cfg.get("fallback") == "router", f"{role} has no OpenRouter fallback"
            assert router.models_for(role)[0].startswith("openrouter/"), role


@pytest.mark.parametrize(("path", "value", "message"), CASES, ids=[c[0] for c in CASES])
def test_invalid_config_value_is_rejected(tmp_path, path, value, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, _with(path, value))


@pytest.mark.parametrize("missing", ["roles", "limits"])
def test_missing_required_section(tmp_path, missing):
    cfg = copy.deepcopy(BASE)
    del cfg[missing]
    with pytest.raises(ValueError, match=f"Missing or invalid '{missing}'"):
        _load(tmp_path, cfg)


def test_non_mapping_yaml_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        _load(tmp_path, ["not", "a", "mapping"])
