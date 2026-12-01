"""`atlas doctor` auth-source transparency (`whoami`) and the GA embedding default (C8)."""

from __future__ import annotations

import json
import sys

import pytest
import yaml

from atlas import cli
from atlas.harnesses import AntigravityCLIAdapter, ClaudeCodeAdapter, credential_whoami, run_doctor
from atlas.harnesses.base import AuthStatus, env_credential_source, mask_secret
from atlas.harnesses.claude_code import claude_auth_source
from atlas.knowledge import KnowledgeConfig
from atlas.router import ModelRouter

SECRET = "sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-wxyz"


def test_mask_secret_shows_only_prefix_and_last_four():
    masked = mask_secret(SECRET)
    assert masked == "sk-a…wxyz"
    assert SECRET not in masked
    assert mask_secret("short-tok") == "****"
    assert mask_secret("") == "(empty)"


def test_env_credential_source_is_masked_and_skips_blank_values():
    env = {"GEMINI_API_KEY": "AIzaSyD-0123456789abcdefghij-wxyz", "OTHER": "  "}
    assert env_credential_source("GEMINI_API_KEY", env) == "env:GEMINI_API_KEY (AIza…wxyz)"
    assert env_credential_source("OTHER", env) is None
    assert env_credential_source("MISSING", env) is None


def _status(**kw) -> AuthStatus:
    base = {"provider": "claude_code", "available": True, "authenticated": True,
            "auth_mode": "subscription"}
    base.update(kw)
    return AuthStatus(**base)


def test_claude_subscription_login_with_no_env_keys():
    source, warning = claude_auth_source("subscription", _status(), environ={})
    assert source == "subscription (claude auth login)"
    assert warning is None


def test_claude_warns_when_api_key_sits_in_the_shell_for_subscription():
    source, warning = claude_auth_source(
        "subscription", _status(), environ={"ANTHROPIC_API_KEY": SECRET}
    )
    assert source == "subscription (claude auth login)"
    assert warning and "ANTHROPIC_API_KEY" in warning and "strips" in warning
    assert SECRET not in (warning or "")


def test_claude_oauth_token_shadows_the_login():
    token = "sk-ant-oat01-" + "x" * 40 + "9876"
    source, warning = claude_auth_source(
        "subscription", _status(auth_mode="oauth_token"),
        environ={"CLAUDE_CODE_OAUTH_TOKEN": token},
    )
    assert source == "env:CLAUDE_CODE_OAUTH_TOKEN (sk-a…9876)"
    assert warning and "takes precedence" in warning


def test_claude_api_mode_reports_the_masked_key():
    source, warning = claude_auth_source(
        "api", _status(auth_mode="api_key"), environ={"ANTHROPIC_API_KEY": SECRET}
    )
    assert source == "env:ANTHROPIC_API_KEY (sk-a…wxyz)"
    assert warning is None


def test_claude_unavailable_binary_has_no_source():
    assert claude_auth_source(None, _status(available=False), environ={}) == (None, None)


async def test_claude_check_auth_fills_auth_source(monkeypatch):
    async def fake_run_cli(args, *, env, timeout_seconds, cwd=None, input_text=None):
        if args[1] == "--version":
            return 0, "2.1.330 (Claude Code)", ""
        return 0, json.dumps({"loggedIn": True, "authMethod": "claude.ai"}), ""

    monkeypatch.setattr(
        "atlas.harnesses.claude_code.shutil.which", lambda _: "/usr/local/bin/claude"
    )
    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_run_cli)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    status = await ClaudeCodeAdapter().check_auth(auth="subscription")
    assert status.authenticated
    assert status.auth_source == "subscription (claude auth login)"
    assert status.env_override_warning and SECRET not in status.env_override_warning


def test_credential_whoami_lists_only_set_variables_masked():
    env = {
        "OPENROUTER_API_KEY": "sk-or-v1-0123456789abcdef-zzzz",
        "GEMINI_API_KEY": "AIzaSyD-0123456789abcdefghij-wxyz",
        "ANTHROPIC_API_KEY": "",
    }
    rows = credential_whoami(env)
    names = [r["name"] for r in rows]
    assert names == ["OPENROUTER_API_KEY", "GEMINI_API_KEY"]
    dumped = json.dumps(rows)
    assert "0123456789" not in dumped


def _write_cfg(tmp_path, backends: dict) -> str:
    cfg = {
        "roles": {"judge": ["openrouter/google/gemini-4-neon"]},
        "backends": backends,
        "limits": {"max_parallel_calls": 2, "max_tokens": 1000, "timeout_seconds": 10},
    }
    path = tmp_path / "harness.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


async def test_doctor_flags_gemini_and_google_keys_both_set(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyD-0123456789abcdefghij-wxyz")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyD-9999999999abcdefghij-vvvv")
    cfg = _write_cfg(tmp_path, {"judge": {"type": "litellm", "model": "gemini/gemini-4-neon"}})
    report = await run_doctor(ModelRouter(cfg))
    gem = next(c for c in report["checks"] if c["provider"] == "gemini")
    assert gem["auth_source"] == "env:GEMINI_API_KEY (AIza…wxyz)"
    assert "GOOGLE_API_KEY" in gem["env_override_warning"]
    assert {r["name"] for r in report["whoami"]} >= {"GEMINI_API_KEY", "GOOGLE_API_KEY"}
    assert "0123456789" not in json.dumps(report)


def test_doctor_cli_prints_masked_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-0123456789abcdef-zzzz")
    cfg = _write_cfg(tmp_path, {"judge": {"type": "openrouter"}})

    async def fake_auth(self, auth=None):  # pragma: no cover - no harness configured
        raise AssertionError("no harness in this config")

    monkeypatch.setattr(ClaudeCodeAdapter, "check_auth", fake_auth)
    monkeypatch.setattr(AntigravityCLIAdapter, "check_auth", fake_auth)
    monkeypatch.setattr(sys, "argv", ["atlas", "doctor", "--config", cfg])
    try:
        cli.main()
    except SystemExit as exc:  # unhealthy doctor exits 1; that is fine here
        assert exc.code in (0, 1, None)
    out = capsys.readouterr().out
    assert "using env:OPENROUTER_API_KEY (sk-o…zzzz)" in out
    assert "Credentials in this shell (masked):" in out
    assert "0123456789" not in out


def test_embedding_default_is_the_ga_model(tmp_path):
    assert KnowledgeConfig().embedding_model == "gemini-embedding-2"
    for name in ("config/harness.yaml", "config/models.yaml"):
        data = yaml.safe_load(open(name, encoding="utf-8"))
        assert data["knowledge"]["embedding_model"] == "gemini-embedding-2"


@pytest.mark.parametrize("value", ["gemini-embedding-001"])
def test_embedding_model_override_still_wins(value):
    assert KnowledgeConfig.from_dict({"embedding_model": value}).embedding_model == value
