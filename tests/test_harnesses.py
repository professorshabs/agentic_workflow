import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.harnesses import (
    AntigravityCLIAdapter,
    ClaudeCodeAdapter,
    HarnessError,
    run_doctor,
)
from atlas.harnesses.base import (
    capture_workspace_build_result,
    find_git_changes_outside_app,
    scoped_subprocess_env,
    snapshot_file_hashes,
    snapshot_git_status,
)
from atlas.local_models import LocalResolutionResult
from atlas.router import ModelRouter
from atlas.schemas import WorkspaceBuildResult
from atlas.telemetry import ledger_entry, render_token_report_md, summarize_usage


def _harness_yaml(tmp_path: Path, *, supervisor_enabled: bool = True) -> Path:
    skills_dir = tmp_path / "skills"
    (skills_dir / "writing-clean-code").mkdir(parents=True)
    (skills_dir / "writing-clean-code" / "SKILL.md").write_text(
        "---\nname: writing-clean-code\ndescription: Clean code rules\n---\n\nKeep code clean.\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "harness.yaml"
    cfg.write_text(
        f"""
roles:
  parser: [openrouter/google/gemini-4-neon]
  researcher: [openrouter/google/gemini-4-neon]
  judge: [openrouter/anthropic/claude-opus-5.5]
  builder: [local-auto]
  fixer: [openrouter/anthropic/claude-sonnet-5.5]
backends:
  parser:
    type: harness
    provider: antigravity
    model: gemini-4-neon-medium
    timeout_seconds: 180
    fallback: router
  researcher:
    type: harness
    provider: antigravity
    model: gemini-4-neon-high
    timeout_seconds: 300
    max_parallel: 3
    fallback: router
  judge:
    type: harness
    provider: claude_code
    model: opus
    read_only: true
    auth: subscription
    max_budget_usd: 1.50
  supervisor:
    enabled: {str(supervisor_enabled).lower()}
    type: harness
    provider: claude_code
    model: opus
    tools: [Read, Grep, Glob]
    auth: subscription
    max_budget_usd: 1.50
  builder:
    type: local_harness
    local_harness: local_openai
    local_providers:
      ollama: http://localhost:11434/v1
      lm_studio: http://localhost:1234/v1
    local_model: gpt-oss:20b
    preferred: [gpt-oss:20b, gemma4:26b]
    require_tools: true
    min_context_tokens: 64000
    memory_budget_fraction: 0.70
    require_tool_smoke_check: true
  fixer:
    type: openrouter
    rotate:
      - openrouter/anthropic/claude-sonnet-5.5
      - openrouter/openai/gpt-6.2-sol
skills:
  sources: ["{skills_dir}"]
  allowlist: [writing-clean-code]
  by_role:
    builder: [writing-clean-code]
    fixer: [writing-clean-code]
limits:
  max_parallel_calls: 4
  max_tokens: 2000
  timeout_seconds: 60
  attempts_per_model: 1
  repair_attempts: 0
  max_fix_rounds: 3
  verify_timeout_seconds: 60
limits_extra:
  max_total_tokens_per_run: 50000
verification:
  require_requirement_tests: true
  require_product_contract: true
""",
        encoding="utf-8",
    )
    return cfg


def test_router_validates_v4_harness_config_and_rejects_unsafe_options(tmp_path):
    valid = ModelRouter(_harness_yaml(tmp_path))
    assert valid.backend_for("judge")["provider"] == "claude_code"
    assert valid.max_total_tokens == 50000

    # Rejects cloud fallback on builder and unsafe supervisor tools.
    bad_fallback = tmp_path / "bad_fb.yaml"
    bad_fallback.write_text(
        """
roles:
  builder: [local]
backends:
  builder:
    type: local_harness
    allow_cloud_fallback: true
limits:
  max_parallel_calls: 1
  max_tokens: 100
  timeout_seconds: 10
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="local-only"):
        ModelRouter(bad_fallback)

    bad_tools = tmp_path / "bad_tools.yaml"
    bad_tools.write_text(
        """
roles:
  supervisor: [opus]
backends:
  supervisor:
    type: harness
    provider: claude_code
    tools: [Read, Bash]
limits:
  max_parallel_calls: 1
  max_tokens: 100
  timeout_seconds: 10
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="subset of"):
        ModelRouter(bad_tools)


def test_scoped_subprocess_env_and_claude_billing_guard(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")

    claude_env = scoped_subprocess_env(
        ("ANTHROPIC_", "CLAUDE_"), {"NO_COLOR"}, drop_names={"ANTHROPIC_API_KEY"}
    )
    assert "ANTHROPIC_API_KEY" not in claude_env
    assert "OPENROUTER_API_KEY" not in claude_env
    assert "GEMINI_API_KEY" not in claude_env


async def test_claude_code_billing_guard_and_strict_readonly_flags(monkeypatch, tmp_path):
    seen_calls: list[tuple[list[str], dict[str, str], Path | None]] = []
    seen_stdin: list[str | None] = []

    async def fake_run_cli(args, *, env, timeout_seconds, cwd=None, input_text=None):
        if args[1] == "--version":
            return 0, "2.1.330 (Claude Code)", ""
        seen_calls.append((list(args), dict(env), cwd))
        seen_stdin.append(input_text)
        return (
            0,
            json.dumps(
                {
                    "structured_output": {"approved": True, "summary": "ok"},
                    "total_cost_usd": 0.42,
                    "usage": {"input_tokens": 120, "output_tokens": 45},
                }
            ),
            "",
        )

    monkeypatch.setattr(
        "atlas.harnesses.claude_code.shutil.which", lambda _: "/usr/local/bin/claude"
    )
    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_run_cli)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-be-stripped-in-subscription")

    adapter = ClaudeCodeAdapter()

    # Subscription auth strips ANTHROPIC_API_KEY, passes --tools "", omits --max-turns and
    # --dangerously-skip-permissions, and records cost_source="subscription" with cost_usd=None.
    res_sub = await adapter.run_structured(
        role="judge",
        model="opus",
        system="sys",
        user="usr",
        json_schema={"type": "object"},
        auth="subscription",
        max_budget_usd=1.50,
    )
    args_sub, env_sub, _ = seen_calls[0]
    assert "--dangerously-skip-permissions" not in args_sub
    assert "--max-turns" not in args_sub
    assert args_sub[args_sub.index("--tools") + 1] == ""
    assert "--json-schema" in args_sub
    assert args_sub[args_sub.index("--max-budget-usd") + 1] == "1.5"
    assert "ANTHROPIC_API_KEY" not in env_sub
    # The prompt travels on stdin, never in argv (argv entries are capped at 128 KiB on Linux).
    assert seen_stdin[0] is not None and "USER REQUEST:\nusr" in seen_stdin[0]
    assert not any("USER REQUEST" in a for a in args_sub)
    assert res_sub.cost_usd is None
    assert res_sub.cost_source == "subscription"
    assert res_sub.auth_mode == "subscription"

    # Supervisor with auth="api" preserves ANTHROPIC_API_KEY and passes Read,Grep,Glob + cwd.
    res_api = await adapter.run_structured(
        role="supervisor",
        model="opus",
        system="sys",
        user="usr",
        auth="api",
        tools=["Read", "Grep", "Glob"],
        cwd=tmp_path,
    )
    args_api, env_api, cwd_api = seen_calls[1]
    assert env_api["ANTHROPIC_API_KEY"] == "should-be-stripped-in-subscription"
    assert args_api[args_api.index("--tools") + 1] == "Read,Grep,Glob"
    assert cwd_api == tmp_path
    assert res_api.cost_usd == 0.42
    assert res_api.cost_source == "reported"

    with pytest.raises(ValueError, match="disallowed tools"):
        await adapter.run_structured(
            role="supervisor", model="opus", system="s", user="u", tools=["Bash"]
        )


async def test_agy_status_check_schema_timeout_and_router_fallback(monkeypatch, tmp_path):
    seen_args: list[list[str]] = []

    async def fake_run_agy(args, *, env, timeout_seconds, cwd=None):
        if args[1] == "--version":
            return 0, "1.5.15", ""
        seen_args.append(list(args))
        # Exit code 0 with status != SUCCESS must fail loudly!
        return (
            0,
            json.dumps({"status": "DENIED", "error": "permission denied by sandbox"}),
            "",
        )

    monkeypatch.setattr(
        "atlas.harnesses.antigravity.shutil.which", lambda _: "/opt/homebrew/bin/agy"
    )
    monkeypatch.setattr("atlas.harnesses.antigravity._run_agy", fake_run_agy)

    adapter = AntigravityCLIAdapter()
    with pytest.raises(HarnessError, match="status=DENIED"):
        await adapter.run_structured(
            role="parser",
            model="gemini-4-neon-medium",
            system="sys",
            user="usr",
            json_schema={"type": "object"},
            timeout_seconds=180,
        )

    assert "--sandbox" in seen_args[0]
    assert "--json-schema" in seen_args[0]
    assert "--print-timeout" in seen_args[0]

    # When fallback: router is set, Router falls through to LiteLLM when agy fails.
    router = ModelRouter(_harness_yaml(tmp_path))

    async def fake_acompletion(*, model, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=0.001),
        )

    monkeypatch.setattr("atlas.router.litellm.acompletion", fake_acompletion)
    used, text = await router.complete_structured(
        "openrouter/google/gemini-4-neon", "sys", "usr", role="parser"
    )
    assert used == "openrouter/google/gemini-4-neon"
    assert text == '{"ok": true}'
    assert len(router.call_log) == 2
    assert router.call_log[0]["error"]
    assert router.call_log[1]["cost_source"] == "reported"


def test_workspace_guards_reject_symlink_escape_and_git_escape(tmp_path):
    repo = tmp_path / "repo"
    app_dir = repo / "app" / "demo"
    app_dir.mkdir(parents=True)
    (repo / "README.md").write_text("# Root\n", encoding="utf-8")

    def git(*args: str):
        subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)

    git("init", "-b", "main")
    git("config", "user.name", "Tester")
    git("config", "user.email", "tester@example.com")
    git("add", "README.md")
    git("commit", "-m", "init")

    before_git = snapshot_git_status(app_dir)
    before_hashes = snapshot_file_hashes(app_dir)
    (app_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")
    # Modification inside app_dir is allowed:
    assert find_git_changes_outside_app(app_dir, before_git) == []

    # Modification outside app_dir in repo IS caught!
    (repo / "src_leak.py").write_text("bad\n", encoding="utf-8")
    escaped = find_git_changes_outside_app(app_dir, before_git)
    assert escaped == ["src_leak.py"]

    res = capture_workspace_build_result(
        app_dir,
        before_hashes,
        summary="Built",
        harness="antigravity_sdk",
        harness_version="0.1.24",
        model="ollama/gpt-oss:20b",
    )
    assert isinstance(res, WorkspaceBuildResult)
    assert res.created_files == ["main.py"]

    # Ignored workspace dirs (such as Atlas's own .agents/skills symlinks) may target external
    # skill directories without triggering the workspace-escape guard.
    external_skill = tmp_path / "skills" / "demo-skill"
    external_skill.mkdir(parents=True)
    (external_skill / "SKILL.md").write_text("# Demo Skill\n", encoding="utf-8")
    (app_dir / ".agents" / "skills").mkdir(parents=True)
    (app_dir / ".agents" / "skills" / "demo-skill").symlink_to(external_skill)
    hashes_with_skill = snapshot_file_hashes(app_dir)
    assert "main.py" in hashes_with_skill
    assert not any(k.startswith(".agents/") for k in hashes_with_skill)

    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    (app_dir / "escape").symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink escapes workspace"):
        snapshot_file_hashes(app_dir)


def test_find_git_changes_outside_app_ignores_usage_ledger_only(tmp_path):
    repo = tmp_path / "repo"
    app_dir = repo / "app" / "demo"
    app_dir.mkdir(parents=True)
    (repo / "usage").mkdir()
    (repo / "usage" / "ledger.jsonl").write_text('{"run_id":"r1"}\n', encoding="utf-8")

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)

    git("init", "-b", "main")
    git("config", "user.name", "Tester")
    git("config", "user.email", "tester@example.com")
    git("add", "usage/ledger.jsonl")
    git("commit", "-m", "init")

    before_git = snapshot_git_status(app_dir)
    # Concurrent usage telemetry updates outside app_dir must not trip the escape guard.
    (repo / "usage" / "ledger.jsonl").write_text('{"run_id":"r2"}\n', encoding="utf-8")
    assert find_git_changes_outside_app(app_dir, before_git) == []

    # Other outside-app modifications in the repo are still caught.
    (repo / "src_leak.py").write_text("leak\n", encoding="utf-8")
    assert find_git_changes_outside_app(app_dir, before_git) == ["src_leak.py"]


def test_honest_telemetry_tracks_unpriced_auth_mode_and_run_metadata():
    summary = summarize_usage(
        [
            {
                "role": "judge",
                "requested_model": "opus",
                "used_model": "opus",
                "harness": "claude_code",
                "auth_mode": "subscription",
                "cost_usd": None,
                "cost_source": "subscription",
                "prompt_tokens": 200,
                "completion_tokens": 50,
            },
            {
                "role": "builder",
                "requested_model": "gpt-oss:20b",
                "used_model": "ollama/gpt-oss:20b",
                "harness": "antigravity_sdk",
                "auth_mode": "local",
                "cost_usd": 0.0,
                "cost_source": "local_free",
            },
        ]
    )
    assert summary.cost_usd == 0.0
    assert summary.unpriced_calls == 1
    assert summary.calls[0].auth_mode == "subscription"
    assert summary.calls[1].cost_source == "local_free"
    assert "partial" in render_token_report_md(summary)
    entry = ledger_entry(
        run_id="r1",
        mode="build",
        spec_path="specs/x.md",
        status="verified",
        summary=summary,
        local_model="ollama/gpt-oss:20b",
        builder_backend="local_harness",
        fix_rounds=2,
    )
    assert entry["local_model"] == "ollama/gpt-oss:20b"
    assert entry["builder_backend"] == "local_harness"
    assert entry["fix_rounds"] == 2
    assert entry["unpriced_calls"] == 1


@pytest.mark.asyncio
async def test_run_doctor_mixed_auth_provider_keys_and_offload_flag(tmp_path, monkeypatch):
    cfg = tmp_path / "doctor_mixed.yaml"
    cfg.write_text(
        """
roles:
  parser: [anthropic/claude-sonnet-4]
  builder: [local-auto]
  fixer: [openrouter/m]
backends:
  parser:
    type: litellm
    model: anthropic/claude-sonnet-4
  judge:
    type: harness
    provider: claude_code
    auth: subscription
  skill_synth:
    type: harness
    provider: claude_code
    auth: api
  builder:
    type: local_harness
    local_harness: local_openai
  fixer:
    type: harness
    provider: antigravity
limits:
  max_parallel_calls: 2
  max_tokens: 1000
  timeout_seconds: 10
""".strip()
        + "\n",
        encoding="utf-8",
    )
    from atlas.harnesses.base import AuthStatus

    seen_auths: list[str | None] = []

    async def fake_claude_auth(self, *, auth=None):
        seen_auths.append(auth)
        return AuthStatus(
            provider="claude_code",
            available=True,
            authenticated=True,
            auth_mode="api_key" if auth == "api" else (auth or "subscription"),
        )

    async def fake_agy_auth(self, *, auth=None):
        return AuthStatus(provider="antigravity", available=True, authenticated=True)

    async def fake_local_auth(self, *, auth=None):
        return AuthStatus(provider="local_openai", available=True, authenticated=True)

    async def fake_local(**kwargs):
        return LocalResolutionResult(reason="stopped")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(ClaudeCodeAdapter, "check_auth", fake_claude_auth)
    monkeypatch.setattr(AntigravityCLIAdapter, "check_auth", fake_agy_auth)
    monkeypatch.setattr("atlas.harnesses.LocalOpenAIAdapter.check_auth", fake_local_auth)
    monkeypatch.setattr("atlas.harnesses.resolve_local_model", fake_local)

    report = await run_doctor(ModelRouter(cfg))
    assert set(seen_auths) == {"api", "subscription"}
    assert {
        c["auth_mode"] for c in report["checks"] if c["provider"] == "claude_code"
    } == {"subscription", "api_key"}
    by_provider = {c["provider"]: c for c in report["checks"]}
    assert "anthropic" in by_provider and by_provider["anthropic"]["authenticated"] is True
    assert "openrouter" not in by_provider


@pytest.mark.asyncio
async def test_run_doctor_uses_router_model_for_harness_fallback_credentials(tmp_path, monkeypatch):
    cfg = tmp_path / "doctor_fallback.yaml"
    cfg.write_text(
        """
roles:
  parser: [gemini-4-neon-medium]
backends:
  parser:
    type: harness
    provider: antigravity
    model: gemini-4-neon-medium
    fallback: router
    router_model: openai/gpt-4.1
limits:
  max_parallel_calls: 1
  max_tokens: 1000
  timeout_seconds: 10
""".strip()
        + "\n",
        encoding="utf-8",
    )
    from atlas.harnesses.base import AuthStatus

    async def fake_agy_auth(self, *, auth=None):
        return AuthStatus(provider="antigravity", available=True, authenticated=True)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(AntigravityCLIAdapter, "check_auth", fake_agy_auth)

    report = await run_doctor(ModelRouter(cfg))
    by_provider = {check["provider"]: check for check in report["checks"]}
    assert by_provider["openai"]["authenticated"] is True
    assert "openrouter" not in by_provider


@pytest.mark.asyncio
async def test_run_doctor_reports_signed_out_harness(tmp_path, monkeypatch):
    cfg = tmp_path / "doctor_signed_out.yaml"
    cfg.write_text(
        """
roles:
  parser: [claude_code/sonnet]
  reviewer: [gemini-4-neon-medium]
backends:
  parser:
    type: harness
    provider: claude_code
    model: sonnet
    fallback: router
  reviewer:
    type: harness
    provider: antigravity
    model: gemini-4-neon-medium
    fallback: router
limits:
  max_parallel_calls: 1
  max_tokens: 1000
  timeout_seconds: 10
""".strip()
        + "\n",
        encoding="utf-8",
    )
    from atlas.harnesses.base import AuthStatus

    async def fake_claude_auth(self, *, auth=None):
        return AuthStatus(
            provider="claude_code",
            available=True,
            authenticated=False,
            login_hint="Run `claude login` to authenticate.",
        )

    async def fake_agy_auth(self, *, auth=None):
        return AuthStatus(
            provider="antigravity",
            available=True,
            authenticated=False,
            login_hint="Run `agy auth login` to authenticate.",
        )

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(ClaudeCodeAdapter, "check_auth", fake_claude_auth)
    monkeypatch.setattr(AntigravityCLIAdapter, "check_auth", fake_agy_auth)

    report = await run_doctor(ModelRouter(cfg))
    by_provider = {check["provider"]: check for check in report["checks"]}
    assert by_provider["claude_code"]["available"] is True
    assert by_provider["claude_code"]["authenticated"] is False
    assert "claude login" in by_provider["claude_code"]["login_hint"]
    assert by_provider["antigravity"]["available"] is True
    assert by_provider["antigravity"]["authenticated"] is False
    assert "agy auth login" in by_provider["antigravity"]["login_hint"]
