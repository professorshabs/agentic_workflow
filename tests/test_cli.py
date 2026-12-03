"""In-process tests for `atlas` CLI commands (subprocess tests elsewhere are not traced by
coverage)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from atlas import cli
from atlas.local_models import LocalModelCandidate, LocalResolutionResult
from atlas.schemas import CheckResult

REPO = Path(__file__).resolve().parents[1]
HARNESS_CFG = REPO / "config" / "harness.yaml"

CALLS = [
    {
        "role": "parser",
        "requested_model": "m",
        "used_model": "m",
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cost_usd": 0.01,
        "cost_source": "reported",
    }
]


@pytest.fixture
def run_cli(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: False)  # never read the real .env

    def _run(*argv: str) -> tuple[int, str, str]:
        monkeypatch.setattr(sys, "argv", ["atlas", *argv])
        code = 0
        try:
            cli.main()
        except SystemExit as exc:
            code = int(exc.code or 0)
        out, err = capsys.readouterr()
        return code, out, err

    return _run


def _write_run(run_dir: Path, status: str = "verified") -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({"status": status, "model_calls": CALLS}), encoding="utf-8"
    )
    return run_dir


def test_version_output(run_cli):
    code, out, _ = run_cli("--version")
    assert code == 0 and out.startswith("atlas ")


def test_verify_text_json_and_failure(run_cli, monkeypatch):
    checks = [
        CheckResult(name="pytest", command="pytest -q", passed=True, exit_code=0),
        CheckResult(name="ruff", command="ruff check", passed=False, exit_code=1,
                    stderr="E501 line too long"),
    ]

    async def fake_verify(app_dir, timeout_seconds, **kwargs):
        return "python", checks

    monkeypatch.setattr(cli, "verify_app", fake_verify)
    code, out, _ = run_cli("verify", "--app-dir", "app/x")
    assert code == 1
    assert "[PASS] pytest" in out and "[FAIL] ruff" in out and "E501" in out

    code, out, _ = run_cli("verify", "--app-dir", "app/x", "--json")
    payload = json.loads(out)
    assert code == 1 and payload["stack"] == "python" and payload["passed"] is False

    async def passing(app_dir, timeout_seconds, **kwargs):
        return "python", checks[:1]

    monkeypatch.setattr(cli, "verify_app", passing)
    assert run_cli("verify")[0] == 0


def test_tokens_latest_run_explicit_run_and_ledger(run_cli, tmp_path):
    runs = tmp_path / "runs"
    _write_run(runs / "20260101T000000Z-a")
    latest = _write_run(runs / "20260102T000000Z-b")
    (runs / "not-a-run").mkdir()

    code, out, _ = run_cli("tokens", "--runs-root", str(runs))
    assert code == 0 and "120" in out

    code, out, _ = run_cli("tokens", str(latest), "--json")
    assert code == 0 and json.loads(out)["total_tokens"] == 120

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({"run_id": "a", "spec_path": "specs/x.md", "status": "verified",
                    "calls": 1, "prompt_tokens": 100, "completion_tokens": 20,
                    "total_tokens": 120, "cost_usd": 0.01}) + "\n",
        encoding="utf-8",
    )
    code, out, _ = run_cli("tokens", "--all", "--ledger", str(ledger), "--json")
    assert code == 0 and json.loads(out)["runs"] == 1
    code, out, _ = run_cli("tokens", "--all", "--ledger", str(ledger))
    assert code == 0 and "Project token usage" in out


def test_tokens_errors_are_usage_errors(run_cli, tmp_path):
    code, _, err = run_cli("tokens", "--runs-root", str(tmp_path / "missing"))
    assert code == 2 and "Runs directory not found" in err
    (tmp_path / "empty").mkdir()
    code, _, err = run_cli("tokens", "--runs-root", str(tmp_path / "empty"))
    assert code == 2 and "No run directories" in err
    (tmp_path / "bare").mkdir()
    code, _, err = run_cli("tokens", str(tmp_path / "bare"))
    assert code == 2 and "Neither tokens.json nor manifest.json" in err


def test_validate_config(run_cli, tmp_path):
    code, out, _ = run_cli("validate-config", "--config", str(HARNESS_CFG))
    assert code == 0 and "Config valid" in out

    bad = tmp_path / "bad.yaml"
    bad.write_text("roles: {}\nlimits: {}\nbackends:\n  skill_outline:\n    type: nope\n",
                   encoding="utf-8")
    code, _, err = run_cli("validate-config", "--config", str(bad))
    assert code == 2 and err.startswith("Error:")


def test_doctor_text_json_and_unhealthy(run_cli, monkeypatch):
    report = {
        "healthy": False,
        "checks": [
            {"provider": "claude_code", "available": True, "authenticated": True,
             "auth_mode": "subscription", "version": "2.1.331", "details": "signed in"},
            {"provider": "antigravity", "available": True, "authenticated": False,
             "auth_mode": "cached_login", "details": "authentication required",
             "login_hint": "Run `agy` interactively to sign in"},
            {"provider": "local_model_daemon", "available": True, "authenticated": True,
             "ready": True, "details": "selected gemma4:12b"},
        ],
        "skills": {"configured": True, "resolved": ["writing-clean-code"]},
    }
    seen: dict[str, Any] = {}

    async def fake_doctor(router, *, live=False):
        seen["live"] = live
        return report

    monkeypatch.setattr(cli, "run_doctor", fake_doctor)
    code, out, _ = run_cli("doctor", "--config", str(HARNESS_CFG), "--live")
    assert code == 1 and seen["live"] is True
    assert "[OK] claude_code (2.1.331) [auth=subscription]" in out
    assert "[FAIL] antigravity" in out and "hint: Run `agy` interactively" in out
    assert "[OK] local_model_daemon" in out
    assert "Skills allowlist resolved: writing-clean-code" in out

    report["healthy"] = True
    code, out, _ = run_cli("doctor", "--config", str(HARNESS_CFG), "--json")
    assert code == 0 and json.loads(out)["healthy"] is True


def test_doctor_prefers_harness_yaml_and_prints_terminal_summary(run_cli, monkeypatch, tmp_path):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    minimal = (
        "roles:\n  parser: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
    )
    (cfg_dir / "models.yaml").write_text(minimal, encoding="utf-8")
    (cfg_dir / "harness.yaml").write_text(minimal, encoding="utf-8")
    monkeypatch.delenv("ATLAS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)

    seen_paths: list[Path] = []

    async def fake_doctor(router, *, live=False):
        del live
        seen_paths.append(router.path)
        return {
            "healthy": True,
            "checks": [],
            "skills": {"configured": False, "resolved": []},
            "whoami": [],
            "terminal": {
                "term_program": "Ghostty",
                "term": "xterm-256color",
                "color_depth": "truecolor",
                "clipboard": "pbcopy+osc52",
                "editor": "vim",
                "hints": ["sample hint"],
            },
        }

    monkeypatch.setattr(cli, "run_doctor", fake_doctor)
    code, out, _ = run_cli("doctor")
    assert code == 0
    assert seen_paths[-1].name == "harness.yaml"
    assert "Terminal: Ghostty · truecolor · clipboard=pbcopy+osc52 · editor=vim" in out
    assert "hint: sample hint" in out

    code2, _, _ = run_cli("doctor", "--config", str(cfg_dir / "models.yaml"))
    assert code2 == 0
    assert seen_paths[-1].name == "models.yaml"


def test_detect_local_lists_candidates_and_fails_without_selection(run_cli, monkeypatch):
    chosen = LocalModelCandidate(provider="ollama", name="gemma4:12b",
                                 base_url="http://localhost:11434/v1", parameter_size_b=12,
                                 loaded=True, tool_smoke_passed=True)
    other = LocalModelCandidate(provider="lm_studio", name="tiny", base_url="http://x/v1",
                                tool_smoke_passed=False)
    seen: dict[str, Any] = {}

    async def fake_resolve(**kwargs):
        seen.update(kwargs)
        return LocalResolutionResult(selected=chosen, candidates=[chosen, other],
                                     rejected={"tiny": "tool smoke check failed"},
                                     reason="Selected gemma4:12b")

    monkeypatch.setattr(cli, "resolve_local_model", fake_resolve)
    code, out, _ = run_cli("detect-local", "--config", str(HARNESS_CFG), "--local-model",
                           "gemma4:12b")
    assert code == 0
    assert "ollama: gemma4:12b (12B) [loaded, smoke=ok, SELECTED]" in out
    assert "lm_studio: tiny (?B) [smoke=fail]" in out
    assert "rejected tiny: tool smoke check failed" in out
    assert seen["explicit_model"] == "gemma4:12b"
    assert seen["require_tool_smoke_check"] is True

    async def none_ready(**kwargs):
        seen.update(kwargs)
        return LocalResolutionResult(reason="No local model is ready")

    monkeypatch.setattr(cli, "resolve_local_model", none_ready)
    code, out, _ = run_cli("detect-local", "--config", str(HARNESS_CFG), "--no-smoke-check",
                           "--json")
    assert code == 1 and json.loads(out)["selected"] is None
    assert seen["require_tool_smoke_check"] is False


def test_runtime_errors_exit_one(run_cli, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("token budget exceeded")

    monkeypatch.setattr(cli, "run_doctor", boom)
    code, _, err = run_cli("doctor", "--config", str(HARNESS_CFG))
    assert code == 1 and "token budget exceeded" in err


def test_verify_cli_product_contract(run_cli, monkeypatch, tmp_path):
    app_dir = tmp_path / "product"
    (app_dir / "tests").mkdir(parents=True)
    (app_dir / "README.md").write_text("# Demo\n\nInstall & test: `pytest`.\n", encoding="utf-8")
    (app_dir / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    e2e_text = "def test_product():\n    val = 'demo'\n    assert val.upper() == 'DEMO'\n"
    (app_dir / "tests" / "test_e2e_product.py").write_text(e2e_text, encoding="utf-8")

    async def passing(app_path, timeout_seconds, **kwargs):
        return "python", [CheckResult(name="pytest", command="pytest", passed=True, exit_code=0)]

    monkeypatch.setattr(cli, "verify_app", passing)

    code, out, _ = run_cli("verify", "--app-dir", str(app_dir), "--json")
    assert code == 0
    assert [c["name"] for c in json.loads(out)["checks"]] == ["pytest"]

    code, out, _ = run_cli(
        "verify",
        "--app-dir",
        str(app_dir),
        "--product-contract",
        "--test-hygiene",
        "--json",
    )
    assert code == 0
    names = [c["name"] for c in json.loads(out)["checks"]]
    assert names == ["pytest", "product-contract", "test-hygiene"]
