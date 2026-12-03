import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from atlas.schemas import WorkspaceBuildResult
from atlas.verify import (
    _run_subprocess,
    _verification_env,
    check_product_contract,
    detect_stack,
    verify_app,
)


def test_verification_environment_removes_credentials(monkeypatch):
    monkeypatch.setenv("PATH", "/tools/bin")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "provider-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY_FALLBACK", "openrouter-backup-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "github-secret")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", "/tmp/summary")
    monkeypatch.setenv("ACTIONS_RUNTIME_TOKEN", "runtime-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("PIP_INDEX_URL", "https://user:password@example.test/simple")
    monkeypatch.setenv("DOCKER_AUTH_CONFIG", "registry-auth")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/tmp/google-creds.json")

    env = _verification_env()

    assert env["PATH"] == "/tools/bin"
    assert "ANTHROPIC_API_KEY" not in env
    assert "OPENROUTER_API_KEY" not in env
    assert "OPENROUTER_API_KEY_FALLBACK" not in env
    assert "GEMINI_API_KEY" not in env
    assert "GITHUB_TOKEN" not in env
    assert "GITHUB_STEP_SUMMARY" not in env
    assert "ACTIONS_RUNTIME_TOKEN" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "PIP_INDEX_URL" not in env
    assert "DOCKER_AUTH_CONFIG" not in env
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in env


def test_workspace_build_result_rejects_unsafe_paths():
    for bad in ("../escape.py", "/etc/passwd", ".git/config", ".github/workflows/ci.yml", "  "):
        with pytest.raises(ValidationError):
            WorkspaceBuildResult(
                summary="s",
                harness="local",
                model="m",
                app_dir="app",
                created_files=[bad],
            )

    wb = WorkspaceBuildResult(
        summary="s",
        harness="local",
        model="m",
        app_dir="app",
        created_files=["./src/app.py"],
    )
    assert wb.created_files == ["src/app.py"]


async def test_verify_app_supports_nodejs_zero_dependency(tmp_path):
    app_dir = tmp_path / "node_app"
    app_dir.mkdir()
    (app_dir / "package.json").write_text(
        json.dumps({"name": "demo", "version": "1.0.0", "scripts": {"test": "node --test"}}),
        encoding="utf-8",
    )
    (app_dir / "index.mjs").write_text(
        "export function greet(name) { return `Hello, ${name}!`; }\n",
        encoding="utf-8",
    )
    (app_dir / "index.test.mjs").write_text(
        (
            "import test from 'node:test';\n"
            "import assert from 'node:assert/strict';\n"
            "import { greet } from './index.mjs';\n"
            "test('greet', () => { assert.equal(greet('Atlas'), 'Hello, Atlas!'); });\n"
        ),
        encoding="utf-8",
    )

    stack, checks = await verify_app(app_dir)
    assert stack == "node"
    assert checks
    assert all(c.passed for c in checks)


def test_cli_verify_tokens_and_validate_config_smoke(tmp_path):
    app_dir = tmp_path / "py_app"
    (app_dir / "tests").mkdir(parents=True)
    (app_dir / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")

    verify_proc = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "verify", "--app-dir", str(app_dir), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    payload = json.loads(verify_proc.stdout)
    assert payload["stack"] == "python"
    assert payload["passed"] is True

    run_dir = tmp_path / "runs" / "20261123T120000Z-deadbeef"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "20261123T120000Z-deadbeef",
                "model_calls": [
                    {
                        "role": "builder",
                        "used_model": "test-model",
                        "prompt_tokens": 11,
                        "completion_tokens": 9,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    tokens_proc = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "tokens", "--runs-root", str(tmp_path / "runs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tokens_proc.returncode == 0, tokens_proc.stderr
    assert "## Token Usage & Cost" in tokens_proc.stdout
    assert "20" in tokens_proc.stdout

    val_proc = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "validate-config"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert val_proc.returncode == 0, val_proc.stderr
    assert "Config valid:" in val_proc.stdout


async def test_detect_stack_and_verify_app_edge_cases(tmp_path):
    missing_stack, missing_checks = await verify_app(tmp_path / "does_not_exist")
    assert missing_stack == "other"
    assert missing_checks[0].name == "app-dir-exists"
    assert missing_checks[0].passed is False

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / ".gitkeep").write_text("", encoding="utf-8")
    (empty_dir / ".venv").mkdir()
    (empty_dir / ".venv" / "ignored.py").write_text("x = 1\n", encoding="utf-8")
    assert detect_stack(empty_dir) == "other"
    empty_stack, empty_checks = await verify_app(empty_dir)
    assert empty_stack == "other"
    assert empty_checks[0].name == "stack-detection"
    assert empty_checks[0].passed is False

    py_no_tests = tmp_path / "py_no_tests"
    py_no_tests.mkdir()
    (py_no_tests / "app.py").write_text("x = 1\n", encoding="utf-8")
    assert detect_stack(py_no_tests) == "python"
    stack, checks = await verify_app(py_no_tests)
    assert stack == "python"
    pytest_chk = next(c for c in checks if c.name == "python-pytest")
    assert pytest_chk.passed is False
    assert "0 tests" in pytest_chk.stderr

    py_syntax_err = tmp_path / "py_syntax_err"
    py_syntax_err.mkdir()
    (py_syntax_err / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    _, syn_checks = await verify_app(py_syntax_err)
    assert next(c for c in syn_checks if c.name == "python-compile").passed is False

    node_bad_json = tmp_path / "node_bad"
    node_bad_json.mkdir()
    (node_bad_json / "package.json").write_text("{bad json", encoding="utf-8")
    _, bad_node_checks = await verify_app(node_bad_json)
    assert bad_node_checks[0].name == "node-package-json"
    assert bad_node_checks[0].passed is False

    node_no_tests = tmp_path / "node_no_tests"
    node_no_tests.mkdir()
    (node_no_tests / "package.json").write_text(
        json.dumps({"name": "no-tests", "scripts": {"test": "echo Error: no test specified"}}),
        encoding="utf-8",
    )
    _, no_test_checks = await verify_app(node_no_tests)
    assert no_test_checks[0].name == "node-tests-present"
    assert no_test_checks[0].passed is False

    node_scripts = tmp_path / "node_scripts"
    node_scripts.mkdir()
    (node_scripts / "package.json").write_text(
        json.dumps(
            {
                "name": "scripts-demo",
                "scripts": {
                    "typecheck": "node -e \"console.log('typecheck ok')\"",
                    "build": "node -e \"console.log('build ok')\"",
                    "lint": "node -e \"console.log('lint ok')\"",
                },
            }
        ),
        encoding="utf-8",
    )
    (node_scripts / "basic.test.mjs").write_text(
        "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
        "test('ok', () => assert.equal(1, 1));\n",
        encoding="utf-8",
    )
    _, script_checks = await verify_app(node_scripts)
    assert {c.name for c in script_checks} == {
        "node-test",
        "node-typecheck",
        "node-build",
        "node-lint",
    }
    assert all(c.passed for c in script_checks)

    mixed_dir = tmp_path / "mixed"
    (mixed_dir / "tests").mkdir(parents=True)
    (mixed_dir / "tests" / "test_mix.py").write_text("def test_mix():\n    assert 1 == 1\n")
    (mixed_dir / "package.json").write_text(
        json.dumps({"name": "mix", "scripts": {"test": "node --test"}}),
        encoding="utf-8",
    )
    (mixed_dir / "mix.test.mjs").write_text(
        "import test from 'node:test';\ntest('mix', () => {});\n",
        encoding="utf-8",
    )
    assert detect_stack(mixed_dir) == "mixed"
    mix_stack, mix_checks = await verify_app(mixed_dir)
    assert mix_stack == "mixed"
    assert any(c.name == "python-pytest" and c.passed for c in mix_checks)
    assert any(c.name == "node-test" and c.passed for c in mix_checks)

    timeout_res = await _run_subprocess(
        "slow",
        [sys.executable, "-c", "import time; time.sleep(5)"],
        tmp_path,
        timeout=0.1,
    )
    assert timeout_res.passed is False
    assert timeout_res.exit_code == 124
    assert "timed out" in timeout_res.stderr.lower()


def test_cli_error_codes_version_and_tokens_json(tmp_path):
    ver_proc = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_proc.returncode == 0
    assert "atlas" in ver_proc.stdout

    missing_verify = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "verify", "--app-dir", str(tmp_path / "nope")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_verify.returncode == 1

    missing_runs = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "tokens", "--runs-root", str(tmp_path / "no_runs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_runs.returncode == 2

    run_dir = tmp_path / "runs" / "20261123T120000Z-12345678"
    run_dir.mkdir(parents=True)
    (run_dir / "tokens.json").write_text(
        json.dumps(
            {
                "total_calls": 1,
                "prompt_tokens": 5,
                "completion_tokens": 7,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 12,
            }
        ),
        encoding="utf-8",
    )
    tok_json = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "tokens", str(run_dir), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tok_json.returncode == 0
    assert json.loads(tok_json.stdout)["total_tokens"] == 12


def test_check_product_contract_enforces_standalone_app(tmp_path):
    prod = tmp_path / "product"
    prod.mkdir()
    (prod / "main.py").write_text("from atlas.router import ModelRouter\n", encoding="utf-8")

    bad = check_product_contract(prod)
    assert bad.name == "product-contract"
    assert bad.passed is False
    assert "Missing README" in bad.stderr
    assert "Missing dependency file" in bad.stderr
    assert "No test files found" in bad.stderr
    assert "main.py" in bad.stderr

    (prod / "README.md").write_text("# Product\n", encoding="utf-8")
    (prod / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (prod / "main.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")
    (prod / "test_main.py").write_text("# R001\nfrom main import hello\n", encoding="utf-8")

    good = check_product_contract(prod)
    assert good.passed is True
    assert good.exit_code == 0
