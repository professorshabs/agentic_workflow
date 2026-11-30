"""Pre-build E2E red check and the `test-hygiene` verification check (plan §3.4)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from atlas.pipeline.e2e import (
    E2ERedCheckError,
    check_e2e_red_baseline,
    generate_e2e_tests,
)
from atlas.pipeline.verify import check_test_hygiene
from atlas.router import ModelRouter
from atlas.schemas import E2ETestSuite, GeneratedFile, ParsedSpec, Requirement

REAL_CLI_TEST = """import subprocess
import sys


def test_r001_greets_by_name(tmp_path):  # R001
    proc = subprocess.run(
        [sys.executable, "-m", "greeter", "Ada"],
        capture_output=True, text=True, check=False, cwd=tmp_path,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "Hello, Ada!"
"""

IMPORTS_PRODUCT = """from greeter import greet


def test_r001_greet():  # R001
    assert greet("Ada") == "Hello, Ada!"
"""


def _suite(*files: tuple[str, str], verifiable: bool = True) -> E2ETestSuite:
    return E2ETestSuite(
        summary="suite",
        product_interface="python -m greeter NAME",
        stack="python",
        verifiable=verifiable,
        unverifiable_reason=None if verifiable else "hardware",
        scenarios=["greet"],
        files=[GeneratedFile(path=p, content=c) for p, c in files] if verifiable else [],
    )


# --- red check ---------------------------------------------------------------------------


def test_real_black_box_tests_fail_before_the_product_exists():
    result = check_e2e_red_baseline(_suite(("tests/test_e2e_product.py", REAL_CLI_TEST)))
    assert result.ok and not result.skipped
    assert result.problems == []


def test_tests_that_import_the_missing_product_count_as_red():
    result = check_e2e_red_baseline(_suite(("tests/test_e2e_product.py", IMPORTS_PRODUCT)))
    assert result.ok


def test_suite_that_passes_with_no_product_is_rejected():
    vacuous = "def test_r001():  # R001\n    assert True\n"
    result = check_e2e_red_baseline(_suite(("tests/test_e2e_product.py", vacuous)))
    assert not result.ok
    assert "pass" in " ".join(result.problems).lower()


def test_syntax_error_in_an_e2e_file_is_rejected():
    broken = "def test_r001(:\n    assert 1\n"
    result = check_e2e_red_baseline(_suite(("tests/test_e2e_product.py", broken)))
    assert not result.ok
    assert "tests/test_e2e_product.py" in result.problems[0]
    assert "syntax" in result.problems[0].lower()


def test_file_with_no_tests_is_rejected():
    result = check_e2e_red_baseline(_suite(("tests/test_e2e_product.py", "X = 1\n")))
    assert not result.ok
    assert "no tests" in " ".join(result.problems).lower()


def test_individual_tests_that_pass_without_a_product_are_noted_not_rejected():
    mixed = REAL_CLI_TEST + "\n\ndef test_r002_constant():  # R002\n    assert 2 + 2 == 4\n"
    result = check_e2e_red_baseline(_suite(("tests/test_e2e_product.py", mixed)))
    assert result.ok
    assert any("test_r002_constant" in note for note in result.notes)


def test_unverifiable_suite_is_skipped():
    result = check_e2e_red_baseline(_suite(verifiable=False))
    assert result.skipped and result.ok


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_node_suite_that_passes_with_no_product_is_rejected():
    vacuous = "import test from 'node:test';\ntest('R001 ok', () => {});\n"
    result = check_e2e_red_baseline(_suite(("tests/e2e.product.test.mjs", vacuous)))
    assert not result.ok


# --- generate_e2e_tests wiring ------------------------------------------------------------

SPEC = ParsedSpec(
    summary="Greeter CLI",
    requirements=[
        Requirement(id="R001", title="Greet", description="Print a greeting for a name.")
    ],
)


def _router(tmp_path: Path, *, red_check: bool | None) -> ModelRouter:
    verification: dict = {}
    if red_check is not None:
        verification["e2e_red_check"] = red_check
    cfg = {
        "roles": {"e2e": ["openrouter/test/e2e"]},
        "limits": {"max_tokens": 1000, "timeout_seconds": 30, "max_parallel_calls": 2},
        "verification": verification,
    }
    path = tmp_path / "models.yaml"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return ModelRouter(path)


def _reply(content: str) -> str:
    return json.dumps(
        {
            "summary": "s",
            "product_interface": "python -m greeter NAME",
            "stack": "python",
            "verifiable": True,
            "scenarios": ["greet"],
            "files": [{"path": "tests/test_e2e_product.py", "content": content}],
        }
    )


def _scripted(router: ModelRouter, replies: list[str], seen: list[str]) -> None:
    async def complete(model, system, user, role=None):
        del model, system, role
        seen.append(user)
        return "openrouter/test/e2e", replies[len(seen) - 1]

    router.complete = complete  # type: ignore[method-assign]


async def test_vacuous_suite_gets_one_repair_with_the_reason(tmp_path):
    router = _router(tmp_path, red_check=True)
    seen: list[str] = []
    _scripted(router, [_reply("def test_r001():\n    assert True\n"), _reply(REAL_CLI_TEST)], seen)

    suite = await generate_e2e_tests(router, SPEC)

    assert len(seen) == 2
    assert "PRE-BUILD RED CHECK FAILED" in seen[1]
    assert "test_r001_greets_by_name" in suite.files[0].content


async def test_suite_still_vacuous_after_repair_stops_the_run(tmp_path):
    router = _router(tmp_path, red_check=True)
    seen: list[str] = []
    vacuous = _reply("def test_r001():\n    assert True\n")
    _scripted(router, [vacuous, vacuous], seen)

    with pytest.raises(E2ERedCheckError, match="pass"):
        await generate_e2e_tests(router, SPEC)
    assert len(seen) == 2


async def test_red_check_is_off_when_the_config_does_not_ask_for_it(tmp_path):
    router = _router(tmp_path, red_check=None)
    seen: list[str] = []
    _scripted(router, [_reply("def test_r001():\n    assert True\n")], seen)

    suite = await generate_e2e_tests(router, SPEC)

    assert len(seen) == 1 and suite.files


# --- test hygiene -------------------------------------------------------------------------


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_hygiene_passes_real_tests(tmp_path):
    _write(tmp_path, "tests/test_app.py", IMPORTS_PRODUCT)
    result = check_test_hygiene(tmp_path)
    assert result.passed, result.stderr


@pytest.mark.parametrize(
    ("snippet", "reason"),
    [
        ("import pytest\n\n@pytest.mark.skip\ndef test_r001():\n    assert f() == 1\n", "skip"),
        ("import pytest\n\ndef test_r001():\n    pytest.skip('later')\n", "skip"),
        ("def test_r001():\n    pass\n", "empty"),
        ('def test_r001():\n    """Todo."""\n    ...\n', "empty"),
        ("def test_r001():\n    assert True\n", "constant"),
        ("def test_r001():\n    assert 1 == 1\n", "constant"),
        ("import unittest\n\n@unittest.skip('x')\ndef test_r001():\n    assert f()\n", "skip"),
    ],
)
def test_hygiene_flags_tests_that_cannot_fail(tmp_path, snippet, reason):
    _write(tmp_path, "tests/test_app.py", snippet)
    result = check_test_hygiene(tmp_path)
    assert not result.passed
    assert "tests/test_app.py" in result.stderr
    assert reason in result.stderr.lower()


def test_hygiene_allows_conditional_skips_and_constant_plus_real_asserts(tmp_path):
    _write(
        tmp_path,
        "tests/test_app.py",
        "import shutil\nimport pytest\n\n"
        "def test_r001():\n"
        "    if shutil.which('chromium') is None:\n"
        "        pytest.skip('no browser')\n"
        "    assert True\n"
        "    assert run() == 3\n",
    )
    assert check_test_hygiene(tmp_path).passed


@pytest.mark.parametrize(
    "snippet",
    [
        "test.skip('R001 later', () => { expect(1).toBe(2); });\n",
        "it.skip('R001', () => {});\n",
        "test('R001', () => {});\n",
        "test('R001', () => { assert.ok(true); });\n",
    ],
)
def test_hygiene_flags_js_tests_that_cannot_fail(tmp_path, snippet):
    _write(tmp_path, "tests/app.test.mjs", snippet)
    result = check_test_hygiene(tmp_path)
    assert not result.passed
    assert "tests/app.test.mjs" in result.stderr


def test_hygiene_ignores_files_outside_tests_and_dependencies(tmp_path):
    _write(tmp_path, "node_modules/pkg/test/a.test.js", "it.skip('x', () => {});\n")
    _write(tmp_path, ".venv/lib/test_x.py", "def test_x():\n    pass\n")
    _write(tmp_path, "app.py", "def test_helper():\n    pass\n")
    assert check_test_hygiene(tmp_path).passed


def test_cli_verify_test_hygiene_flag(monkeypatch, capsys, tmp_path):
    import sys

    from atlas import cli
    from atlas.schemas import CheckResult

    async def passing(app_path, timeout_seconds, **kwargs):
        return "python", [CheckResult(name="pytest", command="pytest", passed=True, exit_code=0)]

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(cli, "verify_app", passing)
    _write(tmp_path, "tests/test_app.py", "def test_r001():\n    assert True\n")

    def run(*argv: str) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["atlas", "verify", "--app-dir", str(tmp_path), *argv])
        code = 0
        try:
            cli.main()
        except SystemExit as exc:
            code = int(exc.code or 0)
        return code, json.loads(capsys.readouterr().out)

    code, report = run("--json")
    assert code == 0 and [c["name"] for c in report["checks"]] == ["pytest"]

    code, report = run("--json", "--test-hygiene")
    assert code == 1
    hygiene = report["checks"][-1]
    assert hygiene["name"] == "test-hygiene" and not hygiene["passed"]
    assert "constant" in hygiene["stderr"]


def test_slow_suite_is_inconclusive_not_rejected():
    slow = "import time\n\n\ndef test_r001():\n    time.sleep(5)\n    assert run() == 1\n"
    result = check_e2e_red_baseline(
        _suite(("tests/test_e2e_product.py", slow)), timeout_seconds=1
    )
    assert result.ok
    assert any("inconclusive" in note for note in result.notes)
