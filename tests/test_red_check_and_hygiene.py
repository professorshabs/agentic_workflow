"""Tests for `check_test_hygiene` verification check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from atlas.verify import check_test_hygiene

IMPORTS_PRODUCT = """from greeter import greet


def test_r001_greet():  # R001
    assert greet("Ada") == "Hello, Ada!"
"""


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
