"""The fix loop in a real `run_build`: stuck failures, reverts and escalation (plan §3.5–3.6)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from atlas import runner as runner_mod
from atlas.runner import run_build
from atlas.schemas import (
    CheckResult,
    GeneratedApp,
    GeneratedFile,
    ParsedSpec,
    PatchResult,
    Plan,
    Requirement,
    ToolDecision,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

SPEC = ParsedSpec(
    summary="Demo app",
    requirements=[Requirement(id="R001", title="Run", description="Runs cleanly")],
)


def _setup(
    tmp_path: Path, *, pipeline: str = "", fixer_backend: str = "", e2e: bool = False
) -> tuple[Path, Path]:
    spec_file = tmp_path / "spec.md"
    spec_file.write_text("# Demo\nA small app\n", encoding="utf-8")
    plan = Plan(
        spec=SPEC,
        decisions=[
            ToolDecision(
                requirement_id="R001",
                options=[{"name": "stdlib"}, {"name": "alt"}],
                pick="stdlib",
                rationale="Standard library",
            )
        ],
        tasks=["Write app.py"],
    )
    from_run = tmp_path / "prev_run"
    from_run.mkdir()
    (from_run / "spec.json").write_text(SPEC.model_dump_json(indent=2), encoding="utf-8")
    (from_run / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    if e2e:
        suite = {
            "summary": "s", "product_interface": "python app.py", "stack": "python",
            "verifiable": True, "scenarios": ["runs"],
            "files": [{"path": "tests/test_e2e_product.py",
                       "content": "import subprocess, sys\n\n\ndef test_r001():  # R001\n"
                                  "    assert subprocess.run([sys.executable, 'app.py']).returncode"
                                  " == 0\n"}],
        }
        (from_run / "e2e_tests.json").write_text(json.dumps(suite), encoding="utf-8")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n"
        "  parser: [openrouter/m]\n  researcher: [openrouter/m]\n  judge: [openrouter/m]\n"
        "  builder: [openrouter/m]\n  fixer: [openrouter/m]\n"
        "limits:\n  max_parallel_calls: 2\n  max_tokens: 1000\n  timeout_seconds: 10\n"
        "  max_fix_rounds: 3\n"
        "verification:\n  require_requirement_tests: false\n  require_product_contract: false\n"
        f"  require_e2e_tests: {'true' if e2e else 'false'}\n"
        + pipeline
        + fixer_backend,
        encoding="utf-8",
    )
    return spec_file, cfg


async def _fake_build(*args, **kwargs):
    return GeneratedApp(
        summary="Built",
        stack="python",
        files=[GeneratedFile(path="app.py", content="x = 1\n", purpose="app")],
    )


def _patch(content: str, diagnosis: str) -> PatchResult:
    return PatchResult(
        diagnosis=diagnosis,
        root_cause="app.py sets x wrong",
        evidence=["app.py:1"],
        files=[GeneratedFile(path="app.py", content=content, purpose="fix")],
    )


async def _run(tmp_path, spec_file, cfg, verify_fn):
    runs_root = tmp_path / "runs"
    app_dir = tmp_path / "app" / "demo"
    await run_build(
        spec_file,
        runs_root,
        app_dir,
        config_path=cfg,
        from_run=tmp_path / "prev_run",
        verify_fn=verify_fn,
        ledger_path=tmp_path / "usage" / "ledger.jsonl",
    )
    [out_dir] = list(runs_root.iterdir())
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    return app_dir, manifest, report


async def test_protected_e2e_lint_failure_stops_after_one_round_with_a_report(
    tmp_path, monkeypatch
):
    """Replays run 20261126T095231Z: a lint error in the protected E2E file can't be fixed."""
    spec_file, cfg = _setup(tmp_path, e2e=True)
    fixes: list[dict] = []

    async def fake_verify(app_dir: Path):
        return "python", [
            CheckResult(
                name="python-ruff", command="ruff check .", passed=False, exit_code=1,
                stdout="tests/test_e2e_product.py:12:5: UP031 Use format specifiers",
            )
        ]

    async def fake_fix(*args, **kwargs):
        fixes.append(kwargs)
        return _patch("x = 2\n", "tried to satisfy ruff in app.py")

    monkeypatch.setattr(runner_mod, "build_app", _fake_build)
    monkeypatch.setattr(runner_mod, "fix_app", fake_fix)

    _, manifest, report = await _run(tmp_path, spec_file, cfg, fake_verify)

    assert len(fixes) == 1  # not 3: the second identical failure stopped the loop
    assert manifest["fix_loop_stopped"] == "stuck"
    (row,) = manifest["open_failures"]
    assert row["check"] == "python-ruff" and row["kind"] == "protected"
    assert "### Open failures" in report
    assert "protected E2E file" in report


async def test_round_that_makes_things_worse_is_reverted(tmp_path, monkeypatch):
    spec_file, cfg = _setup(tmp_path, pipeline="pipeline:\n  product_history: true\n")
    fixes: list[dict] = []

    async def fake_verify(app_dir: Path):
        content = (app_dir / "app.py").read_text()
        failing = {"x = 1\n": 1, "x = 2\n": 2, "x = 3\n": 0}[content]
        checks = [
            CheckResult(name=f"check-{i}", command="c", passed=False, exit_code=1,
                        stderr=f"AssertionError: {content.strip()} wrong in check {i}")
            for i in range(failing)
        ]
        return "python", checks or [CheckResult(name="check-0", command="c", passed=True,
                                                exit_code=0)]

    async def fake_fix(*args, **kwargs):
        fixes.append(kwargs)
        return _patch("x = 2\n" if len(fixes) == 1 else "x = 3\n", f"attempt {len(fixes)}")

    monkeypatch.setattr(runner_mod, "build_app", _fake_build)
    monkeypatch.setattr(runner_mod, "fix_app", fake_fix)

    app_dir, manifest, _ = await _run(tmp_path, spec_file, cfg, fake_verify)

    assert manifest["status"] == "verified"
    assert manifest["product_history"]["reverted_rounds"] == [1]
    assert any("reverted" in d for d in fixes[1]["previous_diagnoses"])
    assert (app_dir / "app.py").read_text() == "x = 3\n"
    log = subprocess.run(
        ["git", "-C", str(app_dir), "log", "--format=%s"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    assert log[-1].startswith("build:") and log[0].startswith("fix round 2")
    assert manifest["product_history"]["base"] != manifest["product_history"]["head"]


async def test_stuck_code_failure_gets_one_escalated_round_then_stops(tmp_path, monkeypatch):
    escalate = (
        "backends:\n  fixer:\n    type: openrouter\n"
        "    escalate: {type: openrouter, model: openrouter/stronger}\n"
    )
    spec_file, cfg = _setup(tmp_path, fixer_backend=escalate)
    fixes: list[dict] = []

    async def fake_verify(app_dir: Path):
        return "python", [
            CheckResult(name="python-pytest", command="pytest", passed=False, exit_code=1,
                        stderr="FAILED tests/test_app.py::test_r001 - AssertionError: 2 != 3")
        ]

    async def fake_fix(*args, **kwargs):
        fixes.append(kwargs)
        return _patch(f"x = {len(fixes) + 1}\n", f"attempt {len(fixes)}")

    monkeypatch.setattr(runner_mod, "build_app", _fake_build)
    monkeypatch.setattr(runner_mod, "fix_app", fake_fix)

    _, manifest, report = await _run(tmp_path, spec_file, cfg, fake_verify)

    assert [f["escalate"] for f in fixes] == [False, True]
    assert fixes[1]["stuck_failures"]
    assert manifest["fix_loop_stopped"] == "stuck"
    assert manifest["open_failures"][0]["kind"] == "code"
    assert "### Open failures" in report


def test_bad_escalate_entry_is_rejected_by_validate_config(tmp_path):
    from atlas.router import ModelRouter

    _, cfg = _setup(
        tmp_path,
        fixer_backend="backends:\n  fixer:\n    type: openrouter\n    escalate: {type: bogus}\n",
    )
    with pytest.raises(ValueError, match="escalate"):
        ModelRouter(cfg)
