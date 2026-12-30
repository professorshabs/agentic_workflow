"""Offline TDD tests for Go, TypeScript, and dbt support in `atlas.verify`."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from atlas import verify as verify_mod
from atlas.schemas import CheckResult, WorkspaceBuildResult
from atlas.verify import detect_stack, detect_stacks, verify_app


def _make_exec(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _stub_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    failing = fail_names or set()

    async def fake_run(
        name: str,
        argv: list[str],
        cwd: Path,
        timeout: float,
        env: dict[str, str] | None = None,
    ) -> CheckResult:
        calls.append({"name": name, "argv": list(argv), "cwd": cwd, "timeout": timeout, "env": env})
        passed = name not in failing
        return CheckResult(
            name=name,
            command=" ".join(argv),
            passed=passed,
            exit_code=0 if passed else 1,
            stdout="ok" if passed else "",
            stderr="" if passed else "boom",
        )

    monkeypatch.setattr(verify_mod, "_run_subprocess", fake_run)
    return calls


def test_detect_stacks_and_detect_stack_combinations(tmp_path: Path) -> None:
    go_dir = tmp_path / "go_app"
    go_dir.mkdir()
    (go_dir / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    (go_dir / "main.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    assert detect_stacks(go_dir) == ("go",)
    assert detect_stack(go_dir) == "go"

    ts_cfg = tmp_path / "ts_cfg"
    ts_cfg.mkdir()
    (ts_cfg / "package.json").write_text(json.dumps({"name": "ts-demo"}), encoding="utf-8")
    (ts_cfg / "tsconfig.json").write_text("{}", encoding="utf-8")
    assert detect_stacks(ts_cfg) == ("node", "typescript")
    assert detect_stack(ts_cfg) == "typescript"

    ts_no_cfg = tmp_path / "ts_no_cfg"
    ts_no_cfg.mkdir()
    (ts_no_cfg / "package.json").write_text(json.dumps({"name": "ts-no-cfg"}), encoding="utf-8")
    (ts_no_cfg / "app.ts").write_text("export const x: number = 1;\n", encoding="utf-8")
    assert detect_stacks(ts_no_cfg) == ("node", "typescript")
    assert detect_stack(ts_no_cfg) == "node"

    ts_only = tmp_path / "ts_only"
    ts_only.mkdir()
    (ts_only / "tsconfig.json").write_text("{}", encoding="utf-8")
    (ts_only / "app.ts").write_text("export const x: number = 1;\n", encoding="utf-8")
    assert detect_stacks(ts_only) == ("typescript",)
    assert detect_stack(ts_only) == "typescript"

    for fname in ("dbt_project.yml", "dbt_project.yaml"):
        dbt_dir = tmp_path / f"dbt_{fname.replace('.', '_')}"
        dbt_dir.mkdir()
        (dbt_dir / fname).write_text("name: demo\nversion: '1.0.0'\n", encoding="utf-8")
        # dbt_packages/ should be ignored during scanning
        (dbt_dir / "dbt_packages" / "pkg").mkdir(parents=True)
        (dbt_dir / "dbt_packages" / "pkg" / "helper.py").write_text("x = 1\n", encoding="utf-8")
        assert detect_stacks(dbt_dir) == ("dbt",)
        assert detect_stack(dbt_dir) == "dbt"

    py_node_ts = tmp_path / "py_node_ts"
    py_node_ts.mkdir()
    (py_node_ts / "app.py").write_text("x = 1\n", encoding="utf-8")
    (py_node_ts / "package.json").write_text("{}", encoding="utf-8")
    (py_node_ts / "tsconfig.json").write_text("{}", encoding="utf-8")
    assert detect_stacks(py_node_ts) == ("python", "node", "typescript")
    assert detect_stack(py_node_ts) == "mixed"

    py_dbt = tmp_path / "py_dbt"
    py_dbt.mkdir()
    (py_dbt / "app.py").write_text("x = 1\n", encoding="utf-8")
    (py_dbt / "dbt_project.yml").write_text("name: demo\n", encoding="utf-8")
    assert detect_stacks(py_dbt) == ("python", "dbt")
    assert detect_stack(py_dbt) == "mixed"

    go_node = tmp_path / "go_node"
    go_node.mkdir()
    (go_node / "go.mod").write_text("module m\n", encoding="utf-8")
    (go_node / "package.json").write_text("{}", encoding="utf-8")
    assert detect_stacks(go_node) == ("node", "go")
    assert detect_stack(go_node) == "mixed"

    py_ts = tmp_path / "py_ts"
    py_ts.mkdir()
    (py_ts / "app.py").write_text("x = 1\n", encoding="utf-8")
    (py_ts / "tsconfig.json").write_text("{}", encoding="utf-8")
    assert detect_stacks(py_ts) == ("python", "typescript")
    assert detect_stack(py_ts) == "mixed"

    for label in ("go", "typescript", "dbt"):
        res = WorkspaceBuildResult(
            summary="ok",
            harness="claude_code",
            model="sonnet",
            app_dir=".",
            stack=label,  # type: ignore[arg-type]
        )
        assert res.stack == label


async def test_verify_go_missing_binary_with_tests_without_tests_and_no_mod(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    go_dir = tmp_path / "go_with_tests"
    go_dir.mkdir()
    (go_dir / "go.mod").write_text("module example.com/demo\n", encoding="utf-8")
    (go_dir / "calc_test.go").write_text("package demo\n", encoding="utf-8")

    # Missing go binary
    monkeypatch.setattr(verify_mod.shutil, "which", lambda _name: None)
    stack, checks = await verify_app(go_dir)
    assert stack == "go"
    assert len(checks) == 1
    assert checks[0].name == "go-binary"
    assert checks[0].passed is False
    assert checks[0].exit_code == 127

    # With go.mod + *_test.go
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-be-stripped")
    monkeypatch.setattr(
        verify_mod.shutil, "which", lambda name: "/usr/local/bin/go" if name == "go" else None
    )
    calls = _stub_subprocess(monkeypatch)
    stack, checks = await verify_app(go_dir)
    assert stack == "go"
    assert [c["name"] for c in calls] == ["go-vet", "go-build", "go-test"]
    assert [c["argv"] for c in calls] == [
        ["/usr/local/bin/go", "vet", "./..."],
        ["/usr/local/bin/go", "build", "./..."],
        ["/usr/local/bin/go", "test", "./..."],
    ]
    for c in calls:
        assert c["env"] is not None
        assert "OPENAI_API_KEY" not in c["env"]

    # With go.mod and zero *_test.go files -> passes with [no test files] note
    go_no_tests = tmp_path / "go_no_tests"
    go_no_tests.mkdir()
    (go_no_tests / "go.mod").write_text("module example.com/lib\n", encoding="utf-8")
    (go_no_tests / "lib.go").write_text("package lib\n", encoding="utf-8")
    stack, checks = await verify_app(go_no_tests)
    assert stack == "go"
    assert all(c.passed for c in checks)
    test_chk = next(c for c in checks if c.name == "go-test")
    assert "[no test files]" in test_chk.stdout

    # Without go.mod -> skips go-build
    go_no_mod = tmp_path / "go_no_mod"
    go_no_mod.mkdir()
    (go_no_mod / "main.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    calls.clear()
    stack, checks = await verify_app(go_no_mod)
    assert stack == "go"
    assert [c["name"] for c in calls] == ["go-vet", "go-test"]

    # Nested go.mod runs inside the module subdirectory with go-build
    go_nested = tmp_path / "go_nested"
    (go_nested / "svc").mkdir(parents=True)
    (go_nested / "svc" / "go.mod").write_text("module example.com/svc\n", encoding="utf-8")
    (go_nested / "svc" / "main.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    calls.clear()
    stack, checks = await verify_app(go_nested)
    assert stack == "go"
    assert [c["name"] for c in calls] == ["go-vet", "go-build", "go-test"]
    assert all(c["cwd"] == (go_nested / "svc").resolve() for c in calls)


async def test_verify_typescript_skips_duplicate_prefers_local_tsc_and_standalone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _stub_subprocess(monkeypatch)
    monkeypatch.setattr(
        verify_mod.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("npm", "node", "tsc") else None,
    )

    # 1. Skips ts-typecheck when package.json already defines scripts.typecheck
    dup_dir = tmp_path / "ts_dup"
    dup_dir.mkdir()
    (dup_dir / "tsconfig.json").write_text("{}", encoding="utf-8")
    (dup_dir / "package.json").write_text(
        json.dumps({"scripts": {"test": "node --test", "typecheck": "tsc --noEmit"}}),
        encoding="utf-8",
    )
    stack, checks = await verify_app(dup_dir)
    assert stack == "typescript"
    assert "node-typecheck" in [c.name for c in checks]
    assert "ts-typecheck" not in [c.name for c in checks]

    # 2. Prefers node_modules/.bin/tsc and passes -p tsconfig.json
    local_dir = tmp_path / "ts_local"
    local_dir.mkdir()
    (local_dir / "tsconfig.json").write_text("{}", encoding="utf-8")
    (local_dir / "package.json").write_text(
        json.dumps({"scripts": {"test": "node --test"}}), encoding="utf-8"
    )
    bin_name = "tsc.cmd" if os.name == "nt" else "tsc"
    local_tsc = _make_exec(local_dir / "node_modules" / ".bin" / bin_name)
    calls.clear()
    await verify_app(local_dir)
    ts_call = next(c for c in calls if c["name"] == "ts-typecheck")
    assert ts_call["argv"] == [str(local_tsc), "--noEmit", "-p", "tsconfig.json"]

    # 3. Without tsconfig.json, passes relative TS files directly
    no_cfg = tmp_path / "ts_files"
    (no_cfg / "src").mkdir(parents=True)
    (no_cfg / "package.json").write_text(
        json.dumps({"scripts": {"test": "node --test"}}), encoding="utf-8"
    )
    (no_cfg / "src" / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    calls.clear()
    await verify_app(no_cfg)
    ts_call = next(c for c in calls if c["name"] == "ts-typecheck")
    assert ts_call["argv"] == ["/usr/bin/tsc", "--noEmit", "src/a.ts"]

    # 4. Standalone TS (no package.json) runs ts-typecheck without node-tests-present
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ts-secret")
    solo = tmp_path / "ts_solo"
    (solo / "src").mkdir(parents=True)
    (solo / "tsconfig.json").write_text("{}", encoding="utf-8")
    (solo / "src" / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    calls.clear()
    stack, checks = await verify_app(solo)
    assert stack == "typescript"
    assert [c.name for c in checks] == ["ts-typecheck"]
    assert checks[0].passed is True
    assert "ANTHROPIC_API_KEY" not in calls[0]["env"]

    # 4b. Nested tsconfig.json uses -p frontend/tsconfig.json instead of bare files
    nested_ts = tmp_path / "ts_nested"
    (nested_ts / "frontend").mkdir(parents=True)
    (nested_ts / "frontend" / "tsconfig.json").write_text("{}", encoding="utf-8")
    (nested_ts / "frontend" / "index.ts").write_text("export const x = 1;\n", encoding="utf-8")
    calls.clear()
    stack, checks = await verify_app(nested_ts)
    assert stack == "typescript"
    assert calls[0]["argv"] == ["/usr/bin/tsc", "--noEmit", "-p", "frontend/tsconfig.json"]

    # 5. Missing tsc fails with exit_code=127
    monkeypatch.setattr(verify_mod.shutil, "which", lambda _name: None)
    stack, checks = await verify_app(solo)
    assert stack == "typescript"
    assert checks[0].name == "ts-typecheck"
    assert checks[0].passed is False
    assert checks[0].exit_code == 127


async def test_verify_dbt_prefers_venv_isolates_profiles_and_never_runs_warehouse_cmds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dbt_dir = tmp_path / "dbt_proj"
    dbt_dir.mkdir()
    (dbt_dir / "dbt_project.yml").write_text("name: demo\nprofile: demo\n", encoding="utf-8")

    # Missing dbt binary (isolated from target python's sibling bin/ dir)
    monkeypatch.setattr(verify_mod, "_find_tool", lambda _name: None)
    monkeypatch.setattr(verify_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        verify_mod,
        "_discover_target_python",
        lambda _dir: str(tmp_path / "no-dbt-env" / "bin" / "python"),
    )
    stack, checks = await verify_app(dbt_dir)
    assert stack == "dbt"
    assert checks[0].name == "dbt-binary"
    assert checks[0].passed is False
    assert checks[0].exit_code == 127

    # Prefers .venv/bin/dbt, isolates profiles dir when profiles.yml is missing, appends hint
    rel_dbt = Path("Scripts/dbt.exe") if os.name == "nt" else Path("bin/dbt")
    venv_dbt = _make_exec(dbt_dir / ".venv" / rel_dbt)
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "super-secret")
    calls = _stub_subprocess(monkeypatch, fail_names={"dbt-parse"})
    stack, checks = await verify_app(dbt_dir)
    assert stack == "dbt"
    assert len(checks) == 1
    chk = checks[0]
    assert chk.name == "dbt-parse"
    assert chk.passed is False
    assert "profiles.yml" in chk.stderr
    call = calls[0]
    assert call["argv"][0] == str(venv_dbt)
    assert call["argv"][1] == "parse"
    assert "--no-use-colors" in call["argv"]
    assert not any(bad in call["argv"] for bad in ("run", "build", "test"))
    profiles_idx = call["argv"].index("--profiles-dir") + 1
    used_profiles = Path(call["argv"][profiles_idx])
    assert used_profiles != Path.home() / ".dbt"
    assert used_profiles != dbt_dir.resolve()
    assert not used_profiles.exists()
    assert call["env"]["DBT_SEND_ANONYMOUS_USAGE_STATS"] == "false"
    assert "SNOWFLAKE_PASSWORD" not in call["env"]

    # Nested dbt_project.yml runs with --project-dir pointing to the subdirectory
    nested_dbt = tmp_path / "dbt_nested"
    (nested_dbt / "analytics").mkdir(parents=True)
    (nested_dbt / "analytics" / "dbt_project.yml").write_text(
        "name: analytics\nprofile: a\n", encoding="utf-8"
    )
    (nested_dbt / "analytics" / "profiles.yml").write_text("a:\n  target: dev\n", encoding="utf-8")
    monkeypatch.setattr(
        verify_mod, "_find_tool", lambda name: "/usr/bin/dbt" if name == "dbt" else None
    )
    calls_nested = _stub_subprocess(monkeypatch)
    n_stack, n_checks = await verify_app(nested_dbt)
    assert n_stack == "dbt"
    assert n_checks[0].passed is True
    assert "--project-dir" in calls_nested[0]["argv"]
    assert str((nested_dbt / "analytics").resolve()) in calls_nested[0]["argv"]
    assert calls_nested[0]["cwd"] == (nested_dbt / "analytics").resolve()

    # When local profiles.yml exists, uses app_dir as --profiles-dir
    (dbt_dir / "profiles.yml").write_text("demo:\n  target: dev\n", encoding="utf-8")
    calls2 = _stub_subprocess(monkeypatch)
    stack, checks2 = await verify_app(dbt_dir)
    assert stack == "dbt"
    assert checks2[0].passed is True
    assert calls2[0]["argv"] == [
        str(venv_dbt),
        "parse",
        "--no-use-colors",
        "--profiles-dir",
        str(dbt_dir.resolve()),
    ]


async def test_verify_app_dispatches_all_detected_stacks_in_mixed_repo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mixed = tmp_path / "go_node"
    mixed.mkdir()
    (mixed / "go.mod").write_text("module m\n", encoding="utf-8")
    (mixed / "main.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    (mixed / "package.json").write_text(
        json.dumps({"scripts": {"test": "node --test"}}), encoding="utf-8"
    )
    monkeypatch.setattr(
        verify_mod.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("go", "npm", "node") else None,
    )
    _stub_subprocess(monkeypatch)
    stack, checks = await verify_app(mixed)
    assert stack == "mixed"
    names = {c.name for c in checks}
    assert {"node-test", "go-vet", "go-build", "go-test"} <= names
