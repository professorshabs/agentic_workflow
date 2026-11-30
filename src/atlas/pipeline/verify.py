"""Stack-agnostic verification runner for generated applications."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from atlas.schemas import CheckResult

_IGNORED_DIRS = {
    ".agents",
    ".git",
    ".github",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
}
_MAX_OUTPUT_CHARS = 8000
_SENSITIVE_ENV_MARKERS = (
    "API_KEY",
    "ACCESS_KEY",
    "ACCESS_TOKEN",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "AUTH",
    "INDEX_URL",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "AUTHORIZATION",
)
_SENSITIVE_ENV_NAMES = {
    "AWS_CONFIG_FILE",
    "AWS_PROFILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "DATABASE_URL",
    "DOCKER_CONFIG",
    "DOCKER_AUTH_CONFIG",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "KUBECONFIG",
    "MONGO_URL",
    "MONGODB_URI",
    "NPM_CONFIG_USERCONFIG",
    "REDIS_URL",
    "SSH_AUTH_SOCK",
}
_SENSITIVE_ENV_PREFIXES = ("ACTIONS_", "GITHUB_", "RUNNER_")
# tests/, __tests__/, test_x.py, x_test.go, x.test.ts, x.spec.js ... (but not "latest.py")
_TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|__tests__|specs?)/|(^|/)test_[^/]+$|_test\.[^/]+$|\.(test|spec)\.[^/]+$",
    flags=re.IGNORECASE,
)


def _tail(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return "... [truncated]\n" + text[-limit:]


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    sibling = Path(sys.executable).parent / name
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return None


def credential_free_env() -> dict[str, str]:
    """Copy of the process environment without credentials (API keys, tokens, CI secrets)."""
    env = os.environ.copy()
    for key in list(env):
        normalized = key.upper()
        if (
            normalized in _SENSITIVE_ENV_NAMES
            or normalized.startswith(_SENSITIVE_ENV_PREFIXES)
            or any(marker in normalized for marker in _SENSITIVE_ENV_MARKERS)
        ):
            env.pop(key, None)
    return env


_verification_env = credential_free_env


def _iter_source_files(app_dir: Path) -> list[Path]:
    if not app_dir.is_dir():
        return []
    root = app_dir.resolve()
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in _IGNORED_DIRS for part in rel.parts):
            continue
        files.append(path)
    return files


def detect_stack(app_dir: Path) -> Literal["python", "node", "mixed", "other"]:
    """Detect whether `app_dir` is a Python, Node.js, mixed, or other project."""
    files = _iter_source_files(app_dir)
    names = {f.name for f in files}
    has_python = (
        "pyproject.toml" in names
        or "requirements.txt" in names
        or any(f.suffix == ".py" for f in files)
    )
    has_node = "package.json" in names or any(
        f.suffix in {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"} for f in files
    )
    if has_python and has_node:
        return "mixed"
    if has_python:
        return "python"
    if has_node:
        return "node"
    return "other"


async def _run_subprocess(
    name: str,
    argv: list[str],
    cwd: Path,
    timeout: float,
    env: dict[str, str] | None = None,
) -> CheckResult:
    started = time.monotonic()
    cmd_str = " ".join(shlex.quote(part) for part in argv)
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env if env is not None else _verification_env(),
        )
    except OSError as exc:
        return CheckResult(
            name=name,
            command=cmd_str,
            passed=False,
            exit_code=127,
            duration_ms=round((time.monotonic() - started) * 1000, 1),
            stdout="",
            stderr=str(exc),
        )

    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.CancelledError:
        # A cancelled build must not leave test/lint processes running.
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        raise
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return CheckResult(
            name=name,
            command=cmd_str,
            passed=False,
            exit_code=124,
            duration_ms=round((time.monotonic() - started) * 1000, 1),
            stdout="",
            stderr=f"Command timed out after {timeout:.0f}s",
        )

    exit_code = proc.returncode if proc.returncode is not None else 1
    stdout = _tail(stdout_b.decode("utf-8", errors="replace").strip())
    stderr = _tail(stderr_b.decode("utf-8", errors="replace").strip())
    return CheckResult(
        name=name,
        command=cmd_str,
        passed=(exit_code == 0),
        exit_code=exit_code,
        duration_ms=round((time.monotonic() - started) * 1000, 1),
        stdout=stdout,
        stderr=stderr,
    )


def _has_external_python_deps(app_dir: Path) -> bool:
    req_file = app_dir / "requirements.txt"
    if req_file.is_file():
        lines = [
            ln.strip()
            for ln in req_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if any(not ln.lower().startswith("pytest") for ln in lines):
            return True

    pyproject = app_dir / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            return True
        project = data.get("project", {})
        if isinstance(project, dict):
            deps = project.get("dependencies", [])
            if isinstance(deps, list) and any(
                isinstance(d, str) and not d.lower().startswith("pytest") for d in deps
            ):
                return True
    return False


def _python_env(app_dir: Path) -> dict[str, str]:
    env = _verification_env()
    paths = [str(app_dir.resolve())]
    src_dir = (app_dir / "src").resolve()
    if src_dir.is_dir():
        paths.append(str(src_dir))
    existing = env.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


async def _run_python_checks(
    app_dir: Path,
    python_exe: str,
    timeout: float,
    env: dict[str, str],
    lint_exclude: list[str] | None = None,
) -> list[CheckResult]:
    checks: list[CheckResult] = []
    compile_res = await _run_subprocess(
        "python-compile",
        [python_exe, "-m", "compileall", "-f", "-q", "."],
        app_dir,
        timeout,
        env=env,
    )
    checks.append(compile_res)

    pytest_res = await _run_subprocess(
        "python-pytest",
        [python_exe, "-B", "-m", "pytest"],
        app_dir,
        timeout,
        env=env,
    )
    if pytest_res.exit_code == 5:
        note = "Pytest collected 0 tests (exit code 5)."
        pytest_res.stderr = f"{note}\n{pytest_res.stderr}".strip() if pytest_res.stderr else note
    checks.append(pytest_res)

    ruff_exe = _find_tool("ruff")
    if ruff_exe:
        ruff_res = await _run_subprocess(
            "python-ruff",
            [
                ruff_exe,
                "check",
                "--isolated",
                "--no-cache",
                *[arg for path in lint_exclude or [] for arg in ("--extend-exclude", path)],
                ".",
            ],
            app_dir,
            timeout,
            env=env,
        )
        if lint_exclude:
            ruff_res.stdout = (
                f"{ruff_res.stdout}\n(not linted: authoritative E2E test file(s) "
                f"{', '.join(lint_exclude)}; nobody may edit them)"
            ).strip()
        checks.append(ruff_res)

    return checks


async def _verify_python(
    app_dir: Path, timeout: float, lint_exclude: list[str] | None = None
) -> list[CheckResult]:
    env = _python_env(app_dir)
    pytest_available = importlib.util.find_spec("pytest") is not None
    needs_isolated_install = _has_external_python_deps(app_dir) or not pytest_available

    if not needs_isolated_install:
        return await _run_python_checks(app_dir, sys.executable, timeout, env, lint_exclude)

    with tempfile.TemporaryDirectory(prefix="atlas-verify-") as tmpdir:
        venv_dir = Path(tmpdir) / "venv"
        uv_exe = _find_tool("uv")
        if uv_exe:
            venv_res = await _run_subprocess(
                "python-venv",
                [uv_exe, "venv", "--python", sys.executable, str(venv_dir)],
                app_dir,
                timeout,
            )
        else:
            venv_res = await _run_subprocess(
                "python-venv", [sys.executable, "-m", "venv", str(venv_dir)], app_dir, timeout
            )
        if not venv_res.passed:
            return [venv_res]

        venv_python = str(
            venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        install_targets: list[str] = ["pytest"]
        req_file = app_dir / "requirements.txt"
        if req_file.is_file():
            install_targets.extend(["-r", str(req_file)])
        if (app_dir / "pyproject.toml").is_file():
            install_targets.extend(["-e", str(app_dir)])

        if uv_exe:
            install_cmd = [uv_exe, "pip", "install", "--python", venv_python, *install_targets]
        else:
            install_cmd = [venv_python, "-m", "pip", "install", *install_targets]

        install_res = await _run_subprocess("python-install", install_cmd, app_dir, timeout)
        if not install_res.passed:
            return [install_res]

        checks = [install_res]
        checks.extend(await _run_python_checks(app_dir, venv_python, timeout, env, lint_exclude))
        return checks


async def _verify_node(app_dir: Path, timeout: float) -> list[CheckResult]:
    checks: list[CheckResult] = []
    pkg_path = app_dir / "package.json"
    scripts: dict[str, object] = {}
    has_deps = False

    if pkg_path.is_file():
        try:
            pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return [
                CheckResult(
                    name="node-package-json",
                    command="parse package.json",
                    passed=False,
                    exit_code=1,
                    stderr=f"Invalid package.json: {exc}",
                )
            ]
        raw_scripts = pkg.get("scripts", {})
        if isinstance(raw_scripts, dict):
            scripts = raw_scripts
        deps = pkg.get("dependencies", {})
        dev_deps = pkg.get("devDependencies", {})
        has_deps = bool(deps) or bool(dev_deps)

    npm_exe = shutil.which("npm")
    node_exe = shutil.which("node")

    if has_deps and not (app_dir / "node_modules").exists():
        if not npm_exe:
            return [
                CheckResult(
                    name="node-install",
                    command="npm install",
                    passed=False,
                    exit_code=127,
                    stderr="npm executable not found on PATH",
                )
            ]
        install_res = await _run_subprocess(
            "node-install",
            [npm_exe, "install", "--no-audit", "--no-fund"],
            app_dir,
            timeout,
        )
        checks.append(install_res)
        if not install_res.passed:
            return checks

    test_script = scripts.get("test")
    has_real_test_script = (
        isinstance(test_script, str)
        and bool(test_script.strip())
        and "no test specified" not in test_script.lower()
    )
    node_test_files = [
        f
        for f in _iter_source_files(app_dir)
        if f.name.endswith((".test.js", ".test.mjs", ".test.cjs"))
    ]

    if has_real_test_script:
        if not npm_exe:
            checks.append(
                CheckResult(
                    name="node-test",
                    command="npm test",
                    passed=False,
                    exit_code=127,
                    stderr="npm executable not found on PATH",
                )
            )
        else:
            checks.append(await _run_subprocess("node-test", [npm_exe, "test"], app_dir, timeout))
    elif node_test_files:
        if not node_exe:
            checks.append(
                CheckResult(
                    name="node-test",
                    command="node --test",
                    passed=False,
                    exit_code=127,
                    stderr="node executable not found on PATH",
                )
            )
        else:
            rel_tests = [str(f.relative_to(app_dir.resolve())) for f in sorted(node_test_files)]
            checks.append(
                await _run_subprocess(
                    "node-test", [node_exe, "--test", *rel_tests], app_dir, timeout
                )
            )
    else:
        checks.append(
            CheckResult(
                name="node-tests-present",
                command="npm test",
                passed=False,
                exit_code=1,
                stderr="No test script in package.json and no *.test.{js,mjs,cjs} files found.",
            )
        )

    if npm_exe:
        for script_name in ("typecheck", "build", "lint"):
            if isinstance(scripts.get(script_name), str) and str(scripts[script_name]).strip():
                checks.append(
                    await _run_subprocess(
                        f"node-{script_name}",
                        [npm_exe, "run", script_name],
                        app_dir,
                        timeout,
                    )
                )

    return checks


def check_requirement_coverage(app_dir: Path, requirement_ids: list[str]) -> CheckResult:
    """Pass only if every requirement ID is mentioned in at least one test file.

    Plain text search, no model call. It catches generated suites that skip a requirement;
    it cannot prove a test is meaningful, so reviewing the PR still matters.
    """
    started = time.monotonic()
    root = app_dir.resolve() if app_dir.is_dir() else app_dir
    test_texts: dict[str, str] = {}
    for path in _iter_source_files(app_dir):
        rel = path.relative_to(root).as_posix()
        if _TEST_PATH_RE.search(rel):
            try:
                test_texts[rel] = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

    found: dict[str, list[str]] = {}
    missing: list[str] = []
    for req_id in requirement_ids:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(req_id)}(?![0-9])", flags=re.IGNORECASE
        )
        files = sorted(rel for rel, text in test_texts.items() if pattern.search(text))
        if files:
            found[req_id] = files
        else:
            missing.append(req_id)

    stdout = "\n".join(f"{rid}: {', '.join(files)}" for rid, files in found.items())
    stderr = ""
    if not test_texts:
        stderr = "No test files found."
    elif missing:
        stderr = (
            f"No test mentions requirement(s): {', '.join(missing)}. Add tests for them and put "
            f"the requirement ID in the test name or a comment next to it (e.g. `# {missing[0]}`)."
        )
    passed = bool(test_texts) and not missing
    return CheckResult(
        name="spec-coverage",
        command=f"every requirement has a test mentioning its ID ({', '.join(requirement_ids)})",
        passed=passed,
        exit_code=0 if passed else 1,
        duration_ms=round((time.monotonic() - started) * 1000, 1),
        stdout=stdout,
        stderr=stderr,
    )


_PRODUCT_ATLAS_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+atlas(?:\.|\b)|import\s+atlas(?:\.|\b))", re.M
)
_README_NAMES = {"readme.md", "readme.rst", "readme.txt", "readme"}
_DEP_FILES = {"pyproject.toml", "requirements.txt", "package.json"}


def _is_runnable_product(root: Path) -> bool:
    """A CLI or service people run (so it needs a Dockerfile), not a library or static page."""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            data = {}
        if (data.get("project") or {}).get("scripts"):
            return True
    package_json = root / "package.json"
    if package_json.is_file():
        try:
            pkg = json.loads(package_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pkg = {}
        if isinstance(pkg, dict) and (
            pkg.get("bin") or (isinstance(pkg.get("scripts"), dict) and pkg["scripts"].get("start"))
        ):
            return True
    for path in _iter_source_files(root):
        rel = path.relative_to(root).as_posix()
        if path.name == "__main__.py" and not _TEST_PATH_RE.search(rel):
            return True
    return False


def check_product_contract(app_dir: Path) -> CheckResult:
    """Verify the built product is self-contained (README, deps, tests, no `import atlas`)."""
    started = time.monotonic()
    root = app_dir.resolve() if app_dir.is_dir() else app_dir
    top_names = {p.name.lower() for p in root.iterdir()} if root.is_dir() else set()

    has_readme = bool(top_names & _README_NAMES)
    has_deps = bool(top_names & _DEP_FILES)

    has_tests = False
    runnable = _is_runnable_product(root)
    has_dockerfile = "dockerfile" in top_names
    atlas_imports: list[str] = []
    for path in _iter_source_files(app_dir):
        rel = path.relative_to(root).as_posix()
        if _TEST_PATH_RE.search(rel):
            has_tests = True
        if path.suffix == ".py":
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if _PRODUCT_ATLAS_IMPORT_RE.search(text):
                atlas_imports.append(rel)

    issues: list[str] = []
    if not has_readme:
        issues.append("Missing README file at product root.")
    if not has_deps:
        issues.append(
            "Missing dependency file (pyproject.toml, requirements.txt, or package.json)."
        )
    if not has_tests:
        issues.append("No test files found inside the product directory.")
    if runnable and not has_dockerfile:
        issues.append(
            "Runnable app without a Dockerfile: add a minimal Dockerfile at the product root "
            "(pinned slim base image, non-root USER) and a .dockerignore so it can be deployed."
        )
    if atlas_imports:
        issues.append(
            "Product must stand on its own without importing Atlas: "
            + ", ".join(sorted(atlas_imports))
        )

    passed = not issues
    stdout_parts = [
        f"readme={has_readme}",
        f"deps={has_deps}",
        f"tests={has_tests}",
        f"runnable={runnable}",
        f"dockerfile={has_dockerfile}",
        f"atlas_imports={len(atlas_imports)}",
    ]
    return CheckResult(
        name="product-contract",
        command="self-contained product check (README, deps, tests, no import atlas)",
        passed=passed,
        exit_code=0 if passed else 1,
        duration_ms=round((time.monotonic() - started) * 1000, 1),
        stdout=", ".join(stdout_parts),
        stderr="\n".join(issues),
    )


_E2E_DEF_RE = re.compile(
    r"(?:^\s*(?:async\s+)?def\s+test_|\b(?:test|it)\s*\()",
    flags=re.MULTILINE,
)
_E2E_ASSERT_RE = re.compile(r"\b(?:assert|expect|raises)\b|assert\.", flags=re.MULTILINE)
_E2E_SKIP_RE = re.compile(
    r"@pytest\.mark\.skip\b|pytest\.skip\s*\(|(?:test|it)\.skip\s*\(",
    flags=re.MULTILINE,
)
_JS_SKIP_RE = re.compile(r"\b(?:test|it|describe)\.skip\s*\(", flags=re.MULTILINE)


def _is_pytest_skip(node: ast.AST, *, decorator: bool = False) -> bool:
    """`pytest.skip(...)`, or as a decorator `pytest.mark.skip` / `pytest.mark.skip(...)`."""
    target = node.func if isinstance(node, ast.Call) else node
    if not isinstance(target, ast.Attribute) or target.attr != "skip":
        return False
    owner = target.value
    is_mark = (isinstance(owner, ast.Attribute) and owner.attr == "mark") or (
        isinstance(owner, ast.Name) and owner.id == "mark"  # `from pytest import mark`
    )
    if decorator or is_mark:
        return is_mark
    return isinstance(owner, ast.Name) and owner.id == "pytest"


def _unconditional_python_skips(text: str) -> list[int] | None:
    """Line numbers of skips that always fire; None when the file does not parse.

    Unconditional: `@pytest.mark.skip` on a test, a module-level `pytestmark` skip, a
    `pytest.skip(...)` statement at module level, or one that is the first statement of a test
    function. A skip inside `if`/`try`/`with`/a loop (no browser available, say), after other
    statements (a helper's fallback), or `skipif` is conditional.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    lines: list[int] = []

    def direct_skip_calls(body: list[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                if _is_pytest_skip(stmt.value):
                    lines.append(stmt.lineno)

    direct_skip_calls(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for deco in node.decorator_list:
                if _is_pytest_skip(deco, decorator=True):
                    lines.append(deco.lineno)
            if not isinstance(node, ast.ClassDef) and node.name.startswith("test"):
                body = node.body
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    body = body[1:]  # docstring
                direct_skip_calls(body[:1])
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            values = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [
                node.value
            ]
            if any(_is_pytest_skip(v, decorator=True) for v in values):
                lines.append(node.lineno)
    return sorted(set(lines))


def unconditional_skip_lines(path: str, text: str) -> list[int]:
    """Lines with skips that always fire (Python via its syntax tree, JS by pattern)."""
    if path.endswith(".py"):
        found = _unconditional_python_skips(text)
        if found is not None:
            return found
        return [text.count("\n", 0, m.start()) + 1 for m in _E2E_SKIP_RE.finditer(text)]
    return [text.count("\n", 0, m.start()) + 1 for m in _JS_SKIP_RE.finditer(text)]


_JS_TEST_EXTS = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts")
_JS_HYGIENE_SKIP_RE = re.compile(
    r"\b(?:it|test|describe)\.skip\s*\(|(?<![\w.$])x(?:it|test|describe)\s*\(",
    flags=re.MULTILINE,
)
_JS_TEST_CALL_RE = re.compile(r"(?<![\w.$])(?:it|test)\s*\(\s*(['\"`])", flags=re.MULTILINE)
_JS_LITERAL = r"(?:true|false|null|undefined|-?\d+(?:\.\d+)?|'[^'\n]*'|\"[^\"\n]*\")"
_JS_CONSTANT_ASSERT_RE = re.compile(
    rf"^(?:assert(?:\.(?:ok|equal|strictEqual|deepEqual|deepStrictEqual))?\s*\(\s*{_JS_LITERAL}"
    rf"(?:\s*,\s*{_JS_LITERAL})*\s*\)|expect\s*\(\s*{_JS_LITERAL}\s*\)\s*\.\s*"
    rf"(?:toBe|toEqual|toStrictEqual|toBeTruthy|toBeFalsy|toBeNull|toBeDefined)\s*\(\s*"
    rf"(?:{_JS_LITERAL})?\s*\))$"
)


def _is_constant_expr(node: ast.AST) -> bool:
    """True for expressions built only from literals (`True`, `1 == 1`, `not False`, ...)."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp):
        return _is_constant_expr(node.operand)
    if isinstance(node, ast.BoolOp):
        return all(_is_constant_expr(v) for v in node.values)
    if isinstance(node, ast.Compare):
        return _is_constant_expr(node.left) and all(_is_constant_expr(c) for c in node.comparators)
    if isinstance(node, ast.BinOp):
        return _is_constant_expr(node.left) and _is_constant_expr(node.right)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_constant_expr(e) for e in node.elts)
    return False


def _is_unittest_skip(node: ast.AST) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    return (
        isinstance(target, ast.Attribute)
        and target.attr == "skip"
        and isinstance(target.value, ast.Name)
        and target.value.id == "unittest"
    )


def _python_hygiene_issues(text: str) -> list[tuple[int, str]]:
    """(line, problem) for Python tests that can never fail; [] when the file doesn't parse."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    issues: list[tuple[int, str]] = []
    for line in _unconditional_python_skips(text) or []:
        issues.append((line, "unconditional skip"))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test"):
            continue
        for deco in node.decorator_list:
            if _is_unittest_skip(deco):
                issues.append((deco.lineno, f"{node.name}: unconditional skip"))
        body = list(node.body)
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body = body[1:]
        meaningful = [
            stmt
            for stmt in body
            if not isinstance(stmt, ast.Pass)
            and not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
        ]
        if not meaningful:
            issues.append((node.lineno, f"{node.name}: empty test body"))
        elif all(
            isinstance(stmt, ast.Assert) and _is_constant_expr(stmt.test) for stmt in meaningful
        ):
            issues.append((node.lineno, f"{node.name}: constant-only assertion (cannot fail)"))
    return sorted(set(issues))


def _js_balanced_body(text: str, open_idx: int) -> str | None:
    """Text between the `{` at `open_idx` and its matching `}` (strings skipped)."""
    depth = 0
    quote: str | None = None
    i = open_idx
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
        i += 1
    return None


def _js_hygiene_issues(text: str) -> list[tuple[int, str]]:
    def line_of(idx: int) -> int:
        return text.count("\n", 0, idx) + 1

    issues = [(line_of(m.start()), "skipped test") for m in _JS_HYGIENE_SKIP_RE.finditer(text)]
    for match in _JS_TEST_CALL_RE.finditer(text):
        quote = match.group(1)
        name_end = text.find(quote, match.end())
        if name_end < 0:
            continue
        # The callback: first `=>` or `function` after the name, then its `{`.
        rest = text[name_end + 1 : name_end + 400]
        fn = re.match(
            r"\s*,\s*(?:async\s*)?(?:function\s*\w*\s*\([^)]*\)|\([^)]*\)\s*=>|\w+\s*=>)\s*\{",
            rest,
        )
        if fn is None:
            continue
        body = _js_balanced_body(text, name_end + 1 + fn.end() - 1)
        if body is None:
            continue
        cleaned = re.sub(r"//[^\n]*|/\*.*?\*/", "", body, flags=re.DOTALL)
        statements = [s.strip() for s in re.split(r"[;\n]", cleaned) if s.strip()]
        if not statements:
            issues.append((line_of(match.start()), "empty test body"))
        elif all(_JS_CONSTANT_ASSERT_RE.match(s) for s in statements):
            issues.append((line_of(match.start()), "constant-only assertion (cannot fail)"))
    return sorted(set(issues))


def check_test_hygiene(app_dir: Path, *, exclude: Sequence[str] = ()) -> CheckResult:
    """Fail on product tests that can never fail: unconditional skips, empty bodies, `assert True`.

    Static and conservative: a skip inside a condition, or a constant assert next to real
    code, passes. Files in `exclude` (the authoritative E2E files, which have their own
    `e2e-product-tests` check and can't be edited by the fixer) are not inspected.
    """
    started = time.monotonic()
    root = app_dir.resolve() if app_dir.is_dir() else app_dir
    excluded = {normalize_rel_path(p).casefold() for p in exclude}
    problems: list[str] = []
    files_checked = 0
    for path in sorted(_iter_source_files(app_dir)):
        rel = path.relative_to(root).as_posix()
        if not _TEST_PATH_RE.search(rel) or rel.casefold() in excluded:
            continue
        if path.suffix == ".py":
            analyzer = _python_hygiene_issues
        elif path.name.endswith(_JS_TEST_EXTS):
            analyzer = _js_hygiene_issues
        else:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        files_checked += 1
        problems.extend(f"{rel}:{line}: {problem}" for line, problem in analyzer(text))
    passed = not problems
    stderr = "\n".join(problems)
    if problems:
        stderr += (
            "\nEvery test must be able to fail: remove unconditional skips, and assert on the "
            "product's real behavior (output, return value, exit code, files written)."
        )
    return CheckResult(
        name="test-hygiene",
        command="static test hygiene check (no skipped, empty or constant-only tests)",
        passed=passed,
        exit_code=0 if passed else 1,
        duration_ms=round((time.monotonic() - started) * 1000, 1),
        stdout=f"test_files={files_checked} problems={len(problems)}",
        stderr=stderr,
    )


def normalize_rel_path(path: str) -> str:
    """Normalize a workspace-relative path to POSIX form without leading `./`."""
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def e2e_file_hashes(files: Sequence[Any]) -> dict[str, str]:
    """Compute SHA-256 digests keyed by normalized path for authoritative E2E test files."""
    hashes: dict[str, str] = {}
    for entry in files:
        rel = normalize_rel_path(str(entry.path))
        content = str(entry.content)
        # materialize_files canonicalizes generated text files with a final newline.
        if content and not content.endswith("\n"):
            content += "\n"
        hashes[rel] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return hashes


def check_e2e_tests(
    app_dir: Path,
    expected_files: list[str],
    *,
    verifiable: bool = True,
    unverifiable_reason: str | None = None,
    expected_hashes: dict[str, str] | None = None,
) -> CheckResult:
    """Verify researcher/QA-generated black-box E2E product tests remain intact and runnable."""
    started = time.monotonic()
    root = app_dir.resolve() if app_dir.is_dir() else app_dir
    issues: list[str] = []
    notes: list[str] = []
    present: list[str] = []

    if not verifiable and not expected_files:
        reason = (unverifiable_reason or "Marked unverifiable offline").strip()
        return CheckResult(
            name="e2e-product-tests",
            command="black-box E2E product test applicability check",
            passed=True,
            exit_code=0,
            duration_ms=round((time.monotonic() - started) * 1000, 1),
            stdout=f"unverifiable offline: {reason}",
            stderr="",
        )

    if not expected_files:
        issues.append("No E2E test files were generated.")

    for rel in expected_files:
        target = (root / rel).resolve()
        if root not in target.parents:
            issues.append(f"{rel}: path escapes app directory")
            continue
        if not target.is_file():
            issues.append(f"Missing required E2E product test file: {rel}")
            continue
        try:
            text = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            issues.append(f"{rel}: unreadable ({exc})")
            continue
        present.append(rel)
        untouched = False
        if expected_hashes is not None:
            expected_sha = expected_hashes.get(normalize_rel_path(rel))
            if expected_sha is None:
                issues.append(f"{rel}: no authoritative SHA-256 digest was provided")
            else:
                # Hash the bytes on disk: reading as text folds \r\n into \n.
                actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    issues.append(
                        f"{rel}: modified from authoritative E2E suite (sha256 mismatch)"
                    )
                else:
                    untouched = True
        content_issues: list[str] = []
        if not _E2E_DEF_RE.search(text):
            content_issues.append(f"{rel}: contains no test definitions")
        if not _E2E_ASSERT_RE.search(text):
            content_issues.append(f"{rel}: contains no assertions")
        skip_lines = unconditional_skip_lines(rel, text)
        if skip_lines:
            where = ", ".join(str(n) for n in skip_lines[:5])
            content_issues.append(f"{rel}: contains unconditional skip marker (line {where})")
        if untouched:
            # The file is exactly what the E2E stage wrote, and nobody may change it, so these
            # can't be fixed by the builder or fixer: report them without failing the check.
            notes.extend(f"note (authoritative file, not failing): {i}" for i in content_issues)
        else:
            issues.extend(content_issues)

    passed = not issues
    cmd_files = ", ".join(expected_files) if expected_files else "none"
    return CheckResult(
        name="e2e-product-tests",
        command=f"black-box E2E product test integrity ({cmd_files})",
        passed=passed,
        exit_code=0 if passed else 1,
        duration_ms=round((time.monotonic() - started) * 1000, 1),
        stdout="\n".join([", ".join(present), *notes]).strip(),
        stderr="\n".join(issues),
    )


async def verify_app(
    app_dir: Path,
    *,
    timeout_seconds: float = 180.0,
    extra_commands: list[str] | None = None,
    allow_custom_commands: bool = False,
    lint_exclude: list[str] | None = None,
) -> tuple[str, list[CheckResult]]:
    """Detect the project stack and run automated build, lint, and test checks.

    `lint_exclude` lists files (relative to `app_dir`) that the lint step skips: the
    authoritative E2E tests, which the builder and fixer are not allowed to change.
    """
    if not app_dir.is_dir():
        return (
            "other",
            [
                CheckResult(
                    name="app-dir-exists",
                    command=f"test -d {app_dir}",
                    passed=False,
                    exit_code=1,
                    stderr=f"Application directory not found: {app_dir}",
                )
            ],
        )

    stack = detect_stack(app_dir)
    checks: list[CheckResult] = []

    if stack in ("python", "mixed"):
        checks.extend(await _verify_python(app_dir, timeout_seconds, lint_exclude))
    if stack in ("node", "mixed"):
        checks.extend(await _verify_node(app_dir, timeout_seconds))

    if stack == "other":
        if allow_custom_commands and extra_commands:
            for idx, cmd in enumerate(extra_commands, 1):
                argv = shlex.split(cmd)
                if argv:
                    checks.append(
                        await _run_subprocess(f"custom-{idx}", argv, app_dir, timeout_seconds)
                    )
        else:
            checks.append(
                CheckResult(
                    name="stack-detection",
                    command="detect_stack",
                    passed=False,
                    exit_code=1,
                    stderr="No supported Python or Node.js project files found in app directory.",
                )
            )

    return stack, checks
