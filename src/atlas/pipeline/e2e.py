"""Authoritative black-box end-to-end product test generation before build."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atlas.events import publish
from atlas.router import ModelRouter
from atlas.schemas import (
    ClarificationReport,
    E2ETestSuite,
    ParsedSpec,
    Plan,
    ResearchReport,
)

from .util import complete_json_model, prompt, role_target_label
from .verify import credential_free_env

logger = logging.getLogger("atlas.pipeline.e2e")


def _compact(value: Any) -> str:
    """Serialize JSON compactly to avoid wasting prompt tokens on indentation."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _ruff_executable() -> str | None:
    """Locate `ruff` either next to the running Python interpreter or on PATH."""
    sibling = Path(sys.executable).parent / "ruff"
    if sibling.is_file():
        return str(sibling)
    return shutil.which("ruff")


def sanitize_e2e_suite_files(suite: E2ETestSuite) -> E2ETestSuite:
    """Auto-fix deterministic Python lint issues in authoritative E2E files."""
    ruff = _ruff_executable()
    if not ruff or not suite.files:
        return suite
    updated = []
    changed = False
    for file_entry in suite.files:
        content = file_entry.content
        if file_entry.path.endswith(".py") and content.strip():
            try:
                proc = subprocess.run(
                    [
                        ruff,
                        "check",
                        "--isolated",
                        "--no-cache",
                        "--fix",
                        "--quiet",
                        "--stdin-filename",
                        file_entry.path,
                        "-",
                    ],
                    input=content,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                proc = None
            if proc is not None and proc.returncode in (0, 1) and proc.stdout:
                if proc.stdout != content:
                    changed = True
                updated.append(file_entry.model_copy(update={"content": proc.stdout}))
                continue
        updated.append(file_entry)
    return suite.model_copy(update={"files": updated}) if changed else suite


class E2ERedCheckError(RuntimeError):
    """The generated E2E suite still failed the pre-build red check after one repair."""


@dataclass
class RedCheckResult:
    """Outcome of running a new E2E suite once, in an empty folder, before the build."""

    ok: bool
    skipped: bool = False
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    command: str = ""


_PYTEST_PASSED_RE = re.compile(r"^PASSED (\S+)", flags=re.MULTILINE)
_RED_TIMEOUT_SECONDS = 120.0
_JS_EXTS = (".js", ".mjs", ".cjs")


def _tail(text: str, limit: int = 1200) -> str:
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def check_e2e_red_baseline(
    suite: E2ETestSuite, *, timeout_seconds: float = _RED_TIMEOUT_SECONDS
) -> RedCheckResult:
    """Run the E2E suite with no product present: it must compile, and must not all pass.

    A suite that passes before anything is built can't tell a working product from a missing
    one (superpowers: "if you didn't watch it fail, you don't know it tests the right thing").
    Single tests that pass (a negative case such as "unknown flag exits non-zero") are only
    noted. Imports of the missing product count as red: that is the product not existing yet.
    """
    if not suite.verifiable or not suite.files:
        return RedCheckResult(ok=True, skipped=True, notes=["suite not verifiable offline"])
    py_files = [f for f in suite.files if f.path.endswith(".py")]
    js_files = [f for f in suite.files if f.path.endswith(_JS_EXTS)]
    problems: list[str] = []
    for entry in py_files:
        try:
            compile(entry.content, entry.path, "exec")
        except SyntaxError as exc:
            problems.append(f"{entry.path}: syntax error at line {exc.lineno}: {exc.msg}")
    node = shutil.which("node")
    with tempfile.TemporaryDirectory(prefix="atlas-e2e-red-") as tmp:
        root = Path(tmp)
        for entry in suite.files:
            target = root / entry.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(entry.content, encoding="utf-8")
        if node:
            for entry in js_files:
                proc = subprocess.run(
                    [node, "--check", entry.path],
                    cwd=root, capture_output=True, text=True, timeout=30, check=False,
                )
                if proc.returncode != 0:
                    problems.append(f"{entry.path}: syntax error: {_tail(proc.stderr, 400)}")
        if problems:
            return RedCheckResult(ok=False, problems=problems, command="compile")

        env = credential_free_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        notes: list[str] = []
        commands: list[str] = []
        ran = False
        if py_files:
            if importlib.util.find_spec("pytest") is None:
                notes.append("pytest is not installed next to Atlas; Python red check skipped")
            else:
                args = [sys.executable, "-B", "-m", "pytest", "-q", "-rA",
                        "-p", "no:cacheprovider", *(f.path for f in py_files)]
                commands.append("pytest -q -rA " + " ".join(f.path for f in py_files))
                try:
                    proc = subprocess.run(
                        args, cwd=root, env=env, capture_output=True, text=True,
                        timeout=timeout_seconds, check=False,
                    )
                except subprocess.TimeoutExpired:
                    # Tests that poll for a server that doesn't exist yet can be slow without
                    # being wrong: inconclusive, not a reason to stop the run.
                    notes.append(
                        f"pytest did not finish within {timeout_seconds:.0f}s with no product "
                        "present; red check inconclusive"
                    )
                else:
                    ran = True
                    output = proc.stdout + proc.stderr
                    passed = _PYTEST_PASSED_RE.findall(proc.stdout)
                    if proc.returncode == 0:
                        problems.append(
                            f"all {len(passed) or 'collected'} Python E2E tests pass with no "
                            "product built, so they cannot detect a missing or broken product"
                        )
                    elif proc.returncode == 5:
                        problems.append("pytest found no tests in the E2E files")
                    elif proc.returncode in (3, 4):
                        problems.append(f"pytest could not run the E2E files: {_tail(output)}")
                    elif proc.returncode == 2 and not re.search(
                        r"ModuleNotFoundError|ImportError", output
                    ):
                        problems.append(f"pytest could not collect the E2E files: {_tail(output)}")
                    elif passed:
                        notes.append(
                            "passes with no product (check it is not vacuous): "
                            + ", ".join(passed[:10])
                        )
        if js_files and node:
            commands.append("node --test " + " ".join(f.path for f in js_files))
            try:
                proc = subprocess.run(
                    [node, "--test", *(f.path for f in js_files)],
                    cwd=root, env=env, capture_output=True, text=True,
                    timeout=timeout_seconds, check=False,
                )
            except subprocess.TimeoutExpired:
                notes.append(
                    f"node --test did not finish within {timeout_seconds:.0f}s; red check "
                    "inconclusive"
                )
            else:
                ran = True
                if proc.returncode == 0:
                    problems.append(
                        "all Node E2E tests pass with no product built, so they cannot detect "
                        "a missing or broken product"
                    )
        elif js_files:
            notes.append("node is not installed; Node red check skipped")
    return RedCheckResult(
        ok=not problems,
        skipped=not ran and not problems,
        problems=problems,
        notes=notes,
        command=" && ".join(commands),
    )


def _red_check_feedback(result: RedCheckResult) -> str:
    lines = [
        "PRE-BUILD RED CHECK FAILED for your previous E2E suite. Atlas ran it in an empty folder "
        "(no product built yet). Every suite must compile and must FAIL before the product "
        "exists; tests must exercise the real product's observable behavior.",
        *(f"- {p}" for p in result.problems),
        "Return a corrected suite in the same JSON format.",
    ]
    return "\n".join(lines)


async def _red_checked(suite: E2ETestSuite) -> RedCheckResult:
    result = await asyncio.to_thread(check_e2e_red_baseline, suite)
    status = "skipped" if result.skipped else ("passed" if result.ok else "failed")
    publish(
        "item", "e2e_tests", status, check="red-baseline",
        problems=result.problems[:5], notes=result.notes[:5],
    )
    return result


async def generate_e2e_tests(
    router: ModelRouter,
    spec: ParsedSpec,
    research_report: ResearchReport | None = None,
    plan: Plan | None = None,
    clarifications: ClarificationReport | None = None,
    *,
    raw_spec: str = "",
) -> E2ETestSuite:
    """Generate black-box end-to-end product tests covering the finished product contract."""
    role = "researcher"
    model = ""
    for candidate_role in ("e2e", "researcher", "judge", "parser"):
        try:
            models = router.models_for(candidate_role)
            if models:
                role = candidate_role
                model = models[0]
                break
        except ValueError:
            continue
    if not model:
        raise ValueError("No model configured for e2e/researcher/judge/parser roles")

    parts = [f"PARSED SPECIFICATION:\n{_compact(spec.model_dump(mode='json'))}"]
    if raw_spec.strip():
        parts.append(f"RAW SPECIFICATION:\n{raw_spec.strip()[:12_000]}")

    if clarifications is not None and clarifications.items:
        clar_payload = [
            item.model_dump(mode="json")
            for item in clarifications.items
            if item.answer.strip()
        ]
        if clar_payload:
            parts.append(f"USER CLARIFICATIONS:\n{_compact(clar_payload)}")

    if research_report is not None and research_report.notes:
        scenarios_by_req: dict[str, list[str]] = {}
        findings_by_req: dict[str, list[str]] = {}
        for note in research_report.notes:
            req_scenarios = scenarios_by_req.setdefault(note.requirement_id, [])
            for scen in note.e2e_scenarios:
                cleaned = scen.strip()
                if cleaned and cleaned not in req_scenarios:
                    req_scenarios.append(cleaned)
            if plan is None and note.findings:
                req_findings = findings_by_req.setdefault(note.requirement_id, [])
                for finding in note.findings[:3]:
                    cleaned = finding.strip()
                    if cleaned and cleaned not in req_findings:
                        req_findings.append(cleaned)
        scenarios: list[dict[str, Any]] = []
        for req_id, req_scenarios in scenarios_by_req.items():
            entry: dict[str, Any] = {"requirement_id": req_id}
            if req_scenarios:
                entry["e2e_scenarios"] = req_scenarios
            if plan is None and findings_by_req.get(req_id):
                entry["findings"] = findings_by_req[req_id][:3]
            if len(entry) > 1:
                scenarios.append(entry)
        if scenarios:
            label = (
                "RESEARCH E2E SCENARIOS:"
                if plan is not None
                else "RESEARCH E2E SCENARIOS & FINDINGS:"
            )
            parts.append(f"{label}\n{_compact(scenarios)}")

    if plan is not None:
        decisions_payload = [
            {
                "requirement_id": d.requirement_id,
                "pick": d.pick,
                "rationale": d.rationale[:300],
            }
            for d in plan.decisions
        ]
        plan_payload = {"decisions": decisions_payload, "tasks": plan.tasks}
        parts.append(f"ENGINEERING PLAN DECISIONS & TASKS:\n{_compact(plan_payload)}")
        if plan.global_constraints:
            parts.append(f"GLOBAL CONSTRAINTS:\n{_compact(plan.global_constraints)}")
        if plan.review_focus:
            parts.append(
                "REVIEW FOCUS (edge cases no requirement spells out; cover each one you can test "
                f"offline):\n{_compact(plan.review_focus)}"
            )

    target = role_target_label(router, role, fallback_model=model)
    logger.info(
        "[e2e] Calling role=%s target=%s for %d requirement(s)...",
        role,
        target,
        len(spec.requirements),
    )
    user = "\n\n".join(parts)
    _, suite = await complete_json_model(
        router,
        model=model,
        role=role,
        system=prompt("e2e_tests"),
        user=user,
        schema=E2ETestSuite,
    )
    suite = sanitize_e2e_suite_files(suite)
    if not router.e2e_red_check:
        return suite

    result = await _red_checked(suite)
    if result.ok:
        if result.notes:
            logger.info("[e2e] Red check passed (%s)", "; ".join(result.notes))
        elif not result.skipped:
            logger.info("[e2e] Red check passed: the suite fails with no product, as it must")
        return suite

    logger.warning(
        "[e2e] Red check failed (%s); asking for one corrected suite",
        "; ".join(result.problems),
    )
    _, suite = await complete_json_model(
        router,
        model=model,
        role=role,
        system=prompt("e2e_tests"),
        user=f"{user}\n\n{_red_check_feedback(result)}",
        schema=E2ETestSuite,
    )
    suite = sanitize_e2e_suite_files(suite)
    result = await _red_checked(suite)
    if not result.ok:
        raise E2ERedCheckError(
            "The generated E2E tests failed the pre-build red check twice, so the build was "
            "not started: " + "; ".join(result.problems)
        )
    logger.info("[e2e] Red check passed after one correction")
    return suite
