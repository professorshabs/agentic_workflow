"""Fix-loop discipline: product history, fingerprints, stuck detection (plan §3.5–3.6)."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from atlas.harnesses.base import find_git_changes_outside_app, snapshot_git_status
from atlas.pipeline.fixloop import (
    ATLAS_PRODUCT_MARKER,
    FailureTracker,
    ProductRepo,
    classify_failure,
    failure_fingerprint,
)
from atlas.schemas import CheckResult, VerificationRound

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _check(name: str, stderr: str = "", passed: bool = False) -> CheckResult:
    return CheckResult(
        name=name, command=name, passed=passed, exit_code=0 if passed else 1, stderr=stderr
    )


def _round(n: int, *checks: CheckResult) -> VerificationRound:
    return VerificationRound(
        round_number=n, passed=all(c.passed for c in checks), stack_detected="python",
        checks=list(checks),
    )


# --- product repository -----------------------------------------------------------------


def test_product_repo_commits_and_reverts_a_bad_round(tmp_path):
    app = tmp_path / "app" / "demo"
    app.mkdir(parents=True)
    (app / "main.py").write_text("x = 1\n")
    (app / "PLAN.md").write_text("atlas plan, not product\n")
    (app / "node_modules" / "pkg").mkdir(parents=True)
    (app / "node_modules" / "pkg" / "index.js").write_text("//\n")

    repo = ProductRepo.open_or_init(app)
    assert repo is not None
    assert (app / ".git" / ATLAS_PRODUCT_MARKER).is_file()
    base = repo.commit("build: initial product")
    assert base

    tracked = subprocess.run(
        ["git", "-C", str(app), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.split()
    assert tracked == ["main.py"]  # Atlas's own files and dependencies stay out

    (app / "main.py").write_text("x = 2\n")
    (app / "extra.py").write_text("y = 1\n")
    bad = repo.commit("fix round 1: made it worse")
    assert bad and bad != base
    assert "main.py" in repo.diff_stat(base, bad)

    assert repo.reset_to(base)
    assert (app / "main.py").read_text() == "x = 1\n"
    assert not (app / "extra.py").exists()
    assert repo.head() == base


def test_atlas_never_commits_into_a_repository_it_did_not_create(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert ProductRepo.open_or_init(tmp_path) is None


def test_open_existing_atlas_repo_is_reused(tmp_path):
    first = ProductRepo.open_or_init(tmp_path)
    assert first is not None
    first.commit("one")
    again = ProductRepo.open_or_init(tmp_path)
    assert again is not None and again.head() == first.head()


def test_escape_guard_still_watches_the_outer_repo_with_a_product_repo_inside(tmp_path):
    outer = tmp_path / "atlas"
    app = outer / "app" / "demo"
    app.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(outer)], check=True)
    (outer / "README.md").write_text("hi\n")
    assert ProductRepo.open_or_init(app) is not None

    before = snapshot_git_status(app)
    assert before is not None and before[0] == outer.resolve()
    (outer / "escaped.txt").write_text("written outside the product\n")
    assert find_git_changes_outside_app(app, before) == ["escaped.txt"]


# --- fingerprints and classification ----------------------------------------------------


def test_fingerprint_ignores_line_numbers_temp_paths_and_timings():
    a = _check("python-ruff", "tests/test_e2e_product.py:12:5: UP031 Use format specifiers\n")
    b = _check("python-ruff", "tests/test_e2e_product.py:40:9: UP031 Use format specifiers\n")
    c = _check(
        "python-pytest",
        "FAILED tests/test_app.py::test_r001 - AssertionError: /tmp/pytest-of-x/p0 in 0.42s\n",
    )
    d = _check(
        "python-pytest",
        "FAILED tests/test_app.py::test_r001 - AssertionError: /tmp/pytest-of-y/p7 in 1.10s\n",
    )
    assert failure_fingerprint(a) == failure_fingerprint(b)
    assert failure_fingerprint(c) == failure_fingerprint(d)
    assert failure_fingerprint(a) != failure_fingerprint(c)


@pytest.mark.parametrize(
    ("check", "kind"),
    [
        (_check("python-ruff", "tests/test_e2e_product.py:3:1: UP031 Use format"), "protected"),
        (_check("e2e-product-tests", "tests/test_e2e_product.py: unconditional skip"),
         "protected"),
        (_check("node-test", "sh: 1: node: command not found"), "environment"),
        (_check("python-pytest", "ModuleNotFoundError: No module named 'pytest'"), "environment"),
        (_check("python-pytest", "tests/test_e2e_product.py::test_r001 AssertionError"), "code"),
        (_check("python-pytest", "AssertionError: expected 3, got 2"), "code"),
    ],
)
def test_classify_failure(check, kind):
    assert classify_failure(check, ["tests/test_e2e_product.py"]) == kind


# --- stuck detection --------------------------------------------------------------------


def test_same_failure_in_two_rounds_is_stuck_and_new_ones_are_not():
    lint = _check("python-ruff", "tests/test_e2e_product.py:12:5: UP031 Use format specifiers")
    bug = _check("python-pytest", "AssertionError: expected 3, got 2")
    other = _check("python-pytest", "AssertionError: expected 'Ada', got ''")
    tracker = FailureTracker(protected_files=["tests/test_e2e_product.py"])

    tracker.record(_round(1, lint, bug))
    assert tracker.stuck() == []

    tracker.record(_round(2, lint, other))
    stuck = tracker.stuck()
    assert [s.check_name for s in stuck] == ["python-ruff"]
    assert stuck[0].kind == "protected" and stuck[0].rounds_seen == 2
    assert not tracker.all_failing_stuck()

    tracker.record(_round(3, lint))
    assert tracker.all_failing_stuck()
    assert tracker.all_stuck_unfixable()


def test_supervisor_review_and_passing_checks_are_not_fingerprinted():
    tracker = FailureTracker()
    tracker.record(_round(1, _check("pytest", passed=True), _check("supervisor-review", "x")))
    assert tracker.current() == []
    assert not tracker.all_failing_stuck()


def test_open_failures_report_lists_what_was_tried_and_asks_about_design():
    bug = _check("python-pytest", "AssertionError: expected 3, got 2")
    tracker = FailureTracker()
    for n in (1, 2, 3, 4):
        tracker.record(_round(n, bug))
    report = tracker.open_failures(
        ["Round 1: off-by-one in sum", "Round 2: wrong parser", "Round 3: rounding"]
    )
    (entry,) = report
    assert entry["check"] == "python-pytest" and entry["kind"] == "code"
    assert entry["rounds_seen"] == 4
    assert entry["tried"] == [
        "Round 1: off-by-one in sum", "Round 2: wrong parser", "Round 3: rounding"
    ]
    assert entry["architecture_question"] is True
