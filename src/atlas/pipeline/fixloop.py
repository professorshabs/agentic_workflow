"""Fix-loop discipline: product git history, failure fingerprints and the breaker.

Adapted from superpowers' fix loop and systematic-debugging (plan §3.5–3.6):

- Every product folder gets its own git history (only when Atlas created it), with a commit
  after the build and after every fix round, so a round that makes things worse is reverted
  and reviewers can be handed a diff.
- Every failing check gets a fingerprint. A failure that survives a fix round is "stuck":
  the next round goes one model tier up, and if it is still there (or it can't be fixed by
  editing product code at all) the loop stops and reports instead of burning rounds.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from atlas.schemas import CheckResult, VerificationRound

logger = logging.getLogger("atlas.pipeline.fixloop")

ATLAS_PRODUCT_MARKER = "atlas-product-repo"
# Kept out of product history: Atlas's own working files, dependencies and caches.
_EXCLUDES = (
    ".agents/",
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "dist/",
    "build/",
    ".gitkeep",
    "PLAN.md",
    "BUILD_BRIEF.md",
)
_GIT_CONFIG = (
    "-c", "user.name=Atlas",
    "-c", "user.email=atlas@localhost",
    "-c", "commit.gpgsign=false",
    "-c", "core.hooksPath=/dev/null",  # never run the user's global git hooks on products
    "-c", "init.defaultBranch=main",
)

FailureKind = Literal["protected", "environment", "code"]


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


class ProductRepo:
    """The git history of one product folder, owned by Atlas."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def open_or_init(cls, app_dir: Path) -> ProductRepo | None:
        """Open Atlas's repository in `app_dir`, creating it if the folder has none.

        Returns None (history off) when git is missing or the folder already holds a
        repository Atlas didn't create: Atlas never commits into someone else's repo.
        """
        if shutil.which("git") is None or not app_dir.is_dir():
            return None
        root = app_dir.resolve()
        git_dir = root / ".git"
        if git_dir.exists():
            if (git_dir / ATLAS_PRODUCT_MARKER).is_file():
                return cls(root)
            logger.info(
                "[history] %s has its own git repository; Atlas won't commit to it", root
            )
            return None
        repo = cls(root)
        if repo._git("init", "-q").returncode != 0:
            return None
        (git_dir / ATLAS_PRODUCT_MARKER).write_text(
            "This repository was created by Atlas to record the product's build history.\n",
            encoding="utf-8",
        )
        info = git_dir / "info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "exclude").write_text("\n".join(_EXCLUDES) + "\n", encoding="utf-8")
        return repo

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *_GIT_CONFIG, "-C", str(self.root), *args],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=_git_env(),
        )

    def head(self) -> str | None:
        proc = self._git("rev-parse", "HEAD")
        return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None

    def commit(self, message: str) -> str | None:
        """Commit everything in the product folder (an empty commit if nothing changed)."""
        if self._git("add", "-A").returncode != 0:
            return None
        proc = self._git("commit", "-q", "--allow-empty", "--no-verify", "-m", message)
        if proc.returncode != 0:
            logger.warning("[history] commit failed: %s", proc.stderr.strip()[:300])
            return None
        return self.head()

    def reset_to(self, sha: str) -> bool:
        """Put the product folder back exactly as it was at `sha` (ignored files untouched)."""
        if self._git("reset", "-q", "--hard", sha).returncode != 0:
            return False
        return self._git("clean", "-q", "-fd").returncode == 0

    def diff_stat(self, base: str, head: str) -> str:
        proc = self._git("diff", "--stat", f"{base}..{head}")
        return proc.stdout.strip() if proc.returncode == 0 else ""

    def diff(self, base: str, head: str, *, max_chars: int = 60_000) -> str:
        proc = self._git("diff", "-U5", f"{base}..{head}")
        text = proc.stdout if proc.returncode == 0 else ""
        if len(text) > max_chars:
            text = text[:max_chars] + "\n... [diff cut short]\n"
        return text


# --- fingerprints ---------------------------------------------------------------------------

_ERROR_LINE_RE = re.compile(
    r"Error|error|FAILED|AssertionError|Traceback|not found|No module named|"
    r"\b[A-Z]{1,4}\d{3,4}\b|^E\s{2,}",
)
_TEMP_PATH_RE = re.compile(r"(?:/private)?/(?:tmp|var/folders)/[^\s:'\"),]*")


def _normalize(line: str) -> str:
    line = _TEMP_PATH_RE.sub("<tmp>", line)
    line = re.sub(r"0x[0-9a-fA-F]+", "<addr>", line)
    line = re.sub(r"\b\d+(?:\.\d+)?\s*(?:ms|s)\b", "<time>", line)
    line = re.sub(r"\d+", "#", line)
    return " ".join(line.split())


def failure_fingerprint(check: CheckResult) -> str:
    """Stable identity of a failure: the check plus its first error line, normalized."""
    lines = [ln for ln in f"{check.stderr}\n{check.stdout}".splitlines() if ln.strip()]
    first = next((ln for ln in lines if _ERROR_LINE_RE.search(ln)), lines[0] if lines else "")
    return f"{check.name}: {_normalize(first)}"[:240]


_LINT_LIKE_RE = re.compile(r"ruff|lint|compile|typecheck|e2e-product-tests", re.IGNORECASE)
_ENV_RE = re.compile(
    r"command not found|No module named '(?:pytest|ruff|pip|setuptools)'|ENOTFOUND|"
    r"getaddrinfo|Could not resolve host|Network is unreachable|Temporary failure in name "
    r"resolution|timed out after|Permission denied",
)


def classify_failure(check: CheckResult, protected_files: Sequence[str] = ()) -> FailureKind:
    """Whether editing product code can fix this failure.

    `protected`: a lint/compile/integrity problem inside an authoritative E2E file, which the
    fixer may not edit. `environment`: a missing tool, network or permission. `code`: the rest.
    """
    text = f"{check.stderr}\n{check.stdout}"
    if _LINT_LIKE_RE.search(check.name) and any(p and p in text for p in protected_files):
        return "protected"
    if _ENV_RE.search(text):
        return "environment"
    return "code"


@dataclass
class StuckFailure:
    fingerprint: str
    check_name: str
    kind: FailureKind
    rounds_seen: int


class FailureTracker:
    """Counts, per fingerprint, the consecutive verification rounds it has failed in."""

    def __init__(self, protected_files: Sequence[str] = (), *, stuck_after: int = 2) -> None:
        self.protected_files = list(protected_files)
        self.stuck_after = stuck_after
        self._streak: dict[str, int] = {}
        self._checks: dict[str, CheckResult] = {}

    def record(self, verification_round: VerificationRound) -> None:
        current = {
            failure_fingerprint(c): c
            for c in verification_round.checks
            if not c.passed and c.name != "supervisor-review"
        }
        self._streak = {fp: self._streak.get(fp, 0) + 1 for fp in current}
        self._checks = current

    def current(self) -> list[str]:
        return list(self._checks)

    def stuck(self) -> list[StuckFailure]:
        return [
            StuckFailure(
                fingerprint=fp,
                check_name=check.name,
                kind=classify_failure(check, self.protected_files),
                rounds_seen=self._streak[fp],
            )
            for fp, check in self._checks.items()
            if self._streak[fp] >= self.stuck_after
        ]

    def all_failing_stuck(self) -> bool:
        return bool(self._checks) and len(self.stuck()) == len(self._checks)

    def all_stuck_unfixable(self) -> bool:
        stuck = self.stuck()
        return bool(stuck) and all(s.kind != "code" for s in stuck)

    def open_failures(self, tried: Sequence[str]) -> list[dict[str, object]]:
        """Report rows for failures still open when the loop ends (for manifest and report)."""
        rows: list[dict[str, object]] = []
        distinct_attempts = len({t.strip().lower() for t in tried if t.strip()})
        for fp, check in self._checks.items():
            kind = classify_failure(check, self.protected_files)
            rows.append(
                {
                    "check": check.name,
                    "fingerprint": fp,
                    "kind": kind,
                    "rounds_seen": self._streak.get(fp, 0),
                    "tried": list(tried),
                    "architecture_question": kind == "code" and distinct_attempts >= 3,
                }
            )
        return rows
