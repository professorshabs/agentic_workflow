"""Deterministic offline scorer and suite summary for generated implementation plans.

Evaluates any `PLAN.md` (from Atlas or Lungisi) against the structural, test-closure,
check-hygiene, decision-hygiene and conciseness gates defined in
`docs/PLAN_CONSISTENCY_DESIGN.md`. Zero LLM calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from atlas.review_lenses import LARGE_REQUIREMENTS_WORDS
from atlas.tui.plan_review import (
    check_shell_syntax,
    lint_check_command,
    lint_plan_structure,
    lint_requirements_tests,
    missing_check_tests,
    missing_tests_issue,
    plan_check_command,
)

_REQUIRED_HEADINGS = (
    ("goal", re.compile(r"^#{1,3}\s*goal\b", re.IGNORECASE | re.MULTILINE)),
    ("requirements", re.compile(r"^#{1,3}\s*requirements\b", re.IGNORECASE | re.MULTILINE)),
    ("approach", re.compile(r"^#{1,3}\s*approach\b", re.IGNORECASE | re.MULTILINE)),
    ("files", re.compile(r"^#{1,3}\s*files?\b", re.IGNORECASE | re.MULTILINE)),
    ("steps", re.compile(r"^#{1,3}\s*steps\b", re.IGNORECASE | re.MULTILINE)),
    ("check", re.compile(r"^#{1,3}\s*check\b", re.IGNORECASE | re.MULTILINE)),
    ("risks", re.compile(r"^#{1,3}\s*risks?\b", re.IGNORECASE | re.MULTILINE)),
)
_DESIGN_HEADING_RE = re.compile(r"^#{1,3}\s*design\b", re.IGNORECASE | re.MULTILINE)
_APPROACH_SECTION_RE = re.compile(
    r"^#{1,3}\s*approach\b[^\n]*\n(.*?)(?=^#{1,3}\s|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_REVIEW_STATUS_SECTION_RE = re.compile(
    r"^#{1,3}\s*review\s+status\b[^\n]*\n(.*?)(?=^#{1,3}\s|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_OPTION_MENTION_RE = re.compile(r"\boption\s*[1-9a-c]\b|\brejected\b|\balternative\b", re.I)
_UNRESOLVED_SERIOUS_RE = re.compile(r"\[\s*(?:critical|high)\s*\]", re.IGNORECASE)


@dataclass(frozen=True)
class EvalSpec:
    """One golden specification in the multi-domain plan evaluation suite."""

    id: str
    title: str
    text: str
    kind: str = "general"
    max_lines: int | None = None

    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass
class OfflineScore:
    """Deterministic offline score (0–100) and diagnostic findings for one plan."""

    spec_id: str
    score: float
    blocking_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    line_count: int = 0

    @property
    def passed(self) -> bool:
        return self.score >= 85.0 and not self.blocking_errors


@dataclass(frozen=True)
class SuiteSummary:
    """Aggregate pass/fail metrics across a suite of scored plans."""

    count: int
    mean: float
    minimum: float
    pass_rate_85: float
    total_blocking_errors: int
    passed_gate: bool


def _parse_spec_file(path: Path) -> EvalSpec:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    meta: dict[str, object] = {}
    body = raw.strip()
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                parsed = yaml.safe_load("\n".join(lines[1:idx])) or {}
                if isinstance(parsed, dict):
                    meta = parsed
                body = "\n".join(lines[idx + 1 :]).strip()
                break
    raw_max = meta.get("max_lines")
    max_lines = int(raw_max) if isinstance(raw_max, int) and not isinstance(raw_max, bool) else None
    return EvalSpec(
        id=str(meta.get("id") or path.stem),
        title=str(meta.get("title") or path.stem),
        text=body,
        kind=str(meta.get("kind") or "general"),
        max_lines=max_lines,
    )


def load_specs(specs_dir: Path) -> list[EvalSpec]:
    """Load all `.md` golden specifications from `specs_dir` in sorted order."""
    return [_parse_spec_file(p) for p in sorted(specs_dir.glob("*.md"))]


def score_plan_offline(plan_text: str, spec: EvalSpec | None = None) -> OfflineScore:
    """Score `plan_text` deterministically (0–100) using Atlas's Phase 3 plan gates."""
    spec_id = spec.id if spec is not None else "ad-hoc"
    lines = plan_text.splitlines()
    blocking: list[str] = []
    warnings: list[str] = []
    deductions = 0.0

    # 1. Required headings
    for name, pattern in _REQUIRED_HEADINGS:
        if pattern.search(plan_text) is None:
            blocking.append(f"Missing required heading: `## {name.title()}`.")
            deductions += 8.0
    if spec is not None and spec.word_count >= LARGE_REQUIREMENTS_WORDS:
        if _DESIGN_HEADING_RE.search(plan_text) is None:
            blocking.append("Missing `## Design` heading for a large (>=150-word) specification.")
            deductions += 8.0

    # 2. ## Check presence, syntax and offline hygiene
    check_cmd = plan_check_command(plan_text)
    if not check_cmd:
        blocking.append("Missing executable command under `## Check`.")
        deductions += 15.0
    else:
        syntax_err = check_shell_syntax(check_cmd)
        if syntax_err:
            blocking.append(syntax_err)
            deductions += 15.0
        for issue in lint_check_command(check_cmd):
            blocking.append(issue)
            deductions += 10.0

    # 3. Test-graph closure across ## Requirements and ## Files
    missing_tests = missing_check_tests(plan_text)
    if missing_tests:
        blocking.append(missing_tests_issue(missing_tests))
        deductions += 12.0

    # 4. Offline hygiene inside ## Requirements Test column
    for req_issue in lint_requirements_tests(plan_text):
        warnings.append(req_issue)
        deductions += 5.0

    # 5. Structural hygiene (duplicates, phase order, stale dates, open decisions)
    for struct_issue in lint_plan_structure(plan_text):
        blocking.append(struct_issue)
        deductions += 10.0

    # 6. Approach trade-off hygiene (at least 2 options/alternatives)
    approach_match = _APPROACH_SECTION_RE.search(plan_text)
    if approach_match is not None:
        mentions = _OPTION_MENTION_RE.findall(approach_match.group(1))
        if len(mentions) < 2:
            warnings.append(
                "`## Approach` should compare at least 2 options (chosen + rejected alternative)."
            )
            deductions += 5.0

    # 7. Unresolved critical/high items in ## Review status
    status_match = _REVIEW_STATUS_SECTION_RE.search(plan_text)
    if status_match is not None and _UNRESOLVED_SERIOUS_RE.search(status_match.group(1)):
        blocking.append("`## Review status` still has unresolved critical or high items.")
        deductions += 15.0

    # 8. Conciseness cap for small specs
    if spec is not None and spec.max_lines is not None and len(lines) > spec.max_lines:
        warnings.append(
            f"Plan is {len(lines)} lines, exceeding concise cap of {spec.max_lines} lines for "
            f"`{spec.id}`."
        )
        deductions += 10.0

    score = max(0.0, round(100.0 - deductions, 1))
    return OfflineScore(
        spec_id=spec_id,
        score=score,
        blocking_errors=blocking,
        warnings=warnings,
        line_count=len(lines),
    )


def summarize_suite(scores: list[OfflineScore]) -> SuiteSummary:
    """Compute suite-level mean, floor and gate pass status (Mean >= 85, Min >= 80, 0 errors)."""
    if not scores:
        return SuiteSummary(0, 0.0, 0.0, 0.0, 0, False)
    vals = [s.score for s in scores]
    mean = round(sum(vals) / len(vals), 1)
    minimum = min(vals)
    pass_rate = round(100.0 * sum(1 for s in scores if s.passed) / len(scores), 1)
    total_blocking = sum(len(s.blocking_errors) for s in scores)
    passed_gate = mean >= 85.0 and minimum >= 80.0 and total_blocking == 0
    return SuiteSummary(
        count=len(scores),
        mean=mean,
        minimum=minimum,
        pass_rate_85=pass_rate,
        total_blocking_errors=total_blocking,
        passed_gate=passed_gate,
    )
