"""`/plan`'s plan review: a plan-shaped review, its merge, and the coverage check.

Deterministic Markdown/shell check parsing, linting, and test-runner analysis live in
`atlas.tui.plan_check_lint` and are re-exported here for callers.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from atlas.harnesses import (
    AntigravityCLIAdapter,
    ClaudeCodeAdapter,
    HarnessInvocationResult,
)
from atlas.review_lenses import lenses_by_name, lenses_prompt_block
from atlas.schemas import StrictModel

from .drivers import invocation_to_call_dict
from .models import format_supervisor_display
from .plan_check_lint import (
    _CHECK_HEADING_RE as _CHECK_HEADING_RE,
)
from .plan_check_lint import (
    _section_body as _section_body,
)
from .plan_check_lint import (
    check_shell_syntax as check_shell_syntax,
)
from .plan_check_lint import (
    lint_check_command as lint_check_command,
)
from .plan_check_lint import (
    lint_plan_structure as lint_plan_structure,
)
from .plan_check_lint import (
    lint_requirements_tests as lint_requirements_tests,
)
from .plan_check_lint import (
    missing_check_tests as missing_check_tests,
)
from .plan_check_lint import (
    missing_tests_issue as missing_tests_issue,
)
from .plan_check_lint import (
    plan_check_command as plan_check_command,
)
from .supervisors import format_supervisors_label, run_supervisors_structured

Severity = Literal["critical", "high", "medium", "low"]
SEVERITY_ORDER: dict[str, int] = {"critical": 0, "high": 1, "medium": 2, "low": 3}
MAX_REQUIREMENTS_CHARS = 12_000


class PlanFinding(StrictModel):
    severity: Severity
    issue: str = Field(min_length=1)
    fix: str = ""


class OpenDecision(StrictModel):
    decision: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    recommendation: str = ""


class PlanReviewAdvice(StrictModel):
    """One reviewer's structured review of a plan."""

    verdict: Literal["approve", "needs_revision"]
    findings: list[PlanFinding] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    open_decisions: list[OpenDecision] = Field(default_factory=list)
    check_issues: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "medium"


class PlanReviewerReport(StrictModel):
    name: str
    model: str
    harness: str
    advice: PlanReviewAdvice | None = None
    error: str | None = None
    usage: HarnessInvocationResult | None = None


class PlanReviewResult(StrictModel):
    """The merged review, plus who answered and what was used."""

    verdict: Literal["approve", "needs_revision"]
    findings: list[PlanFinding] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    open_decisions: list[OpenDecision] = Field(default_factory=list)
    check_issues: list[str] = Field(default_factory=list)
    reviewers: list[PlanReviewerReport] = Field(default_factory=list)
    lenses: list[str] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    workspace_mutated: list[str] = Field(default_factory=list)

    @property
    def answered(self) -> list[str]:
        return [r.name for r in self.reviewers if r.advice is not None]

    @property
    def failed(self) -> dict[str, str]:
        return {r.name: (r.error or "no answer") for r in self.reviewers if r.advice is None}

    def is_empty(self) -> bool:
        """Nothing to act on: no findings, missing requirements, decisions or check issues."""
        return not (
            self.findings or self.missing_requirements or self.open_decisions
            or self.check_issues
        )

    def gate_items(self) -> list[str]:
        """What the coverage check must find addressed: critical/high findings, missing
        requirements and check issues."""
        items = [
            f"[{f.severity}] {f.issue}" + (f" (fix: {f.fix})" if f.fix else "")
            for f in self.findings
            if f.severity in ("critical", "high")
        ]
        items += [f"[missing requirement] {req}" for req in self.missing_requirements]
        items += [f"[check] {issue}" for issue in self.check_issues]
        return items


class UnaddressedItem(StrictModel):
    item: str = Field(min_length=1)
    severity: Severity = "high"
    missing: str = ""  # what the plan still lacks for this item


class PlanVerification(StrictModel):
    """Review items, requirements, broken invariants and contradictions still open."""

    unaddressed: list[UnaddressedItem] = Field(default_factory=list)
    broken_invariants: list[UnaddressedItem] = Field(default_factory=list)
    contradictions: list[UnaddressedItem] = Field(default_factory=list)

    def all_open_items(self) -> list[UnaddressedItem]:
        """All open items, promoting broken invariants and contradictions to at least high."""
        items = list(self.unaddressed)
        for inv in self.broken_invariants:
            sev: Severity = "critical" if inv.severity == "critical" else "high"
            has_prefix = inv.item.lower().startswith("[broken invariant]")
            prefix = "" if has_prefix else "[broken invariant] "
            items.append(inv.model_copy(update={"item": f"{prefix}{inv.item}", "severity": sev}))
        for con in self.contradictions:
            sev = "critical" if con.severity == "critical" else "high"
            prefix = "" if con.item.lower().startswith("[contradiction]") else "[contradiction] "
            items.append(con.model_copy(update={"item": f"{prefix}{con.item}", "severity": sev}))
        return items


@dataclass
class VerificationRun:
    """The coverage check's answer (None if the checker didn't answer), its notices, the
    files it changed during its read-only call, and its usage for the ledger."""

    verification: PlanVerification | None = None
    notices: list[str] = field(default_factory=list)
    mutated: list[str] = field(default_factory=list)
    usage: HarnessInvocationResult | None = None


_PLAN_REVIEWER_SYSTEM = """\
You are a senior read-only reviewer of an implementation plan, before anything is built.
Read the plan file from the workspace; do not modify, create or delete any file.
Judge the plan against the requirements:
1. Coverage: every requirement and constraint needs a step that meets it and a test that
   proves it. List each one the plan drops, or only restates without a mechanism, under
   missing_requirements, in the requirement's own words.
2. Correctness: are the core rules right? Check the semantics, the invariants, and edge
   cases such as late, duplicate, corrected or reversed data, partial failure and re-runs.
   A wrong core rule is critical.
3. The ## Check command: it must run from a clean folder, exit, and need no cloud
   credentials or real environments (no apply or deploy). It must also assert what it means:
   a bare `grep … &&` passes only when it finds a match. Put problems in check_issues.
4. Decisions the plan leaves open that block building go in open_decisions, with options and
   a recommendation.
Each finding has a severity and a concrete fix. critical: the result would be wrong or
unsafe. high: a requirement is unmet, or failure is likely. medium: a gap that should be
closed. low: polish. Keep critical and high for absent or broken primary mechanisms, not for
hardening a sound one. Use the review lenses' checklists where they apply, and do not repeat
what the plan already states. verdict is "approve" only when there is no critical or high
finding and no missing requirement.
Respond ONLY with JSON matching the requested schema (verdict, findings, missing_requirements,
open_decisions, check_issues, confidence).
"""

_VERIFIER_SYSTEM = """\
You check whether a revised implementation plan addresses specific review items, covers its
requirements, and is internally sound. Read the plan file from the workspace; do not modify,
create or delete any file.
1. Frozen checklist (`unaddressed`): check ONLY the provided `items_to_check` and explicit
   requirements in the requirements text — do not invent new medium/low polish items. An item
   counts as addressed when the plan has something concrete for it: a step, a test, a
   requirement row with its step, a design point, or an explicit open decision with options.
   It also counts when the plan rejects the item with a reason under "Risks and open questions"
   that the requirements support (reviewers can be wrong). A vague restatement does not count.
2. Adversarial invariant audit (`broken_invariants`): inspect every formula, inequality
   (`<=`, `>=`, `<`, `>`), timestamp boundary, state transition, join cardinality and negative
   test in the plan. Try to construct a concrete counterexample (e.g. zero duplicates, late
   event arriving weeks after decision, missing/empty directory). Put any rule broken by a
   counterexample in `broken_invariants` with severity `critical` (wrong result or leakage) or
   `high`, and state the counterexample in `missing`.
3. Cross-section contradictions (`contradictions`): flag any two sections of the plan that
   state conflicting rules (e.g. Design says no PII reaches Bronze while Steps mask PII in
   Silver, or two sections assign different owners/layers to the same step), with severity
   `high` or `critical`.
Return empty lists when everything is addressed and sound.
Respond ONLY with JSON matching the requested schema.
"""


def _norm(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")


def merge_plan_reviews(
    reports: list[PlanReviewerReport],
    *,
    lenses: list[str] | None = None,
    notices: list[str] | None = None,
    mutated: list[str] | None = None,
) -> PlanReviewResult:
    """Merge reviews without a model call: findings deduplicated (the highest severity wins)
    and ordered by severity; the other lists unioned. The verdict is needs_revision if a
    reviewer says so, or if anything critical/high or a missing requirement was found."""
    findings: dict[str, PlanFinding] = {}
    missing: dict[str, str] = {}
    checks: dict[str, str] = {}
    decisions: dict[str, OpenDecision] = {}
    verdicts: list[str] = []
    for rep in reports:
        adv = rep.advice
        if adv is None:
            continue
        verdicts.append(adv.verdict)
        for finding in adv.findings:
            key = _norm(finding.issue)
            current = findings.get(key)
            if current is None:
                findings[key] = finding
            elif SEVERITY_ORDER[finding.severity] < SEVERITY_ORDER[current.severity]:
                findings[key] = current.model_copy(update={"severity": finding.severity})
        for req in adv.missing_requirements:
            missing.setdefault(_norm(req), req)
        for issue in adv.check_issues:
            checks.setdefault(_norm(issue), issue)
        for decision in adv.open_decisions:
            decisions.setdefault(_norm(decision.decision), decision)
    ordered = sorted(findings.values(), key=lambda f: SEVERITY_ORDER[f.severity])
    serious = any(f.severity in ("critical", "high") for f in ordered) or bool(missing)
    verdict: Literal["approve", "needs_revision"] = (
        "needs_revision" if serious or "needs_revision" in verdicts else "approve"
    )
    return PlanReviewResult(
        verdict=verdict,
        findings=ordered,
        missing_requirements=list(missing.values()),
        open_decisions=list(decisions.values()),
        check_issues=list(checks.values()),
        reviewers=list(reports),
        lenses=list(lenses or []),
        notices=list(notices or []),
        workspace_mutated=list(mutated or []),
    )


def format_plan_review(
    result: PlanReviewResult, *, extra_check_issues: Sequence[str] = ()
) -> str:
    """The whole review as Markdown, never clipped: the reviser and review.md get all of it."""
    label = format_supervisors_label(result.answered)
    verdict = "approve" if result.verdict == "approve" else "needs revision"
    lines = [f"PLAN REVIEW (from {label}): {verdict}"]
    for name, error in result.failed.items():
        lines.append(f"_{format_supervisor_display(name)} did not answer: {error}_")
    if result.lenses:
        lines.append(f"Review lenses: {', '.join(result.lenses)}")
    if result.findings:
        lines.append("")
        lines.append("Findings (most severe first):")
        for idx, finding in enumerate(result.findings, 1):
            fix = f" Fix: {finding.fix}" if finding.fix else ""
            lines.append(f"{idx}. [{finding.severity}] {finding.issue}{fix}")
    if result.missing_requirements:
        lines.append("")
        lines.append("Requirements the plan misses or only restates:")
        lines.extend(f"- {req}" for req in result.missing_requirements)
    checks = [*result.check_issues, *extra_check_issues]
    if checks:
        lines.append("")
        lines.append("Problems with the ## Check command:")
        lines.extend(f"- {issue}" for issue in checks)
    if result.open_decisions:
        lines.append("")
        lines.append("Open decisions (options, recommendation):")
        for decision in result.open_decisions:
            options = "; ".join(decision.options) or "no options given"
            rec = f" Recommended: {decision.recommendation}." if decision.recommendation else ""
            lines.append(f"- {decision.decision} ({options}).{rec}")
    return "\n".join(lines)


def format_plan_review_reports(result: PlanReviewResult) -> str:
    """Each reviewer's own report (errors included), for review.md."""
    chunks: list[str] = []
    for rep in result.reviewers:
        if rep.advice is None:
            chunks.append(f"### {rep.name} ({rep.harness}) — ERROR\n{rep.error or 'no answer'}")
            continue
        adv = rep.advice
        single = merge_plan_reviews([rep])
        body = "\n".join(format_plan_review(single).splitlines()[1:]).strip()
        chunks.append(
            f"### {rep.name} ({rep.harness}/{rep.model}, verdict={adv.verdict}, "
            f"confidence={adv.confidence})\n{body or '(no findings)'}"
        )
    return "\n\n".join(chunks)


def plan_review_calls(
    result: PlanReviewResult | None,
    prices: dict[str, Any],
    *,
    extra: Sequence[HarnessInvocationResult] = (),
) -> list[dict[str, Any]]:
    """Ledger entries for the review calls (and any verification calls in `extra`)."""
    usages = [r.usage for r in (result.reviewers if result else []) if r.usage is not None]
    return [invocation_to_call_dict("chat_supervisor", u, prices) for u in [*usages, *extra]]


async def review_plan_parallel(
    *,
    question: str,
    workspace: Path,
    context_summary: str,
    relevant_files: list[str],
    supervisors: list[str],
    lenses: list[str] | None = None,
    timeout_seconds: float = 240.0,
    claude_adapter: ClaudeCodeAdapter | None = None,
    agy_adapter: AntigravityCLIAdapter | None = None,
    fallbacks: dict[str, list[str]] | None = None,
) -> PlanReviewResult | None:
    """The supervisors review the plan file in parallel (read-only); None if none answered."""
    lens_names = list(lenses or [])
    brief: dict[str, Any] = {
        "task": question,
        "plan_file": relevant_files[0] if relevant_files else "PLAN.md",
        "workspace": str(workspace.resolve()),
        "context": context_summary,
    }
    if lens_names:
        brief["review_lenses"] = lenses_prompt_block(lenses_by_name(lens_names))
    run = await run_supervisors_structured(
        supervisors=supervisors,
        system=_PLAN_REVIEWER_SYSTEM,
        user_prompt=json.dumps(brief, indent=2),
        output_model=PlanReviewAdvice,
        workspace=workspace,
        timeout_seconds=timeout_seconds,
        claude_adapter=claude_adapter,
        agy_adapter=agy_adapter,
        fallbacks=fallbacks,
    )
    reports = [
        PlanReviewerReport(
            name=r.name, model=r.model, harness=r.harness, advice=r.data, error=r.error,
            usage=r.usage,
        )
        for r in run.replies
    ]
    if not any(r.advice is not None for r in reports):
        return None
    return merge_plan_reviews(
        reports, lenses=lens_names, notices=run.notices, mutated=run.mutated
    )


async def verify_plan_revision(
    *,
    plan_file: str,
    workspace: Path,
    requirements: str,
    items: list[str],
    supervisor: str,
    timeout_seconds: float = 180.0,
    claude_adapter: ClaudeCodeAdapter | None = None,
    agy_adapter: AntigravityCLIAdapter | None = None,
    fallbacks: dict[str, list[str]] | None = None,
) -> VerificationRun:
    """One supervisor checks the revised plan file against `items` and the requirements."""
    brief = {
        "plan_file": plan_file,
        "requirements": requirements[:MAX_REQUIREMENTS_CHARS],
        "items_to_check": items,
    }
    run = await run_supervisors_structured(
        supervisors=[supervisor],
        system=_VERIFIER_SYSTEM,
        user_prompt=json.dumps(brief, indent=2),
        output_model=PlanVerification,
        workspace=workspace,
        timeout_seconds=timeout_seconds,
        claude_adapter=claude_adapter,
        agy_adapter=agy_adapter,
        max_budget_usd=0.50,
        fallbacks=fallbacks,
    )
    outcome = VerificationRun(notices=list(run.notices), mutated=list(run.mutated))
    for reply in run.replies:
        if reply.data is not None:
            outcome.verification = reply.data
            outcome.usage = reply.usage
            break
    return outcome
