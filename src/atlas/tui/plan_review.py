"""`/plan`'s plan review: a plan-shaped review, its merge, the coverage check and a check lint.

See docs/PLAN_REVIEW_UPGRADE_DESIGN.md. The supervisors review PLAN.md read-only against the
requirements (with the selected review lenses' checklists) and return findings by severity,
missing requirements, open decisions and check issues. The reports are merged without a model
call. After the review-driven revision, one supervisor checks the revised plan
(`verify_plan_revision`); `lint_check_command` reviews the plan's `## Check` without a model.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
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
    """One supervisor checks the revised plan file against `items` and the requirements.
    `verification` is None when it could not answer (the caller keeps the plan as it is);
    `notices` and `mutated` report a failure or files changed during the read-only call."""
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


# -- the plan's ## Check, without a model -------------------------------------------------------

_HEADING_LINE_RE = re.compile(r"^#{1,3}\s")
_CHECK_HEADING_RE = re.compile(r"^#{1,3}\s*check\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _fence_after(line: str, fence: str | None) -> str | None:
    """The open code fence after `line` (None outside one): a ``` or ~~~ line opens a fence,
    and only a line starting with the same marker closes it."""
    match = _FENCE_RE.match(line)
    if match is None:
        return fence
    marker = match.group(1)
    if fence is None:
        return marker
    closes = (
        marker[0] == fence[0] and len(marker) >= len(fence)
        and not line.strip()[len(marker):].strip()  # a closing fence has no info string
    )
    return None if closes else fence


def _section_body(plan_text: str, heading_re: re.Pattern[str]) -> str | None:
    """Body lines under the first heading matching `heading_re` outside fenced code, up to
    the next heading outside a fence (a `# comment` line inside a fence is not a heading)."""
    lines = plan_text.splitlines()
    start: int | None = None
    fence: str | None = None
    for idx, line in enumerate(lines):
        was_open = fence is not None
        fence = _fence_after(line, fence)
        if not was_open and fence is None and heading_re.match(line):
            start = idx
            break
    if start is None:
        return None
    body: list[str] = []
    fence = None
    for line in lines[start + 1 :]:
        was_open = fence is not None
        fence = _fence_after(line, fence)
        if not was_open and fence is None and _HEADING_LINE_RE.match(line):
            break
        body.append(line)
    return "\n".join(body)


def _check_section(plan_text: str) -> str | None:
    """The text under the plan's `## Check` heading (see `_section_body`)."""
    body = _section_body(plan_text, _CHECK_HEADING_RE)
    return None if body is None else body + "\n"


def plan_check_command(plan_text: str) -> str | None:
    """The shell command under the plan's `## Check` heading: a code block's lines joined
    with `&&` (``` or ~~~ fences), else the first inline code span, else the first line
    ("$ " dropped)."""
    body = _check_section(plan_text)
    if body is None:
        return None
    fence = re.search(r"(`{3,}|~{3,})[^\n]*\n(.*?)\1", body, re.DOTALL)
    if fence is not None:
        return _join_shell_lines(fence.group(2)) or None
    inline = re.search(r"`([^`\n]+)`", body)
    if inline is not None:
        return inline.group(1).strip() or None
    for line in body.splitlines():
        cleaned = line.strip().removeprefix("$ ").strip()
        if cleaned:
            return cleaned
    return None


def _strip_shell_comment(line: str) -> str:
    """`line` without a trailing `# comment` (a `#` inside quotes or a word is kept)."""
    quote = ""
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
        elif ch == "\\" and quote != "'":
            escaped = True
        elif quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line


_CONTINUES_RE = re.compile(r"(?:&&|\|\||\|)$")


def _join_shell_lines(block: str) -> str:
    """A fenced block's commands as one `&&` chain: comments and `$ ` prompts dropped, `\\`
    continuations joined (a `\\` inside a comment continues nothing, as in bash), a line
    ending in `&&`, `||` or `|` continued on the next, and a trailing `;` made an `&&`."""
    out = ""
    pending = ""  # a line continued with `\\`
    for raw in block.splitlines():
        line = _strip_shell_comment(raw.strip().removeprefix("$ ").strip()).strip()
        if line.endswith("\\") and not line.endswith("\\\\"):
            pending = f"{pending} {line[:-1].strip()}".strip()
            continue
        line = f"{pending} {line}".strip()
        pending = ""
        if line.endswith(";") and not line.endswith("\\;"):  # keep `find -exec … \;`
            line = line[:-1].rstrip()
        if not line:
            continue
        if not out:
            out = line
        elif _CONTINUES_RE.search(out):
            out = f"{out} {line}"
        else:
            out = f"{out} && {line}"
    if pending:
        out = f"{out} && {pending}" if out else pending
    return out



_REAL_ENV_RE = re.compile(
    r"\b(?:terraform(?:\s+-\S+)*\s+(?:apply|destroy)"
    r"|databricks(?:\s+-\S+)*\s+bundle\s+(?:deploy|run|destroy)"
    r"|kubectl\s+(?:apply|delete|create)|helm\s+(?:install|upgrade|uninstall)"
    r"|cdk\s+deploy|serverless\s+deploy|pulumi\s+up)\b"
    r"|(?:^|[\s=])prod(?:uction)?(?:\.tfvars|\.env)?(?=\s|$)"
)
_CREDENTIALS_RE = re.compile(
    r"^(?:terraform(?:\s+-\S+)*\s+plan\b|databricks(?:\s+-\S+)*\s+bundle\s+validate\b"
    r"|(?:aws|gcloud|az|gsutil|bq)\s+(?!--?(?:version|help)\b|help\b))"
)
_GREP_RE = re.compile(r"^(?:grep|egrep|fgrep|rg|git\s+grep)\s")
_NEGATED_GREP_RE = re.compile(r"^!\s*(?:grep|egrep|fgrep|rg|git\s+grep)\s")


def _has_unquoted_pipe(part: str) -> bool:
    quote = ""
    for ch in part:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "|":
            return True
    return False


_ENV_PREFIX_RE = re.compile(
    r"""^(?:env\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|"[^"]*"|\S*)\s+)+"""
)


_LINT_SPLIT_RE = re.compile(r"&&|\|\||;|\n")


def lint_check_command(check: str) -> list[str]:
    """Problems with a plan's check command that need no model to see: a bare `grep` that
    passes only when it finds a match, a command that changes a real environment, and one
    that needs cloud credentials (the check runs from a clean folder without them).
    Leading `VAR=value` assignments (and `env`) are looked through."""
    issues: list[str] = []
    for raw in _LINT_SPLIT_RE.split(check):
        part = raw.strip()
        if not part:
            continue
        cmd = _ENV_PREFIX_RE.sub("", part)
        if _NEGATED_GREP_RE.match(cmd):
            issues.append(
                f"`{part}` also passes on a missing or empty folder, and fails on code that "
                "names the thing in order to deny it: assert the property with a test instead "
                "(a test on the output, or a policy test on the generated config)."
            )
        elif _GREP_RE.match(cmd) and not _has_unquoted_pipe(cmd):
            issues.append(
                f"`{part}` passes only when it finds a match, and `! grep` also passes on a "
                "missing or empty folder: assert the property with a test instead (a test on "
                "the output, or a policy test on the generated config)."
            )
        if _REAL_ENV_RE.search(part):  # the original: `DEPLOY_ENV=prod …` targets prod
            issues.append(
                f"`{part}` changes or targets a real environment; the check must not "
                "(plan and validate only, against a synthetic or dev target)."
            )
        elif _CREDENTIALS_RE.match(cmd):
            issues.append(
                f"`{part}` needs cloud credentials, which the check (run from a clean "
                "folder) does not have; run it in CI instead and keep the check offline."
            )
    return issues


def check_shell_syntax(check: str) -> str | None:
    """Validate `check` with `bash -n` offline (no execution); None when valid or bash absent."""
    if not check or not check.strip():
        return None
    bash = shutil.which("bash")
    if bash is None:
        return None
    try:
        proc = subprocess.run(
            [bash, "-n", "-c", check],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        return None
    detail = " ".join((proc.stderr or proc.stdout or "").split()).strip()
    return f"The ## Check shell command has a syntax error: {detail or f'exit {proc.returncode}'}"


# -- Requirements vs Check, without a model -------------------------------------------------------

_REQUIREMENTS_HEADING_RE = re.compile(r"^#{1,3}\s*requirements\b", re.IGNORECASE)
_FILES_HEADING_RE = re.compile(r"^#{1,3}\s*files?\b", re.IGNORECASE)
_RISKS_HEADING_RE = re.compile(r"^#{1,3}\s*risks?\b", re.IGNORECASE)
_ANY_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PHASE_HEADING_RE = re.compile(r"\bphase\s+(\d+)\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_OPEN_DECISION_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s*\*{0,2}open\s+decision\b", re.I)
_TEST_FILE_RE = re.compile(
    r"(?<![\w./-])((?:[\w.-]+/)*(?:test_[\w-]+\.py|[\w-]+_test\.(?:py|go|rs)"
    r"|[\w-]+\.(?:test|spec)\.[cm]?[jt]sx?|tests/(?:[\w-]+/)*[\w-]+\.rs))(?![\w.-])"
)
# Splitting a check into commands, and the test runners Atlas understands.
_COMMAND_SPLIT_RE = re.compile(r"&&|\|\||;|\|")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_REDIRECT_RE = re.compile(r"^\d*[<>]")
_RUN_WRAPPERS = {"uv", "poetry", "pdm", "hatch", "pipenv", "rye", "coverage"}  # `<tool> run`
_PREFIX_WRAPPERS = {"npx", "bunx", "pnpx", "time", "env", "exec", "nice"}
# `<tool> [flags] <command>`, with the flags that take a value.
_FLAG_WRAPPERS = {
    "uvx": {"--with", "--from", "--python", "-p"},
    "xvfb-run": {"-s", "--server-args", "-n", "--server-num", "-e", "--error-file",
                 "-f", "--auth-file", "-w", "--wait"},
}
# `<tool> run [flags] <command>`.
_RUN_FLAG_WRAPPERS = {
    "pipx": {"--spec", "--python"},
    "conda": {"-n", "--name", "-p", "--prefix"},
    "micromamba": {"-n", "--name", "-p", "--prefix"},
}
_WRAPPER_VALUE_FLAGS = {"--with", "--python", "-p", "--extra", "--group", "--package",
                        "--directory", "--env", "-e", "--source", "--rcfile"}
_PYTEST_VALUE_FLAGS = {
    "-k", "-m", "-p", "-c", "-o", "-n", "-W", "-r", "--cov", "--cov-report", "--cov-config",
    "--rootdir", "--maxfail", "--durations", "--tb", "--junitxml", "--junit-xml",
    "--log-level", "--basetemp", "--ignore", "--deselect", "--confcutdir", "--import-mode",
    "--color", "--capture", "--dist", "--reruns",
}
_GO_VALUE_FLAGS = {"-run", "-timeout", "-count", "-p", "-tags", "-coverprofile", "-bench", "-cpu"}
_JS_VALUE_FLAGS = {"--config", "-c", "--reporter", "--project", "--testNamePattern", "-t"}
_NODE_VALUE_FLAGS = {
    "--import", "--require", "-r", "--loader", "--experimental-loader", "--test-reporter",
    "--test-reporter-destination", "--test-name-pattern", "--test-skip-pattern",
    "--test-concurrency", "--test-timeout", "--env-file", "--conditions", "-C",
    # bun test / deno test
    "--timeout", "--preload", "--rerun-each", "--coverage-dir", "--coverage-reporter",
    "--filter", "--reporter", "--config", "-c",
}
_PLAYWRIGHT_VALUE_FLAGS = {
    "--project", "--config", "-c", "--grep", "-g", "--grep-invert", "--reporter",
    "--workers", "-j", "--retries", "--timeout", "--shard", "--repeat-each", "--output",
}
_PM_SUBCOMMANDS = {  # npm/pnpm/yarn/bun words that are not a program to run
    "install", "i", "ci", "add", "remove", "rm", "uninstall", "update", "up", "upgrade",
    "build", "start", "dev", "lint", "init", "create", "publish", "pack", "link", "audit",
    "outdated", "why", "list", "ls", "config", "set", "store", "cache", "prune", "dedupe",
    "rebuild", "version", "login", "logout", "whoami", "info", "view", "help",
}
_NPM_DIR_FLAGS = {"--prefix", "-C", "--dir", "--cwd"}
_MAKE_TEST_TARGET_RE = re.compile(r"(?:test|tests|check)(?:[-_:][\w-]+)?")
_TEST_SCRIPT_RE = re.compile(r"(?:^|[_-])(?:test|tests|check|checks)(?:\.sh)?$")


def _shell_tokens(part: str) -> list[str]:
    """`part`'s words, with redirections (`2>&1`, `> log`) dropped."""
    try:
        words = shlex.split(part)
    except ValueError:
        words = part.split()
    out: list[str] = []
    skip = False
    for word in words:
        if skip:
            skip = False
            continue
        if _REDIRECT_RE.match(word):
            skip = word in {">", ">>", "<", "2>", "1>", "2>>"}
            continue
        out.append(word)
    return out


def _skip_flags(words: list[str], value_flags: set[str]) -> list[str]:
    """`words` without leading flags (and the values of `value_flags`)."""
    w = list(words)
    while w and w[0].startswith("-"):
        flag = w.pop(0)
        if flag in value_flags and w:
            w.pop(0)
    return w


def _bare_command(words: list[str]) -> tuple[list[str], str]:
    """The command without `VAR=value`, `uv run` / `poetry run` / `coverage run` (and their
    flags), `npx`, `timeout 600`, `python -m` and a path before the program; plus the program
    as written when it was called by path (`./scripts/run_tests`), else "".
    `.venv/bin/pytest -q` -> `pytest -q`."""
    w = list(words)
    changed = True
    while changed and w:
        changed = False
        while w and _ENV_ASSIGN_RE.match(w[0]):
            w.pop(0)
            changed = True
        if not w:
            break
        head = w[0].rsplit("/", 1)[-1]
        if head in _RUN_WRAPPERS and len(w) >= 2 and w[1] == "run":
            w = _skip_flags(w[2:], _WRAPPER_VALUE_FLAGS)
            if w and w[0] == "-m":  # `coverage run -m pytest`
                w = w[1:]
            changed = True
        elif head in _PREFIX_WRAPPERS:
            w = w[1:]
            changed = True
        elif head in _FLAG_WRAPPERS:
            w = _skip_flags(w[1:], _FLAG_WRAPPERS[head])
            changed = True
        elif head in _RUN_FLAG_WRAPPERS and len(w) >= 2 and w[1] == "run":
            w = _skip_flags(w[2:], _RUN_FLAG_WRAPPERS[head])
            changed = True
        elif head == "timeout":
            w = _skip_flags(w[1:], {"-s", "--signal", "-k", "--kill-after"})
            w = w[1:]  # the duration
            changed = True
        elif re.match(r"^python[\d.]*$", head) and len(w) >= 3 and w[1] == "-m":
            w = w[2:]
            changed = True
    if not w:
        return [], ""
    program = w[0] if "/" in w[0] else ""
    w[0] = w[0].rsplit("/", 1)[-1]
    return w, program


def _join_path(cwd: str, path: str) -> str:
    joined = posixpath.normpath(posixpath.join(cwd, path)) if cwd else posixpath.normpath(path)
    return "" if joined == "." else joined.removeprefix("./")


def _under(test_file: str, folder: str) -> bool:
    return not folder or test_file == folder or test_file.startswith(folder + "/")


def _positional(args: list[str], value_flags: set[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        if arg.startswith("-"):
            skip = arg in value_flags
            continue
        out.append(arg)
    return out


_PYTHON_RE = re.compile(r"^python[\d.]*$")
_JS_INTERPRETERS = {"node", "deno", "tsx", "ts-node", "bun"}


def _test_language(test_file: str) -> str:
    """`py`, `go`, `rs` or `js`: the language of a test file `_TEST_FILE_RE` found."""
    if test_file.endswith(".py"):
        return "py"
    if test_file.endswith(".go"):
        return "go"
    if test_file.endswith(".rs"):
        return "rs"
    return "js"


def _names(test_file: str, cwd: str, path: str) -> bool:
    """Whether `path`, written in a command run from `cwd`, is `test_file` or a folder holding
    it (a path in the plan may be written from either folder)."""
    path = path.split("::", 1)[0]
    return _under(test_file, _join_path(cwd, path)) or bool(
        cwd and _under(test_file, _join_path("", path))
    )


def _pytest_excludes(args: list[str]) -> list[str]:
    """Paths a pytest command leaves out: `--ignore` values, and `--deselect` values that name
    a whole file or folder (a `file::test` deselects one test, not the file)."""
    out: list[str] = []
    for idx, arg in enumerate(args):
        flag, eq, value = arg.partition("=")
        if flag not in {"--ignore", "--deselect"}:
            continue
        if not eq:
            value = args[idx + 1] if idx + 1 < len(args) else ""
        if value and (flag == "--ignore" or "::" not in value):
            out.append(value)
    return out


def _unittest_runs(args: list[str], cwd: str, test_file: str) -> bool:
    """`python -m unittest [discover -s DIR | paths | dotted.modules]` (bare: discovery)."""
    if args[:1] == ["discover"] or not _positional(args, set()):
        start = "."
        for idx, arg in enumerate(args):
            if arg in {"-s", "--start-directory"} and idx + 1 < len(args):
                start = args[idx + 1]
        return _under(test_file, _join_path(cwd, start))
    for target in _positional(args, set()):
        path = target if target.endswith(".py") or "/" in target else (
            target.replace(".", "/")
        )
        if _names(test_file, cwd, path) or _names(test_file, cwd, path + ".py"):
            return True
    return False


def _package_manager_runs(head: str, args: list[str], cwd: str, test_file: str) -> bool:
    """`npm|pnpm|yarn|bun [--prefix dir] …`: a test script (`test`, `run test:unit`) runs the
    folder's suite; `exec`/`dlx`/`x <tool>` and pnpm/yarn's `<tool>` run that tool."""
    folder = cwd
    rest: list[str] = []
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg in _NPM_DIR_FLAGS and idx + 1 < len(args):
            folder = _join_path(cwd, args[idx + 1])
            idx += 2
            continue
        flag_name, eq, flag_val = arg.partition("=")
        if eq and flag_name in _NPM_DIR_FLAGS and flag_val:
            folder = _join_path(cwd, flag_val)
            idx += 1
            continue
        if arg.startswith("-C") and len(arg) > 2:
            folder = _join_path(cwd, arg[2:])
            idx += 1
            continue
        if not arg.startswith("-"):
            rest = args[idx:]
            break
        idx += 1
    if not rest:
        return False
    word = rest[0]
    if word == "test" or _MAKE_TEST_TARGET_RE.fullmatch(word) and head != "npm":
        return _under(test_file, folder)  # `npm test`, `yarn test:unit`
    if word == "run":
        script = _positional(rest[1:], set())[:1]
        return bool(script) and bool(_MAKE_TEST_TARGET_RE.fullmatch(script[0])) and _under(
            test_file, folder
        )
    if word in {"exec", "dlx", "x"}:
        tool = rest[1:]
    elif head in {"pnpm", "yarn", "bun"} and word not in _PM_SUBCOMMANDS:
        tool = rest  # `pnpm vitest run`: a local binary
    else:
        return False
    tool = [t for t in tool if t != "--"] if tool[:1] == ["--"] else tool
    words, program = _bare_command(_skip_flags(tool, set()))
    if not words:
        return False
    rest_args = [a for a in words[1:] if a != "--"]
    return _command_runs([words[0], *rest_args], program, folder, test_file)


def _command_runs(words: list[str], program: str, cwd: str, test_file: str) -> bool:
    """Whether one command (already bare) runs `test_file` from folder `cwd`. A runner runs
    only its own language's tests (`pytest -q` does not run `app.test.ts`); a build tool or a
    test script (`npm test`, `make check`, `./scripts/run_tests`) may run anything. Naming a
    file is not running it: `test -f`, `ls`, `cat` and `--ignore` don't count."""
    head, args = words[0], words[1:]
    lang = _test_language(test_file)
    if program and _names(test_file, cwd, program):
        return True  # the test file itself, run by path (`./tests/test_a.py`)
    if head in {"test", "["}:
        return False  # the shell's file test (`test -f dist/index.html`), not a test run
    if head in {"pytest", "py.test"}:
        if lang != "py" or any(_names(test_file, cwd, p) for p in _pytest_excludes(args)):
            return False
        paths = [a.split("::", 1)[0] for a in _positional(args, _PYTEST_VALUE_FLAGS)]
    elif head == "unittest":
        return lang == "py" and _unittest_runs(args, cwd, test_file)
    elif _PYTHON_RE.match(head):
        script = _positional(args, {"-W", "-X"})
        return lang == "py" and bool(script) and "-c" not in args and _names(
            test_file, cwd, script[0]
        )
    elif head in {"vitest", "jest", "mocha"}:
        if lang != "js":
            return False
        if head == "vitest" and args and args[0] in {"run", "watch", "related"}:
            args = args[1:]
        paths = _positional(args, _JS_VALUE_FLAGS)
        if any(p in test_file for p in paths if "/" not in p and "." not in p):
            return True  # vitest/jest treat a bare word as a file-name filter
    elif head == "go" and args[:1] == ["test"]:
        if lang != "go":
            return False
        packages = _positional(args[1:], _GO_VALUE_FLAGS) or ["."]
        for package in packages:
            folder = _join_path(cwd, package.removesuffix("...").rstrip("/"))
            recursive = package.endswith("...")
            directory = posixpath.dirname(test_file)
            if (recursive and _under(test_file, folder)) or directory == folder:
                return True
        return False
    elif head in {"npm", "pnpm", "yarn"} or (head == "bun" and args[:1] != ["test"]):
        return _package_manager_runs(head, args, cwd, test_file)
    elif head == "playwright" and args[:1] == ["test"]:
        if lang != "js":
            return False
        paths = _positional(args[1:], _PLAYWRIGHT_VALUE_FLAGS)
    elif head == "cypress" and args[:1] == ["run"]:
        if lang != "js":
            return False
        specs = [
            spec
            for idx, arg in enumerate(args)
            if arg.startswith("--spec") or arg == "-s"
            for spec in (
                arg.partition("=")[2] if "=" in arg
                else (args[idx + 1] if idx + 1 < len(args) else "")
            ).split(",")
            if spec
        ]
        return any(_names(test_file, cwd, spec) for spec in specs) if specs else _under(
            test_file, cwd
        )
    elif head in _JS_INTERPRETERS:
        if lang != "js":
            return False
        testing = args[:1] == ["test"] or "--test" in args  # deno/bun test, node --test
        paths = _positional(args[1:] if args[:1] == ["test"] else args, _NODE_VALUE_FLAGS)
        if not testing:
            return bool(paths) and _names(test_file, cwd, paths[0])  # `node a.test.js`
    elif head == "make":
        folder = cwd
        for idx, arg in enumerate(args):
            if arg in {"-C", "--directory"} and idx + 1 < len(args):
                folder = _join_path(cwd, args[idx + 1])
            elif arg.startswith("--directory=") and len(arg) > len("--directory="):
                folder = _join_path(cwd, arg.split("=", 1)[1])
            elif arg.startswith("-C") and len(arg) > 2:
                folder = _join_path(cwd, arg[2:])
        targets = _positional(args, {"-C", "--directory", "-f", "--file", "-j", "--jobs"})
        runs = any(_MAKE_TEST_TARGET_RE.fullmatch(a) for a in targets)
        return runs and _under(test_file, folder)
    elif head == "cargo" and args[:1] == ["test"]:
        if lang != "rs":
            return False
        cargo_args = args[1:]
        explicit_tests: list[str] = []
        for idx, arg in enumerate(cargo_args):
            if arg == "--test" and idx + 1 < len(cargo_args):
                explicit_tests.append(cargo_args[idx + 1])
            elif arg.startswith("--test=") and len(arg) > len("--test="):
                explicit_tests.append(arg.split("=", 1)[1])
        if explicit_tests:
            stem = posixpath.basename(test_file).removesuffix(".rs")
            return _under(test_file, cwd) and stem in explicit_tests
        return _under(test_file, cwd)
    elif head in {"tox", "nox"}:
        return lang == "py" and _under(test_file, cwd)
    elif head in {"bash", "sh", "zsh"} and "-c" in args:
        idx = args.index("-c")
        inner = args[idx + 1] if idx + 1 < len(args) else ""
        prefix = f"cd {shlex.quote(cwd)} && " if cwd else ""
        return bool(inner) and _runs_test_file(prefix + inner, test_file)
    elif head in {"bash", "sh", "zsh"}:
        script = _positional(args, set())
        name = script[0].rsplit("/", 1)[-1] if script else ""
        return bool(_TEST_SCRIPT_RE.search(name)) and _under(test_file, cwd)
    elif (program or head.endswith(".sh")) and _TEST_SCRIPT_RE.search(head):
        return _under(test_file, cwd)  # a test script: assume it runs the suite
    else:
        return False  # `cargo test` runs Rust tests only; `ls`, `cat`, `echo` run nothing
    if not paths:
        return _under(test_file, cwd)  # a runner with no paths runs the whole suite
    return any(_names(test_file, cwd, p) for p in paths)


def _requirements_section(plan_text: str) -> str | None:
    return _section_body(plan_text, _REQUIREMENTS_HEADING_RE)


def _files_section(plan_text: str) -> str | None:
    return _section_body(plan_text, _FILES_HEADING_RE)


def _risks_section(plan_text: str) -> str | None:
    return _section_body(plan_text, _RISKS_HEADING_RE)


def _runs_test_file(check: str, test_file: str) -> bool:
    """Whether the check command runs `test_file`: given to a runner of its language (as a
    file or a folder holding it), run directly, or covered by a whole-suite run (`pytest -q`,
    `uv run pytest`, `npm test`, `go test ./...`, `make check`), following `cd` between
    commands. A path that only appears in the check (`test -f`, `ls`, `--ignore=`) is not run."""
    cwd = ""
    for part in _COMMAND_SPLIT_RE.split(check):
        words, program = _bare_command(_shell_tokens(part.strip()))
        if not words:
            continue
        if words[0] == "cd":
            cwd = _join_path(cwd, words[1]) if len(words) > 1 else ""
            continue
        if _command_runs(words, program, cwd, test_file):
            return True
    return False


def missing_check_tests(plan_text: str) -> list[str]:
    """Test files named in `## Requirements` or `## Files` that `## Check` never runs
    (empty when the plan has neither section or no check)."""
    requirements = _requirements_section(plan_text)
    files = _files_section(plan_text)
    check = plan_check_command(plan_text)
    if (requirements is None and files is None) or not check:
        return []
    named: list[str] = []
    for section in (requirements or "", files or ""):
        for match in _TEST_FILE_RE.finditer(section):
            path = match.group(1).removeprefix("./")
            if path not in named:
                named.append(path)
    return [path for path in named if not _runs_test_file(check, path)]


def missing_tests_issue(missing: list[str]) -> str:
    """The issue text for test files the check does not run."""
    return (
        "The ## Check doesn't run these test files named in ## Requirements / ## Files, so it "
        f"cannot prove those requirements: {', '.join(missing)}"
    )


def lint_requirements_tests(plan_text: str) -> list[str]:
    """Flag cloud-credential, mutating or grep commands used in the `Test` column of
    `## Requirements`."""
    requirements = _requirements_section(plan_text)
    if not requirements:
        return []
    seen: set[str] = set()
    issues: list[str] = []
    for line in requirements.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 3:
            continue
        first_norm = cells[0].lower()
        if first_norm == "requirement" or re.fullmatch(r":?-{2,}:?", cells[0]):
            continue
        test_cell = cells[2]
        candidates = re.findall(r"`([^`\n]+)`", test_cell) or [test_cell]
        for cand in candidates:
            for issue in lint_check_command(cand.strip()):
                msg = f"In ## Requirements: {issue}"
                if msg not in seen:
                    seen.add(msg)
                    issues.append(msg)
    return issues


def _norm_heading(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?)\s+", "", text.strip())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower())
    return " ".join(cleaned.split())


def lint_plan_structure(plan_text: str, *, today_year: int | None = None) -> list[str]:
    """Deterministic structural checks on `PLAN.md`: duplicate headings at the same level,
    out-of-order phase numbers, stale decision dates and incomplete open decisions."""
    issues: list[str] = []
    seen_headings: dict[tuple[int, str], str] = {}
    dup_reported: set[tuple[int, str]] = set()
    last_phase: int | None = None
    fence: str | None = None
    for line in plan_text.splitlines():
        was_open = fence is not None
        fence = _fence_after(line, fence)
        if was_open or fence is not None:
            continue
        m = _ANY_MD_HEADING_RE.match(line)
        if not m:
            continue
        level = len(m.group(1))
        raw_text = m.group(2).strip()
        norm = _norm_heading(raw_text)
        if norm and norm != "review status":
            key = (level, norm)
            if key in seen_headings and key not in dup_reported:
                dup_reported.add(key)
                issues.append(
                    f"Duplicate heading `{'#' * level} {raw_text}` appears more than once; "
                    "merge into a single section so rules do not contradict each other."
                )
            else:
                seen_headings[key] = raw_text
        phase_match = _PHASE_HEADING_RE.search(raw_text)
        if phase_match:
            phase_num = int(phase_match.group(1))
            if last_phase is not None and phase_num < last_phase:
                issues.append(
                    f"Out-of-order phases: `Phase {phase_num}` appears after `Phase {last_phase}`."
                )
            last_phase = phase_num

    year_floor = (today_year if today_year is not None else date.today().year) - 1
    risks = _risks_section(plan_text)
    if risks:
        # Check open decision blocks for options, recommendation and owner/decider.
        blocks: list[list[str]] = []
        current: list[str] = []
        for line in risks.splitlines():
            if _OPEN_DECISION_LINE_RE.match(line):
                if current:
                    blocks.append(current)
                current = [line]
            elif current:
                if re.match(r"^\s*(?:[-*+]|\d+[.)])\s", line) and not re.match(r"^\s{2,}", line):
                    blocks.append(current)
                    current = []
                else:
                    current.append(line)
        if current:
            blocks.append(current)
        for block in blocks:
            joined = "\n".join(block).lower()
            missing_parts = []
            if "option" not in joined:
                missing_parts.append("options")
            if "recommend" not in joined:
                missing_parts.append("recommendation")
            if "decider" not in joined and "owner" not in joined:
                missing_parts.append("owner/decider")
            if missing_parts:
                title = block[0].strip().lstrip("-*+ ").strip()[:80]
                issues.append(
                    f"Incomplete open decision ({title}): missing {', '.join(missing_parts)}."
                )

        # Check for stale ISO dates in decision records / risks.
        for date_match in _ISO_DATE_RE.finditer(risks):
            found_year = int(date_match.group(1))
            if found_year < year_floor:
                issues.append(
                    f"Stale date `{date_match.group(0)}` in Risks and open questions; "
                    "use the current date."
                )
    return issues
