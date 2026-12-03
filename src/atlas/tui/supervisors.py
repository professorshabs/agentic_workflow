"""Read-only parallel supervision (Sonnet || Neon Medium) and smart guidance consolidation."""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from atlas.engine.delegation import FilteredRollout
from atlas.harnesses import (
    AntigravityCLIAdapter,
    ClaudeCodeAdapter,
    HarnessInvocationResult,
)
from atlas.harnesses.base import snapshot_file_hashes
from atlas.llm_utils import extract_json_object
from atlas.schemas import StrictModel

from .models import format_model_display, resolve_harness_model

_WORD_RE = re.compile(r"[a-z0-9_]{4,}")


class SupervisorAdvice(StrictModel):
    """Structured read-only advice from one supervisor."""

    root_cause: str = Field(min_length=1)
    recommended_steps: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    commands_to_verify: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "medium"


class ConflictMergeOutput(StrictModel):
    """Structured reconciliation returned when Neon Medium arbitrates conflicting advice."""

    diagnosis: str = Field(min_length=1)
    steps: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    commands_to_verify: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    chosen_approach: str = Field(min_length=1)


class IndividualSupervisorReport(StrictModel):
    """Outcome from one supervisor invocation."""

    name: str
    model: str
    harness: str
    advice: SupervisorAdvice | None = None
    error: str | None = None
    usage: HarnessInvocationResult | None = None


class ConsolidatedGuidance(StrictModel):
    """Merged guidance delivered to the local driver (<= guidance_max_tokens)."""

    diagnosis: str
    steps: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    commands_to_verify: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    chosen_approach: str = ""
    consolidator: str
    individual_reports: list[IndividualSupervisorReport] = Field(default_factory=list)
    workspace_mutated_by_neon: list[str] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    arbiter_usage: HarnessInvocationResult | None = None


_SUPERVISOR_SYSTEM = """\
You are a senior read-only engineering supervisor advising a local coding agent on a hard problem.
Inspect only what you need in the workspace without modifying, creating, or deleting any files.
Respond ONLY with JSON matching the requested schema: concrete root cause, ordered steps,
relevant workspace file paths, exact verification commands, and key risks.
"""

_CONSOLIDATOR_SYSTEM = """\
You are consolidating independent read-only engineering diagnoses (Advisor A, Advisor B, ...)
into ONE plan for a small local coding model. Evaluate them objectively, merge what they agree on
without repeating it, list any disagreements and which side you chose and why, keep the steps
concrete and ordered, and respond ONLY with JSON matching the requested schema.
"""


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def _advices_conflict(a: SupervisorAdvice, b: SupervisorAdvice) -> bool:
    files_a = {f.strip().lower() for f in a.target_files if f.strip()}
    files_b = {f.strip().lower() for f in b.target_files if f.strip()}
    if files_a and files_b and not (files_a & files_b):
        return True
    words_a = set(_WORD_RE.findall(a.root_cause.lower()))
    words_b = set(_WORD_RE.findall(b.root_cause.lower()))
    if words_a and words_b:
        jaccard = len(words_a & words_b) / len(words_a | words_b)
        if jaccard < 0.15:
            return True
    return False


def _any_advices_conflict(advices: list[SupervisorAdvice]) -> bool:
    for i in range(len(advices)):
        for j in range(i + 1, len(advices)):
            if _advices_conflict(advices[i], advices[j]):
                return True
    return False


def format_supervisors_label(supervisors: list[str] | None = None) -> str:
    """Format supervisor identifiers (e.g. `['sonnet', 'neon-medium']`) for display."""
    items = list(supervisors) if supervisors is not None else ["sonnet", "neon-medium"]
    if not items:
        return "none"
    labels: list[str] = []
    seen: set[str] = set()
    for raw in items:
        lbl = format_model_display(raw)
        if lbl and lbl not in seen:
            seen.add(lbl)
            labels.append(lbl)
    return " || ".join(labels) if labels else "none"


def merge_consensus_advice(
    reports: list[IndividualSupervisorReport],
    *,
    mutated: list[str],
    notices: list[str],
) -> ConsolidatedGuidance:
    """Deterministically merge agreeing structured advice with zero extra LLM calls."""
    valid = [r for r in reports if r.advice is not None]
    if len(valid) == 1:
        only = valid[0]
        assert only.advice is not None
        return ConsolidatedGuidance(
            diagnosis=only.advice.root_cause,
            steps=list(only.advice.recommended_steps),
            target_files=list(only.advice.target_files),
            commands_to_verify=list(only.advice.commands_to_verify),
            risks=list(only.advice.risks),
            chosen_approach=f"Single surviving supervisor ({only.name})",
            consolidator="single_supervisor",
            individual_reports=reports,
            workspace_mutated_by_neon=mutated,
            notices=notices,
        )
    advices = [(r.name, r.advice) for r in valid if r.advice is not None]
    unique_causes = {adv.root_cause.strip().lower() for _, adv in advices}
    if len(unique_causes) == 1:
        diagnosis = advices[0][1].root_cause
    else:
        diagnosis = " | ".join(f"[{name}] {adv.root_cause}" for name, adv in advices)
    return ConsolidatedGuidance(
        diagnosis=diagnosis,
        steps=_dedup_preserve([s for _, adv in advices for s in adv.recommended_steps]),
        target_files=_dedup_preserve([f for _, adv in advices for f in adv.target_files]),
        commands_to_verify=_dedup_preserve(
            [c for _, adv in advices for c in adv.commands_to_verify]
        ),
        risks=_dedup_preserve([rk for _, adv in advices for rk in adv.risks]),
        chosen_approach="Deterministic consensus merge (supervisors aligned)",
        consolidator="deterministic_consensus",
        individual_reports=reports,
        workspace_mutated_by_neon=mutated,
        notices=notices,
    )


async def consult_supervisors_parallel(
    *,
    question: str,
    workspace: Path,
    context_summary: str = "",
    relevant_files: list[str] | None = None,
    last_errors: list[str] | None = None,
    supervisors: list[str] | None = None,
    consolidator_mode: str = "always_neon",
    timeout_seconds: float = 180.0,
    claude_adapter: ClaudeCodeAdapter | None = None,
    agy_adapter: AntigravityCLIAdapter | None = None,
    rng: random.Random | None = None,
) -> ConsolidatedGuidance | None:
    """Ask configured supervisors in parallel (read-only) and consolidate guidance."""
    resolved_ws = workspace.resolve()
    claude = claude_adapter or ClaudeCodeAdapter()
    agy = agy_adapter or AntigravityCLIAdapter()
    schema = SupervisorAdvice.model_json_schema()

    requested = list(supervisors) if supervisors is not None else ["sonnet", "neon-medium"]
    selected: list[tuple[str, str, str]] = []
    seen_names: set[str] = set()
    notices: list[str] = []
    for raw_sup in requested:
        spec = resolve_harness_model(raw_sup)
        if spec is None:
            notices.append(f"Unknown supervisor '{raw_sup}'; skipping.")
            continue
        if spec[2].lower() in seen_names:
            continue
        seen_names.add(spec[2].lower())
        selected.append(spec)
    if not selected:
        return None

    # Supervisors get a filtered rollout (C3): intent, files, failing checks, summary.
    rollout = FilteredRollout(
        user_intent=question,
        files_touched=list(relevant_files or []),
        failing_checks=[str(e)[:600] for e in list(last_errors or [])[-5:]],
        last_summary=context_summary[-4000:],
    )
    brief = {
        "question": question,
        "workspace": str(resolved_ws),
        "relevant_files": list(relevant_files or []),
        "recent_errors": list(last_errors or [])[-5:],
        "context": context_summary[-4000:],
        "rollout": rollout.to_markdown(max_tokens=2000),
    }
    user_prompt = json.dumps(brief, indent=2)

    has_agy = any(harness == "agy" for harness, _, _ in selected)
    before_hashes = (
        snapshot_file_hashes(resolved_ws, skip_escaping_symlinks=True) if has_agy else {}
    )

    async def _ask_claude(sup_name: str, model_id: str) -> IndividualSupervisorReport:
        res = await claude.run_structured(
            role="chat_supervisor",
            model=model_id,
            system=_SUPERVISOR_SYSTEM,
            user=user_prompt,
            json_schema=schema,
            timeout_seconds=timeout_seconds,
            auth="subscription",
            max_budget_usd=1.00,
            tools=["Read", "Grep", "Glob"],
            cwd=resolved_ws,
        )
        advice = SupervisorAdvice.model_validate(extract_json_object(res.text))
        return IndividualSupervisorReport(
            name=sup_name,
            model=res.used_model,
            harness=res.harness,
            advice=advice,
            usage=res,
        )

    async def _ask_agy(sup_name: str, model_id: str) -> IndividualSupervisorReport:
        res = await agy.run_structured(
            role="chat_supervisor",
            model=model_id,
            system=_SUPERVISOR_SYSTEM,
            user=user_prompt,
            json_schema=schema,
            timeout_seconds=timeout_seconds,
            cwd=resolved_ws,
            mode="plan",
        )
        advice = SupervisorAdvice.model_validate(extract_json_object(res.text))
        return IndividualSupervisorReport(
            name=sup_name,
            model=res.used_model,
            harness=res.harness,
            advice=advice,
            usage=res,
        )

    coros: list[Coroutine[Any, Any, IndividualSupervisorReport]] = [
        _ask_claude(sup_name, model_id)
        if harness == "claude_code"
        else _ask_agy(sup_name, model_id)
        for harness, model_id, sup_name in selected
    ]
    raw_results = await asyncio.gather(*coros, return_exceptions=True)

    mutated: list[str] = []
    if has_agy:
        after_hashes = snapshot_file_hashes(resolved_ws, skip_escaping_symlinks=True)
        mutated = sorted(
            (set(after_hashes) ^ set(before_hashes))
            | {
                k
                for k in (set(after_hashes) & set(before_hashes))
                if after_hashes[k] != before_hashes[k]
            }
        )

    reports: list[IndividualSupervisorReport] = []
    for (harness, model_id, name), outcome in zip(selected, raw_results, strict=True):
        if isinstance(outcome, BaseException):
            notices.append(f"Supervisor '{name}' unavailable: {outcome}")
            reports.append(
                IndividualSupervisorReport(
                    name=name, model=model_id, harness=harness, error=str(outcome)
                )
            )
        else:
            reports.append(outcome)

    if mutated:
        notices.append(
            f"Warning: workspace changed during read-only Neon Medium call: {', '.join(mutated)}"
        )

    valid = [r for r in reports if r.advice is not None]
    if not valid:
        return None
    if len(valid) == 1:
        return merge_consensus_advice(reports, mutated=mutated, notices=notices)

    advices = [r.advice for r in valid if r.advice is not None]
    always_arbiter = consolidator_mode in ("always_neon", "always_hydrogen")
    need_arbiter = always_arbiter or _any_advices_conflict(advices)
    if not need_arbiter:
        return merge_consensus_advice(reports, mutated=mutated, notices=notices)

    # Neon Medium consolidates (always, or on conflict): blind order, empty temp dir.
    rand = rng or random.Random()
    pair = list(valid)
    rand.shuffle(pair)
    arbiter_payload: dict[str, Any] = {"question": question}
    for idx, rep in enumerate(pair):
        key = f"advisor_{chr(97 + idx)}" if idx < 26 else f"advisor_{idx + 1}"
        arbiter_payload[key] = rep.advice.model_dump(mode="json") if rep.advice else {}
    arbiter_schema = ConflictMergeOutput.model_json_schema()
    arbiter_res: HarnessInvocationResult | None = None
    arbiter_label = "agy/gemini-4-neon-medium"
    try:
        arbiter_res = await agy.run_structured(
            role="chat_consolidator",
            model="gemini-4-neon-medium",
            system=_CONSOLIDATOR_SYSTEM,
            user=json.dumps(arbiter_payload, indent=2),
            json_schema=arbiter_schema,
            timeout_seconds=min(timeout_seconds, 120.0),
            cwd=None,
        )
        merged = ConflictMergeOutput.model_validate(extract_json_object(arbiter_res.text))
    except Exception as exc:
        notices.append(f"Neon Medium consolidation failed ({exc}); falling back to Sonnet.")
        try:
            arbiter_res = await claude.run_structured(
                role="chat_consolidator",
                model="sonnet",
                system=_CONSOLIDATOR_SYSTEM,
                user=json.dumps(arbiter_payload, indent=2),
                json_schema=arbiter_schema,
                timeout_seconds=min(timeout_seconds, 120.0),
                auth="subscription",
                max_budget_usd=0.75,
                tools=None,
                cwd=None,
            )
            arbiter_label = "claude_code/sonnet"
            merged = ConflictMergeOutput.model_validate(extract_json_object(arbiter_res.text))
        except Exception as exc2:
            notices.append(f"Sonnet consolidation also failed ({exc2}); using merged summary.")
            return merge_consensus_advice(reports, mutated=mutated, notices=notices)

    return ConsolidatedGuidance(
        diagnosis=merged.diagnosis,
        steps=merged.steps,
        target_files=merged.target_files,
        commands_to_verify=merged.commands_to_verify,
        risks=merged.risks,
        disagreements=merged.disagreements,
        chosen_approach=merged.chosen_approach,
        consolidator=arbiter_label,
        individual_reports=reports,
        workspace_mutated_by_neon=mutated,
        notices=notices,
        arbiter_usage=arbiter_res,
    )


def format_guidance_for_gemma(guidance: ConsolidatedGuidance, *, max_tokens: int = 2000) -> str:
    """Format consolidated guidance as compact Markdown capped at ~`max_tokens`."""
    sup_names = [r.name for r in guidance.individual_reports]
    sup_label = format_supervisors_label(sup_names) if sup_names else "Sonnet || Neon Medium"
    lines = [
        f"SUPERVISOR GUIDANCE (from {sup_label}):",
        f"Diagnosis: {guidance.diagnosis}",
    ]
    if guidance.target_files:
        lines.append("Target files: " + ", ".join(guidance.target_files[:12]))
    if guidance.steps:
        lines.append("Steps:")
        for idx, step in enumerate(guidance.steps[:10], 1):
            lines.append(f"{idx}. {step}")
    if guidance.commands_to_verify:
        lines.append("Verify commands: " + " ; ".join(guidance.commands_to_verify[:4]))
    if guidance.risks:
        lines.append("Risks: " + "; ".join(guidance.risks[:5]))
    if guidance.disagreements:
        lines.append("Disagreements resolved: " + "; ".join(guidance.disagreements[:4]))
    if guidance.chosen_approach:
        lines.append(f"Approach: {guidance.chosen_approach}")

    text = "\n".join(lines)
    max_chars = max(800, int(max_tokens) * 4)
    if len(text) > max_chars:
        text = text[: max_chars - 20].rstrip() + "\n... [truncated]"
    return text


def format_raw_reports(guidance: ConsolidatedGuidance) -> str:
    """Format raw unmerged supervisor answers for `/supervise --raw`."""
    chunks: list[str] = []
    for rep in guidance.individual_reports:
        if rep.error:
            chunks.append(f"### {rep.name} ({rep.harness}) — ERROR\n{rep.error}")
            continue
        if rep.advice is None:
            continue
        adv = rep.advice
        steps_md = "\n".join(f"  {i}. {s}" for i, s in enumerate(adv.recommended_steps, 1))
        chunks.append(
            f"### {rep.name} ({rep.harness}/{rep.model}, confidence={adv.confidence})\n"
            f"- **Root cause:** {adv.root_cause}\n"
            f"- **Files:** {', '.join(adv.target_files) or '(none)'}\n"
            f"- **Steps:**\n{steps_md}\n"
            f"- **Risks:** {', '.join(adv.risks) or '(none)'}"
        )
    return "\n\n".join(chunks)
