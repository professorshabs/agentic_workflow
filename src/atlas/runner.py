"""Core pipeline orchestration and approval recording shared by CLI and API."""

import asyncio
import functools
import json
import logging
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, ParamSpec

from atlas.events import ensure_persistent_bus, publish, publishing
from atlas.pipeline.build import (
    FixerRequestError,
    build_app,
    build_app_workspace,
    fix_app,
    fixer_escalation_available,
    fixer_model_for_round,
    materialize_files,
    patch_lacks_evidence,
    supervise_app,
)
from atlas.pipeline.clarify import (
    ClarificationCancelledError,
    apply_clarifications_to_spec,
    clarify_with_user,
    collect_clarifying_questions,
)
from atlas.pipeline.e2e import generate_e2e_tests, sanitize_e2e_suite_files
from atlas.pipeline.fixloop import FailureTracker, ProductRepo
from atlas.pipeline.judge import judge
from atlas.pipeline.parse import parse_spec
from atlas.pipeline.render import render_plan, render_run_report
from atlas.pipeline.research import research
from atlas.pipeline.run_ledger import RunLedger
from atlas.pipeline.util import role_target_label
from atlas.pipeline.verify import (
    check_e2e_tests,
    check_product_contract,
    check_requirement_coverage,
    check_test_hygiene,
    e2e_file_hashes,
    normalize_rel_path,
    verify_app,
)
from atlas.router import ModelRouter, TokenBudgetExceededError
from atlas.schemas import (
    ApprovalRecord,
    CheckResult,
    ClarificationReport,
    E2ETestSuite,
    GeneratedApp,
    ParsedSpec,
    Plan,
    ResearchReport,
    Review,
    VerificationReport,
    VerificationRound,
    WorkspaceBuildResult,
)
from atlas.skills import resolve_role_skills
from atlas.telemetry import append_ledger, ledger_entry, summarize_usage

logger = logging.getLogger("atlas.runner")

VerifyFn = Callable[[Path], Awaitable[tuple[str, list[CheckResult]]]]


def _write_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _fmt_elapsed(started: float) -> str:
    return f"{time.monotonic() - started:.1f}s"


def _fmt_usage_brief(summary: Any) -> str:
    cost_part = f", ${summary.cost_usd:.4f}" if summary.cost_usd is not None else ""
    api_cost = getattr(summary, "api_cost_usd", None)
    api_part = (
        f", ~${api_cost:.2f} at API prices"
        if api_cost is not None and api_cost != summary.cost_usd
        else ""
    )
    return f"{summary.total_calls} calls, {summary.total_tokens:,} tokens{cost_part}{api_part}"


def _flow_description(
    router: ModelRouter,
    *,
    skip_research: bool,
    use_e2e: bool,
    max_fix_rounds: int,
    local_model: str | None,
    from_run: Path | None,
) -> dict[str, Any]:
    """What this run is configured to do, so the UI can draw the right stations and stops."""
    targets: dict[str, str] = {}
    for role in ("parser", "researcher", "judge", "e2e"):
        try:
            targets[role] = role_target_label(router, role)
        except Exception:
            targets[role] = role
    builder = router.backend_for("builder")
    btype = str(builder.get("type") or "openrouter")
    attempts: list[dict[str, str]] = []
    if btype == "local_harness":
        preferred = builder.get("preferred") or []
        local = local_model or builder.get("local_model") or (preferred[0] if preferred else "")
        attempts.append({
            "name": "local",
            "label": str(local or "local model"),
            "kind": "local",
            "provider": str(builder.get("local_harness") or "antigravity_sdk"),
        })
        for target in builder.get("offload") or []:
            if isinstance(target, dict):
                ttype = str(target.get("type") or "harness")
                tprov = (
                    str(target.get("provider") or "antigravity")
                    if ttype == "harness"
                    else ttype
                )
                tlabel = str(target.get("model") or target.get("provider") or "")
                attempts.append({
                    "name": str(target.get("name") or target.get("model") or "offload"),
                    "label": tlabel,
                    "kind": ttype,
                    "provider": tprov,
                })
    elif btype == "harness":
        prov = str(builder.get("provider") or "harness")
        attempts.append({
            "name": prov,
            "label": str(builder.get("model") or ""),
            "kind": "harness",
            "provider": prov,
        })
    else:
        try:
            label = role_target_label(router, "builder")
        except Exception:
            label = "builder"
        attempts.append({"name": "builder", "label": label, "kind": btype, "provider": btype})
    rotate = router.backend_for("fixer").get("rotate")
    if isinstance(rotate, list) and rotate:
        fixer_models = [
            f"{m.get('provider', 'harness')}/{m.get('model', '')}"
            if isinstance(m, dict) and m.get("type") == "harness"
            else str(m.get("model", "") if isinstance(m, dict) else m)
            for m in rotate
        ]
    else:
        try:
            fixer_models = router.models_for("fixer")[:1]
        except ValueError:
            fixer_models = []
    supervisor_enabled = bool(router.backend_for("supervisor").get("enabled", False))
    reviewers = (
        [str(r.get("name") or "reviewer") for r in router.supervisor_reviewers()]
        if supervisor_enabled
        else []
    )
    builder_skills = [
        m.name for m in resolve_role_skills("builder", router.skills_config())
    ]
    return {
        "skip_research": skip_research,
        "e2e": use_e2e,
        "from_run": str(from_run) if from_run else None,
        "targets": targets,
        "builder": {"type": btype, "attempts": attempts, "skills": builder_skills},
        "fixer": fixer_models,
        "max_fix_rounds": max_fix_rounds,
        "supervisor_enabled": supervisor_enabled,
        "supervisor_reviewers": reviewers,
    }


def _record_decisions(
    run_ledger: RunLedger,
    manifest: dict[str, Any],
    clarifications: ClarificationReport | None,
    plan: Plan | None,
    review: Review | None,
) -> None:
    """Write the decisions this run made on the user's behalf into the run ledger."""
    if clarifications is not None:
        unanswered = [i for i in clarifications.items if not i.answer.strip()]
        if unanswered:
            run_ledger.ruling(
                f"built without answers to {len(unanswered)} clarifying question(s)",
                "no terminal to ask and no answer in --answers",
                "the builder guessed; check: "
                + "; ".join(i.question for i in unanswered[:3]),
            )
    if plan is not None:
        for decision in plan.decisions:
            if decision.confidence != "high":
                run_ledger.ruling(
                    f"{decision.requirement_id} uses {decision.pick}",
                    decision.rationale,
                    f"{decision.confidence} confidence; alternatives: "
                    + ", ".join(o.name for o in decision.options if o.name != decision.pick),
                )
    if manifest.get("build_offloaded_to"):
        run_ledger.ruling(
            f"build handed to {manifest['build_offloaded_to']} "
            f"({manifest.get('build_offload_harness', 'harness')})",
            "the local model could not finish the build",
            "uses subscription/API quota instead of the local model",
        )
    if review is not None:
        for minor in review.deferred_minors:
            run_ledger.minor(minor)
        for item in review.declined_to_judge:
            run_ledger.note(f"Reviewer set aside: {item}")


def _failing_check_count(verification_round: VerificationRound) -> int:
    """Failing checks, not counting the supervisor's review (graded separately)."""
    return sum(
        1 for c in verification_round.checks if not c.passed and c.name != "supervisor-review"
    )


def _publish_e2e(e2e_suite: E2ETestSuite) -> None:
    publish(
        "stage",
        "e2e_tests",
        "passed" if e2e_suite.verifiable else "unverifiable",
        verifiable=e2e_suite.verifiable,
        test_files=[f.path for f in e2e_suite.files],
        reason=e2e_suite.unverifiable_reason or "",
        interface=e2e_suite.product_interface,
    )


def _log_verification_round(round_obj: VerificationRound, elapsed_s: float) -> None:
    passed_count = sum(1 for c in round_obj.checks if c.passed)
    if publishing():
        for chk in round_obj.checks:
            publish(
                "check",
                "verify",
                "passed" if chk.passed else "failed",
                round=round_obj.round_number,
                name=chk.name,
                exit_code=chk.exit_code,
                seconds=round(chk.duration_ms / 1000.0, 1),
                command=chk.command,
                output="" if chk.passed else (chk.stderr or chk.stdout)[-1500:],
            )
        publish(
            "round",
            "verify",
            "passed" if round_obj.passed else "failed",
            round=round_obj.round_number,
            stack=round_obj.stack_detected,
            passed_checks=passed_count,
            total_checks=len(round_obj.checks),
            seconds=round(elapsed_s, 1),
        )
    logger.info(
        "[verify] Round %d %s in %.1fs (stack=%s, %d/%d checks passed)",
        round_obj.round_number,
        "PASSED" if round_obj.passed else "FAILED",
        elapsed_s,
        round_obj.stack_detected,
        passed_count,
        len(round_obj.checks),
    )
    for chk in round_obj.checks:
        logger.info(
            "[verify]   [%s] %s (exit=%d, %.1fs)",
            "PASS" if chk.passed else "FAIL",
            chk.name,
            chk.exit_code,
            chk.duration_ms / 1000.0,
        )


def _record_in_ledger(ledger_path: Path | None, manifest: dict[str, Any], summary: Any) -> None:
    """Append this run to the project ledger. Never hides the run's own result or error."""
    if ledger_path is None:
        return
    try:
        append_ledger(
            ledger_path,
            ledger_entry(
                run_id=str(manifest["run_id"]),
                mode=str(manifest.get("mode", "plan")),
                spec_path=str(manifest.get("spec_path", "")),
                status=str(manifest.get("status", "unknown")),
                summary=summary,
                created_at=manifest.get("created_at"),
                completed_at=manifest.get("completed_at") or datetime.now(UTC).isoformat(),
                local_model=manifest.get("local_model"),
                builder_backend=manifest.get("builder_backend"),
                fix_rounds=int(manifest.get("fix_rounds") or 0),
            ),
        )
    except OSError as exc:
        logger.warning("Could not append to token ledger %s: %s", ledger_path, exc)


def _run_clarifications(
    out: Path,
    manifest: dict[str, Any],
    spec: ParsedSpec,
    report: ResearchReport | None,
    *,
    interactive_clarify: bool,
    ask_fn: Callable[[str], str] | None,
    clarification_answers: dict[str, str] | None,
) -> tuple[ParsedSpec, ClarificationReport | None]:
    questions = collect_clarifying_questions(spec, report)
    if not questions:
        logger.info("[clarify] No clarifying questions needed")
        publish("stage", "clarify", "skipped", reason="No clarifying questions needed")
        return spec, None
    will_prompt = ask_fn is not None or (interactive_clarify and sys.stdin.isatty())
    if clarification_answers:
        answered_keys = {
            str(k).strip().lower()
            for k, v in clarification_answers.items()
            if str(v).strip()
        }
        all_prefilled = all(
            (clarification_answers.get(q.question) or "").strip()
            or q.question.strip().lower() in answered_keys
            or str(idx) in answered_keys
            for idx, q in enumerate(questions, 1)
        )
        mode = "prefilled" if (all_prefilled or not will_prompt) else "prefilled + interactive"
    else:
        mode = "interactive" if will_prompt else "non-interactive"
    logger.info("[clarify] %d clarifying question(s) (%s)", len(questions), mode)
    publish(
        "stage",
        "clarify",
        "waiting_input" if mode in ("interactive", "prefilled + interactive") else "running",
        total=len(questions),
        mode=mode,
        questions=[q.question for q in questions][:30],
    )
    clarifications = clarify_with_user(
        questions,
        ask_fn=ask_fn,
        prefilled_answers=clarification_answers,
        interactive=interactive_clarify,
    )
    (out / "clarifications.json").write_text(
        clarifications.model_dump_json(indent=2), encoding="utf-8"
    )
    answered_count = sum(1 for item in clarifications.items if item.answer.strip())
    manifest["clarifications_count"] = len(clarifications.items)
    manifest["clarifications_answered"] = answered_count
    manifest["stages"]["clarify"] = "completed"
    if answered_count > 0:
        spec = apply_clarifications_to_spec(spec, clarifications)
        (out / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    _write_manifest(out, manifest)
    logger.info("[clarify] Done — %d/%d answered", answered_count, len(clarifications.items))
    publish(
        "stage",
        "clarify",
        "passed",
        answered=answered_count,
        total=len(clarifications.items),
        items=[
            {"question": i.question, "answer": i.answer, "requirement_id": i.requirement_id}
            for i in clarifications.items
        ][:30],
    )
    return spec, clarifications


_P = ParamSpec("_P")


def _records_run_events(
    fn: Callable[_P, Coroutine[Any, Any, Path]],
) -> Callable[_P, Coroutine[Any, Any, Path]]:
    """Every plan/build run writes `runs/<id>/events.jsonl`, with or without `--ui` (B1)."""

    @functools.wraps(fn)
    async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> Path:
        with ensure_persistent_bus():
            return await fn(*args, **kwargs)

    return wrapper


@_records_run_events
async def run_plan(
    spec_path: Path,
    out_root: Path,
    config_path: Path | None = None,
    router: ModelRouter | None = None,
    ledger_path: Path | None = None,
    *,
    interactive_clarify: bool = False,
    ask_fn: Callable[[str], str] | None = None,
    clarification_answers: dict[str, str] | None = None,
    generate_e2e: bool | None = None,
) -> Path:
    if not spec_path.is_file():
        raise FileNotFoundError(f"Specification file not found: {spec_path}")
    raw_spec = spec_path.read_text(encoding="utf-8").strip()
    if not raw_spec:
        raise ValueError("Specification file is empty")

    active_router = router if router is not None else ModelRouter(config_path)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    # Preserve input spec immediately so failed runs remain auditable.
    (out / "spec.md").write_text(raw_spec + "\n", encoding="utf-8")

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "mode": "plan",
        "status": "running",
        "created_at": datetime.now(UTC).isoformat(),
        "spec_path": str(spec_path),
        "stages": {},
    }
    _write_manifest(out, manifest)
    run_started = time.monotonic()
    failed = False
    error_text: str | None = None
    logger.info("Atlas plan started: run_id=%s spec=%s out=%s", run_id, spec_path, out)
    if publishing():
        planned_e2e = (
            generate_e2e if generate_e2e is not None else active_router.require_e2e_tests
        )
        publish(
            "run",
            "run",
            "running",
            run_id=run_id,
            mode="plan",
            spec_path=str(spec_path),
            out_dir=str(out.resolve()),
            flow=_flow_description(
                active_router,
                skip_research=False,
                use_e2e=bool(planned_e2e),
                max_fix_rounds=0,
                local_model=None,
                from_run=None,
            ),
        )
        publish("stage", "run", "passed", spec_path=str(spec_path), run_id=run_id)

    try:
        stage_started = time.monotonic()
        logger.info(
            "[parse] Parsing specification (%s)...",
            role_target_label(active_router, "parser"),
        )
        publish("stage", "parse", "running", target=role_target_label(active_router, "parser"))
        spec = await parse_spec(active_router, raw_spec)
        manifest["stages"]["parse"] = "completed"
        (out / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        _write_manifest(out, manifest)
        functional_count = sum(1 for r in spec.requirements if r.kind == "functional")
        logger.info(
            "[parse] Done in %s — %d requirement(s) (%d functional), %d open question(s)",
            _fmt_elapsed(stage_started),
            len(spec.requirements),
            functional_count,
            len(spec.open_questions),
        )
        publish(
            "stage",
            "parse",
            "passed",
            requirements=len(spec.requirements),
            functional=functional_count,
            open_questions=len(spec.open_questions),
            summary=spec.summary,
            requirement_titles={r.id: r.title for r in spec.requirements},
        )

        stage_started = time.monotonic()
        logger.info(
            "[research] Researching %d requirement(s) (%s)...",
            len(spec.requirements),
            role_target_label(active_router, "researcher"),
        )
        publish(
            "stage",
            "research",
            "running",
            target=role_target_label(active_router, "researcher"),
            total=len(spec.requirements),
        )
        report = await research(active_router, spec)
        manifest["stages"]["research"] = "completed"
        manifest["research_notes_count"] = len(report.notes)
        manifest["research_failures_count"] = len(report.failures)
        (out / "research.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        _write_manifest(out, manifest)
        logger.info(
            "[research] Done in %s — %d note(s), %d failure(s)",
            _fmt_elapsed(stage_started),
            len(report.notes),
            len(report.failures),
        )
        publish(
            "stage",
            "research",
            "partial" if report.failures else "passed",
            notes=len(report.notes),
            failures=len(report.failures),
        )

        spec, clarifications = _run_clarifications(
            out,
            manifest,
            spec,
            report,
            interactive_clarify=interactive_clarify,
            ask_fn=ask_fn,
            clarification_answers=clarification_answers,
        )

        stage_started = time.monotonic()
        logger.info(
            "[judge] Judging architecture decisions for %d requirement(s) (%s)...",
            len(spec.requirements),
            role_target_label(active_router, "judge"),
        )
        publish(
            "stage",
            "judge",
            "running",
            target=role_target_label(active_router, "judge"),
            total=len(spec.requirements),
        )
        plan = await judge(active_router, spec, report)
        plan_hash = plan.content_sha256()
        manifest["stages"]["judge"] = "completed"
        manifest["plan_sha256"] = plan_hash
        (out / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        logger.info(
            "[judge] Done in %s — %d decision(s), %d task(s), %d risk(s)",
            _fmt_elapsed(stage_started),
            len(plan.decisions),
            len(plan.tasks),
            len(plan.risks),
        )
        publish(
            "stage",
            "judge",
            "passed",
            decisions=len(plan.decisions),
            tasks=len(plan.tasks),
            risks=len(plan.risks),
            picks={d.requirement_id: d.pick for d in plan.decisions},
        )

        e2e_suite: E2ETestSuite | None = None
        use_e2e = (
            generate_e2e
            if generate_e2e is not None
            else active_router.require_e2e_tests
        )
        if use_e2e:
            stage_started = time.monotonic()
            logger.info("[e2e] Generating authoritative E2E product tests...")
            publish(
                "stage",
                "e2e_tests",
                "running",
                target=role_target_label(active_router, "e2e"),
            )
            e2e_suite = await generate_e2e_tests(
                active_router,
                spec,
                report,
                plan,
                clarifications,
                raw_spec=raw_spec,
            )
            (out / "e2e_tests.json").write_text(
                e2e_suite.model_dump_json(indent=2), encoding="utf-8"
            )
            manifest["stages"]["e2e_tests"] = "completed"
            manifest["e2e_verifiable"] = e2e_suite.verifiable
            manifest["e2e_test_files"] = [f.path for f in e2e_suite.files]
            _write_manifest(out, manifest)
            _publish_e2e(e2e_suite)
            if e2e_suite.verifiable:
                e2e_desc = ", ".join(f.path for f in e2e_suite.files) or "no files"
                logger.info(
                    "[e2e] Done in %s — verifiable (%s)", _fmt_elapsed(stage_started), e2e_desc
                )
            else:
                logger.info(
                    "[e2e] Done in %s — marked unverifiable (%s)",
                    _fmt_elapsed(stage_started),
                    e2e_suite.unverifiable_reason or "unspecified",
                )
        else:
            publish("stage", "e2e_tests", "skipped")

        rendered = render_plan(
            plan,
            run_id=run_id,
            plan_sha256=plan_hash,
            research_failures=report.failures,
            clarifications=clarifications,
            e2e_suite=e2e_suite,
        )
        (out / "plan.md").write_text(rendered, encoding="utf-8")
        manifest["stages"]["render"] = "completed"
        logger.info("[plan] Rendered %s", out / "plan.md")

        manifest["status"] = "plan_ready"
        manifest["completed_at"] = datetime.now(UTC).isoformat()
    except Exception as exc:
        failed = True
        manifest["status"] = "failed"
        error_text = f"{type(exc).__name__}: {exc}"
        manifest["error"] = error_text
        logger.error(
            "[failed] Plan %s failed after %s: %s: %s",
            run_id,
            _fmt_elapsed(run_started),
            type(exc).__name__,
            exc,
        )
        raise
    finally:
        summary = summarize_usage(active_router.call_log)
        (out / "tokens.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        manifest["token_usage"] = summary.model_dump(mode="json", exclude={"calls"})
        manifest["model_calls"] = active_router.call_log
        _write_manifest(out, manifest)
        _record_in_ledger(ledger_path, manifest, summary)
        if not failed:
            logger.info(
                "[done] Plan ready in %s — %s (%s)",
                _fmt_elapsed(run_started),
                out / "plan.md",
                _fmt_usage_brief(summary),
            )
        if publishing():
            if not failed:
                publish("stage", "report", "passed", report=str(out / "plan.md"))
            publish(
                "run",
                "run",
                "failed" if failed else "passed",
                result=str(manifest.get("status") or "plan_ready"),
                error=error_text,
                elapsed_seconds=round(time.monotonic() - run_started, 1),
                usage={
                    "calls": summary.total_calls,
                    "tokens": summary.total_tokens,
                    "input_tokens": summary.prompt_tokens,
                    "output_tokens": summary.completion_tokens,
                    "cost_usd": summary.cost_usd,
                    "unpriced_calls": summary.unpriced_calls,
                    "api_cost_usd": summary.api_cost_usd,
                    "api_unestimated_calls": summary.api_unestimated_calls,
                },
            )

    return out


def _load_resumed_artifacts(
    from_run: Path,
) -> tuple[
    ParsedSpec,
    ResearchReport | None,
    ClarificationReport | None,
    Plan | None,
    E2ETestSuite | None,
]:
    if not from_run.is_dir():
        raise FileNotFoundError(f"Run directory not found: {from_run}")
    spec_file = from_run / "spec.json"
    if not spec_file.is_file():
        raise FileNotFoundError(f"Cannot resume from {from_run}: spec.json not found")
    spec = ParsedSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))
    research_file = from_run / "research.json"
    report_obj = (
        ResearchReport.model_validate_json(research_file.read_text(encoding="utf-8"))
        if research_file.is_file()
        else None
    )
    clar_file = from_run / "clarifications.json"
    clarifications = (
        ClarificationReport.model_validate_json(clar_file.read_text(encoding="utf-8"))
        if clar_file.is_file()
        else None
    )
    plan_file = from_run / "plan.json"
    plan = (
        Plan.model_validate_json(plan_file.read_text(encoding="utf-8"))
        if plan_file.is_file()
        else None
    )
    e2e_file = from_run / "e2e_tests.json"
    e2e_suite = (
        sanitize_e2e_suite_files(
            E2ETestSuite.model_validate_json(e2e_file.read_text(encoding="utf-8"))
        )
        if e2e_file.is_file()
        else None
    )
    return spec, report_obj, clarifications, plan, e2e_suite


@_records_run_events
async def run_build(
    spec_path: Path,
    out_root: Path,
    app_dir: Path,
    *,
    config_path: Path | None = None,
    router: ModelRouter | None = None,
    skip_research: bool = False,
    clean_app_dir: bool = False,
    max_fix_rounds: int | None = None,
    verify_fn: VerifyFn | None = None,
    report_out: Path | None = None,
    ledger_path: Path | None = None,
    local_model: str | None = None,
    interactive_clarify: bool = False,
    ask_fn: Callable[[str], str] | None = None,
    clarification_answers: dict[str, str] | None = None,
    generate_e2e: bool | None = None,
    from_run: Path | None = None,
) -> Path:
    """Run spec -> (optional research/plan) -> build -> verify/fix loop with token tracking."""
    if not spec_path.is_file():
        raise FileNotFoundError(f"Specification file not found: {spec_path}")
    raw_spec = spec_path.read_text(encoding="utf-8").strip()
    if not raw_spec:
        raise ValueError("Specification file is empty")

    resumed = _load_resumed_artifacts(from_run) if from_run is not None else None

    active_router = router if router is not None else ModelRouter(config_path)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    (out / "spec.md").write_text(raw_spec + "\n", encoding="utf-8")
    run_ledger = RunLedger(out / "ledger.md", run_id=run_id, spec_path=str(spec_path))

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "mode": "build",
        "status": "running",
        "created_at": datetime.now(UTC).isoformat(),
        "spec_path": str(spec_path),
        "app_dir": str(app_dir),
        "stages": {},
    }
    if from_run is not None:
        manifest["resumed_from"] = str(from_run)
    _write_manifest(out, manifest)
    run_started = time.monotonic()
    logger.info("Atlas build started: run_id=%s spec=%s app_dir=%s", run_id, spec_path, app_dir)
    if publishing():
        planned_e2e = (
            generate_e2e if generate_e2e is not None else active_router.require_e2e_tests
        )
        publish(
            "run",
            "run",
            "running",
            run_id=run_id,
            mode="build",
            spec_path=str(spec_path),
            app_dir=str(app_dir),
            out_dir=str(out.resolve()),
            from_run=str(from_run) if from_run is not None else None,
            flow=_flow_description(
                active_router,
                skip_research=skip_research,
                use_e2e=bool(planned_e2e),
                max_fix_rounds=(
                    max_fix_rounds
                    if max_fix_rounds is not None
                    else active_router.max_fix_rounds
                ),
                local_model=local_model,
                from_run=from_run,
            ),
        )
        publish("stage", "run", "passed", spec_path=str(spec_path), run_id=run_id)

    spec: ParsedSpec | None = None
    plan: Plan | None = None
    report_obj: ResearchReport | None = None
    clarifications: ClarificationReport | None = None
    e2e_suite: E2ETestSuite | None = None
    rendered_plan: str | None = None
    generated_app: GeneratedApp | WorkspaceBuildResult | None = None
    verification: VerificationReport | None = None
    rounds: list[VerificationRound] = []
    fix_attempt = 0
    latest_review: Review | None = None
    written_files: list[str] = []
    tracked_files: set[str] = set()
    error_text: str | None = None
    open_failures: list[dict[str, Any]] = []

    try:
        use_e2e = (
            generate_e2e
            if generate_e2e is not None
            else active_router.require_e2e_tests
        )

        if resumed is not None:
            spec, report_obj, clarifications, plan, e2e_suite = resumed
            manifest["stages"]["parse"] = "reused"
            (out / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

            if report_obj is not None:
                manifest["stages"]["research"] = "reused"
                manifest["research_notes_count"] = len(report_obj.notes)
                manifest["research_failures_count"] = len(report_obj.failures)
                (out / "research.json").write_text(
                    report_obj.model_dump_json(indent=2), encoding="utf-8"
                )
            else:
                manifest["stages"]["research"] = "skipped"

            if clarifications is not None:
                manifest["stages"]["clarify"] = "reused"
                manifest["clarifications_count"] = len(clarifications.items)
                manifest["clarifications_answered"] = sum(
                    1 for item in clarifications.items if item.answer.strip()
                )
                (out / "clarifications.json").write_text(
                    clarifications.model_dump_json(indent=2), encoding="utf-8"
                )

            if plan is not None:
                plan_hash = plan.content_sha256()
                manifest["stages"]["judge"] = "reused"
                manifest["plan_sha256"] = plan_hash
                (out / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
            else:
                manifest["stages"]["judge"] = "skipped"

            functional_count = sum(1 for r in spec.requirements if r.kind == "functional")
            publish(
                "stage",
                "parse",
                "reused",
                from_run=str(from_run),
                requirements=len(spec.requirements),
                functional=functional_count,
                open_questions=len(spec.open_questions),
                summary=spec.summary,
                requirement_titles={r.id: r.title for r in spec.requirements},
            )
            if report_obj is not None:
                publish(
                    "stage",
                    "research",
                    "reused",
                    from_run=str(from_run),
                    notes=len(report_obj.notes),
                    failures=len(report_obj.failures),
                    total=len(spec.requirements),
                )
            else:
                publish("stage", "research", "skipped", from_run=str(from_run))
            if clarifications is not None:
                publish(
                    "stage",
                    "clarify",
                    "reused",
                    from_run=str(from_run),
                    answered=manifest.get("clarifications_answered", 0),
                    total=len(clarifications.items),
                    items=[
                        {
                            "question": i.question,
                            "answer": i.answer,
                            "requirement_id": i.requirement_id,
                        }
                        for i in clarifications.items
                    ][:30],
                )
            else:
                publish("stage", "clarify", "skipped", from_run=str(from_run))
            if plan is not None:
                publish(
                    "stage",
                    "judge",
                    "reused",
                    from_run=str(from_run),
                    decisions=len(plan.decisions),
                    tasks=len(plan.tasks),
                    risks=len(plan.risks),
                    picks={d.requirement_id: d.pick for d in plan.decisions},
                )
            else:
                publish("stage", "judge", "skipped", from_run=str(from_run))
            if not use_e2e:
                e2e_suite = None
                publish("stage", "e2e_tests", "skipped", from_run=str(from_run))
            elif e2e_suite is not None:
                manifest["stages"]["e2e_tests"] = "reused"
                publish(
                    "stage",
                    "e2e_tests",
                    "reused",
                    from_run=str(from_run),
                    verifiable=e2e_suite.verifiable,
                    test_files=[f.path for f in e2e_suite.files],
                    reason=e2e_suite.unverifiable_reason or "",
                    interface=e2e_suite.product_interface,
                )
                manifest["e2e_verifiable"] = e2e_suite.verifiable
                manifest["e2e_test_files"] = [f.path for f in e2e_suite.files]
                (out / "e2e_tests.json").write_text(
                    e2e_suite.model_dump_json(indent=2), encoding="utf-8"
                )
            else:
                stage_started = time.monotonic()
                logger.info("[e2e] Generating authoritative E2E product tests...")
                publish(
                    "stage",
                    "e2e_tests",
                    "running",
                    target=role_target_label(active_router, "e2e"),
                )
                e2e_suite = await generate_e2e_tests(
                    active_router,
                    spec,
                    report_obj,
                    plan,
                    clarifications,
                    raw_spec=raw_spec,
                )
                (out / "e2e_tests.json").write_text(
                    e2e_suite.model_dump_json(indent=2), encoding="utf-8"
                )
                manifest["stages"]["e2e_tests"] = "completed"
                manifest["e2e_verifiable"] = e2e_suite.verifiable
                manifest["e2e_test_files"] = [f.path for f in e2e_suite.files]
                _publish_e2e(e2e_suite)
                if e2e_suite.verifiable:
                    e2e_desc = ", ".join(f.path for f in e2e_suite.files) or "no files"
                    logger.info(
                        "[e2e] Done in %s — verifiable (%s)",
                        _fmt_elapsed(stage_started),
                        e2e_desc,
                    )
                else:
                    logger.info(
                        "[e2e] Done in %s — marked unverifiable (%s)",
                        _fmt_elapsed(stage_started),
                        e2e_suite.unverifiable_reason or "unspecified",
                    )

            if plan is not None:
                rendered_plan = render_plan(
                    plan,
                    run_id=run_id,
                    plan_sha256=plan.content_sha256(),
                    research_failures=report_obj.failures if report_obj else [],
                    clarifications=clarifications,
                    e2e_suite=e2e_suite,
                )
                (out / "plan.md").write_text(rendered_plan, encoding="utf-8")

            _write_manifest(out, manifest)
            logger.info(
                "[resume] Reused planning artifacts from %s "
                "(%d requirement(s), plan=%s, e2e=%s)",
                from_run,
                len(spec.requirements),
                bool(plan),
                bool(e2e_suite),
            )
        else:
            stage_started = time.monotonic()
            logger.info(
                "[parse] Parsing specification (%s)...",
                role_target_label(active_router, "parser"),
            )
            publish(
                "stage", "parse", "running", target=role_target_label(active_router, "parser")
            )
            spec = await parse_spec(active_router, raw_spec)
            manifest["stages"]["parse"] = "completed"
            (out / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            _write_manifest(out, manifest)
            functional_count = sum(1 for r in spec.requirements if r.kind == "functional")
            logger.info(
                "[parse] Done in %s — %d requirement(s) (%d functional), %d open question(s)",
                _fmt_elapsed(stage_started),
                len(spec.requirements),
                functional_count,
                len(spec.open_questions),
            )
            publish(
                "stage",
                "parse",
                "passed",
                requirements=len(spec.requirements),
                functional=functional_count,
                open_questions=len(spec.open_questions),
                summary=spec.summary,
                requirement_titles={r.id: r.title for r in spec.requirements},
            )

            if skip_research:
                manifest["stages"]["research"] = "skipped"
                manifest["stages"]["judge"] = "skipped"
                logger.info("[research] Skipped (--skip-research)")
                logger.info("[judge] Skipped (--skip-research)")
                publish("stage", "research", "skipped", reason="--skip-research")
                publish("stage", "judge", "skipped", reason="--skip-research")
                spec, clarifications = _run_clarifications(
                    out,
                    manifest,
                    spec,
                    None,
                    interactive_clarify=interactive_clarify,
                    ask_fn=ask_fn,
                    clarification_answers=clarification_answers,
                )
                if use_e2e:
                    stage_started = time.monotonic()
                    logger.info("[e2e] Generating authoritative E2E product tests...")
                    publish(
                        "stage",
                        "e2e_tests",
                        "running",
                        target=role_target_label(active_router, "e2e"),
                    )
                    e2e_suite = await generate_e2e_tests(
                        active_router,
                        spec,
                        None,
                        None,
                        clarifications,
                        raw_spec=raw_spec,
                    )
                    (out / "e2e_tests.json").write_text(
                        e2e_suite.model_dump_json(indent=2), encoding="utf-8"
                    )
                    manifest["stages"]["e2e_tests"] = "completed"
                    manifest["e2e_verifiable"] = e2e_suite.verifiable
                    manifest["e2e_test_files"] = [f.path for f in e2e_suite.files]
                    _write_manifest(out, manifest)
                    _publish_e2e(e2e_suite)
                    if e2e_suite.verifiable:
                        e2e_desc = ", ".join(f.path for f in e2e_suite.files) or "no files"
                        logger.info(
                            "[e2e] Done in %s — verifiable (%s)",
                            _fmt_elapsed(stage_started),
                            e2e_desc,
                        )
                    else:
                        logger.info(
                            "[e2e] Done in %s — marked unverifiable (%s)",
                            _fmt_elapsed(stage_started),
                            e2e_suite.unverifiable_reason or "unspecified",
                        )
            else:
                stage_started = time.monotonic()
                logger.info(
                    "[research] Researching %d requirement(s) (%s)...",
                    len(spec.requirements),
                    role_target_label(active_router, "researcher"),
                )
                publish(
                    "stage",
                    "research",
                    "running",
                    target=role_target_label(active_router, "researcher"),
                    total=len(spec.requirements),
                )
                report_obj = await research(active_router, spec)
                manifest["stages"]["research"] = "completed"
                manifest["research_notes_count"] = len(report_obj.notes)
                manifest["research_failures_count"] = len(report_obj.failures)
                (out / "research.json").write_text(
                    report_obj.model_dump_json(indent=2), encoding="utf-8"
                )
                _write_manifest(out, manifest)
                logger.info(
                    "[research] Done in %s — %d note(s), %d failure(s)",
                    _fmt_elapsed(stage_started),
                    len(report_obj.notes),
                    len(report_obj.failures),
                )
                publish(
                    "stage",
                    "research",
                    "partial" if report_obj.failures else "passed",
                    notes=len(report_obj.notes),
                    failures=len(report_obj.failures),
                )

                spec, clarifications = _run_clarifications(
                    out,
                    manifest,
                    spec,
                    report_obj,
                    interactive_clarify=interactive_clarify,
                    ask_fn=ask_fn,
                    clarification_answers=clarification_answers,
                )

                stage_started = time.monotonic()
                logger.info(
                    "[judge] Judging architecture decisions for %d requirement(s) (%s)...",
                    len(spec.requirements),
                    role_target_label(active_router, "judge"),
                )
                publish(
                    "stage",
                    "judge",
                    "running",
                    target=role_target_label(active_router, "judge"),
                    total=len(spec.requirements),
                )
                plan = await judge(active_router, spec, report_obj)
                plan_hash = plan.content_sha256()
                manifest["stages"]["judge"] = "completed"
                manifest["plan_sha256"] = plan_hash
                (out / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
                logger.info(
                    "[judge] Done in %s — %d decision(s), %d task(s), %d risk(s)",
                    _fmt_elapsed(stage_started),
                    len(plan.decisions),
                    len(plan.tasks),
                    len(plan.risks),
                )
                publish(
                    "stage",
                    "judge",
                    "passed",
                    decisions=len(plan.decisions),
                    tasks=len(plan.tasks),
                    risks=len(plan.risks),
                    picks={d.requirement_id: d.pick for d in plan.decisions},
                )

                if use_e2e:
                    stage_started = time.monotonic()
                    logger.info("[e2e] Generating authoritative E2E product tests...")
                    publish(
                        "stage",
                        "e2e_tests",
                        "running",
                        target=role_target_label(active_router, "e2e"),
                    )
                    e2e_suite = await generate_e2e_tests(
                        active_router,
                        spec,
                        report_obj,
                        plan,
                        clarifications,
                        raw_spec=raw_spec,
                    )
                    (out / "e2e_tests.json").write_text(
                        e2e_suite.model_dump_json(indent=2), encoding="utf-8"
                    )
                    manifest["stages"]["e2e_tests"] = "completed"
                    manifest["e2e_verifiable"] = e2e_suite.verifiable
                    manifest["e2e_test_files"] = [f.path for f in e2e_suite.files]
                    _publish_e2e(e2e_suite)
                    if e2e_suite.verifiable:
                        e2e_desc = ", ".join(f.path for f in e2e_suite.files) or "no files"
                        logger.info(
                            "[e2e] Done in %s — verifiable (%s)",
                            _fmt_elapsed(stage_started),
                            e2e_desc,
                        )
                    else:
                        logger.info(
                            "[e2e] Done in %s — marked unverifiable (%s)",
                            _fmt_elapsed(stage_started),
                            e2e_suite.unverifiable_reason or "unspecified",
                        )

                rendered_plan = render_plan(
                    plan,
                    run_id=run_id,
                    plan_sha256=plan_hash,
                    research_failures=report_obj.failures,
                    clarifications=clarifications,
                    e2e_suite=e2e_suite,
                )
                (out / "plan.md").write_text(rendered_plan, encoding="utf-8")
                _write_manifest(out, manifest)
                logger.info("[plan] Rendered %s", out / "plan.md")

        builder_backend = active_router.backend_for("builder")
        builder_type = str(builder_backend.get("type") or "openrouter")
        manifest["build_mode"] = builder_type
        manifest["builder_backend"] = builder_type
        stage_started = time.monotonic()
        target_label = (
            f"local/{local_model}"
            if (builder_type == "local_harness" and local_model)
            else role_target_label(active_router, "builder")
        )
        logger.info(
            "[build] Building product in %s (backend=%s, target=%s)...",
            app_dir,
            builder_type,
            target_label,
        )
        for planned_stage in ("research", "clarify", "judge", "e2e_tests"):
            if planned_stage not in manifest["stages"]:
                publish("stage", planned_stage, "skipped")
        publish("stage", "build", "running", backend=builder_type, target=target_label)
        if builder_type in ("local_harness", "harness"):
            generated_app = await build_app_workspace(
                active_router,
                spec,
                app_dir,
                plan,
                raw_spec=raw_spec,
                clean=clean_app_dir,
                local_model_override=local_model,
                e2e_suite=e2e_suite,
                plan_markdown=rendered_plan,
                clarifications=clarifications,
            )
            written_files = list(generated_app.files_snapshot)
            if builder_type == "local_harness":
                if generated_app.harness in ("antigravity_sdk", "local_openai"):
                    manifest["local_model"] = generated_app.model
                else:
                    # The local model could not finish; a cloud model built the product.
                    manifest["build_offloaded_to"] = generated_app.model
                    manifest["build_offload_harness"] = generated_app.harness
        else:
            publish(
                "attempt",
                "build",
                "running",
                attempt="builder",
                phase="building",
                provider=builder_type,
                model=target_label,
            )
            try:
                generated_app = await build_app(
                    active_router,
                    spec,
                    plan,
                    raw_spec=raw_spec,
                    e2e_suite=e2e_suite,
                )
            except Exception as exc:
                publish(
                    "attempt",
                    "build",
                    "failed",
                    attempt="builder",
                    provider=builder_type,
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            written_files = materialize_files(app_dir, generated_app.files, clean=clean_app_dir)
            publish(
                "attempt",
                "build",
                "passed",
                attempt="builder",
                provider=builder_type,
                model=target_label,
                files=len(written_files),
            )

        if e2e_suite is not None and e2e_suite.files:
            e2e_written = materialize_files(app_dir, e2e_suite.files, clean=False)
            tracked_files.update(e2e_written)

        manifest["stages"]["build"] = "completed"
        if isinstance(generated_app, WorkspaceBuildResult) and generated_app.available_skills:
            manifest["builder_available_skills"] = list(generated_app.available_skills)
            manifest["builder_used_skills"] = list(generated_app.used_skills)
            manifest["builder_skills_mode"] = generated_app.skills_mode
        (out / "build.json").write_text(generated_app.model_dump_json(indent=2), encoding="utf-8")
        tracked_files.update(written_files)
        _write_manifest(out, manifest)
        model_note = (
            f", model={generated_app.model}"
            if isinstance(generated_app, WorkspaceBuildResult)
            else ""
        )
        skills_note = (
            f", skills={','.join(generated_app.used_skills)}"
            if isinstance(generated_app, WorkspaceBuildResult) and generated_app.used_skills
            else ""
        )
        logger.info(
            "[build] Done in %s — %d file(s) written%s%s",
            _fmt_elapsed(stage_started),
            len(written_files),
            model_note,
            skills_note,
        )
        publish(
            "stage",
            "build",
            "passed",
            files=len(written_files),
            model=generated_app.model if isinstance(generated_app, WorkspaceBuildResult) else None,
            harness=(
                generated_app.harness if isinstance(generated_app, WorkspaceBuildResult) else None
            ),
            offloaded_to=manifest.get("build_offloaded_to"),
            available_skills=(
                list(generated_app.available_skills)
                if isinstance(generated_app, WorkspaceBuildResult)
                else []
            ),
            used_skills=(
                list(generated_app.used_skills)
                if isinstance(generated_app, WorkspaceBuildResult)
                else []
            ),
            skills_mode=(
                generated_app.skills_mode
                if isinstance(generated_app, WorkspaceBuildResult)
                else None
            ),
            summary=generated_app.summary[:600],
        )

        rounds_limit = (
            max_fix_rounds if max_fix_rounds is not None else active_router.max_fix_rounds
        )
        # Review findings have a separate budget from automated verification fixes.
        review_rounds_limit = active_router.max_review_fix_rounds

        product_repo = (
            ProductRepo.open_or_init(app_dir) if active_router.product_history else None
        )
        last_good_sha: str | None = None
        if product_repo is not None:
            last_good_sha = product_repo.commit(
                f"build: product for {spec_path.name} [run {run_id}]"
            )
            manifest["product_history"] = {
                "path": str(app_dir),
                "base": last_good_sha,
                "head": last_good_sha,
                "reverted_rounds": [],
            }
            logger.info("[history] Product history at %s (build commit %s)", app_dir,
                        (last_good_sha or "?")[:7])

        functional_ids = [r.id for r in spec.requirements if r.kind == "functional"]
        check_coverage = active_router.require_requirement_tests and bool(functional_ids)
        check_contract = active_router.require_product_contract
        check_hygiene = active_router.test_hygiene_check
        e2e_paths = [f.path for f in e2e_suite.files] if e2e_suite is not None else []
        e2e_expected_hashes = (
            e2e_file_hashes(e2e_suite.files) if e2e_suite is not None else {}
        )
        e2e_norm_set = set(e2e_expected_hashes)
        e2e_guard = {p.casefold() for p in e2e_norm_set}

        async def _run_verify() -> tuple[str, list[CheckResult]]:
            if verify_fn is not None:
                stack, found_checks = await verify_fn(app_dir)
            else:
                stack, found_checks = await verify_app(
                    app_dir,
                    timeout_seconds=active_router.verify_timeout_seconds,
                    lint_exclude=sorted(e2e_norm_set) or None,
                )
            if check_coverage:
                found_checks = [*found_checks, check_requirement_coverage(app_dir, functional_ids)]
            if check_contract:
                found_checks = [*found_checks, check_product_contract(app_dir)]
            if check_hygiene:
                found_checks = [
                    *found_checks,
                    check_test_hygiene(app_dir, exclude=sorted(e2e_norm_set)),
                ]
            if e2e_suite is not None:
                found_checks = [
                    *found_checks,
                    check_e2e_tests(
                        app_dir,
                        e2e_paths,
                        verifiable=e2e_suite.verifiable,
                        unverifiable_reason=e2e_suite.unverifiable_reason,
                        expected_hashes=e2e_expected_hashes,
                    ),
                ]
            return stack, found_checks

        round_num = 1
        verify_started = time.monotonic()
        logger.info("[verify] Round %d: running verification checks in %s...", round_num, app_dir)
        publish("stage", "verify", "running", round=round_num)
        stack_detected, checks = await _run_verify()
        current_round = VerificationRound(
            round_number=round_num,
            passed=bool(checks) and all(c.passed for c in checks),
            stack_detected=stack_detected,
            checks=checks,
        )
        rounds.append(current_round)
        _log_verification_round(current_round, time.monotonic() - verify_started)

        previous_diagnoses: list[str] = []
        tracker = FailureTracker(
            sorted(e2e_norm_set), stuck_after=active_router.stuck_after_rounds
        )
        tracker.record(current_round)
        last_good_round = current_round
        escalated = False
        last_chance_used = False
        review_sha: str | None = None
        effective_limit = rounds_limit
        review_fix_rounds = 0
        pending_sup_check: CheckResult | None = None
        supervisor_enabled = bool(active_router.backend_for("supervisor").get("enabled", False))
        while fix_attempt <= effective_limit:
            if current_round.passed and supervisor_enabled:
                if pending_sup_check is not None:
                    current_round.checks = [*current_round.checks, pending_sup_check]
                    current_round.passed = False
                    pending_sup_check = None
                else:
                    sup_started = time.monotonic()
                    rnames = ", ".join(
                        str(r.get("name") or r.get("provider") or "reviewer")
                        for r in active_router.supervisor_reviewers()
                    )
                    logger.info("[supervisor] Running acceptance review (%s)...", rnames)
                    publish("stage", "supervisor", "running", reviewers=rnames.split(", "))
                    rereview: dict[str, Any] = {}
                    if latest_review is not None and not latest_review.approved:
                        rereview["open_findings"] = list(latest_review.issues)
                        if previous_diagnoses:
                            rereview["fix_diagnosis"] = previous_diagnoses[-1]
                        head_sha = product_repo.head() if product_repo is not None else None
                        if product_repo is not None and review_sha and head_sha:
                            rereview["fix_diff"] = product_repo.diff(review_sha, head_sha)
                    review = await supervise_app(
                        active_router, spec, app_dir, current_round, plan=plan, **rereview
                    )
                    latest_review = review
                    review_sha = product_repo.head() if product_repo is not None else None
                    if rereview:
                        run_ledger.note(
                            f"Supervisor re-review scoped to {len(rereview['open_findings'])} open "
                            f"finding(s){' and the fix diff' if 'fix_diff' in rereview else ''}"
                        )
                    (out / "supervisor_review.json").write_text(
                        review.model_dump_json(indent=2), encoding="utf-8"
                    )
                    manifest["supervisor_approved"] = review.approved
                    manifest["supervisor_reviewers"] = [v.reviewer for v in review.reviewers]
                    if review.reviewer_failures:
                        manifest["supervisor_reviewer_failures"] = list(review.reviewer_failures)
                        for failure in review.reviewer_failures:
                            failed_name, _, failed_error = failure.partition(": ")
                            run_ledger.ruling(
                                f"supervisor verdict taken without reviewer '{failed_name}'",
                                f"that reviewer failed ({failed_error[:240]})",
                                "one fewer independent review of the product this round",
                            )
                    logger.info(
                        "[supervisor] Verdict in %s: %s (%d issue(s))",
                        _fmt_elapsed(sup_started),
                        "APPROVED" if review.approved else "CHANGES REQUESTED",
                        len(review.issues),
                    )
                    publish(
                        "stage",
                        "supervisor",
                        "passed" if review.approved else "partial",
                        approved=review.approved,
                        issues=review.issues[:30],
                        improvement_plan=review.improvement_plan[:30],
                    )
                    if review.approved:
                        break
                    reviewer_names = ", ".join(v.reviewer for v in review.reviewers)
                    sup_cmd = (
                        f"supervisor acceptance review ({reviewer_names})"
                        if reviewer_names
                        else "supervisor acceptance review"
                    )
                    stderr_sections: list[str] = []
                    if review.issues:
                        stderr_sections.append(
                            "Issues:\n" + "\n".join(f"- {item}" for item in review.issues)
                        )
                    if review.improvement_plan:
                        stderr_sections.append(
                            "Improvement plan:\n"
                            + "\n".join(
                                f"{idx}. {step}"
                                for idx, step in enumerate(review.improvement_plan, 1)
                            )
                        )
                    if review.requirement_notes:
                        stderr_sections.append(
                            "Requirement notes:\n"
                            + "\n".join(
                                f"- {req_id}: {note}"
                                for req_id, note in review.requirement_notes.items()
                            )
                        )
                    sup_stderr = "\n\n".join(stderr_sections) or review.summary
                    sup_check = CheckResult(
                        name="supervisor-review",
                        command=sup_cmd,
                        passed=False,
                        exit_code=1,
                        stdout=review.summary,
                        stderr=sup_stderr,
                    )
                    current_round.checks = [*current_round.checks, sup_check]
                    current_round.passed = False

            active_sup_check = next(
                (c for c in current_round.checks if c.name == "supervisor-review" and not c.passed),
                None,
            )
            has_review_failure = active_sup_check is not None
            if has_review_failure and review_fix_rounds >= review_rounds_limit:
                break
            if (
                not current_round.passed
                and has_review_failure
                and fix_attempt >= effective_limit
                and review_fix_rounds < review_rounds_limit
            ):
                effective_limit += 1

            if current_round.passed or fix_attempt >= effective_limit:
                break

            # A failure seen in two rounds in a row is stuck. A stuck code failure gets one
            # last-chance round (the stronger `fixer.escalate` model when configured, else
            # the next fixer); still stuck after that, or not fixable by editing product
            # code at all, and the loop stops and reports instead of burning rounds.
            stuck = tracker.stuck()
            if tracker.all_failing_stuck() and (
                tracker.all_stuck_unfixable() or last_chance_used
            ):
                manifest["fix_loop_stopped"] = "stuck"
                run_ledger.ruling(
                    f"stopped the fix loop after {fix_attempt} round(s)",
                    "every failing check failed the same way in consecutive rounds ("
                    + "; ".join(f"{s.check_name} [{s.kind}]" for s in stuck)
                    + ")",
                    "the product stays unverified; see Open failures for what to change",
                )
                logger.warning(
                    "[fix] Stopping the fix loop: every failing check has failed the same way "
                    "for %d+ rounds (%s); see Open failures in the report.",
                    active_router.stuck_after_rounds,
                    ", ".join(f"{s.check_name} [{s.kind}]" for s in stuck),
                )
                publish(
                    "stage", "fix", "failed", round=fix_attempt + 1, max_rounds=effective_limit,
                    error="stuck: " + "; ".join(s.fingerprint for s in stuck)[:600],
                )
                break
            last_chance = not last_chance_used and any(s.kind == "code" for s in stuck)
            if last_chance:
                last_chance_used = True
            escalate_now = (
                fixer_escalation_available(active_router)
                and not escalated
                and (last_chance or fix_attempt + 1 == effective_limit)
            )

            fix_attempt += 1
            if has_review_failure:
                review_fix_rounds += 1
            fix_started = time.monotonic()
            failing_names = ", ".join(c.name for c in current_round.checks if not c.passed)
            logger.info(
                "[fix] Round %d/%d: fixing [%s]%s...",
                fix_attempt,
                effective_limit,
                failing_names,
                " (escalated one tier up)" if escalate_now else "",
            )
            cur_fixer = fixer_model_for_round(active_router, fix_attempt, escalate=escalate_now)
            if escalate_now:
                escalated = True
                run_ledger.ruling(
                    f"fix round {fix_attempt} escalated to {cur_fixer}",
                    "a failure survived a round" if last_chance else "last fix round",
                    "a stronger, more expensive model for this round",
                )
            publish(
                "stage",
                "fix",
                "running",
                round=fix_attempt,
                max_rounds=effective_limit,
                failing=[c.name for c in current_round.checks if not c.passed],
                model=cur_fixer,
            )
            try:
                patch = await fix_app(
                    active_router,
                    spec,
                    app_dir,
                    current_round,
                    plan=plan,
                    fix_round=fix_attempt,
                    previous_diagnoses=list(previous_diagnoses),
                    protected_files=sorted(e2e_norm_set),
                    escalate=escalate_now,
                    stuck_failures=[s.fingerprint for s in stuck] or None,
                )
            except TokenBudgetExceededError:
                raise
            except FixerRequestError as fix_exc:
                # A round that returns no usable patch should not end a long run while rounds
                # remain: move on to the next round (the next fixer in the rotation, or the
                # same one again) and tell it what went wrong.
                if (
                    has_review_failure
                    and fix_attempt >= effective_limit
                    and review_fix_rounds < review_rounds_limit
                ):
                    effective_limit += 1
                elif fix_attempt >= effective_limit:
                    raise
                next_fixer = fixer_model_for_round(active_router, fix_attempt + 1)
                reason = (
                    str(fix_exc).removeprefix("Fixer request failed with ")
                    or type(fix_exc).__name__
                )
                logger.warning(
                    "[fix] Round %d/%d (%s) failed (%s); %s for round %d/%d.",
                    fix_attempt,
                    effective_limit,
                    cur_fixer,
                    reason,
                    f"rotating to {next_fixer}"
                    if next_fixer != cur_fixer
                    else f"retrying {next_fixer}",
                    fix_attempt + 1,
                    effective_limit,
                )
                publish(
                    "stage",
                    "fix",
                    "failed",
                    round=fix_attempt,
                    max_rounds=effective_limit,
                    model=cur_fixer,
                    error=reason,
                )
                hint = (
                    " Return only the files that must change, and keep each one short."
                    if "OutputTruncated" in reason
                    else ""
                )
                previous_diagnoses.append(
                    f"Round {fix_attempt} ({cur_fixer}) returned no usable patch "
                    f"({reason[:240]}).{hint}"
                )
                continue
            current_round.diagnosis = patch.diagnosis
            previous_diagnoses.append(patch.diagnosis)
            dropped_protected = [
                p.path for p in patch.files if normalize_rel_path(p.path).casefold() in e2e_guard
            ]
            safe_patch_files = [
                p
                for p in patch.files
                if normalize_rel_path(p.path).casefold() not in e2e_guard
            ]
            safe_deletes = [
                p for p in patch.delete_files if normalize_rel_path(p).casefold() not in e2e_guard
            ]
            if dropped_protected:
                logger.warning(
                    "[fix] Ignoring edits to protected E2E test file(s): %s",
                    ", ".join(dropped_protected),
                )
                run_ledger.ruling(
                    f"ignored fix round {fix_attempt}'s edits to {', '.join(dropped_protected)}",
                    "authoritative E2E tests may not be changed by the fixer",
                    "if an E2E test itself is wrong, it needs a human or a new E2E run",
                )
            updated = materialize_files(
                app_dir,
                safe_patch_files,
                clean=False,
                delete_files=safe_deletes,
            )
            if e2e_suite is not None and e2e_suite.files:
                materialize_files(app_dir, e2e_suite.files, clean=False)
            tracked_files.update(updated)
            tracked_files.difference_update(safe_deletes)
            diag_line = patch.diagnosis.splitlines()[0][:120] if patch.diagnosis else ""
            run_ledger.note(
                f"Fix round {fix_attempt}/{effective_limit} ({cur_fixer}): "
                f"{diag_line or 'no diagnosis'}"
            )
            if patch_lacks_evidence(patch):
                logger.warning(
                    "[fix] Round %d/%d patched without naming a root cause and its evidence",
                    fix_attempt,
                    effective_limit,
                )
                run_ledger.note(
                    f"Fix round {fix_attempt} gave no root cause/evidence for its patch"
                )
            round_sha = (
                product_repo.commit(f"fix round {fix_attempt}: {diag_line or 'patch'}")
                if product_repo is not None
                else None
            )
            logger.info(
                "[fix] Round %d/%d done in %s — updated %d file(s)%s",
                fix_attempt,
                effective_limit,
                _fmt_elapsed(fix_started),
                len(updated),
                f" — {diag_line}" if diag_line else "",
            )
            publish(
                "stage",
                "fix",
                "passed",
                round=fix_attempt,
                max_rounds=effective_limit,
                updated=updated[:50],
                diagnosis=patch.diagnosis[:1500],
            )

            round_num += 1
            verify_started = time.monotonic()
            logger.info(
                "[verify] Round %d: running verification checks in %s...", round_num, app_dir
            )
            publish("stage", "verify", "running", round=round_num)
            stack_detected, checks = await _run_verify()
            current_round = VerificationRound(
                round_number=round_num,
                passed=bool(checks) and all(c.passed for c in checks),
                stack_detected=stack_detected,
                checks=checks,
            )
            if active_sup_check is not None and not current_round.passed:
                # A review-directed fix can break automated checks. Keep the review request
                # attached so the fixer can recover both the check failure and review finding,
                # including when product history is disabled and there is nothing to revert.
                current_round.checks.append(active_sup_check)
            rounds.append(current_round)
            _log_verification_round(current_round, time.monotonic() - verify_started)

            before_failing = _failing_check_count(last_good_round)
            after_failing = _failing_check_count(current_round)
            if (
                product_repo is not None
                and last_good_sha is not None
                and after_failing > before_failing
                and product_repo.reset_to(last_good_sha)
            ):
                logger.warning(
                    "[fix] Round %d/%d made things worse (%d -> %d failing checks); "
                    "reverted the product to the previous round.",
                    fix_attempt,
                    effective_limit,
                    before_failing,
                    after_failing,
                )
                manifest["product_history"]["reverted_rounds"].append(fix_attempt)
                run_ledger.ruling(
                    f"reverted fix round {fix_attempt}",
                    f"it made things worse ({before_failing} -> {after_failing} failing checks)",
                    "that round's changes are discarded; the next round starts from before it",
                )
                previous_diagnoses.append(
                    f"Round {fix_attempt} made things worse ({before_failing} -> "
                    f"{after_failing} failing checks) and was reverted; take a different approach."
                )
                publish(
                    "stage", "fix", "failed", round=fix_attempt, max_rounds=effective_limit,
                    error=f"reverted: {before_failing} -> {after_failing} failing checks",
                )
                round_num += 1
                verify_started = time.monotonic()
                logger.info("[verify] Round %d: re-checking the reverted product...", round_num)
                stack_detected, checks = await _run_verify()
                current_round = VerificationRound(
                    round_number=round_num,
                    passed=bool(checks) and all(c.passed for c in checks),
                    stack_detected=stack_detected,
                    checks=checks,
                )
                rounds.append(current_round)
                _log_verification_round(current_round, time.monotonic() - verify_started)
                if (
                    active_sup_check is not None
                    and current_round.passed
                    and review_sha is not None
                    and product_repo.head() == review_sha
                ):
                    pending_sup_check = active_sup_check
            elif round_sha is not None:
                last_good_sha = round_sha
                last_good_round = current_round
            else:
                last_good_round = current_round
            tracker.record(current_round)

        manifest["fix_rounds"] = fix_attempt
        if product_repo is not None:
            manifest["product_history"]["head"] = product_repo.head()
        if not current_round.passed:
            open_failures = tracker.open_failures(previous_diagnoses)
        if open_failures:
            manifest["open_failures"] = open_failures

        verification = VerificationReport(
            passed=current_round.passed,
            stack_detected=current_round.stack_detected,
            rounds=rounds,
            final_checks=current_round.checks,
        )
        (out / "verification.json").write_text(
            verification.model_dump_json(indent=2), encoding="utf-8"
        )
        manifest["stages"]["verify"] = "completed"
        manifest["verification_passed"] = verification.passed
        publish(
            "stage",
            "verify",
            "passed" if verification.passed else "failed",
            rounds=len(rounds),
            fix_rounds=fix_attempt,
        )
        manifest["verification_rounds"] = len(rounds)
        manifest["status"] = "verified" if verification.passed else "verification_failed"
        manifest["completed_at"] = datetime.now(UTC).isoformat()
    except (asyncio.CancelledError, ClarificationCancelledError):
        # Cancelled from the interactive CLI (Ctrl+C / Esc): record it as such, not "running".
        manifest["status"] = "cancelled"
        manifest["completed_at"] = datetime.now(UTC).isoformat()
        logger.warning("[cancelled] Build %s cancelled after %s", run_id, _fmt_elapsed(run_started))
        raise
    except Exception as exc:
        manifest["status"] = "failed"
        error_text = f"{type(exc).__name__}: {exc}"
        manifest["error"] = error_text
        logger.error(
            "[failed] Build %s failed after %s: %s",
            run_id,
            _fmt_elapsed(run_started),
            error_text,
        )
        raise
    finally:
        _record_decisions(run_ledger, manifest, clarifications, plan, latest_review)
        token_summary = summarize_usage(active_router.call_log)
        (out / "tokens.json").write_text(
            token_summary.model_dump_json(indent=2), encoding="utf-8"
        )
        manifest["token_usage"] = token_summary.model_dump(mode="json", exclude={"calls"})
        manifest["model_calls"] = active_router.call_log
        sorted_files = sorted(tracked_files)
        manifest["generated_files"] = sorted_files
        if verification is None and rounds:
            last_round = rounds[-1]
            verification = VerificationReport(
                passed=False,
                stack_detected=last_round.stack_detected,
                rounds=rounds,
                final_checks=last_round.checks,
            )
            (out / "verification.json").write_text(
                verification.model_dump_json(indent=2), encoding="utf-8"
            )
            manifest["fix_rounds"] = fix_attempt
        if verification is not None:
            manifest["verification_passed"] = verification.passed
            manifest["verification_rounds"] = len(verification.rounds)
        report_md = render_run_report(
            run_id=run_id,
            spec_path=str(spec_path),
            status=str(manifest.get("status", "unknown")),
            spec=spec,
            generated_app=generated_app,
            verification=verification,
            token_summary=token_summary,
            written_files=sorted_files,
            app_dir=str(app_dir),
            error=error_text,
            supervisor_review=latest_review,
            clarifications=clarifications,
            e2e_suite=e2e_suite,
            open_failures=open_failures,
            rulings=run_ledger.rulings(),
            deferred_minors=run_ledger.minors(),
        )
        (out / "report.md").write_text(report_md, encoding="utf-8")
        if report_out is not None:
            report_out.parent.mkdir(parents=True, exist_ok=True)
            report_out.write_text(report_md, encoding="utf-8")
        _write_manifest(out, manifest)
        _record_in_ledger(ledger_path, manifest, token_summary)
        if error_text is None:
            logger.info(
                "[done] Build %s in %s — report=%s (%s)",
                manifest["status"],
                _fmt_elapsed(run_started),
                out / "report.md",
                _fmt_usage_brief(token_summary),
            )
        if publishing():
            final_status = str(manifest.get("status", "unknown"))
            publish("stage", "report", "passed", report=str(out / "report.md"))
            publish(
                "run",
                "run",
                {"verified": "passed", "verification_failed": "failed", "failed": "failed"}.get(
                    final_status, "cancelled"
                ),
                result=final_status,
                error=error_text,
                elapsed_seconds=round(time.monotonic() - run_started, 1),
                usage={
                    "calls": token_summary.total_calls,
                    "tokens": token_summary.total_tokens,
                    "input_tokens": token_summary.prompt_tokens,
                    "output_tokens": token_summary.completion_tokens,
                    "cost_usd": token_summary.cost_usd,
                    "unpriced_calls": token_summary.unpriced_calls,
                    "api_cost_usd": token_summary.api_cost_usd,
                    "api_unestimated_calls": token_summary.api_unestimated_calls,
                },
            )

    return out


def record_approval(
    run_dir: Path,
    *,
    plan_sha256: str,
    approved_by: str,
    source: Literal["cli", "api", "telegram", "github"] = "api",
    notes: str | None = None,
) -> ApprovalRecord:
    """Record an explicit human approval bound to the run's exact plan SHA-256."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") not in ("plan_ready", "approved"):
        raise ValueError(
            f"Run '{manifest.get('run_id')}' is not ready for approval "
            f"(status={manifest.get('status')})"
        )

    expected_hash = manifest.get("plan_sha256")
    if not expected_hash or expected_hash != plan_sha256:
        raise ValueError("Provided plan_sha256 does not match the run's generated plan")

    record = ApprovalRecord(
        run_id=manifest["run_id"],
        plan_sha256=plan_sha256,
        approved_by=approved_by,
        approved_at=datetime.now(UTC).isoformat(),
        source=source,
        notes=notes,
    )
    (run_dir / "approval.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
    manifest["status"] = "approved"
    manifest["approved_at"] = record.approved_at
    manifest["approved_by"] = record.approved_by
    _write_manifest(run_dir, manifest)
    return record
