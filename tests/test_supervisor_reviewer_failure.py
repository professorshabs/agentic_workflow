"""A failing supervisor reviewer must not throw away the other reviewer's verdict."""

import json

import pytest

from atlas.harnesses import ClaudeCodeAdapter
from atlas.harnesses.base import HarnessInvocationResult
from atlas.pipeline import build as build_mod
from atlas.pipeline.render import render_run_report
from atlas.router import ModelRouter, OutputTruncatedError, TokenBudgetExceededError
from atlas.schemas import CheckResult, ParsedSpec, Requirement, VerificationRound
from atlas.telemetry import summarize_usage

_CONFIG = """
roles:
  supervisor: [openrouter/google/gemini-4-neon]
backends:
  supervisor:
    enabled: true
    mode: unanimous
    reviewers:
      - name: opus
        type: harness
        provider: claude_code
        model: opus
        auth: subscription
      - name: neon
        type: openrouter
        model: openrouter/google/gemini-4-neon
limits:
  max_parallel_calls: 2
  max_tokens: 1000
  timeout_seconds: 10
  repair_attempts: 0
"""


def _setup(tmp_path):
    cfg = tmp_path / "sup.yaml"
    cfg.write_text(_CONFIG.strip() + "\n", encoding="utf-8")
    spec = ParsedSpec(
        summary="App", requirements=[Requirement(id="R001", title="Req", description="Desc")]
    )
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
    vround = VerificationRound(
        round_number=1,
        passed=True,
        stack_detected="python",
        checks=[CheckResult(name="pytest", command="pytest", passed=True, exit_code=0)],
    )
    return ModelRouter(cfg), spec, app_dir, vround


def _opus_says(approved: bool):
    async def run_structured(self, **kwargs):
        body = {
            "approved": approved,
            "summary": "Looks good" if approved else "Overlay drops errors",
            "issues": [] if approved else ["IMPORTANT [R001] (app.py:1): overlay drops errors"],
        }
        return HarnessInvocationResult(
            text=json.dumps(body),
            used_model="claude-opus-5-5",
            harness="claude_code",
            auth_mode="subscription",
            cost_source="subscription",
            usage_reported=True,
        )

    return run_structured


def _neon_raises(exc: BaseException):
    async def complete_json(rtr, *, model, role, system, user, schema, **kwargs):
        raise exc

    return complete_json


@pytest.mark.asyncio
async def test_failed_reviewer_keeps_surviving_verdict(tmp_path, monkeypatch):
    router, spec, app_dir, vround = _setup(tmp_path)
    events: list[tuple] = []
    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", _opus_says(False))
    monkeypatch.setattr(
        build_mod,
        "complete_json_model",
        _neon_raises(OutputTruncatedError("stopped at the output limit of 6000 tokens")),
    )
    monkeypatch.setattr(
        build_mod,
        "publish",
        lambda kind, stage="run", status=None, **d: events.append((kind, status, d)),
    )

    review = await build_mod.supervise_app(router, spec, app_dir, vround)

    assert review.approved is False  # opus asked for changes, so the fix loop continues
    assert [v.reviewer for v in review.reviewers] == ["opus"]
    assert review.issues and "overlay drops errors" in review.issues[0]
    assert len(review.reviewer_failures) == 1
    assert review.reviewer_failures[0].startswith("neon: OutputTruncatedError: stopped at")
    assert "[neon: FAILED, verdict rests on opus]" in review.summary
    failed_events = [d for kind, status, d in events if kind == "reviewer" and status == "failed"]
    assert failed_events and failed_events[0]["reviewer"] == "neon"
    assert failed_events[0]["approved"] is None
    assert "OutputTruncatedError" in failed_events[0]["error"]

    md = render_run_report(
        run_id="r1",
        spec_path="specs/app.md",
        status="verified",
        spec=spec,
        generated_app=None,
        verification=None,
        token_summary=summarize_usage([]),
        written_files=[],
        supervisor_review=review,
    )
    assert "**Reviewer failures.**" in md
    assert "- neon: OutputTruncatedError: stopped at" in md


@pytest.mark.asyncio
async def test_surviving_approval_approves_and_records_the_gap(tmp_path, monkeypatch):
    router, spec, app_dir, vround = _setup(tmp_path)
    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", _opus_says(True))
    monkeypatch.setattr(build_mod, "complete_json_model", _neon_raises(RuntimeError("boom")))

    review = await build_mod.supervise_app(router, spec, app_dir, vround)

    assert review.approved is True
    assert review.reviewer_failures == ["neon: RuntimeError: boom"]


@pytest.mark.asyncio
async def test_every_reviewer_failing_still_fails_the_review(tmp_path, monkeypatch):
    router, spec, app_dir, vround = _setup(tmp_path)

    async def opus_fails(self, **kwargs):
        raise RuntimeError("opus down")

    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", opus_fails)
    monkeypatch.setattr(build_mod, "complete_json_model", _neon_raises(RuntimeError("neon down")))

    with pytest.raises(RuntimeError, match=r"Supervisor review failed for 2 of 2 reviewer\(s\)"):
        await build_mod.supervise_app(router, spec, app_dir, vround)


@pytest.mark.asyncio
async def test_budget_stop_is_not_downgraded_to_a_reviewer_failure(tmp_path, monkeypatch):
    router, spec, app_dir, vround = _setup(tmp_path)
    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", _opus_says(False))
    monkeypatch.setattr(
        build_mod, "complete_json_model", _neon_raises(TokenBudgetExceededError("budget spent"))
    )

    with pytest.raises(TokenBudgetExceededError):
        await build_mod.supervise_app(router, spec, app_dir, vround)
