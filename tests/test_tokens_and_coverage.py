"""Per-role limits, billed-but-unusable responses, and the project ledger."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from atlas.router import ModelRouter
from atlas.telemetry import (
    append_ledger,
    ledger_entry,
    ledger_totals,
    read_ledger,
    render_ledger_report_md,
    render_token_report_md,
    summarize_usage,
)

CFG = """
roles:
  builder: [m-1]
  parser: [m-1]
role_fallbacks:
  builder: [m-2]
limits:
  max_parallel_calls: 2
  max_tokens: 100
  max_tokens_by_role:
    builder: 32000
  timeout_seconds: 10
  timeout_seconds_by_role:
    builder: 600
  attempts_per_model: 2
"""


def _response(content, finish_reason="stop", prompt=10, completion=5):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
        ],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


@pytest.fixture
def router(tmp_path):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    return ModelRouter(cfg)


async def test_role_limits_are_sent_to_the_provider(router, monkeypatch):
    fake = AsyncMock(return_value=_response('{"ok": true}'))
    monkeypatch.setattr("atlas.router.litellm.acompletion", fake)

    await router.complete("m-1", "sys", "usr", role="builder")
    assert fake.call_args.kwargs["max_tokens"] == 32000
    assert fake.call_args.kwargs["timeout"] == 600

    await router.complete("m-1", "sys", "usr", role="parser")
    assert fake.call_args.kwargs["max_tokens"] == 100
    assert fake.call_args.kwargs["timeout"] == 10


async def test_truncated_output_is_counted_and_fallbacks_are_not_paid_for(router, monkeypatch):
    from atlas.router import OutputTruncatedError

    calls = []

    async def fake(*, model, **kwargs):
        calls.append(model)
        return _response('{"files": [', finish_reason="length", prompt=50, completion=32000)

    monkeypatch.setattr("atlas.router.litellm.acompletion", AsyncMock(side_effect=fake))
    with pytest.raises(OutputTruncatedError, match="max_tokens_by_role.builder"):
        await router.complete("m-1", "sys", "usr", role="builder")

    # The fallback m-2 has the same limit and gets the same prompt: in a real run three judge
    # models were each cut off at 16,000 tokens and all three were billed. Stop at the first.
    assert calls == ["m-1"]
    summary = summarize_usage(router.call_log)
    assert summary.total_calls == 1
    assert summary.failed_calls == 1
    assert summary.completion_tokens == 32000  # the cut-off reply was billed, so it counts
    assert "unusable response" in render_token_report_md(summary)


async def test_truncation_error_is_not_retried_as_invalid_json(tmp_path, monkeypatch):
    from atlas.llm_utils import complete_json_model
    from atlas.router import OutputTruncatedError
    from atlas.schemas import StrictModel

    class _Out(StrictModel):
        summary: str

    cfg = tmp_path / "models.yaml"
    cfg.write_text(CFG + "  repair_attempts: 2\n", encoding="utf-8")
    router = ModelRouter(cfg)
    fake = AsyncMock(return_value=_response('{"summary": "cut', finish_reason="length"))
    monkeypatch.setattr("atlas.router.litellm.acompletion", fake)
    with pytest.raises(OutputTruncatedError):
        await complete_json_model(router, model="m-1", role="parser", system="s", user="u",
                                  schema=_Out)
    assert fake.await_count == 1  # no "repair" call that would be cut off the same way


async def test_empty_reply_with_usage_is_still_counted(router, monkeypatch):
    replies = [_response("   ", prompt=70, completion=3), _response('{"ok": 1}')]
    monkeypatch.setattr("atlas.router.litellm.acompletion", AsyncMock(side_effect=replies))
    await router.complete("m-1", "sys", "usr", role="parser")
    summary = summarize_usage(router.call_log)
    assert summary.total_calls == 2
    assert summary.failed_calls == 1
    assert summary.prompt_tokens == 80


async def test_spending_cap_holds_for_parallel_calls(tmp_path, monkeypatch):
    import asyncio

    from atlas.router import TokenBudgetExceededError

    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n  researcher: [m-1]\nrole_fallbacks:\n  researcher: [m-2]\nlimits:\n"
        "  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "  attempts_per_model: 1\n  max_total_tokens: 30\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg)

    async def slow_reply(**kwargs):
        await asyncio.sleep(0.01)  # like a real network call, so the six calls overlap
        return _response('{"ok": 1}', prompt=10, completion=5)

    fake = AsyncMock(side_effect=slow_reply)
    monkeypatch.setattr("atlas.router.litellm.acompletion", fake)

    # Six calls queued at once, like the research fan-out. Each uses 15 tokens; the cap is 30.
    results = await asyncio.gather(
        *(router.complete("m-1", "s", "u", role="researcher") for _ in range(6)),
        return_exceptions=True,
    )
    assert fake.await_count == 2  # before: all 6 passed the check while spend was still 0
    assert sum(isinstance(r, TokenBudgetExceededError) for r in results) == 4
    assert {c["used_model"] for c in router.call_log} == {"m-1"}  # cap did not try fallbacks


@pytest.mark.parametrize(
    "extra, match",
    [
        ("  max_tokens_by_role: [1]\n", "max_tokens_by_role must be a mapping"),
        ("  max_tokens_by_role:\n    builder: 0\n", r"max_tokens_by_role\['builder'\]"),
        ("  timeout_seconds_by_role:\n    builder: 0\n", r"timeout_seconds_by_role\['builder'\]"),
    ],
)
def test_role_limit_validation(tmp_path, extra, match):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "roles:\n  p: [m]\nlimits:\n  max_parallel_calls: 1\n  max_tokens: 10\n"
        "  timeout_seconds: 5\n" + extra,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=match):
        ModelRouter(cfg)


def test_shipped_config_enables_role_limits():
    root = Path(__file__).resolve().parents[1]
    for rel in ("config/harness.yaml", "config/models.yaml"):
        router = ModelRouter(root / rel)
        assert router.max_tokens_for("skill_synth") > router.max_tokens_for("skill_outline"), rel
        assert router.timeout_for("skill_synth") >= 300, rel


# ---------------------------------------------------------------- ledger


def _summary(prompt, completion, cost, role="builder", model="m-1"):
    return summarize_usage(
        [
            {
                "role": role,
                "used_model": model,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cost_usd": cost,
            }
        ]
    )


def test_ledger_append_read_totals_and_report(tmp_path):
    path = tmp_path / "usage" / "ledger.jsonl"
    append_ledger(path, ledger_entry(run_id="r1", mode="build", spec_path="specs/a.md",
                                     status="verified", summary=_summary(100, 50, 0.01)))
    append_ledger(path, ledger_entry(run_id="r2", mode="plan", spec_path="specs/a.md",
                                     status="plan_ready",
                                     summary=_summary(10, 5, None, role="judge", model="m-9")))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("{broken line from a bad merge\n\n")

    entries = read_ledger(path)
    assert [e["run_id"] for e in entries] == ["r1", "r2"]
    totals = ledger_totals(entries)
    assert totals["total_tokens"] == 165
    assert totals["cost_usd"] == 0.01
    assert totals["by_spec"]["specs/a.md"]["runs"] == 2
    assert set(totals["by_model"]) == {"m-1", "m-9"}
    report = render_ledger_report_md(entries)
    assert "**165 tokens** across 2 run(s)" in report
    assert "| `r2` | plan | `specs/a.md` | plan_ready | 15 |" in report
    assert "No runs recorded" in render_ledger_report_md([])


def test_cli_tokens_all_reads_the_ledger(tmp_path):
    path = tmp_path / "ledger.jsonl"
    append_ledger(path, ledger_entry(run_id="r1", mode="build", spec_path="specs/a.md",
                                     status="verified", summary=_summary(1000, 234, 0.5)))
    res = subprocess.run(
        [sys.executable, "-m", "atlas.cli", "tokens", "--all", "--ledger", str(path), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["total_tokens"] == 1234


# ---------------------------------------------------------------- provider failures

DOWN_CFG = """
roles:
  parser: [openrouter/a]
  researcher: [openrouter/r1, openrouter/r2, openrouter/r3]
role_fallbacks:
  parser: [openrouter/b, gemini/g]
  researcher: [gemini/g]
limits:
  max_parallel_calls: 2
  max_tokens: 100
  timeout_seconds: 10
  attempts_per_model: 2
"""


class _HTTPError(Exception):
    def __init__(self, status_code, message="error"):
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture
def down_router(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY_FALLBACK", raising=False)
    cfg = tmp_path / "models.yaml"
    cfg.write_text(DOWN_CFG, encoding="utf-8")
    return ModelRouter(cfg)


async def test_no_credit_skips_the_provider_for_the_rest_of_the_run(down_router, monkeypatch):
    calls = []

    async def fake(*, model, **kwargs):
        calls.append(model)
        if model.startswith("openrouter/"):
            raise _HTTPError(402, "This request requires more credits")
        return _response('{"ok": true}')

    monkeypatch.setattr("atlas.router.litellm.acompletion", AsyncMock(side_effect=fake))
    monkeypatch.setattr("atlas.router.asyncio.sleep", AsyncMock())

    used, _ = await down_router.complete("openrouter/a", "s", "u", role="parser")
    assert used == "gemini/g"
    # one try at OpenRouter (no retry of a 402), then openrouter/b is skipped without a call
    assert calls == ["openrouter/a", "gemini/g"]
    assert down_router.unavailable_reason("openrouter/anything") is not None

    calls.clear()
    await down_router.complete("openrouter/a", "s", "u", role="parser")
    assert calls == ["gemini/g"]  # later calls go straight to the working provider


async def test_unknown_model_is_skipped_but_its_provider_is_not(down_router, monkeypatch):
    calls = []

    async def fake(*, model, **kwargs):
        calls.append(model)
        if model == "openrouter/a":
            raise _HTTPError(404, "model not found")
        return _response('{"ok": true}')

    monkeypatch.setattr("atlas.router.litellm.acompletion", AsyncMock(side_effect=fake))
    used, _ = await down_router.complete("openrouter/a", "s", "u", role="parser")
    assert used == "openrouter/b"
    assert calls == ["openrouter/a", "openrouter/b"]
    assert down_router.unavailable_reason("openrouter/b") is None


async def test_rate_limits_are_still_retried(down_router, monkeypatch):
    replies = [_HTTPError(429, "slow down"), _response('{"ok": true}')]
    fake = AsyncMock(side_effect=replies)
    monkeypatch.setattr("atlas.router.litellm.acompletion", fake)
    monkeypatch.setattr("atlas.router.asyncio.sleep", AsyncMock())
    used, _ = await down_router.complete("openrouter/a", "s", "u", role="parser")
    assert used == "openrouter/a"
    assert fake.await_count == 2
    assert down_router.unavailable_reason("openrouter/a") is None


def test_credit_error_without_status_code_is_recognised():
    from atlas.router import _status_code

    assert _status_code(RuntimeError('{"error":{"code":402,"message":"..."}}')) == 402
    assert _status_code(RuntimeError("This request requires more credits")) == 402
    assert _status_code(RuntimeError("something else")) is None


async def test_router_does_not_ask_the_same_fallback_model_three_times(
    down_router, monkeypatch
):
    down_router._mark_unavailable("openrouter/r1", 402, RuntimeError("no credit"))
    fake = AsyncMock(return_value=_response('{"findings": ["use the standard library"]}'))
    monkeypatch.setattr("atlas.router.litellm.acompletion", fake)

    used1, _ = await down_router.complete("openrouter/r1", "sys", "req 1", role="researcher")
    used2, _ = await down_router.complete("openrouter/r1", "sys", "req 2", role="researcher")

    assert fake.await_count == 2  # skipped openrouter/* immediately on both calls
    assert {used1, used2} == {"gemini/g"}


async def test_provider_switches_to_fallback_api_key_before_disabling_provider(
    down_router, monkeypatch
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    monkeypatch.setenv("OPENROUTER_API_KEY_FALLBACK", "backup-key")

    seen_calls: list[tuple[str, str | None]] = []

    async def fake(*, model, **kwargs):
        api_key = kwargs.get("api_key")
        seen_calls.append((model, api_key))
        if model.startswith("openrouter/") and api_key != "backup-key":
            raise _HTTPError(402, "This request requires more credits")
        if model.startswith("openrouter/") and len(seen_calls) >= 4:
            raise _HTTPError(402, "Backup key also out of credits")
        return _response('{"ok": true}')

    monkeypatch.setattr("atlas.router.litellm.acompletion", AsyncMock(side_effect=fake))
    monkeypatch.setattr("atlas.router.asyncio.sleep", AsyncMock())

    used1, _ = await down_router.complete("openrouter/a", "s", "u", role="parser")
    assert used1 == "openrouter/a"
    assert seen_calls == [("openrouter/a", None), ("openrouter/a", "backup-key")]

    used2, _ = await down_router.complete("openrouter/a", "s", "u", role="parser")
    assert used2 == "openrouter/a"
    assert seen_calls[-1] == ("openrouter/a", "backup-key")

    used3, _ = await down_router.complete("openrouter/a", "s", "u", role="parser")
    assert used3 == "gemini/g"
    assert seen_calls[-2:] == [("openrouter/a", "backup-key"), ("gemini/g", None)]
    assert down_router.unavailable_reason("openrouter/anything") is not None
