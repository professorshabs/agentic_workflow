"""Engine metrics (cache hits, latency, budget) and the scripted `TestLLM` fixture (A10)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from atlas.engine.metrics import BudgetExceededError, EngineTokenUsage, RunMetrics
from atlas.schemas import ModelCallRecord, TokenUsageSummary, UsageBucket
from atlas.telemetry import extract_usage_metrics, render_token_report_md, summarize_usage
from atlas.testing import ScriptedTurn, TestLLM


def test_cache_hit_ratio_and_mean_latency():
    metrics = RunMetrics()
    assert metrics.cache_hit_ratio() == 0.0
    metrics.record(EngineTokenUsage(prompt_tokens=1000, response_latency_ms=80))
    metrics.record(
        EngineTokenUsage(prompt_tokens=1000, cache_read_tokens=900, response_latency_ms=20)
    )
    assert metrics.prompt_tokens == 2000
    assert metrics.cache_hit_ratio() == pytest.approx(0.45)
    assert metrics.mean_latency_ms() == pytest.approx(50.0)


def test_budget_cap_raises_only_once_spend_passes_it():
    metrics = RunMetrics(max_budget_usd=0.10)
    metrics.record(EngineTokenUsage(cost_usd=0.06))
    metrics.check_budget()
    metrics.record(EngineTokenUsage(cost_usd=None))  # unpriced calls count as zero
    metrics.check_budget()
    metrics.record(EngineTokenUsage(cost_usd=0.05))
    with pytest.raises(BudgetExceededError) as exc:
        metrics.check_budget()
    assert exc.value.spent_usd == pytest.approx(0.11)
    assert "0.1000" in str(exc.value)


def test_no_budget_means_no_check():
    metrics = RunMetrics()
    metrics.record(EngineTokenUsage(cost_usd=1_000.0))
    metrics.check_budget()


def test_usage_maps_to_and_from_the_legacy_call_record_field_names():
    usage = EngineTokenUsage.from_usage_metrics(
        {"prompt_tokens": 10, "completion_tokens": 3, "cached_tokens": 7, "cache_write_tokens": 2,
         "cost_usd": 0.001},
        response_latency_ms=12.5,
    )
    assert usage.cache_read_tokens == 7 and usage.cache_write_tokens == 2
    record = ModelCallRecord(**usage.as_call_record_fields())
    assert record.cached_tokens == 7
    assert record.cache_write_tokens == 2
    assert record.response_latency_ms == 12.5


def test_extract_usage_reads_openai_and_anthropic_cache_fields(monkeypatch):
    monkeypatch.setattr("atlas.telemetry.litellm.completion_cost", lambda **_: 0.0)
    openai_style = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=5,
            total_tokens=105,
            prompt_tokens_details=SimpleNamespace(cached_tokens=64),
        )
    )
    m = extract_usage_metrics(openai_style)
    assert m["cached_tokens"] == 64 and m["cache_write_tokens"] == 0

    anthropic_style = {
        "usage": {
            "input_tokens": 300,
            "output_tokens": 20,
            "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 90,
        }
    }
    m = extract_usage_metrics(anthropic_style)
    assert m["cached_tokens"] == 200
    assert m["cache_write_tokens"] == 90


def test_summaries_aggregate_cache_writes_and_old_logs_still_load():
    old_entry = {"role": "build", "used_model": "m", "prompt_tokens": 10, "completion_tokens": 2}
    new_entry = {
        "role": "build",
        "used_model": "m",
        "prompt_tokens": 20,
        "completion_tokens": 4,
        "cached_tokens": 15,
        "cache_write_tokens": 5,
        "response_latency_ms": 42.0,
    }
    summary = summarize_usage([old_entry, new_entry])
    assert summary.cache_write_tokens == 5
    assert summary.by_stage[0].cache_write_tokens == 5
    assert summary.calls[0].cache_write_tokens == 0
    assert summary.calls[0].response_latency_ms is None
    assert summary.calls[1].response_latency_ms == 42.0
    assert "Cache-write tokens | 5" in render_token_report_md(summary)

    # A manifest written before these fields existed still validates.
    legacy = json.loads(summarize_usage([old_entry]).model_dump_json())
    legacy.pop("cache_write_tokens")
    for bucket in legacy["by_stage"] + legacy["by_model"]:
        bucket.pop("cache_write_tokens")
    for call in legacy["calls"]:
        call.pop("cache_write_tokens")
        call.pop("response_latency_ms")
    restored = TokenUsageSummary.model_validate(legacy)
    assert restored.cache_write_tokens == 0
    assert isinstance(restored.by_stage[0], UsageBucket)
    assert "Cache-write" not in render_token_report_md(restored)


def test_test_llm_replays_turns_and_records_requests():
    llm = TestLLM.from_responses(
        [
            ScriptedTurn(tool_calls=[{"id": "c1", "name": "read_file", "arguments": "{}"}],
                         finish_reason="tool_calls"),
            ScriptedTurn(content="done", usage=EngineTokenUsage(prompt_tokens=5)),
        ]
    )
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    tools = [{"type": "function", "function": {"name": "read_file"}}]

    first = asyncio.run(llm.complete(messages, tools=tools, temperature=0.2))
    messages.append({"role": "assistant", "content": ""})  # caller mutation after the call
    second = asyncio.run(llm.complete(messages, tools=tools))

    assert first.finish_reason == "tool_calls" and second.content == "done"
    assert llm.calls == 2 and llm.remaining == 0
    assert len(llm.message_snapshots[0]) == 2  # snapshot is a copy, not a live reference
    assert llm.requests[0]["kwargs"] == {"temperature": 0.2}
    assert llm.serialized_request(0).startswith('{"messages":[{"content":"s"')


def test_test_llm_raises_scripted_errors_and_on_exhaustion():
    llm = TestLLM.from_responses(
        [TimeoutError("slow"), ScriptedTurn(raise_error=ConnectionError("429"))]
    )
    with pytest.raises(TimeoutError):
        asyncio.run(llm.complete([]))
    with pytest.raises(ConnectionError):
        asyncio.run(llm.complete([]))
    with pytest.raises(AssertionError, match="exhausted"):
        asyncio.run(llm.complete([]))


def test_prefix_stability_can_be_asserted_byte_for_byte():
    llm = TestLLM.from_responses([ScriptedTurn(), ScriptedTurn()])
    base = [{"role": "system", "content": "static"}, {"role": "user", "content": "go"}]
    asyncio.run(llm.complete(base))
    asyncio.run(llm.complete([*base, {"role": "assistant", "content": "ok"}]))
    first = json.dumps(llm.message_snapshots[0], sort_keys=True)
    second = json.dumps(llm.message_snapshots[1][:2], sort_keys=True)
    assert first == second
