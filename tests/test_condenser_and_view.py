"""Context invariants and the mask → summarize → hard-reset condenser pipeline (B2)."""

from __future__ import annotations

import json
import random

import pytest

from atlas.engine.condenser import (
    SUMMARY_SECTIONS,
    AutoCondenserMiddleware,
    LLMSummarizingCondenser,
    ObservationMaskingCondenser,
    PipelineCondenser,
    build_summary_prompt,
    estimate_tokens,
)
from atlas.engine.middleware import LoopState
from atlas.engine.view import ContextView


def _turn(rng: random.Random, n: int, idx: int) -> list[dict]:
    """One user turn: a request, 0-3 tool batches (1-3 calls each), then a final reply."""
    msgs: list[dict] = [{"role": "user", "content": f"request {idx} " + "u" * rng.randint(5, 50)}]
    for b in range(rng.randint(0, 3)):
        calls = [
            {
                "id": f"t{idx}_{b}_{c}",
                "type": "function",
                "function": {
                    "name": rng.choice(["read_file", "write_file", "run_command"]),
                    "arguments": json.dumps({"path": f"f{c}.py"}),
                },
            }
            for c in range(rng.randint(1, 3))
        ]
        msgs.append({"role": "assistant", "content": None, "tool_calls": calls})
        for call in calls:
            msgs.append(
                {"role": "tool", "tool_call_id": call["id"], "content": "x" * rng.randint(10, 3000)}
            )
        if rng.random() < 0.3:
            msgs.append({"role": "user", "content": "Note: retry that call"})
    msgs.append({"role": "assistant", "content": f"done {idx}"})
    return msgs


def _conversation(seed: int, turns: int = 12) -> list[dict]:
    rng = random.Random(seed)
    msgs: list[dict] = [{"role": "system", "content": "static prefix"}]
    for i in range(turns):
        msgs.extend(_turn(rng, turns, i))
    return msgs


def test_valid_conversations_have_no_violations():
    for seed in range(20):
        assert ContextView(_conversation(seed)).validate_invariants() == []


def test_violations_are_reported():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "tool_call_id": "a", "content": "1"},
        {"role": "tool", "tool_call_id": "a", "content": "dup"},
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "zzz", "content": "orphan"},
        {"role": "system", "content": "mid"},
    ]
    problems = " | ".join(ContextView(msgs).validate_invariants())
    assert "duplicate tool result for a" in problems
    assert "b have no result" in problems
    assert "orphan tool result zzz" in problems
    assert "system message at index 6" in problems
    deduped = ContextView(msgs).dedupe_observations()
    assert [m.get("content") for m in deduped if m.get("tool_call_id") == "a"] == ["1"]


def test_safe_indices_are_user_turns_outside_tool_loops():
    msgs = _conversation(3)
    view = ContextView(msgs)
    for idx in view.safe_manipulation_indices():
        assert msgs[idx]["role"] == "user"
        assert msgs[idx - 1]["role"] != "tool"


async def test_masking_keeps_ids_and_only_touches_old_large_results():
    msgs = _conversation(1)
    out = await ObservationMaskingCondenser(keep_recent_fraction=0.3).condense(
        msgs, target_tokens=0
    )
    assert len(out) == len(msgs)
    assert ContextView(out).validate_invariants() == []
    cutoff = int(len(msgs) * 0.7)
    for i, (a, b) in enumerate(zip(msgs, out, strict=True)):
        if a.get("role") == "tool" and len(a["content"]) > 400 and i < cutoff:
            assert b["content"].startswith("[observation masked")
            assert b["tool_call_id"] == a["tool_call_id"]
        elif i >= cutoff:
            assert a == b


@pytest.mark.parametrize("seed", range(15))
async def test_summarized_sequences_never_break_invariants(seed):
    prompts: list[str] = []

    async def summarize(prompt: str) -> str:
        prompts.append(prompt)
        return "\n".join(f"## {s}\n-" for s in SUMMARY_SECTIONS)

    msgs = _conversation(seed, turns=10)
    pipeline = PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize))
    out = await pipeline.condense(msgs, target_tokens=10)
    assert ContextView(out).validate_invariants() == []
    assert out[0] == msgs[0]  # pinned turn-0 prefix
    assert all(m["role"] != "system" for m in out[1:])
    assert out[1]["role"] == "user" and out[1]["content"].startswith("<conversation_summary>")
    assert out[2]["role"] == "assistant"
    assert out[-1] == msgs[-1]
    if prompts:
        assert "<read-files>" in prompts[0] and "<modified-files>" in prompts[0]

    again = await pipeline.condense([*out, *_turn(random.Random(seed), 1, 99)], target_tokens=10)
    assert ContextView(again).validate_invariants() == []
    if len(prompts) > 1:
        assert "<previous-summary>" in prompts[-1]


async def test_masking_alone_is_enough_when_under_target():
    called = []

    async def summarize(prompt: str) -> str:
        called.append(prompt)
        return "s"

    msgs = _conversation(2)
    pipeline = PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize))
    out = await pipeline.condense(msgs, target_tokens=10**9)
    assert called == [] and len(out) == len(msgs)


async def test_hard_reset_recovers_when_summarizing_overflows():
    from litellm.exceptions import ContextWindowExceededError

    calls = {"n": 0}

    async def summarize(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] <= 3:
            raise ContextWindowExceededError(
                message="maximum context length exceeded", model="m", llm_provider="openai"
            )
        return "short summary"

    msgs = _conversation(5, turns=14)
    pipeline = PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize))
    out = await pipeline.condense(msgs, target_tokens=10)
    assert calls["n"] == 4
    assert "Earlier history was dropped" in out[1]["content"]
    assert ContextView(out).validate_invariants() == []
    assert out[0] == msgs[0]


async def test_hard_reset_gives_up_after_five_attempts_and_truncates():
    async def always_overflow(prompt: str) -> str:
        raise RuntimeError("context_length_exceeded")

    msgs = _conversation(6, turns=14)
    pipeline = PipelineCondenser(summarizer=LLMSummarizingCondenser(always_overflow))
    out = await pipeline.condense(msgs, target_tokens=200, force_hard_reset=True)
    assert out[0] == msgs[0]
    assert ContextView(out).validate_invariants() == []
    assert estimate_tokens(out) < estimate_tokens(msgs)


async def test_other_summarizer_errors_propagate():
    async def boom(prompt: str) -> str:
        raise ValueError("bad key")

    pipeline = PipelineCondenser(summarizer=LLMSummarizingCondenser(boom))
    with pytest.raises(ValueError):
        await pipeline.condense(_conversation(7), target_tokens=10)


async def test_auto_condenser_triggers_over_threshold():
    async def summarize(prompt: str) -> str:
        return "summary"

    msgs = _conversation(8, turns=12)
    state = LoopState(messages=[])
    state.messages = msgs  # as LoopEngine does: share the live list
    mw = AutoCondenserMiddleware(
        PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize)),
        max_context_tokens=estimate_tokens(msgs),
        threshold=0.5,
    )
    decision = await mw.before_turn(state)
    assert decision.action == "compact"
    assert state.messages is msgs  # replaced in place for the engine loop
    assert ContextView(msgs).validate_invariants() == []
    quiet = AutoCondenserMiddleware(
        PipelineCondenser(), max_context_tokens=10**9, threshold=0.7
    )
    assert (await quiet.before_turn(LoopState(messages=list(msgs)))).action == "continue"


def test_summary_prompt_lists_files():
    older = _conversation(9, turns=3)[1:]
    prompt = build_summary_prompt(older, "old summary")
    assert "## Next Move" in prompt and "<previous-summary>\nold summary" in prompt


async def test_condenser_handles_tool_only_history_and_assistant_tail():
    async def summarize(_prompt: str) -> str:
        return "summary text"

    msgs: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "start"},
    ]
    for i in range(8):
        cid = f"call_{i}"
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "content": "x" * 1200})

    pipeline = PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize))
    out = await pipeline.condense(msgs, target_tokens=800, force_summarize=True)
    assert ContextView(out).validate_invariants() == []
    # Assistant-leading tails must omit SUMMARY_ACK so roles keep alternating.
    assert any(m["role"] == "user" and "<conversation_summary>" in str(m["content"]) for m in out)


async def test_auto_condenser_and_turn_limit_coexist_in_loop():
    from atlas.engine.capabilities import resolve_model_capabilities
    from atlas.engine.loop import DispatchToolExecutor, LoopEngine
    from atlas.engine.middleware import TurnLimitMiddleware
    from atlas.testing import ScriptedTurn, TestLLM, TestLLMTransport

    async def summarize(_prompt: str) -> str:
        return "compacted"

    async def dispatch(_name: str, _raw: str) -> str:
        return "ok"

    msgs = _conversation(10, turns=6)
    llm = TestLLM.from_responses(
        [
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "call_x",
                        "name": "read_file",
                        "arguments": {"path": "a.py"},
                    }
                ]
            ),
            ScriptedTurn(content="should not run"),
        ]
    )
    condenser = AutoCondenserMiddleware(
        PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize)),
        max_context_tokens=max(10, estimate_tokens(msgs) // 2),
        threshold=0.5,
    )
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=DispatchToolExecutor(dispatch),
        tool_schemas=[],
        caps=resolve_model_capabilities("gemma4:12b", provider="ollama"),
        middlewares=[condenser, TurnLimitMiddleware(max_turns=1)],
        max_turns=5,
    )
    res = await engine.run(msgs)
    assert llm.calls == 1
    assert res.halted_reason is not None  # TurnLimitMiddleware ran after AutoCondenserMiddleware
