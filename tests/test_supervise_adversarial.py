"""Adversarial edge cases for `review_answer_parallel` (the `/supervise` engine)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atlas.harnesses.base import HarnessInvocationResult
from atlas.tui.supervisors import AnswerReview, MergedAnswer, review_answer_parallel

Q = "How do I retry failed dbt models?"
A = "Use dbt retry."


def _res(model: str, harness: str, text: str) -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text=text,
        used_model=model,
        harness=harness,
        auth_mode="subscription",
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        cost_source="subscription",
        usage_reported=True,
    )


class _Fake:
    def __init__(
        self,
        harness: str,
        *,
        bad_json_roles: tuple[str, ...] = (),
        fail_roles: tuple[str, ...] = (),
        mutate: Path | None = None,
    ):
        self.harness = harness
        self.calls: list[dict[str, Any]] = []
        self.bad_json_roles = bad_json_roles
        self.fail_roles = fail_roles
        self.mutate = mutate

    async def run_structured(self, **kw: Any) -> HarnessInvocationResult:
        self.calls.append(kw)
        if kw["role"] in self.fail_roles:
            raise RuntimeError("boom")
        if self.mutate is not None and kw["role"] == "chat_supervisor":
            (self.mutate / "evil.txt").write_text("changed", encoding="utf-8")
        if kw["role"] in self.bad_json_roles:
            return _res(kw["model"], self.harness, "not json at all")
        if kw["role"] == "chat_consolidator":
            out: Any = MergedAnswer(problems=["p", "p"], better_answer="MERGED")
        else:
            out = AnswerReview(
                verdict="incomplete",
                problems=[f"{kw['model']} gap"],
                better_answer=f"answer from {kw['model']}",
            )
        return _res(kw["model"], self.harness, out.model_dump_json())


async def _run(tmp_path, claude, agy, **kw):
    return await review_answer_parallel(
        question=Q,
        answer=kw.pop("answer", A),
        answered_by="gemma",
        workspace=tmp_path,
        claude_adapter=claude,
        agy_adapter=agy,
        **kw,
    )


async def test_duplicate_supervisors_are_reviewed_once(tmp_path):
    claude, agy = _Fake("claude_code"), _Fake("agy")
    res = await _run(tmp_path, claude, agy, supervisors=["sonnet", "SONNET", "sonnet"])
    assert res is not None and res.consolidator == "single_supervisor"
    assert len(claude.calls) == 1


async def test_unknown_supervisor_is_skipped_with_a_notice_and_none_valid_returns_none(tmp_path):
    claude, agy = _Fake("claude_code"), _Fake("agy")
    res = await _run(tmp_path, claude, agy, supervisors=["nope", "sonnet"])
    assert res is not None and any("Unknown supervisor 'nope'" in n for n in res.notices)
    assert await _run(tmp_path, claude, agy, supervisors=["nope"]) is None


async def test_malformed_json_from_one_reviewer_is_survivable(tmp_path):
    claude = _Fake("claude_code")
    agy = _Fake("agy", bad_json_roles=("chat_supervisor",))
    res = await _run(tmp_path, claude, agy, supervisors=["sonnet", "neon-medium"])
    assert res is not None
    assert res.consolidator == "single_supervisor"
    assert res.better_answer == "answer from sonnet"
    assert any("unavailable" in n for n in res.notices)
    assert not [c for c in claude.calls if c["role"] == "chat_consolidator"]


async def test_merge_is_blind_and_handles_three_reviewers(tmp_path):
    claude, agy = _Fake("claude_code"), _Fake("agy")
    res = await _run(tmp_path, claude, agy, supervisors=["sonnet", "opus", "neon-medium"])
    assert res is not None and res.consolidator == "claude_code/sonnet"
    (merge,) = [c for c in claude.calls if c["role"] == "chat_consolidator"]
    payload = json.loads(merge["user"])
    assert {"reviewer_a", "reviewer_b", "reviewer_c"} <= set(payload)
    for key in ("reviewer_a", "reviewer_b", "reviewer_c"):
        assert set(payload[key]) == {"verdict", "problems", "better_answer"}
    assert res.problems == ["p"]  # duplicates collapsed


async def test_neon_merger_failing_falls_back_to_sonnet(tmp_path):
    claude = _Fake("claude_code")
    agy = _Fake("agy", fail_roles=("chat_consolidator",))
    res = await _run(
        tmp_path, claude, agy, supervisors=["opus", "sonnet"], merger="neon-medium"
    )
    assert res is not None and res.consolidator == "claude_code/sonnet"
    assert any("merge failed" in n and "trying" in n for n in res.notices)


async def test_agy_changing_the_workspace_is_flagged(tmp_path):
    claude = _Fake("claude_code")
    agy = _Fake("agy", mutate=tmp_path)
    res = await _run(tmp_path, claude, agy, supervisors=["sonnet", "neon-medium"])
    assert res is not None
    assert res.workspace_mutated == ["evil.txt"]
    assert any("workspace changed" in n for n in res.notices)


async def test_claude_only_review_never_snapshots_or_flags(tmp_path):
    claude, agy = _Fake("claude_code"), _Fake("agy")
    res = await _run(tmp_path, claude, agy, supervisors=["sonnet", "opus"])
    assert res is not None and res.workspace_mutated == []


async def test_blank_answer_switches_to_answer_task_and_hides_answered_by(tmp_path):
    claude, agy = _Fake("claude_code"), _Fake("agy")
    await _run(tmp_path, claude, agy, answer="   ", supervisors=["sonnet"])
    brief = json.loads(claude.calls[0]["user"])
    assert brief["task"] == "answer" and brief["answer"] == "" and brief["answered_by"] == ""


async def test_huge_inputs_are_clipped(tmp_path):
    claude, agy = _Fake("claude_code"), _Fake("agy")
    await review_answer_parallel(
        question="q" * 50_000,
        answer="a" * 90_000,
        answered_by="gemma",
        workspace=tmp_path,
        knowledge=["k" * 90_000],
        supervisors=["sonnet"],
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    brief = json.loads(claude.calls[0]["user"])
    assert len(brief["question"]) < 9_000
    assert len(brief["answer"]) < 17_000
    assert len(brief["knowledge"]) < 9_000
