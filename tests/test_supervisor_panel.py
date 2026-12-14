"""Interface-level tests for `SupervisorPanel` and shared blind arbitration (Phase 6)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.harnesses.base import HarnessError, HarnessInvocationResult
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.harnesses.dispatcher import HarnessDispatcher
from atlas.tui.supervisors import (
    AnswerReview,
    MergedAnswer,
    SupervisorPanel,
    resolve_supervisor_specs,
)


def test_resolve_supervisor_specs_dedupes_case_insensitively_and_notes_unknown() -> None:
    notices: list[str] = []
    specs = resolve_supervisor_specs(
        ["sonnet", "SONNET", "neon-medium", "not-a-model"], notices=notices
    )
    assert [s[2] for s in specs] == ["sonnet", "neon-medium"]
    assert any("not-a-model" in n for n in notices)


async def test_supervisor_panel_review_answer_uses_blind_arbitration_with_fallback(
    tmp_path: Path,
) -> None:
    merge_prompts: list[dict[str, Any]] = []

    class FakeClaude(ClaudeCodeAdapter):
        async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
            if kwargs["role"] == "chat_consolidator":
                merge_prompts.append(json.loads(kwargs["user"]))
                raise HarnessError("sonnet merge 429")
            rev = AnswerReview(
                verdict="incomplete",
                problems=["Missing edge case"],
                better_answer="Improved answer A",
                confidence="high",
            )
            return HarnessInvocationResult(
                harness="claude_code", used_model="sonnet", text=rev.model_dump_json()
            )

    class FakeAgy(AntigravityCLIAdapter):
        async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
            if kwargs["role"] == "chat_consolidator":
                merge_prompts.append(json.loads(kwargs["user"]))
                merged = MergedAnswer(
                    problems=["Missing edge case"],
                    better_answer="Merged final answer",
                    disagreements=[],
                )
                return HarnessInvocationResult(
                    harness="agy",
                    used_model="gemini-4-neon-medium",
                    text=merged.model_dump_json(),
                )
            rev = AnswerReview(
                verdict="incomplete",
                problems=["Also check empty input"],
                better_answer="Improved answer B",
                confidence="medium",
            )
            return HarnessInvocationResult(
                harness="agy", used_model="gemini-4-neon-medium", text=rev.model_dump_json()
            )

    panel = SupervisorPanel(dispatcher=HarnessDispatcher(claude=FakeClaude(), agy=FakeAgy()))
    reviewed = await panel.review_answer(
        question="How to parse CSV?",
        answer="Use split(',')",
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["sonnet", "neon-medium"],
        merger="sonnet",
        rng=random.Random(7),
    )
    assert reviewed is not None
    assert reviewed.better_answer == "Merged final answer"
    assert reviewed.consolidator == "agy/gemini-4-neon-medium"
    assert any("merge failed" in n for n in reviewed.notices)
    # Blind labels (reviewer_a / reviewer_b), never model names.
    assert "reviewer_a" in merge_prompts[0] and "reviewer_b" in merge_prompts[0]
    assert "sonnet" not in json.dumps(merge_prompts[0]).lower()
