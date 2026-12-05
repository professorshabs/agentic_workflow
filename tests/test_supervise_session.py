"""`/supervise --whole-session`, `/supervise off`, and "the chat model answers first".

Owner decisions of 2026-12-05, see docs/SUPERVISE_SESSION_DESIGN.md (Phase 1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses.base import HarnessInvocationResult
from atlas.local_bootstrap import BootstrapResult
from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.tui import app as app_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult, LocalGemmaDriver
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.supervisors import AnswerReview, ReviewedAnswer, ReviewerReport

QUESTION = "Add a /health endpoint to the API"
ANSWER = "Added GET /health that returns ok."
FOCUS = "also verify that feature is complete"


def _session(tmp_path: Path) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  supervisors: [sonnet, neon-medium]\n"
        'knowledge:\n  auto_context: "off"\n',
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(record=True, width=120)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    return sess, console


def _gemma(
    sess: AtlasInteractiveSession, monkeypatch: pytest.MonkeyPatch, answers: list[str]
) -> list[str]:
    """Local Gemma is ready and answers with `answers` in order; returns what it was asked."""
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)
    asked: list[str] = []
    queue = list(answers)

    async def fake_turn(self: Any, **kw: Any) -> DriverTurnResult:
        del self
        asked.append(str(kw["user_text"]))
        text = queue.pop(0) if queue else ANSWER
        return DriverTurnResult(text=text, driver="gemma", model="gemma", harness="local_openai")

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_turn)
    return asked


def _reviews(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        better = f"Better: {kw['answer'] or kw['question']}"
        usage = HarnessInvocationResult(
            text="{}",
            used_model="opus",
            harness="claude_code",
            auth_mode="subscription",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_source="subscription",
            usage_reported=True,
        )
        return ReviewedAnswer(
            problems=["It skipped the test."],
            better_answer=better,
            consolidator="single_supervisor",
            reviewers=[
                ReviewerReport(
                    name="opus",
                    model="opus",
                    harness="claude_code",
                    review=AnswerReview(
                        verdict="incomplete",
                        problems=["It skipped the test."],
                        better_answer=better,
                    ),
                    usage=usage,
                )
            ],
        )

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    return seen


# --- turning it on and off -----------------------------------------------------------------


async def test_whole_session_is_saved_with_models_and_focus(monkeypatch, tmp_path) -> None:
    sess, console = _session(tmp_path)
    seen = _reviews(monkeypatch)

    await sess.handle_slash(
        "supervise", ["opus", "--whole-session", FOCUS], f'opus --whole-session "{FOCUS}"'
    )

    assert sess.meta.auto_supervise == ["opus"]
    assert sess.meta.auto_supervise_focus == FOCUS
    saved = sess.store.load_session(sess.meta.session_id)[0]
    assert saved.auto_supervise == ["opus"]
    assert saved.auto_supervise_focus == FOCUS
    assert seen == []  # nothing to review yet: the next message goes to the chat model first
    out = console.export_text().lower()
    assert "every answer" in out


@pytest.mark.parametrize(
    "args",
    [
        ["opus", "--", "whole-session"],
        ["opus", "--session"],
        ["--whole-session", "opus"],
    ],
)
async def test_whole_session_aliases(monkeypatch, tmp_path, args: list[str]) -> None:
    sess, _ = _session(tmp_path)
    _reviews(monkeypatch)
    await sess.handle_slash("supervise", args, " ".join(args))
    assert sess.meta.auto_supervise == ["opus"]
    assert sess.meta.auto_supervise_focus == ""


async def test_whole_session_without_models_uses_the_current_panel(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    _reviews(monkeypatch)
    await sess.handle_slash("supervise", ["--whole-session"], "--whole-session")
    assert sess.meta.auto_supervise == ["sonnet", "neon-medium"]


async def test_supervise_off_turns_it_off_and_saves(monkeypatch, tmp_path) -> None:
    sess, console = _session(tmp_path)
    _reviews(monkeypatch)
    await sess.handle_slash("supervise", ["opus", "--whole-session", FOCUS], "")

    await sess.handle_slash("supervise", ["off"], "off")

    assert sess.meta.auto_supervise == []
    assert sess.meta.auto_supervise_focus == ""
    saved = sess.store.load_session(sess.meta.session_id)[0]
    assert saved.auto_supervise == []
    assert "off" in console.export_text().lower()


async def test_supervise_off_when_it_was_not_on(monkeypatch, tmp_path) -> None:
    sess, console = _session(tmp_path)
    seen = _reviews(monkeypatch)
    await sess.handle_slash("supervise", ["off"], "off")
    assert seen == []
    assert "not on" in console.export_text().lower()


# --- every turn ----------------------------------------------------------------------------


async def test_each_turn_chat_model_answers_first_then_supervisor_reviews(
    monkeypatch, tmp_path
) -> None:
    sess, _ = _session(tmp_path)
    asked = _gemma(sess, monkeypatch, [ANSWER])
    seen = _reviews(monkeypatch)
    await sess.handle_slash("supervise", ["opus", "--whole-session", FOCUS], "")

    await sess.handle_chat_turn(QUESTION)

    assert asked == [QUESTION]
    (kw,) = seen
    assert kw["supervisors"] == ["opus"]
    assert kw["question"] == QUESTION
    assert kw["answer"] == ANSWER
    assert kw["answered_by"] == "gemma"
    assert kw["focus"] == FOCUS
    # The better answer is now the latest reply.
    assert sess.history[-1] == {"role": "assistant", "content": f"Better: {ANSWER}"}


async def test_every_turn_is_reviewed_until_off(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    _gemma(sess, monkeypatch, ["one", "two", "three"])
    seen = _reviews(monkeypatch)
    await sess.handle_slash("supervise", ["opus", "--whole-session"], "")

    await sess.handle_chat_turn("first")
    await sess.handle_chat_turn("second")
    await sess.handle_slash("supervise", ["off"], "off")
    await sess.handle_chat_turn("third")

    assert [kw["answer"] for kw in seen] == ["one", "two"]
    assert [kw["question"] for kw in seen] == ["first", "second"]


async def test_saved_merger_is_used(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    _gemma(sess, monkeypatch, [ANSWER])
    seen = _reviews(monkeypatch)
    await sess.handle_slash(
        "supervise", ["opus", "--merge-by", "neon-high", "--whole-session"], ""
    )
    assert sess.meta.auto_supervise_merger == "neon-high"

    await sess.handle_chat_turn(QUESTION)

    assert seen[-1]["merger"] == "neon-high"


async def test_slash_commands_are_not_reviewed(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    seen = _reviews(monkeypatch)
    await sess.handle_slash("supervise", ["opus", "--whole-session"], "")
    await sess.handle_slash("permissions", [], "")
    await sess.handle_slash("help", [], "")
    assert seen == []


async def test_a_failed_turn_is_not_reviewed(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    _gemma(sess, monkeypatch, [])
    seen = _reviews(monkeypatch)

    async def broken_turn(self: Any, **kw: Any) -> DriverTurnResult:
        raise RuntimeError("model crashed")

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", broken_turn)
    await sess.handle_slash("supervise", ["opus", "--whole-session"], "")

    with pytest.raises(RuntimeError, match="model crashed"):
        await sess.handle_chat_turn(QUESTION)
    assert seen == []


# --- one-off /supervise with a question and no answer yet ----------------------------------


async def test_one_off_question_goes_to_the_chat_model_first(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    asked = _gemma(sess, monkeypatch, [ANSWER])
    seen = _reviews(monkeypatch)

    await sess.handle_slash("supervise", ["opus", QUESTION], f'opus "{QUESTION}"')

    assert asked == [QUESTION]
    (kw,) = seen
    assert kw["supervisors"] == ["opus"]
    assert kw["question"] == QUESTION
    assert kw["answer"] == ANSWER
    assert kw["focus"] == ""
    assert sess.meta.auto_supervise == []  # a one-off review doesn't turn session mode on
    assert sess.history[0] == {"role": "user", "content": QUESTION}
    assert sess.history[-1] == {"role": "assistant", "content": f"Better: {ANSWER}"}


async def test_one_off_question_with_session_on_is_reviewed_once(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    _gemma(sess, monkeypatch, [ANSWER])
    seen = _reviews(monkeypatch)
    await sess.handle_slash("supervise", ["opus", "--whole-session", FOCUS], "")

    await sess.handle_slash("supervise", ["opus", QUESTION], "")

    assert len(seen) == 1
    assert seen[0]["answer"] == ANSWER


async def test_no_answer_from_the_chat_model_falls_back_to_the_supervisors(
    monkeypatch, tmp_path
) -> None:
    sess, console = _session(tmp_path)
    _gemma(sess, monkeypatch, [""])
    seen = _reviews(monkeypatch)

    await sess.handle_slash("supervise", ["opus", QUESTION], "")

    (kw,) = seen
    assert kw["question"] == QUESTION
    assert kw["answer"] == ""
    assert "no answer" in console.export_text().lower()


async def test_with_an_answer_the_text_is_still_focus(monkeypatch, tmp_path) -> None:
    sess, _ = _session(tmp_path)
    asked = _gemma(sess, monkeypatch, [])
    seen = _reviews(monkeypatch)
    sess.history = [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": ANSWER},
    ]

    await sess.handle_slash("supervise", ["opus", FOCUS], f'opus "{FOCUS}"')

    assert asked == []
    assert seen[-1]["focus"] == FOCUS
    assert seen[-1]["answer"] == ANSWER
