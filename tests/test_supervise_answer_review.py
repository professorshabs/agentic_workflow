"""`/supervise`: the chosen supervisors review your last question and the chat model's answer
and give a better answer, which becomes the latest reply. Knowledge the chat model used
(Qdrant, Obsidian) goes to the supervisors too, and the chat models' own knowledge lookups
keep working."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from atlas.harnesses.base import HarnessInvocationResult
from atlas.local_bootstrap import BootstrapResult
from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.tui import app as app_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult, HarnessChatDriver, LocalGemmaDriver
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.supervisors import (
    AnswerReview,
    MergedAnswer,
    ReviewedAnswer,
    ReviewerReport,
    review_answer_parallel,
)
from atlas.tui.tools import WorkspaceToolkit, chat_tool_schemas

QUESTION = "How do I make the nightly dbt job retry failed models?"
ANSWER = "Use `dbt retry` after a failed run."


def _brain(tmp_path: Path) -> Path:
    brain = tmp_path / "open_brain"
    (brain / "machine" / "wiki").mkdir(parents=True)
    (brain / "machine" / "wiki" / "dbt-retries.md").write_text(
        "# dbt Retries\n\nOur Airflow DAG wraps dbt retry with a max of 2 attempts.\n",
        encoding="utf-8",
    )
    return brain


def _session(
    tmp_path: Path, *, driver: str = "gemma", brain: Path | None = None
) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    knowledge = f"knowledge:\n  brain_path: {brain}\n  auto_context: true\n" if brain else ""
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  supervisors: [sonnet, neon-medium]\n" + knowledge,
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions="ask")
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


def _usage(model: str, harness: str, tokens: int = 100) -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text="{}",
        used_model=model,
        harness=harness,
        auth_mode="subscription",
        prompt_tokens=tokens,
        completion_tokens=tokens // 2,
        total_tokens=tokens + tokens // 2,
        cost_source="subscription",
        usage_reported=True,
    )


def _reviewed(better: str = "Run `dbt retry` from the DAG, at most twice.") -> ReviewedAnswer:
    return ReviewedAnswer(
        problems=["It did not say where to run the retry."],
        better_answer=better,
        consolidator="single_supervisor",
        reviewers=[
            ReviewerReport(
                name="opus",
                model="opus",
                harness="claude_code",
                review=AnswerReview(
                    verdict="incomplete",
                    problems=["It did not say where to run the retry."],
                    better_answer=better,
                ),
                usage=_usage("opus", "claude_code"),
            )
        ],
    )


def _seed_exchange(sess: AtlasInteractiveSession, q: str = QUESTION, a: str = ANSWER) -> None:
    sess.history = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    sess.last_prompt = q


# ---------------------------------------------------------------------------------------------
# review_answer_parallel
# ---------------------------------------------------------------------------------------------


class _FakeClaude:
    def __init__(self, *, fail_roles: tuple[str, ...] = ()) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_roles = fail_roles

    async def run_structured(self, **kw: Any) -> HarnessInvocationResult:
        self.calls.append(kw)
        if kw["role"] in self.fail_roles:
            raise RuntimeError(f"claude {kw['role']} failed")
        if kw["role"] == "chat_consolidator":
            out = MergedAnswer(
                problems=["Merged problem"], better_answer="MERGED ANSWER", disagreements=["x"]
            )
        else:
            out = AnswerReview(
                verdict="incomplete",
                problems=[f"{kw['model']} found a gap"],
                better_answer=f"Better answer from {kw['model']}",
                confidence="high" if kw["model"] == "opus" else "medium",
            )
        res = _usage(kw["model"], "claude_code")
        return res.model_copy(update={"text": out.model_dump_json()})


class _FakeAgy:
    def __init__(self, *, fail_roles: tuple[str, ...] = ()) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_roles = fail_roles

    async def run_structured(self, **kw: Any) -> HarnessInvocationResult:
        self.calls.append(kw)
        if kw["role"] in self.fail_roles:
            raise RuntimeError(
                f"Antigravity CLI failed for role '{kw['role']}' (exit=3): warning: --mode plan "
                "has no effect while slash command expansion is disabled.; RESOURCE_EXHAUSTED "
                "(code 429): Individual quota reached. Resets in 114h51m43s."
            )
        if kw["role"] == "chat_consolidator":
            out: Any = MergedAnswer(problems=["Merged problem"], better_answer="MERGED ANSWER")
        else:
            out = AnswerReview(
                verdict="wrong",
                problems=[f"{kw['model']} disagrees"],
                better_answer=f"Better answer from {kw['model']}",
            )
        res = _usage(kw["model"], "agy")
        return res.model_copy(update={"text": out.model_dump_json()})


async def test_single_supervisor_reviews_question_answer_and_knowledge(tmp_path):
    claude, agy = _FakeClaude(), _FakeAgy()
    res = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        focus="check the Airflow part",
        earlier=[{"role": "user", "content": "We use Airflow 3."}],
        knowledge=["<RETRIEVED_KNOWLEDGE>max of 2 attempts</RETRIEVED_KNOWLEDGE>"],
        workspace=tmp_path,
        supervisors=["opus"],
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert res is not None
    assert res.better_answer == "Better answer from opus"
    assert res.problems == ["opus found a gap"]
    assert res.consolidator == "single_supervisor"
    assert agy.calls == []
    (call,) = claude.calls
    assert call["role"] == "chat_supervisor" and call["model"] == "opus"
    assert call["tools"] == ["Read", "Grep", "Glob"]  # read-only
    brief = json.loads(call["user"])
    assert brief["question"] == QUESTION
    assert brief["answer"] == ANSWER
    assert brief["answered_by"] == "gemma"
    assert brief["focus"] == "check the Airflow part"
    assert "We use Airflow 3." in json.dumps(brief["earlier_conversation"])
    assert "max of 2 attempts" in brief["knowledge"]
    assert "better_answer" in json.dumps(call["json_schema"])


async def test_sonnet_and_neon_review_in_parallel_and_sonnet_merges_by_default(tmp_path):
    claude, agy = _FakeClaude(), _FakeAgy()
    res = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["sonnet", "neon-medium"],
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert res is not None
    assert res.better_answer == "MERGED ANSWER"
    assert res.consolidator == "claude_code/sonnet"
    assert [r.name for r in res.reviewers] == ["sonnet", "neon-medium"]
    assert [c["role"] for c in agy.calls] == ["chat_supervisor"]  # Neon only reviewed
    (merge,) = [c for c in claude.calls if c["role"] == "chat_consolidator"]
    assert merge["model"] == "sonnet"
    assert merge["tools"] is None and merge["cwd"] is None  # the merge reads nothing
    payload = json.loads(merge["user"])
    assert payload["question"] == QUESTION
    answers = json.dumps(payload)
    assert "Better answer from sonnet" in answers
    assert "Better answer from gemini-4-neon-medium" in answers


async def test_any_model_can_merge(tmp_path):
    claude, agy = _FakeClaude(), _FakeAgy()
    res = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["opus", "neon-high"],
        merger="neon-medium",
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert res is not None and res.consolidator == "agy/gemini-4-neon-medium"
    merge = [c for c in agy.calls if c["role"] == "chat_consolidator"][0]
    assert merge["cwd"] is None
    assert not [c for c in claude.calls if c["role"] == "chat_consolidator"]

    claude2 = _FakeClaude()
    res2 = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["sonnet", "neon-medium"],
        merger="opus",
        claude_adapter=claude2,  # type: ignore[arg-type]
        agy_adapter=_FakeAgy(),  # type: ignore[arg-type]
    )
    assert res2 is not None and res2.consolidator == "claude_code/opus"


async def test_merge_falls_back_to_the_other_merger_then_the_most_confident_review(tmp_path):
    # Sonnet can't merge -> Neon Medium merges.
    claude = _FakeClaude(fail_roles=("chat_consolidator",))
    agy = _FakeAgy()
    res = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["opus", "neon-high"],
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert res is not None and res.consolidator == "agy/gemini-4-neon-medium"
    assert res.better_answer == "MERGED ANSWER"
    assert any(
        "Claude Sonnet 5.5 merge failed" in n and "trying Gemini 4 Neon (medium)" in n
        for n in res.notices
    )

    # Neon Medium (chosen) can't merge, e.g. out of quota -> Sonnet merges.
    res_b = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["opus", "neon-high"],
        merger="neon-medium",
        claude_adapter=_FakeClaude(),  # type: ignore[arg-type]
        agy_adapter=_FakeAgy(fail_roles=("chat_consolidator",)),  # type: ignore[arg-type]
    )
    assert res_b is not None and res_b.consolidator == "claude_code/sonnet"

    # Both fail -> the most confident review.
    res2 = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["opus", "neon-high"],
        claude_adapter=_FakeClaude(fail_roles=("chat_consolidator",)),  # type: ignore[arg-type]
        agy_adapter=_FakeAgy(fail_roles=("chat_consolidator",)),  # type: ignore[arg-type]
    )
    assert res2 is not None
    assert res2.better_answer == "Better answer from opus"  # opus said confidence=high
    assert res2.consolidator == "best_single_review"


async def test_unknown_merger_falls_back_to_sonnet(tmp_path):
    claude = _FakeClaude()
    res = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["opus", "neon-high"],
        merger="nonsense-model",
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=_FakeAgy(),  # type: ignore[arg-type]
    )
    assert res is not None and res.consolidator == "claude_code/sonnet"
    assert any("Unknown merge model 'nonsense-model'" in n for n in res.notices)


async def test_failed_supervisor_notice_is_short_and_survivor_answers(tmp_path):
    claude, agy = _FakeClaude(), _FakeAgy(fail_roles=("chat_supervisor",))
    res = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["sonnet", "neon-medium"],
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert res is not None
    assert res.better_answer == "Better answer from sonnet"
    (notice,) = [n for n in res.notices if "neon-medium" in n]
    assert "RESOURCE_EXHAUSTED" in notice and "Resets in 114h51m43s" in notice
    assert "--mode plan" not in notice


async def test_all_supervisors_failing_returns_none(tmp_path):
    claude = _FakeClaude(fail_roles=("chat_supervisor",))
    res = await review_answer_parallel(
        question=QUESTION,
        answer=ANSWER,
        answered_by="gemma",
        workspace=tmp_path,
        supervisors=["opus"],
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=_FakeAgy(),  # type: ignore[arg-type]
    )
    assert res is None


async def test_without_a_previous_answer_the_supervisor_answers_the_question(tmp_path):
    claude = _FakeClaude()
    res = await review_answer_parallel(
        question=QUESTION,
        answer="",
        answered_by="",
        workspace=tmp_path,
        supervisors=["opus"],
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=_FakeAgy(),  # type: ignore[arg-type]
    )
    assert res is not None
    brief = json.loads(claude.calls[0]["user"])
    assert brief["task"] == "answer"
    assert "answer" not in brief or brief["answer"] == ""


# ---------------------------------------------------------------------------------------------
# /supervise in chat
# ---------------------------------------------------------------------------------------------


async def test_supervise_with_a_model_name_reviews_the_last_answer(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _seed_exchange(sess)
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")

    (kw,) = seen
    assert kw["supervisors"] == ["opus"]
    assert kw["question"] == QUESTION
    assert kw["answer"] == ANSWER
    assert kw["answered_by"] == "gemma"
    assert kw["focus"] == ""
    assert sess.meta.supervisors is None  # the saved panel is unchanged

    out = console.export_text()
    assert "Asking Claude Opus 5.5 to review the last answer" in out
    assert "It did not say where to run the retry." in out
    assert "Run `dbt retry` from the DAG" in out or "Run dbt retry from the DAG" in out
    # The better answer is now the latest reply.
    assert sess.history[-1] == {
        "role": "assistant",
        "content": "Run `dbt retry` from the DAG, at most twice.",
    }
    assert sess.history[-2]["role"] == "user"
    assert sess.history[-2]["content"].startswith("Supervisor review (Claude Opus 5.5)")
    events = sess.store.read_transcript(sess.meta.session_id)
    assert events[-1]["kind"] == "assistant"
    assert events[-1]["text"] == "Run `dbt retry` from the DAG, at most twice."
    assert events[-1]["model"] == "Claude Opus 5.5"
    roles = [c["role"] for c in sess.session_calls]
    assert roles == ["chat_supervisor"]


async def test_supervise_model_list_and_focus_text(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _seed_exchange(sess)
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash(
        "supervise", ["opus,neon-high", "check", "the", "SQL"], "opus,neon-high check the SQL"
    )
    assert seen[-1]["supervisors"] == ["opus", "neon-high"]
    assert seen[-1]["focus"] == "check the SQL"

    await sess.handle_slash("supervise", ["opus", "hydrogen-high"], "opus hydrogen-high")
    assert seen[-1]["supervisors"] == ["opus", "hydrogen-high"]
    assert seen[-1]["focus"] == ""


async def test_bare_supervise_uses_the_active_panel(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _seed_exchange(sess)
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", [], "")
    assert seen[-1]["supervisors"] == ["sonnet", "neon-medium"]
    sess.meta.supervisors = ["fable"]
    await sess.handle_slash("supervise", [], "")
    assert seen[-1]["supervisors"] == ["fable"]


async def test_supervising_twice_reviews_the_improved_answer_for_the_original_question(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path)
    _seed_exchange(sess)
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed(better=f"Answer v{len(seen) + 1}")

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")
    await sess.handle_slash("supervise", ["sonnet"], "sonnet")
    assert seen[1]["question"] == QUESTION
    assert seen[1]["answer"] == "Answer v2"
    assert seen[1]["answered_by"] == "Claude Opus 5.5 (supervisor)"
    roles = [m["role"] for m in sess.history]
    assert roles == ["user", "assistant"] * 3  # still alternating for Gemma


async def test_supervise_without_an_answer(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed(better="Direct answer")

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert seen == []
    assert "Nothing to review yet" in console.export_text()

    # With a question and no answer yet, the chat model answers first and the supervisor
    # reviews that answer (owner decision 2026-12-05, docs/SUPERVISE_SESSION_DESIGN.md).
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)

    async def fake_gemma_turn(self: Any, **kw: Any) -> DriverTurnResult:
        return DriverTurnResult(
            text="Gemma's answer", driver="gemma", model="gemma", harness="local_openai"
        )

    async def no_knowledge(text: str) -> str:
        return ""

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_gemma_turn)
    monkeypatch.setattr(sess, "_auto_knowledge", no_knowledge)
    await sess.handle_slash("supervise", ["opus", "what", "is", "dbt?"], "opus what is dbt?")
    assert seen[-1]["question"] == "what is dbt?"
    assert seen[-1]["answer"] == "Gemma's answer"
    assert sess.history[0] == {"role": "user", "content": "what is dbt?"}
    assert sess.history[-1] == {"role": "assistant", "content": "Direct answer"}


async def test_failed_review_leaves_the_conversation_alone(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _seed_exchange(sess)

    async def fake_review(**_kw: Any) -> None:
        return None

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert "No supervisor could review the answer" in console.export_text()
    assert len(sess.history) == 2


async def test_supervise_raw_shows_each_review(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _seed_exchange(sess)

    async def fake_review(**_kw: Any) -> ReviewedAnswer:
        rev = _reviewed()
        return rev.model_copy(
            update={
                "reviewers": [
                    *rev.reviewers,
                    ReviewerReport(name="neon-medium", model="m", harness="agy", error="429 quota"),
                ]
            }
        )

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["--raw"], "--raw")
    out = console.export_text()
    assert "opus" in out and "incomplete" in out
    assert "neon-medium" in out and "429 quota" in out


async def test_harness_chat_model_gets_the_improved_answer_on_the_next_turn(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path, driver="sonnet")
    _seed_exchange(sess)

    async def fake_review(**_kw: Any) -> ReviewedAnswer:
        return _reviewed(better="IMPROVED ANSWER TEXT")

    seen_prompts: list[str] = []

    async def fake_harness_turn(self: Any, **kw: Any) -> DriverTurnResult:
        seen_prompts.append(str(kw["user_text"]))
        return DriverTurnResult(text="ok", driver="sonnet", model="sonnet", harness="claude_code")

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    monkeypatch.setattr(HarnessChatDriver, "run_turn", fake_harness_turn)
    await sess.handle_slash("supervise", ["opus"], "opus")
    await sess.handle_chat_turn("and how do I alert on failures?")
    await sess.handle_chat_turn("thanks")
    assert "IMPROVED ANSWER TEXT" in seen_prompts[0]
    assert "and how do I alert on failures?" in seen_prompts[0]
    assert "IMPROVED ANSWER TEXT" not in seen_prompts[1]


# ---------------------------------------------------------------------------------------------
# Qdrant / Obsidian knowledge: still read on questions, and passed to the supervisors
# ---------------------------------------------------------------------------------------------


def test_chat_models_still_have_the_knowledge_tools():
    names = {t["function"]["name"] for t in chat_tool_schemas(allow_shell=True)}
    assert {"search_qdrant", "search_brain", "read_brain_note"} <= names


async def test_toolkit_keeps_what_the_knowledge_tools_returned(tmp_path):
    from atlas.knowledge import KnowledgeConfig

    brain = _brain(tmp_path)
    kit = WorkspaceToolkit(tmp_path, knowledge_cfg=KnowledgeConfig(brain_path=brain))
    out = await kit.dispatch("search_brain", json.dumps({"query": "dbt retry"}))
    assert "dbt Retries" in out
    assert kit.knowledge_results == [out]
    await kit.dispatch("list_files", json.dumps({"path": "."}))
    assert kit.knowledge_results == [out]


async def test_gemma_turn_knowledge_goes_to_the_supervisors(monkeypatch, tmp_path):
    brain = _brain(tmp_path)
    sess, _ = _session(tmp_path, brain=brain)
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)

    async def fake_gemma_turn(self: Any, **kw: Any) -> DriverTurnResult:
        kit = kw["toolkit"]
        await kit.dispatch("search_brain", json.dumps({"query": "dbt retry"}))
        return DriverTurnResult(text=ANSWER, driver="gemma", model="gemma", harness="local_openai")

    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_gemma_turn)
    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_chat_turn(QUESTION)
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert any("max of 2 attempts" in k for k in seen[-1]["knowledge"])


async def test_harness_turn_auto_knowledge_goes_to_the_supervisors(monkeypatch, tmp_path):
    brain = _brain(tmp_path)
    sess, _ = _session(tmp_path, driver="sonnet", brain=brain)
    seen_prompts: list[str] = []

    async def fake_harness_turn(self: Any, **kw: Any) -> DriverTurnResult:
        seen_prompts.append(str(kw["user_text"]))
        return DriverTurnResult(text=ANSWER, driver="sonnet", model="sonnet", harness="claude_code")

    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(HarnessChatDriver, "run_turn", fake_harness_turn)
    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_chat_turn("What does my obsidian brain say about dbt retry?")
    # The chat model still gets the Obsidian excerpt (auto-context unchanged) ...
    assert "<RETRIEVED_KNOWLEDGE>" in seen_prompts[0] and "max of 2 attempts" in seen_prompts[0]
    # ... and so do the supervisors.
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert any("max of 2 attempts" in k for k in seen[-1]["knowledge"])


async def test_review_fetches_knowledge_when_the_turn_had_none(monkeypatch, tmp_path):
    brain = _brain(tmp_path)
    sess, _ = _session(tmp_path, brain=brain)
    _seed_exchange(sess, q="What does the wiki say about dbt retry?", a="Not sure.")
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert any("max of 2 attempts" in k for k in seen[-1]["knowledge"])


async def test_stale_turn_knowledge_is_not_reused_after_rewind(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _seed_exchange(sess)
    sess._last_turn_knowledge = ("some other answer", ["OLD EXCERPT"])
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert seen[-1]["knowledge"] == []


# ---------------------------------------------------------------------------------------------
# Search first: Atlas looks in Qdrant and Obsidian before the chat model answers
# ---------------------------------------------------------------------------------------------


def _jlp_brain(tmp_path: Path) -> Path:
    brain = tmp_path / "open_brain"
    (brain / "human" / "clients").mkdir(parents=True)
    (brain / "human" / "clients" / "jlp.md").write_text(
        "# JLP\n\nJLP is the John Lewis Partnership; we run its Partnership Data Platform.\n",
        encoding="utf-8",
    )
    (brain / "human" / "clients" / "other.md").write_text(
        "# What is it\n\nWhat is the plan for the week? It is fine.\n", encoding="utf-8"
    )
    return brain


def _grounding_session(
    tmp_path: Path, mode: str, *, driver: str = "gemma"
) -> tuple[AtlasInteractiveSession, Console]:
    brain = _jlp_brain(tmp_path)
    sess, console = _session(tmp_path, driver=driver, brain=brain)
    from dataclasses import replace

    sess.knowledge_cfg = replace(sess.knowledge_cfg, auto_context=mode)
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)
    return sess, console


def _fake_qdrant(calls: list[str], *, fail: bool = False) -> Any:
    async def fake(query: str, *_a: Any, **_kw: Any) -> Any:
        from atlas.knowledge import QdrantHit, QdrantSearchResult

        calls.append(query)
        if fail:
            raise RuntimeError("connection refused")
        return QdrantSearchResult(
            query=query,
            mode="semantic",
            collections=["knowledge_base"],
            hits=[QdrantHit(collection="knowledge_base", score=0.9, title="PDP onboarding",
                            text="JLP Partnership Data Platform onboarding")],
        )

    return fake


def _capture_gemma(monkeypatch: Any, prompts: list[str]) -> None:
    async def fake_gemma_turn(self: Any, **kw: Any) -> DriverTurnResult:
        prompts.append(str(kw["user_text"]))
        return DriverTurnResult(text="ok", driver="gemma", model="gemma", harness="local_openai")

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_gemma_turn)


def test_grounding_query_keeps_the_words_worth_searching():
    from atlas.knowledge import grounding_query

    assert grounding_query("What is JLP?") == "jlp"
    assert grounding_query("What's the JLP payments platform?") == "jlp payments platform"
    assert grounding_query("thanks!") == ""
    assert grounding_query("this is on my qdrant and on obsidian") == ""


def test_auto_context_setting_values(tmp_path):
    from atlas.knowledge import KnowledgeConfig, parse_auto_context
    from atlas.router import _validate_knowledge_config  # type: ignore[attr-defined]

    assert parse_auto_context(None) == "keywords"
    assert parse_auto_context(True) == "keywords"
    assert parse_auto_context(False) == "off"
    assert parse_auto_context("Always") == "always"
    assert KnowledgeConfig.from_dict({"auto_context": "always"}).auto_context == "always"
    for ok in (True, False, "always", "keywords", "off"):
        _validate_knowledge_config({"auto_context": ok})
    import pytest

    with pytest.raises(ValueError, match="always, keywords or off"):
        _validate_knowledge_config({"auto_context": "sometimes"})


def test_shipped_configs_search_first():
    repo = Path(__file__).resolve().parents[1]
    for name in ("harness.yaml", "models.yaml"):
        cfg = ModelRouter(repo / "config" / name).knowledge_config()
        from atlas.knowledge import KnowledgeConfig

        assert KnowledgeConfig.from_dict(cfg).auto_context == "always", name


async def test_always_searches_qdrant_and_obsidian_before_gemma_answers(monkeypatch, tmp_path):
    sess, console = _grounding_session(tmp_path, "always")
    qdrant_calls: list[str] = []
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant(qdrant_calls))
    prompts: list[str] = []
    _capture_gemma(monkeypatch, prompts)

    await sess.handle_chat_turn("What is JLP?")
    assert qdrant_calls == ["jlp"]
    prompt = prompts[0]
    assert prompt.index("<RETRIEVED_KNOWLEDGE>") < prompt.index("USER REQUEST:\nWhat is JLP?")
    assert "PDP onboarding" in prompt  # Qdrant
    assert "John Lewis Partnership" in prompt  # Obsidian
    assert "What is the plan for the week" not in prompt  # filler words don't match notes
    out = console.export_text()
    assert "Searched Qdrant and Obsidian first: Qdrant: 1 hit(s) (semantic)" in out
    assert "Obsidian: 1 note(s)" in out
    # Only the question goes into the conversation, not the excerpts.
    assert sess.history[-2] == {"role": "user", "content": "What is JLP?"}
    # ... and /supervise gets what Gemma had.
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert any("John Lewis Partnership" in k for k in seen[-1]["knowledge"])


async def test_always_also_grounds_claude_code_and_agy_chat(monkeypatch, tmp_path):
    sess, _ = _grounding_session(tmp_path, "always", driver="sonnet")
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant([]))
    prompts: list[str] = []

    async def fake_harness_turn(self: Any, **kw: Any) -> DriverTurnResult:
        prompts.append(str(kw["user_text"]))
        return DriverTurnResult(text="ok", driver="sonnet", model="sonnet", harness="claude_code")

    monkeypatch.setattr(HarnessChatDriver, "run_turn", fake_harness_turn)
    await sess.handle_chat_turn("What is JLP?")
    assert "John Lewis Partnership" in prompts[0] and "PDP onboarding" in prompts[0]


async def test_nothing_to_search_for_skips_the_lookup(monkeypatch, tmp_path):
    sess, console = _grounding_session(tmp_path, "always")
    qdrant_calls: list[str] = []
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant(qdrant_calls))
    prompts: list[str] = []
    _capture_gemma(monkeypatch, prompts)
    await sess.handle_chat_turn("thanks!")
    assert qdrant_calls == []
    assert prompts == ["thanks!"]
    assert "Searched Qdrant" not in console.export_text()


async def test_naming_the_sources_searches_for_the_previous_question(monkeypatch, tmp_path):
    sess, _ = _grounding_session(tmp_path, "always")
    qdrant_calls: list[str] = []
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant(qdrant_calls))
    prompts: list[str] = []
    _capture_gemma(monkeypatch, prompts)
    await sess.handle_chat_turn("What is JLP?")
    await sess.handle_chat_turn("this is on my qdrant and on obsidian")
    assert qdrant_calls == ["jlp", "jlp"]
    assert "John Lewis Partnership" in prompts[1]


async def test_keywords_mode_only_searches_when_asked_and_off_never(monkeypatch, tmp_path):
    sess, _ = _grounding_session(tmp_path, "keywords")
    qdrant_calls: list[str] = []
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant(qdrant_calls))
    prompts: list[str] = []
    _capture_gemma(monkeypatch, prompts)
    await sess.handle_chat_turn("What is JLP?")
    assert "<RETRIEVED_KNOWLEDGE>" not in prompts[-1]
    await sess.handle_chat_turn("What does my obsidian say about JLP?")
    assert "John Lewis Partnership" in prompts[-1]
    assert qdrant_calls == []  # only the brain was named

    from dataclasses import replace

    sess.knowledge_cfg = replace(sess.knowledge_cfg, auto_context="off")
    await sess.handle_chat_turn("What does my obsidian and qdrant say about JLP?")
    assert "<RETRIEVED_KNOWLEDGE>" not in prompts[-1]
    assert qdrant_calls == []


async def test_a_qdrant_failure_is_shown_once_and_obsidian_still_answers(monkeypatch, tmp_path):
    sess, console = _grounding_session(tmp_path, "always")
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant([], fail=True))
    prompts: list[str] = []
    _capture_gemma(monkeypatch, prompts)
    await sess.handle_chat_turn("What is JLP?")
    await sess.handle_chat_turn("Who runs the JLP data platform?")
    out = console.export_text()
    assert out.count("Qdrant auto-search skipped: connection refused") == 1
    assert "John Lewis Partnership" in prompts[0] and "John Lewis Partnership" in prompts[1]


async def test_the_search_line_says_on_every_message_that_qdrant_was_not_reached(
    monkeypatch, tmp_path
):
    sess, console = _grounding_session(tmp_path, "always")
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant([], fail=True))
    _capture_gemma(monkeypatch, [])
    await sess.handle_chat_turn("What is JLP?")
    await sess.handle_chat_turn("Who runs the JLP data platform?")
    out = console.export_text()
    assert out.count("Searched Obsidian first (Qdrant not reachable): Obsidian: 1 note(s)") == 2
    assert "Searched Qdrant and Obsidian" not in out


async def test_the_search_line_names_a_source_that_found_nothing(monkeypatch, tmp_path):
    from atlas.knowledge import QdrantSearchResult

    async def empty_qdrant(query: str, *_a: Any, **_kw: Any) -> Any:
        return QdrantSearchResult(query=query, mode="semantic", collections=["kb"], hits=[])

    sess, console = _grounding_session(tmp_path, "always")
    monkeypatch.setattr("atlas.knowledge.search_qdrant", empty_qdrant)
    _capture_gemma(monkeypatch, [])
    await sess.handle_chat_turn("What is JLP?")
    out = console.export_text()
    assert (
        "Searched Qdrant and Obsidian first: Qdrant: nothing relevant · Obsidian: 1 note(s)"
    ) in out


async def test_the_search_line_when_no_source_could_be_searched(monkeypatch, tmp_path):
    def broken_brain(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("brain folder missing")

    sess, console = _grounding_session(tmp_path, "always")
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant([], fail=True))
    monkeypatch.setattr("atlas.knowledge.search_brain", broken_brain)
    prompts: list[str] = []
    _capture_gemma(monkeypatch, prompts)
    await sess.handle_chat_turn("What is JLP?")
    out = console.export_text()
    assert "Couldn't search your notes (Qdrant not reachable, Obsidian couldn't be read)" in out
    assert "<RETRIEVED_KNOWLEDGE>" not in prompts[0]


async def test_the_search_line_names_only_the_source_asked_for(monkeypatch, tmp_path):
    sess, console = _grounding_session(tmp_path, "keywords")
    qdrant_calls: list[str] = []
    monkeypatch.setattr("atlas.knowledge.search_qdrant", _fake_qdrant(qdrant_calls))
    _capture_gemma(monkeypatch, [])
    await sess.handle_chat_turn("check my obsidian: what is JLP?")
    out = console.export_text()
    assert qdrant_calls == []
    assert "Searched Obsidian first: Obsidian: 1 note(s)" in out


def test_gemma_is_told_to_ground_answers_first():
    from atlas.tui.drivers import _GEMMA_CHAT_SYSTEM

    assert "<RETRIEVED_KNOWLEDGE>" in _GEMMA_CHAT_SYSTEM
    assert "before answering from general knowledge" in _GEMMA_CHAT_SYSTEM


async def test_undo_removes_the_supervised_answer(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    sess.store.append_event(sess.meta.session_id, "user", text=QUESTION)
    sess.store.append_event(sess.meta.session_id, "assistant", text=ANSWER)
    _seed_exchange(sess)

    async def fake_review(**_kw: Any) -> ReviewedAnswer:
        return _reviewed(better="BETTER")

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert sess.history[-1]["content"] == "BETTER"
    await sess.handle_slash("rewind", ["1"], "1")
    assert sess.history == [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": ANSWER},
    ]


async def test_supervise_merger_from_config_and_flag(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _seed_exchange(sess)
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        rev = _reviewed()
        return rev.model_copy(update={"consolidator": "claude_code/sonnet"})

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    # No setting: Sonnet merges; the panel is Sonnet || Neon Medium.
    await sess.handle_slash("supervise", [], "")
    assert seen[-1]["supervisors"] == ["sonnet", "neon-medium"]
    assert seen[-1]["merger"] == "sonnet"
    assert (
        "Asking Claude Sonnet 5.5 || Gemini 4 Neon (medium) to review the last answer"
        in console.export_text()
    )

    # chat.review_merger in the config
    sess.router.cfg.setdefault("chat", {})["review_merger"] = "opus"
    await sess.handle_slash("supervise", [], "")
    assert seen[-1]["merger"] == "opus"

    # --merge-by for one call, in either spelling, alongside model names and focus text
    await sess.handle_slash(
        "supervise",
        ["sonnet,neon-medium", "--merge-by", "neon-high", "check", "SQL"],
        "sonnet,neon-medium --merge-by neon-high check SQL",
    )
    assert seen[-1]["supervisors"] == ["sonnet", "neon-medium"]
    assert seen[-1]["merger"] == "neon-high"
    assert seen[-1]["focus"] == "check SQL"
    await sess.handle_slash("supervise", ["--merge-by=haiku"], "--merge-by=haiku")
    assert seen[-1]["merger"] == "haiku"

    # A typo is refused before any model is called.
    calls = len(seen)
    await sess.handle_slash("supervise", ["--merge-by", "sonet"], "--merge-by sonet")
    assert len(seen) == calls
    assert "Unknown merge model 'sonet'" in console.export_text()


async def test_supervise_says_who_merged(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _seed_exchange(sess)

    async def fake_review(**_kw: Any) -> ReviewedAnswer:
        rev = _reviewed()
        second = rev.reviewers[0].model_copy(update={"name": "neon-medium", "harness": "agy"})
        return rev.model_copy(
            update={"consolidator": "claude_code/sonnet", "reviewers": [*rev.reviewers, second]}
        )

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    await sess.handle_slash("supervise", ["opus,neon-medium"], "opus,neon-medium")
    out = console.export_text()
    assert (
        "reviewed by Claude Opus 5.5 || Gemini 4 Neon (medium) · merged by Claude Sonnet 5.5"
        in out
    )


def test_review_merger_config_validation_and_shipped_default(tmp_path):
    import pytest

    from atlas.router import _validate_chat_config  # type: ignore[attr-defined]

    _validate_chat_config({"review_merger": "sonnet"})
    with pytest.raises(ValueError, match="chat.review_merger"):
        _validate_chat_config({"review_merger": ""})
    with pytest.raises(ValueError, match="chat.review_merger"):
        _validate_chat_config({"review_merger": ["sonnet"]})
    repo = Path(__file__).resolve().parents[1]
    chat = ModelRouter(repo / "config" / "harness.yaml").chat_config()
    assert chat["review_merger"] == "sonnet"
    assert chat["supervisors"] == ["sonnet", "neon-medium"]


async def test_select_with_a_model_name_does_not_turn_the_name_into_focus(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    _seed_exchange(sess)
    seen: list[dict[str, Any]] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw)
        return _reviewed()

    async def fake_pick() -> list[str]:
        return ["sonnet", "neon-medium"]

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    monkeypatch.setattr(sess, "_select_supervisor_models", fake_pick)
    await sess.handle_slash("supervise", ["--select", "sonnet"], "--select sonnet")
    assert seen[-1]["supervisors"] == ["sonnet", "neon-medium"]  # the picker decides
    assert seen[-1]["focus"] == ""  # "sonnet" is a model name, not something to check
