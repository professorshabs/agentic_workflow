"""Gemma reviews only on request, the cheap `/review`, and cost per command (2026-12-18).

docs/GEMMA_ON_REQUEST_REVIEW_DESIGN.md. No real harness or model is called: the Gemma loop,
`ClaudeCodeAdapter.run_structured` and hand-offs are stand-ins.
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses.base import HarnessInvocationResult
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.tui import app as app_mod
from atlas.tui import drivers as drivers_module
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import LocalGemmaDriver
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)
CAND = LocalModelCandidate(
    provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://127.0.0.1:1234/v1"
)


def _session(tmp_path: Path, *, chat: str = "", driver: str = "gemma", perms: str = "ask") -> Any:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG + (f"chat:\n{chat}" if chat else ""), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions=perms)
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(
            BrandIdentity(), Console(file=io.StringIO(), no_color=True, width=200)
        ),
    )
    sess._interactive = False
    return sess


def _out(sess: Any) -> str:
    return sess.renderer.console.file.getvalue()


def _no_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    async def forbidden(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("a cloud reviewer or hand-off ran without the user asking")

    monkeypatch.setattr(drivers_module, "consult_supervisors_parallel", forbidden)
    monkeypatch.setattr(drivers_module, "run_scratch_handoff", forbidden)
    monkeypatch.setattr("atlas.tui.handoff.run_scratch_handoff", forbidden)


# -- Gemma: reviewers only on request ------------------------------------------------------


async def test_gemma_on_request_offers_no_consults_and_never_escalates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session(tmp_path)  # no `gemma_reviews` key: the default is on_request
    _no_cloud(monkeypatch)
    seen: dict[str, Any] = {}

    async def fake_loop(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        seen["tools"] = [t["function"]["name"] for t in kwargs["tools"]]
        seen["system"] = kwargs["messages"][0]["content"]
        seen["hint"] = kwargs.get("repetition_recovery_hint") or ""
        return "", {"prompt_tokens": 5, "completion_tokens": 0}  # stuck: no answer

    monkeypatch.setattr(drivers_module, "run_openai_tool_loop", fake_loop)
    res = await LocalGemmaDriver(candidate=CAND, router=sess.router).run_turn(
        user_text="fix the flaky test",
        history=[],
        toolkit=sess._make_toolkit(),
        notify=lambda _m: None,
    )
    assert "consult_supervisors" not in seen["tools"]
    assert "consult_supervisors" not in seen["system"]
    assert "consult_supervisors" not in seen["hint"]
    assert "Nothing was sent to a cloud model" in res.text
    assert "/review" in res.text and "/handoff" in res.text
    assert not [c for c in res.extra_calls if c.get("role") != "chat_driver"]


async def test_gemma_auto_mode_keeps_consults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session(tmp_path, chat="  gemma_reviews: auto\n")
    seen: dict[str, Any] = {}

    async def fake_loop(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        seen["tools"] = [t["function"]["name"] for t in kwargs["tools"]]
        seen["system"] = kwargs["messages"][0]["content"]
        return "Done.", {"prompt_tokens": 5, "completion_tokens": 2}

    monkeypatch.setattr(drivers_module, "run_openai_tool_loop", fake_loop)
    res = await LocalGemmaDriver(candidate=CAND, router=sess.router).run_turn(
        user_text="hi", history=[], toolkit=sess._make_toolkit(), notify=lambda _m: None
    )
    assert res.text == "Done."
    assert "consult_supervisors" in seen["tools"]
    assert "consult_supervisors" in seen["system"]


async def test_gemma_unavailable_does_not_hand_off_on_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.local_bootstrap import BootstrapResult

    sess = _session(tmp_path)
    _no_cloud(monkeypatch)

    async def nothing(*_a: Any, **_kw: Any) -> str:
        return ""

    monkeypatch.setattr(app_mod.AtlasInteractiveSession, "_auto_knowledge", nothing)
    sess.bootstrap_result = BootstrapResult(ready=False, reason="LM Studio is not running")
    await sess.handle_chat_turn("hello")
    out = _out(sess)
    assert "LM Studio is not running" in out
    assert "/handoff" in out and "handing off" not in out


async def test_gemma_unavailable_in_auto_mode_still_hands_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.local_bootstrap import BootstrapResult
    from atlas.tui.handoff import HandoffResult

    sess = _session(tmp_path, chat="  gemma_reviews: auto\n")
    seen: list[str] = []

    async def fake_handoff(**kw: Any) -> HandoffResult:
        seen.append(kw["prompt_text"])
        return HandoffResult(
            applied=False, harness="claude_code", model="sonnet", diff_text="", summary="Did it."
        )

    async def nothing(*_a: Any, **_kw: Any) -> str:
        return ""

    monkeypatch.setattr("atlas.tui.handoff.run_scratch_handoff", fake_handoff)
    monkeypatch.setattr(app_mod.AtlasInteractiveSession, "_auto_knowledge", nothing)
    sess.bootstrap_result = BootstrapResult(ready=False, reason="LM Studio is not running")
    await sess.handle_chat_turn("hello")
    assert seen == ["hello"]
    assert "handing off" in _out(sess) and "Did it." in _out(sess)


# -- /review ---------------------------------------------------------------------------------


def _review_reply(edits: list[dict[str, str]] | None = None) -> HarnessInvocationResult:
    payload = {
        "verdict": "has_problems",
        "summary": "The fix misses the zero case.",
        "issues": ["`parse_amount('0')` should be allowed."],
        "edits": edits or [],
    }
    return HarnessInvocationResult(
        text=json.dumps(payload),
        used_model="haiku",
        harness="claude_code",
        auth_mode="subscription",
        prompt_tokens=1200,
        completion_tokens=150,
        total_tokens=1350,
        api_cost_usd=0.0016,
    )


def _session_with_a_turn(tmp_path: Path, perms: str = "auto-edit") -> Any:
    sess = _session(tmp_path, perms=perms)
    ws = sess.workspace
    (ws / "amounts.py").write_text(
        "def parse_amount(raw):\n    return int(raw)\n", encoding="utf-8"
    )
    (ws / ".env").write_text("TOKEN=old-secret-value\n", encoding="utf-8")
    sess.checkpoints.capture(0)  # before the turn, as handle_chat_turn does
    (ws / "amounts.py").write_text(
        "def parse_amount(raw):\n    value = int(raw)\n    if value <= 0:\n"
        "        raise ValueError('negative')\n    return value\n",
        encoding="utf-8",
    )
    (ws / ".env").write_text("TOKEN=new-secret-value\n", encoding="utf-8")
    sess.history += [
        {"role": "user", "content": "Reject negative amounts in parse_amount."},
        {"role": "assistant", "content": "Done: parse_amount now raises for negatives."},
    ]
    return sess


@pytest.mark.skipif(shutil.which("git") is None, reason="checkpoints need git")
async def test_review_sends_one_compact_request_to_haiku(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session_with_a_turn(tmp_path)
    calls: list[dict[str, Any]] = []

    async def fake_structured(self: Any, **kw: Any) -> HarnessInvocationResult:
        calls.append(kw)
        return _review_reply()

    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", fake_structured)
    await sess.dispatch_user_input("/review check zero")

    assert len(calls) == 1  # one reviewer, no merger
    kw = calls[0]
    assert kw["model"] == "haiku" and kw["tools"] == [] and kw["replace_system_prompt"] is True
    user = kw["user"]
    assert "Reject negative amounts" in user and "raises for negatives" in user
    assert "+    if value <= 0:" in user  # the turn's diff, from the checkpoint
    assert ".env" not in user and "secret-value" not in user  # never sent
    assert "check zero" in user
    assert len(kw["system"]) < 1500 and len(user) < 30_000
    out = _out(sess)
    assert "has problems" in out.lower() and "zero case" in out
    assert "/review used 1,350 tokens" in out  # the per-command cost line
    assert any(c.get("role") == "chat_review" for c in sess.session_calls)
    # Gemma (or any chat model) gets the review with the next message.
    assert "zero case" in sess._pending_quick_review


@pytest.mark.skipif(shutil.which("git") is None, reason="checkpoints need git")
async def test_review_edits_go_through_the_edit_tool_and_its_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit = {
        "path": "amounts.py",
        "old_text": "    if value <= 0:",
        "new_text": "    if value < 0:",
        "why": "zero is allowed",
    }

    async def fake_structured(self: Any, **kw: Any) -> HarnessInvocationResult:
        return _review_reply([edit])

    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", fake_structured)
    sess = _session_with_a_turn(tmp_path / "auto", perms="auto-edit")
    await sess.dispatch_user_input("/review")
    assert "if value < 0:" in (sess.workspace / "amounts.py").read_text(encoding="utf-8")

    ro = _session_with_a_turn(tmp_path / "ro", perms="read-only")
    await ro.dispatch_user_input("/review")
    assert "if value <= 0:" in (ro.workspace / "amounts.py").read_text(encoding="utf-8")
    assert "the session is read-only" in _out(ro)


async def test_review_with_nothing_to_review(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    await sess.dispatch_user_input("/review")
    assert "Nothing to review yet" in _out(sess)


async def test_claude_structured_call_can_replace_the_system_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses.process_group import MockCLIRunner

    envelope = json.dumps({"type": "result", "result": "ok", "is_error": False})
    runner = MockCLIRunner(
        binaries={"claude": "/bin/claude"},
        responses=[(0, "2.1.332", ""), (0, "  --safe-mode  no user setup", ""), (0, envelope, "")],
    )
    adapter = ClaudeCodeAdapter(runner=runner)
    await adapter.run_structured(
        role="reviewer",
        model="haiku",
        system="Be brief.",
        user="Q and A",
        tools=[],
        replace_system_prompt=True,
    )
    main = next(c for c in runner.calls if "-p" in c["args"])
    args = main["args"]
    assert args[args.index("--system-prompt") + 1] == "Be brief."
    assert args[args.index("--tools") + 1] == ""
    assert main["input_text"] == "Q and A"  # no "SYSTEM INSTRUCTIONS" wrapper


# -- cost per reply and per command --------------------------------------------------------


def test_status_line_shows_this_turn_and_the_session(tmp_path: Path) -> None:
    sess = _session(tmp_path, driver="sonnet")
    sess.meta.total_tokens = 98_765
    sess.renderer.render_status_bar(sess.meta, turn_tokens=12_340, turn_cost=0.0412)
    out = _out(sess)
    assert "this turn 12,340 tokens" in out and "0.0412" in out
    assert "session 98,765 tokens" in out


def test_gemma_and_review_config_is_validated(tmp_path: Path) -> None:
    for bad, key in (
        ("  gemma_reviews: sometimes\n", "gemma_reviews"),
        ("  review_model: ''\n", "review_model"),
    ):
        cfg = tmp_path / f"{key}.yaml"
        cfg.write_text(MIN_CFG + "chat:\n" + bad, encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            ModelRouter(cfg)


def test_review_request_and_reply_helpers() -> None:
    from atlas.tui.quick_review import (
        DIFF_MAX_CHARS,
        ReviewEdit,
        build_review_request,
        edit_refusal,
        parse_review,
        review_note,
    )

    no_ckpt = build_review_request(question="q", answer="a", answered_by="gemma", diff=None)
    assert "not available" in no_ckpt and "FOCUS" not in no_ckpt
    assert "(no files changed)" in build_review_request(
        question="q", answer="a", answered_by="gemma", diff="  "
    )
    big = build_review_request(
        question="q", answer="a", answered_by="gemma", diff="x" * (DIFF_MAX_CHARS + 50)
    )
    assert "diff cut at" in big and len(big) < DIFF_MAX_CHARS + 500

    reply = parse_review(
        "```json\n"
        + json.dumps(
            {
                "verdict": "looks_good",
                "summary": "Fine.",
                "issues": ["", "minor"],
                "edits": [
                    "junk",
                    {"path": "", "old_text": "a", "new_text": "b"},
                    {"path": "a.py", "old_text": "x", "new_text": "y"},
                ],
            }
        )
        + "\n```"
    )
    assert reply.verdict_label == "Looks good" and reply.issues == ["minor"]
    assert reply.edits == [ReviewEdit("a.py", "x", "y")]
    with pytest.raises(ValueError):
        parse_review('{"verdict": "", "summary": ""}')
    assert edit_refusal(ReviewEdit(".env", "a", "b")) and not edit_refusal(reply.edits[0])
    note = review_note(reply, "Claude Haiku 5.5", ["a.py"])
    assert "Looks good. Fine." in note and "- minor" in note and "a.py" in note


async def test_review_rejects_a_model_it_cannot_run(tmp_path: Path) -> None:
    sess = _session(tmp_path, chat="  review_model: gemma\n")
    sess.history += [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    await sess.dispatch_user_input("/review")
    assert "needs a Claude Code or agy model" in _out(sess)


async def test_review_reports_a_failed_or_unreadable_reviewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses.antigravity import AntigravityCLIAdapter
    from atlas.harnesses.base import HarnessError

    sess = _session(tmp_path)
    sess.history += [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    used: list[str] = []

    async def failing(self: Any, **kw: Any) -> HarnessInvocationResult:
        used.append(kw["model"])
        raise HarnessError("quota")

    async def garbled(self: Any, **kw: Any) -> HarnessInvocationResult:
        used.append(kw["model"])
        assert kw["tools"] == []
        return HarnessInvocationResult(
            text="not json", used_model=kw["model"], harness="agy", auth_mode="subscription"
        )

    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", failing)
    monkeypatch.setattr(AntigravityCLIAdapter, "run_structured", garbled)
    await sess.dispatch_user_input("/review sonnet")
    await sess.dispatch_user_input("/review neon-medium is it right?")
    out = _out(sess)
    assert used[0] == "sonnet" and "neon" in used[1]
    assert "failed: quota" in out and "couldn't read" in out
    assert sess._pending_quick_review == ""


@pytest.mark.skipif(shutil.which("git") is None, reason="checkpoints need git")
async def test_review_note_reaches_the_next_message_and_skips_secret_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits = [{"path": ".env", "old_text": "TOKEN", "new_text": "X"}]

    async def fake_structured(self: Any, **kw: Any) -> HarnessInvocationResult:
        return _review_reply(edits)

    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", fake_structured)
    sess = _session_with_a_turn(tmp_path)
    await sess.dispatch_user_input("/review")
    assert "Skipped the edit to .env" in _out(sess)
    assert "new-secret-value" in (sess.workspace / ".env").read_text(encoding="utf-8")

    sent: list[str] = []

    async def fake_loop(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        sent.append(kwargs["messages"][-1]["content"])
        kwargs["totals"].update(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        return "Fixed.", {"prompt_tokens": 1, "completion_tokens": 1}

    async def nothing(*_a: Any, **_kw: Any) -> str:
        return ""

    from atlas.local_bootstrap import BootstrapResult

    monkeypatch.setattr(drivers_module, "run_openai_tool_loop", fake_loop)
    monkeypatch.setattr(app_mod.AtlasInteractiveSession, "_auto_knowledge", nothing)
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=CAND)
    await sess.handle_chat_turn("go on")
    assert "zero case" in sent[0] and sent[0].endswith("go on")
    assert sess._pending_quick_review == ""
    assert "this turn 2 tokens" in _out(sess)


def test_diff_since_without_a_checkpoint(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    assert sess.checkpoints.diff_since(0) is None


def test_command_usage_line_without_a_cost(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    sess.renderer.render_command_usage("/plan", 42, None)
    assert "/plan used 42 tokens" in _out(sess) and "$" not in _out(sess)


def test_switching_sessions_is_not_counted_as_usage(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    snap = sess._usage_snapshot()
    other = sess.store.create_session(cwd=sess.workspace, driver="gemma", permissions="ask")
    other.total_tokens = 50_000
    sess.meta = other  # what `/resume` does
    assert sess._usage_since(snap) == (0, None)
    sess._report_command_usage("/resume", snap)
    assert "used" not in _out(sess)


async def test_clear_drops_a_pending_review(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    sess._pending_quick_review = "Note from Atlas: ..."
    await sess.dispatch_user_input("/clear")
    assert sess._pending_quick_review == ""
