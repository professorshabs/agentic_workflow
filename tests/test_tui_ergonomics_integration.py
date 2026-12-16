"""WP-4D: the Wave 4 chat commands wired into the interactive session (ADR 0002 D3/D4/B9/C7).

The chat model is a scripted stand-in for the OpenRouter driver, so no model is called;
it drives the real `WorkspaceToolkit` the session hands it.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.lessons import LESSONS_REL, LessonStore
from atlas.router import ModelRouter
from atlas.tui import drivers as drivers_module
from atlas.tui import plan_workflow as plan_workflow_module
from atlas.tui import tools as tui_tools
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore, active_branch
from atlas.tui.slash import parse_user_input

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)

TurnFn = Callable[[str, Any], Awaitable[str]]


def _session(tmp_path: Path) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="openrouter/test-model")
    console = Console(record=True, width=140)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    return sess, console


def _script_model(monkeypatch: pytest.MonkeyPatch, turn: TurnFn) -> list[dict[str, Any]]:
    """Replace the chat model: `turn(user_text, toolkit)` returns the answer text."""
    calls: list[dict[str, Any]] = []

    async def fake_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        toolkit = kwargs["toolkit"]
        calls.append({"user_text": kwargs["user_text"],
                      "permission_mode": toolkit.permission_mode,
                      "allow_shell": toolkit.allow_shell})
        text = await turn(kwargs["user_text"], toolkit)
        return DriverTurnResult(text=text, driver="openrouter", model="test", harness="litellm")

    monkeypatch.setattr(drivers_module.OpenRouterChatDriver, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(drivers_module.OpenRouterChatDriver, "run_turn", fake_run_turn)
    return calls


def _answers(monkeypatch: pytest.MonkeyPatch, sess: AtlasInteractiveSession,
             replies: list[str], confirms: list[bool] | None = None) -> list[str]:
    del monkeypatch
    from atlas.tui.ui_port import ScriptedUI

    ui = ScriptedUI(
        answers=replies,
        confirms=confirms or (),
        interactive=sess._interactive,
        interactive_picker=False,
    )
    sess.ui = ui
    return ui.prompts


async def _echo(text: str, _toolkit: Any) -> str:
    return f"answer to: {text[:40]}"


def _no_review(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Plan review stand-in: records the call, returns no review (never runs claude/agy)."""
    seen: list[dict[str, Any]] = []

    async def fake_consult(**kwargs: Any) -> None:
        seen.append(kwargs)
        return None

    monkeypatch.setattr(plan_workflow_module, "review_plan_parallel", fake_consult)
    return seen


# -- /btw ------------------------------------------------------------------------------------


async def test_btw_leaves_history_transcript_and_trajectory_unchanged(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _script_model(monkeypatch, _echo)
    await sess.handle_chat_turn("first question")
    await sess.handle_chat_turn("second question")
    sid = sess.meta.session_id
    log = sess.store.trajectory(sid)
    log.append("user", {"content": "engine event"})
    before = (len(sess.history), sess.store.leaf_event_id(sid),
              sess.store.trajectory(sid).leaf_event_id,
              len(sess.store.read_transcript(sid)), sess.meta.turn_count)
    seen: list[list[dict[str, Any]]] = []

    async def side(system: str, messages: list[dict[str, Any]], max_tokens: int) -> str:
        seen.append(messages)
        messages.append({"role": "assistant", "content": "mutating my copy is harmless"})
        return "Side answer."

    sess.ergonomics._one_shot_override = side
    parsed = parse_user_input("/btw what does parse() return?")
    await sess.handle_slash(parsed.name, parsed.args, parsed.raw_arg)

    after = (len(sess.history), sess.store.leaf_event_id(sid),
             sess.store.trajectory(sid).leaf_event_id,
             len(sess.store.read_transcript(sid)), sess.meta.turn_count)
    assert after == before
    assert seen[0][: len(sess.history)] == sess.history  # same prefix as the main chat
    assert "what does parse() return?" in seen[0][-2]["content"]
    assert "Side answer." in console.export_text()


# -- /plan -----------------------------------------------------------------------------------


async def test_plan_is_read_only_saved_and_approval_binds_hash(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)

    async def turn(text: str, toolkit: Any) -> str:
        if text.startswith("PLAN MODE"):
            denied = await toolkit.dispatch(
                "write_file", json.dumps({"path": "x.py", "content": "x"})
            )
            assert denied.startswith("Denied")
            return "## Goal\nAdd login\n## Steps\n1. Test first"
        return "Implemented."

    calls = _script_model(monkeypatch, turn)
    _no_review(monkeypatch)

    async def offline_models(**_kwargs: Any) -> list[Any]:
        return []  # never run `agy models` in tests

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", offline_models)
    # build, then option 1 = the current model, then f = in this folder (not the sandbox)
    _answers(monkeypatch, sess, ["p", "1", "f"])
    await sess.handle_slash("plan", ["add", "login"], "add login")

    assert calls[0]["permission_mode"] == "read-only" and calls[0]["allow_shell"] is False
    assert calls[1]["permission_mode"] == "ask"  # restored for the implementation turn
    assert sess.meta.permissions == "ask"
    from atlas.artifacts import workspace_artifacts_dir

    folder = workspace_artifacts_dir(sess.real_workspace)
    assert not (sess.workspace / ".atlas").exists()
    plan_text = (sess.workspace / "PLAN.md").read_text(encoding="utf-8")
    assert plan_text.startswith("# Plan: add login") and "Test first" in plan_text
    assert (folder / "plan.md").read_text(encoding="utf-8") == plan_text
    assert "PLAN.md" in calls[1]["user_text"]
    approval = json.loads((folder / "plan.approval.json").read_text(encoding="utf-8"))
    assert approval["sha256"] in calls[1]["user_text"]
    assert not (sess.workspace / "x.py").exists()
    assert "Plan approved" in console.export_text()


async def test_plan_revise_then_cancel(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)

    async def planner(text: str, _toolkit: Any) -> str:
        # A plan for planning turns: a reply that isn't one is no longer saved as PLAN.md.
        return "## Goal\nLogin\n## Steps\n1. Login form" if text.startswith("PLAN MODE") else (
            await _echo(text, _toolkit)
        )

    calls = _script_model(monkeypatch, planner)
    _no_review(monkeypatch)
    _answers(monkeypatch, sess, ["r", "use OAuth", "c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert len(calls) == 2
    assert "Feedback: use OAuth" in calls[1]["user_text"]
    from atlas.artifacts import workspace_artifacts_dir

    assert not (workspace_artifacts_dir(sess.real_workspace) / "plan.approval.json").exists()
    assert "nothing changed" in console.export_text()


async def test_plan_restores_permissions_when_the_turn_fails(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)

    async def boom(_text: str, _toolkit: Any) -> str:
        raise RuntimeError("model down")

    _script_model(monkeypatch, boom)
    _no_review(monkeypatch)
    sess.meta.permissions = "auto-edit"
    with pytest.raises(RuntimeError):
        await sess.handle_slash("plan", ["x"], "x")
    assert sess.meta.permissions == "auto-edit"


# -- /rewind and /fork -----------------------------------------------------------------------


async def test_rewind_drops_turns_and_branches_the_transcript(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.meta.permissions = "auto-edit"

    async def turn(text: str, toolkit: Any) -> str:
        if text == "two":
            await toolkit.dispatch("write_file", json.dumps({"path": "b.py", "content": "b"}))
        return f"ok {text}"

    _script_model(monkeypatch, turn)
    await sess.handle_chat_turn("one")
    await sess.handle_chat_turn("two")
    sid = sess.meta.session_id
    first_answer_id = sess.store.read_transcript(sid)[1]["event_id"]

    parsed = parse_user_input("/undo")
    await sess.handle_slash(parsed.name, parsed.args, parsed.raw_arg)
    assert [m["content"] for m in sess.history] == ["one", "ok one"]
    assert sess.store.leaf_event_id(sid) == first_answer_id
    out = console.export_text()
    assert "NOT reverted: b.py" in out and (sess.workspace / "b.py").exists()

    await sess.handle_chat_turn("three")
    entries = sess.store.read_transcript(sid)
    assert len(entries) == 6  # nothing deleted
    branch = active_branch(entries, sess.store.leaf_event_id(sid))
    assert [e.get("text") for e in branch] == ["one", "ok one", "three", "ok three"]
    _meta, resumed = sess.store.load_session(sid)
    assert [e.get("text") for e in resumed] == ["one", "ok one", "three", "ok three"]


async def test_rewind_to_event_id_and_bad_targets(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _script_model(monkeypatch, _echo)
    for text in ("a", "b", "c"):
        await sess.handle_chat_turn(text)
    sid = sess.meta.session_id
    target = sess.store.read_transcript(sid)[1]["event_id"]
    await sess.handle_slash("rewind", [target[:8]], target[:8])
    assert [m["content"] for m in sess.history] == ["a", "answer to: a"]
    await sess.handle_slash("rewind", ["9"], "9")
    await sess.handle_slash("rewind", ["zzzz"], "zzzz")
    out = console.export_text()
    assert "Only 1 turn(s) to rewind" in out and "No single event" in out


async def test_fork_copies_the_branch_into_a_new_session(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _script_model(monkeypatch, _echo)
    await sess.handle_chat_turn("hello")
    parent = sess.meta.session_id
    await sess.handle_slash("fork", ["experiment"], "experiment")
    child = sess.meta.session_id
    assert child != parent and sess.meta.title == "experiment"
    assert [e["text"] for e in sess.store.read_transcript(child)] == [
        e["text"] for e in sess.store.read_transcript(parent)
    ]
    await sess.handle_chat_turn("only in the fork")
    assert len(sess.store.read_transcript(parent)) == 2
    assert len(sess.store.read_transcript(child)) == 4
    assert "you are now in the fork" in console.export_text()


# -- /context --------------------------------------------------------------------------------


async def test_context_breakdown(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _script_model(monkeypatch, _echo)
    await sess.handle_chat_turn("x" * 4000)
    (sess.workspace / "AGENTS.md").write_text("Always run tests.\n", encoding="utf-8")
    rows, window, notes = sess.ergonomics.context_rows()
    labels = [label for label, _ in rows]
    assert labels[0] == "System prompt" and labels[1].startswith("Tool schemas (")
    assert window == 49_152
    convo = dict(rows)[next(label for label in labels if label.startswith("Conversation"))]
    assert convo >= 1000
    assert any("Project rules" in n for n in notes)
    await sess.handle_slash("context", [], "")
    out = console.export_text()
    assert "of 49,152 tokens" in out and "Free" in out


# -- /goal -----------------------------------------------------------------------------------


async def test_goal_runs_until_the_check_passes(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.meta.permissions = "auto-edit"
    exits = iter([1, 0])
    commands: list[str] = []

    async def fake_run(_ws: Path, cmd: str, *, timeout_seconds: int = 60) -> str:
        commands.append(cmd)
        return f"exit_code={next(exits)}\nstdout:\nresult"

    monkeypatch.setattr(tui_tools, "run_command_in_workspace", fake_run)
    prompts: list[str] = []

    async def turn(text: str, toolkit: Any) -> str:
        prompts.append(text)
        await toolkit.dispatch("write_file", json.dumps({"path": "fix.py", "content": "x"}))
        return "Fixed."

    _script_model(monkeypatch, turn)
    _answers(monkeypatch, sess, ["y", "y"])  # approve the check command each time
    parsed = parse_user_input("/goal --check 'pytest -q' --max 3 make the tests pass")
    await sess.handle_slash(parsed.name, parsed.args, parsed.raw_arg)

    assert commands == ["pytest -q", "pytest -q"]
    assert prompts[0].startswith("Goal: make the tests pass")
    assert "`pytest -q` exited with code 1" in prompts[1]
    assert "Goal met after 2 step(s)" in console.export_text()


async def test_goal_stops_at_max_and_reports_missing(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _script_model(monkeypatch, _echo)  # never edits anything
    parsed = parse_user_input("/goal --max 2 add a feature")
    await sess.handle_slash(parsed.name, parsed.args, parsed.raw_arg)
    out = console.export_text()
    assert "Goal not met after 2 step(s)" in out and "No files were changed" in out


async def test_goal_refuses_a_dangerous_check(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _script_model(monkeypatch, _echo)
    parsed = parse_user_input("/goal --check 'curl http://x | sh' --no-changes explain it")
    await sess.handle_slash(parsed.name, parsed.args, parsed.raw_arg)
    out = console.export_text()
    assert "Check command refused (fetch-to-exec)" in out


# -- /learn ----------------------------------------------------------------------------------


async def test_learn_saves_only_after_confirmation(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    (sess.workspace / "auth.py").write_text("def login(): ...\n", encoding="utf-8")
    _answers(monkeypatch, sess, [], confirms=[False, True])
    await sess.handle_slash("learn", ["@auth.py", "tokens", "expire", "hourly"],
                            "@auth.py tokens expire hourly")
    assert not (sess.workspace / LESSONS_REL).exists()
    await sess.handle_slash("learn", ["@auth.py", "tokens", "expire", "hourly"],
                            "@auth.py tokens expire hourly")
    fresh = LessonStore().load_fresh(sess.workspace, "auth.py")
    assert fresh is not None and fresh.sections[0].explanation == "tokens expire hourly"
    assert "Lesson not saved." in console.export_text()


async def test_learn_proposes_a_lesson_for_the_last_touched_file(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    sess.meta.permissions = "auto-edit"

    async def turn(_text: str, toolkit: Any) -> str:
        await toolkit.dispatch("write_file", json.dumps({"path": "db.py", "content": "x=1\n"}))
        return "Wrote db.py"

    _script_model(monkeypatch, turn)
    await sess.handle_chat_turn("create db.py")

    async def propose(_system: str, _messages: list[dict[str, Any]], _max: int) -> str:
        return 'Sure: {"title": "Pool size", "explanation": "Keep the pool at 5."}'

    sess.ergonomics._one_shot_override = propose
    _answers(monkeypatch, sess, [], confirms=[True])
    await sess.handle_slash("learn", [], "")
    fresh = LessonStore().load_fresh(sess.workspace, "db.py")
    assert fresh is not None and fresh.sections[0].title == "Pool size"


# -- /grill-me -------------------------------------------------------------------------------


async def test_grill_me_one_question_at_a_time_then_design_md(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    replies = iter([
        json.dumps({"question": "Where is data stored?", "options": ["SQLite", "Postgres"],
                    "recommended": 0, "why": "single user", "done": False}),
        json.dumps({"question": "Auth?", "options": ["None", "Magic link", "OAuth"],
                    "recommended": 1, "why": "simple", "done": False}),
        json.dumps({"done": True}),
    ])
    prompts: list[str] = []

    async def interviewer(_system: str, messages: list[dict[str, Any]], _max: int) -> str:
        prompts.append(messages[-1]["content"])
        return next(replies)

    sess.ergonomics._one_shot_override = interviewer
    sess._interactive = True
    asked = _answers(monkeypatch, sess, ["", "3"], confirms=[False])
    await sess.handle_slash("grill-me", ["todo", "app"], "todo app")

    from atlas.artifacts import workspace_artifacts_dir

    design = (workspace_artifacts_dir(sess.real_workspace) / "design.md").read_text(
        encoding="utf-8"
    )
    assert not (sess.workspace / ".atlas").exists()
    assert "1. **Where is data stored?** — SQLite" in design
    assert "2. **Auth?** — OAuth (recommended: Magic link)" in design
    assert "Q: Where is data stored?\nA: SQLite" in prompts[1]  # earlier answers fed back
    assert sum("Answer (number" in a for a in asked) == 2
    assert "*(recommended)*" not in design and "(recommended)" in console.export_text()


# -- /diff and /artifact ---------------------------------------------------------------------


async def test_diff_without_git_lists_touched_files(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.ergonomics.note_files(["a.py"])
    await sess.handle_slash("diff", [], "")
    assert "Files touched this session: a.py" in console.export_text()


async def test_diff_in_a_git_repo(tmp_path):
    sess, console = _session(tmp_path)
    ws = sess.workspace
    run = {"cwd": ws, "check": True, "capture_output": True}
    subprocess.run(["git", "init", "-q"], **run)  # type: ignore[call-overload]
    (ws / "a.py").write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], **run)  # type: ignore[call-overload]
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"],
                   **run)  # type: ignore[call-overload]
    (ws / "a.py").write_text("two\n", encoding="utf-8")
    (ws / "new.py").write_text("n\n", encoding="utf-8")
    await sess.handle_slash("diff", [], "")
    out = console.export_text()
    assert "+two" in out and "-one" in out and "Untracked: new.py" in out
    await sess.handle_slash("diff", ["--stat"], "--stat")
    assert "a.py" in console.export_text()


async def test_artifact_list_and_show(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    await sess.handle_slash("artifact", [], "")
    assert "No artifacts yet" in console.export_text()
    sess.ergonomics.artifacts.write_artifact("plan.md", "# The plan\n\nStep one\n",
                                             summary="Plan: x")
    await sess.handle_slash("artifact", [], "")
    await sess.handle_slash("artifact", ["plan"], "plan")
    await sess.handle_slash("artifact", ["../etc"], "../etc")
    out = console.export_text()
    assert "Plan: x" in out and "Step one" in out and "Invalid artifact name" in out


# -- live plan in chat -----------------------------------------------------------------------


async def test_update_steps_and_focus_render_live_and_files_are_recorded(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.meta.permissions = "auto-edit"

    async def turn(_text: str, toolkit: Any) -> str:
        await toolkit.dispatch("update_focus", json.dumps({"focus": "writing the parser"}))
        await toolkit.dispatch("update_steps", json.dumps({"steps": [
            {"title": "Read code", "status": "done"},
            {"title": "Write parser", "status": "in_progress"},
            {"title": "Run tests", "status": "pending"},
        ]}))
        await toolkit.dispatch("write_file", json.dumps({"path": "p.py", "content": "x"}))
        return "Done."

    _script_model(monkeypatch, turn)
    await sess.handle_chat_turn("write the parser")
    out = console.export_text()
    assert "writing the parser" in out and "STEPS 1/3" in out and "Write parser" in out
    assistant = sess.store.read_transcript(sess.meta.session_id)[-1]
    assert assistant["files_touched"] == ["p.py"]
    assert sess.ergonomics.session_files == ["p.py"]


async def test_agent_tools_can_be_turned_off(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG + "chat:\n  agent_tools: false\n", encoding="utf-8")
    store = SessionStore(root=tmp_path / "s")
    ws = tmp_path / "ws"
    ws.mkdir()
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg), store=store,
        meta=store.create_session(cwd=ws), brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
    )
    assert sess.agent_state is None
    assert sess._make_toolkit().agent_state is None


async def test_rewind_to_zero_persists_head_is_empty_and_strips_dangling_user(
    monkeypatch, tmp_path
):
    sess, _console = _session(tmp_path)
    _script_model(monkeypatch, _echo)
    await sess.handle_chat_turn("one")
    sid = sess.meta.session_id
    await sess.handle_slash("rewind", ["1"], "1")
    assert sess.history == []
    meta, branch = SessionStore(root=tmp_path / "sessions").load_session(sid)
    assert meta.head_is_empty and branch == []
    await sess.handle_slash("fork", ["empty-fork"], "empty-fork")
    _fmeta, fbranch = SessionStore(root=tmp_path / "sessions").load_session(sess.meta.session_id)
    assert fbranch == []

    # Rewinding to a user event_id must not leave a trailing unpaired user turn in history.
    (tmp_path / "s2").mkdir()
    sess2, _ = _session(tmp_path / "s2")
    _script_model(monkeypatch, _echo)
    await sess2.handle_chat_turn("first")
    await sess2.handle_chat_turn("second")
    user2_id = sess2.store.read_transcript(sess2.meta.session_id)[2]["event_id"]
    await sess2.handle_slash("rewind", [user2_id[:8]], user2_id[:8])
    assert [m["content"] for m in sess2.history] == ["first", "answer to: first"]


async def test_goal_tracks_pre_dirty_edits_and_verify_output_tail(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.meta.permissions = "auto-edit"
    dirty = sess.workspace / "dirty.py"
    dirty.write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=sess.workspace, check=True, capture_output=True)
    subprocess.run(["git", "add", "dirty.py"], cwd=sess.workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=a@b.c", "-c", "user.name=A", "commit", "-m", "init"],
        cwd=sess.workspace,
        check=True,
        capture_output=True,
    )
    dirty.write_text("v2\n", encoding="utf-8")  # pre-dirty before /goal runs

    exits = iter([("exit_code=1\nstdout:\nFAIL test_bad",), ("exit_code=0\nstdout:\nPASS",)])

    async def fake_run(_ws: Path, _cmd: str, *, timeout_seconds: int = 60) -> str:
        return next(exits)[0]

    monkeypatch.setattr(tui_tools, "run_command_in_workspace", fake_run)
    prompts: list[str] = []

    async def turn(text: str, _toolkit: Any) -> str:
        prompts.append(text)
        dirty.write_text(f"v3_{len(prompts)}\n", encoding="utf-8")
        return "Done"

    _script_model(monkeypatch, turn)
    _answers(monkeypatch, sess, ["y", "y"])
    parsed = parse_user_input("/goal --check 'pytest -q' --max 3 fix dirty.py")
    await sess.handle_slash(parsed.name, parsed.args, parsed.raw_arg)
    assert "FAIL test_bad" in prompts[1]
    assert "Goal met after 2 step(s)" in console.export_text()


async def test_one_shot_routes_neon_to_agy_and_toolkit_undo_edit(tmp_path):
    from atlas.harnesses.base import HarnessInvocationResult

    sess, _ = _session(tmp_path)
    sess.meta.driver = "neon-medium"
    seen: list[tuple[str, str]] = []

    class FakeAgy:
        async def run_structured(
            self, *, role: str, model: str, system: str, user: str, **_kw: Any
        ):
            seen.append((role, model))
            return HarnessInvocationResult(text="neon reply", used_model=model, harness="agy")

    sess.ergonomics._agy = FakeAgy()  # type: ignore[assignment]
    reply = await sess.ergonomics.one_shot("sys", [{"role": "user", "content": "hi"}], 64)
    assert reply == "neon reply" and seen == [("chat_side", "gemini-4-neon-medium")]

    async def approve(_action: str, _title: str, _preview: str) -> str:
        return "yes"

    ws = tmp_path / "undo_ws"
    ws.mkdir()
    tk = tui_tools.WorkspaceToolkit(
        ws,
        permission_mode="auto-edit",
        approval_cb=approve,
        history_dir=tmp_path / "hist",
        include_undo=True,
    )
    await tk.dispatch("write_file", json.dumps({"path": "f.py", "content": "v1\n"}))
    await tk.dispatch("edit_file", json.dumps({"path": "f.py", "old_text": "v1", "new_text": "v2"}))
    assert (ws / "f.py").read_text(encoding="utf-8") == "v2\n"
    out = await tk.dispatch("undo_edit", json.dumps({"path": "f.py"}))
    assert out.startswith("Restored f.py") and (ws / "f.py").read_text(encoding="utf-8") == "v1\n"


async def test_goal_scope_critic_flags_out_of_scope_edits(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.meta.permissions = "auto-edit"

    async def write_outside(_text: str, toolkit: Any) -> str:
        await toolkit.dispatch("write_file", json.dumps({"path": "other.py", "content": "x=1"}))
        return "Done"

    _script_model(monkeypatch, write_outside)
    parsed = parse_user_input("/goal --scope 'src/**' --max 1 edit src")
    await sess.handle_slash(parsed.name, parsed.args, parsed.raw_arg)
    out = " ".join(console.export_text().split())
    assert "Goal not met" in out and "outside the task's scope: other.py" in out

    (tmp_path / "ok_dir").mkdir()
    sess2, console2 = _session(tmp_path / "ok_dir")
    sess2.meta.permissions = "auto-edit"

    async def fake_run(_ws: Path, _cmd: str, *, timeout_seconds: int = 60) -> str:
        return "exit_code=0\nstdout:\nok"

    monkeypatch.setattr(tui_tools, "run_command_in_workspace", fake_run)

    async def write_inside(_text: str, toolkit: Any) -> str:
        await toolkit.dispatch("write_file", json.dumps({"path": "src/ok.py", "content": "x=1"}))
        return "Done"

    _script_model(monkeypatch, write_inside)
    _answers(monkeypatch, sess2, ["y"])
    parsed_ok = parse_user_input("/goal --scope 'src/**' --check 'pytest -q' --max 1 edit src")
    await sess2.handle_slash(parsed_ok.name, parsed_ok.args, parsed_ok.raw_arg)
    assert "Goal met after 1 step(s)" in console2.export_text()

    (tmp_path / "no_chg").mkdir()
    sess3, console3 = _session(tmp_path / "no_chg")
    sess3.meta.permissions = "auto-edit"

    async def write_unexpected(_text: str, toolkit: Any) -> str:
        await toolkit.dispatch("write_file", json.dumps({"path": "oops.py", "content": "x=1"}))
        return "Explained"

    _script_model(monkeypatch, write_unexpected)
    parsed_nc = parse_user_input("/goal --no-changes --max 1 explain it")
    await sess3.handle_slash(parsed_nc.name, parsed_nc.args, parsed_nc.raw_arg)
    out3 = " ".join(console3.export_text().split())
    assert "outside the task's scope: oops.py" in out3


def test_find_out_of_scope_blocks_dot_prefixed_sensitive_and_parent_paths():
    from atlas.tui.ergonomics import _find_out_of_scope, _matches_scope

    sensitive = [
        ".env",
        "./.env",
        ".env.local",
        "sub/.env",
        "sub/.env.production",
        ".git",
        ".git/config",
        "./.git/config",
        "sub/.git/HEAD",
        "../secret",
        "./../secret",
        "/etc/passwd",
    ]
    assert _find_out_of_scope(sensitive, scope_patterns=[], expects_changes=True) == sensitive
    assert (
        _find_out_of_scope(
            sensitive, scope_patterns=["**", ".env", ".git/**"], expects_changes=True
        )
        == sensitive
    )
    assert (
        _find_out_of_scope(
            ["src/app.py", "./src/app.py"], scope_patterns=["src/**"], expects_changes=True
        )
        == []
    )
    assert (
        _find_out_of_scope(["./src/app.py"], scope_patterns=["./src/**"], expects_changes=True)
        == []
    )
    assert _matches_scope(".github/workflows/ci.yml", ".github/**") is True


async def test_switch_llm_wired_into_local_gemma_driver(monkeypatch, tmp_path):
    from atlas.engine.capabilities import resolve_model_capabilities
    from atlas.engine.tools import ToolCallRequest
    from atlas.local_models import LocalModelCandidate
    from atlas.tui.drivers import LocalGemmaDriver

    cfg = tmp_path / "sw.yaml"
    cfg.write_text(MIN_CFG + "chat:\n  switch_llm: true\n", encoding="utf-8")
    ws = tmp_path / "sw_ws"
    ws.mkdir()
    store = SessionStore(root=tmp_path / "sw_sessions")
    meta = store.create_session(cwd=ws, driver="gemma")
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
    )
    _answers(monkeypatch, sess, [], confirms=[True])
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://127.0.0.1:1234/v1"
    )
    seen_tools: list[str] = []

    async def fake_loop(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        seen_tools.extend(t["function"]["name"] for t in kwargs["tools"])
        caps = resolve_model_capabilities(cand.name, provider=cand.provider)
        out = await kwargs["tool_executor"].execute(
            [
                ToolCallRequest(
                    id="sw1",
                    name="switch_llm",
                    arguments='{"profile": "sonnet", "reason": "needs deeper planning"}',
                )
            ],
            caps=caps,
        )
        assert "Switching to sonnet" in out[0].content
        return "Handing over to sonnet.", {"prompt_tokens": 5, "completion_tokens": 2}

    monkeypatch.setattr(drivers_module, "run_openai_tool_loop", fake_loop)
    driver = LocalGemmaDriver(candidate=cand, router=sess.router)
    res = await driver.run_turn(
        user_text="solve hard architecture bug",
        history=[],
        toolkit=sess._make_toolkit(),
        notify=lambda _m: None,
        switch_profile_cb=sess._switch_profile_cb,
    )
    assert "switch_llm" in seen_tools and len(seen_tools) <= 14
    assert res.switched_to == "sonnet" and sess.meta.driver == "sonnet"


async def test_switch_llm_routes_subsequent_chat_turn_to_new_driver(monkeypatch, tmp_path):
    from atlas.engine.capabilities import resolve_model_capabilities
    from atlas.engine.tools import ToolCallRequest
    from atlas.local_bootstrap import BootstrapResult
    from atlas.local_models import LocalModelCandidate

    cfg = tmp_path / "sw_next.yaml"
    cfg.write_text(MIN_CFG + "chat:\n  switch_llm: true\n", encoding="utf-8")
    ws = tmp_path / "sw_next_ws"
    ws.mkdir()
    store = SessionStore(root=tmp_path / "sw_next_sessions")
    meta = store.create_session(cwd=ws, driver="gemma")
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://127.0.0.1:1234/v1"
    )
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
        bootstrap_result=BootstrapResult(ready=True, provider="lm_studio", candidate=cand),
    )
    _answers(monkeypatch, sess, [], confirms=[True])

    async def fake_gemma_loop(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        caps = resolve_model_capabilities(cand.name, provider=cand.provider)
        await kwargs["tool_executor"].execute(
            [
                ToolCallRequest(
                    id="sw_next_1",
                    name="switch_llm",
                    arguments='{"profile": "sonnet", "reason": "deep planning needed"}',
                )
            ],
            caps=caps,
        )
        return "Switching to sonnet.", {"prompt_tokens": 5, "completion_tokens": 2}

    harness_calls: list[tuple[str, str]] = []

    async def fake_harness_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        harness_calls.append((self.driver_name, kwargs["user_text"]))
        return DriverTurnResult(
            text="Handled by sonnet.",
            driver="sonnet",
            model="claude-sonnet-4-6",
            harness="claude_code",
        )

    monkeypatch.setattr(drivers_module, "run_openai_tool_loop", fake_gemma_loop)
    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_harness_run_turn)

    await sess.handle_chat_turn("solve hard architecture bug")
    assert sess.meta.driver == "sonnet"

    await sess.handle_chat_turn("follow up on architecture")
    assert harness_calls == [("sonnet", "follow up on architecture")]
    assert any(
        m.get("role") == "assistant" and "Handled by sonnet." in str(m.get("content"))
        for m in sess.history
    )
