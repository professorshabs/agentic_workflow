"""WP-4A: terminal query filtering and the agent bookkeeping tools (ADR 0002 A11, D3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from atlas import events
from atlas.engine.agent_tools import (
    AGENT_TOOL_NAMES,
    AgentToolState,
    StepItem,
    TaskItem,
    agent_tool_schemas,
    register_agent_tools,
    select_agent_tools,
)
from atlas.engine.capabilities import resolve_model_capabilities
from atlas.engine.condenser import TASK_TRACKING_HEADING, LLMSummarizingCondenser
from atlas.engine.escape_filter import strip_pty_queries
from atlas.engine.tools import (
    MAX_LOCAL_TOOLS,
    ToolCallRequest,
    ToolRegistry,
    ToolSpec,
    check_local_tool_budget,
)
from atlas.tui import tools as tui_tools
from atlas.tui.tools import WorkspaceToolkit, chat_tool_schemas

GEMMA = resolve_model_capabilities("google/gemma-4-12b-qat", provider="lm_studio")
CLOUD = resolve_model_capabilities("claude-sonnet-4-6", provider="anthropic")


# -- strip_pty_queries -----------------------------------------------------------------------


def test_strip_pty_queries_keeps_colours_and_drops_cursor_report():
    # Acceptance criterion from the build plan.
    assert strip_pty_queries("\x1b[32mok\x1b[0m\x1b[6n") == "\x1b[32mok\x1b[0m"


@pytest.mark.parametrize(
    "query",
    [
        "\x1b[6n", "\x1b[5n", "\x1b[?6n",            # device status reports
        "\x1b[c", "\x1b[0c", "\x1b[>c", "\x1b[=c",   # device attributes
        "\x1b[18t", "\x1b[14t", "\x1b[8;24;80t",     # window size / resize
        "\x1b[>0q",                                  # XTVERSION
        "\x1b[?2026$p",                              # DECRQM
        "\x1b]11;?\x07", "\x1b]10;?\x1b\\", "\x1b]4;1;?\x07",  # colour queries
        "\x1b]52;c;?\x07", "\x1b]52;c;aGVsbG8=\x07",            # clipboard read / write
        "\x1bP+q544e\x1b\\", "\x1bP$qm\x1b\\",                  # XTGETTCAP / DECRQSS
    ],
)
def test_strip_pty_queries_removes_each_query(query):
    assert strip_pty_queries(f"before{query}after") == "beforeafter"


def test_strip_pty_queries_leaves_plain_text_and_other_escapes():
    text = "PASS \x1b[1;31mFAIL\x1b[0m\n\x1b[2K\x1b[1Gprogress 50%\n\x1b]0;title\x07done"
    assert strip_pty_queries(text) == text
    assert strip_pty_queries("") == ""
    assert strip_pty_queries("no escapes") == "no escapes"


async def test_registry_strips_queries_from_terminal_output_only():
    registry = ToolRegistry()

    async def noisy(**_: Any) -> str:
        return "exit_code=0\n\x1b[6nok"

    registry.register(ToolSpec(name="run_command", description="", terminal_output=True), noisy)
    registry.register(ToolSpec(name="read_file", description="", untrusted_output=False), noisy)
    out = await registry.execute_batch(
        [ToolCallRequest(id="1", name="run_command"), ToolCallRequest(id="2", name="read_file")],
        caps=GEMMA,
    )
    assert "\x1b[6n" not in out[0].content and "ok" in out[0].content
    assert "\x1b[6n" in out[1].content  # file bytes are shown exactly


# -- TaskItem / StepItem ---------------------------------------------------------------------


def test_task_item_normalizes_status_spellings():
    # Acceptance criterion from the build plan.
    assert TaskItem(id="1", title="Fix bug", status="completed").status == "done"
    assert TaskItem.model_validate({"title": "a", "status": "Pending"}).status == "todo"
    assert TaskItem.model_validate({"title": "a", "status": "in-progress"}).status == "in_progress"
    assert TaskItem.model_validate({"title": "a", "status": "to do"}).status == "todo"
    assert TaskItem.model_validate({"id": 3, "description": "a"}).id == "3"
    assert TaskItem.model_validate("bare title").title == "bare title"


def test_task_item_rejects_unknown_status():
    with pytest.raises(ValueError):
        TaskItem.model_validate({"title": "a", "status": "maybe"})


def test_step_item_normalizes_and_drops_extra_keys():
    step = StepItem.model_validate({"step": "Write tests", "state": "todo", "id": 1, "x": 2})
    assert (step.title, step.status) == ("Write tests", "pending")
    assert StepItem.model_validate({"title": "t", "status": "complete"}).status == "done"


# -- AgentToolState --------------------------------------------------------------------------


def _state() -> tuple[AgentToolState, list[tuple[str, dict[str, Any]]]]:
    seen: list[tuple[str, dict[str, Any]]] = []
    return AgentToolState(on_event=lambda k, p: seen.append((k, p))), seen


async def test_update_steps_emits_event_and_counts_done():
    state, seen = _state()
    out = await state.update_steps(
        steps=[{"title": "Read code", "status": "completed"},
               {"title": "Write test", "status": "in_progress"},
               "Fix bug"]
    )
    assert out == "Steps updated (1/3 done)."
    kind, payload = seen[-1]
    assert kind == "steps_updated"
    assert [s["status"] for s in payload["steps"]] == ["done", "in_progress", "pending"]


async def test_update_steps_enforces_3_to_12_steps():
    state, seen = _state()
    assert (await state.update_steps(steps=["a", "b"])).startswith("Error: give between 3 and 12")
    too_many = [f"s{i}" for i in range(13)]
    assert (await state.update_steps(steps=too_many)).startswith("Error:")
    assert seen == [] and state.steps == []


async def test_update_steps_accepts_json_string_and_reports_bad_status():
    state, _ = _state()
    ok = await state.update_steps(steps=json.dumps(["a", "b", "c"]))
    assert ok.startswith("Steps updated")
    bad = await state.update_steps(steps=[{"title": "a", "status": "nope"}, "b", "c"])
    assert bad.startswith("Error: invalid step") and "pending, in_progress" in bad
    assert len(state.steps) == 3  # the bad call left the earlier steps alone


async def test_update_focus_truncates_to_eight_words():
    state, seen = _state()
    out = await state.update_focus(focus="one two three four five six seven eight nine ten")
    assert out == "Focus: one two three four five six seven eight"
    assert seen[-1] == ("focus_updated", {"focus": "one two three four five six seven eight"})
    assert (await state.update_focus(focus="  ")).startswith("Error:")


async def test_task_tracker_plan_view_and_tracking_block():
    state, _ = _state()
    assert "No tasks yet" in await state.task_tracker(command="view")
    out = await state.task_tracker(
        command="plan",
        task_list=[{"title": "Parse input", "status": "done"},
                   {"title": "Add tests", "status": "doing", "notes": "edge cases"}],
    )
    assert "[x] 1. Parse input" in out and "[~] 2. Add tests (edge cases)" in out
    assert await state.task_tracker(command="view") == out
    assert (await state.task_tracker(command="delete")).startswith("Error:")
    await state.update_focus(focus="writing the parser tests")
    assert state.tracking_block().endswith("Focus: writing the parser tests")


async def test_agent_events_reach_the_run_event_bus():
    bus = events.RunEventBus(persist=False)
    events.attach(bus)
    try:
        state = AgentToolState(stage="build")
        await state.update_focus(focus="building the login page")
        await state.update_steps(steps=["a", "b", "c"])
    finally:
        events.detach(bus)
    kinds = [e["kind"] for e in bus.events_after(0)]
    assert "focus_updated" in kinds and "steps_updated" in kinds


async def test_think_is_a_noop_scratchpad():
    state, seen = _state()
    assert await state.think(thought="Check the parser first") == "Thought noted."
    assert state.thoughts == ["Check the parser first"] and seen == []


# -- tool budget -----------------------------------------------------------------------------


def test_select_agent_tools_fills_the_local_budget_in_priority_order():
    assert select_agent_tools(caps=GEMMA, base_count=0) == list(AGENT_TOOL_NAMES)
    assert select_agent_tools(caps=GEMMA, base_count=MAX_LOCAL_TOOLS - 2) == [
        "update_steps", "update_focus",
    ]
    assert select_agent_tools(caps=GEMMA, base_count=MAX_LOCAL_TOOLS) == []
    # Cloud models have no tool budget.
    assert select_agent_tools(caps=CLOUD, base_count=40) == list(AGENT_TOOL_NAMES)


def test_think_is_never_offered_to_thinking_models():
    thinking = GEMMA.model_copy(update={"is_thinking_model": True})
    assert "think" not in select_agent_tools(caps=thinking, base_count=0)


def test_check_local_tool_budget():
    check_local_tool_budget(MAX_LOCAL_TOOLS, GEMMA)
    with pytest.raises(ValueError, match="limit is 14"):
        check_local_tool_budget(MAX_LOCAL_TOOLS + 1, GEMMA)
    check_local_tool_budget(40, CLOUD)


def test_chat_toolkit_stays_under_budget_with_oracle():
    base = len(chat_tool_schemas(allow_shell=True, include_consult=True))
    toolkit = WorkspaceToolkit(Path("."), agent_state=AgentToolState())
    extra = toolkit.agent_tool_schemas(caps=GEMMA, base_count=base + 1)  # + ask_oracle
    assert base + 1 + len(extra) <= MAX_LOCAL_TOOLS
    assert [t["function"]["name"] for t in extra][:2] == ["update_steps", "update_focus"]
    assert WorkspaceToolkit(Path(".")).agent_tool_schemas(caps=GEMMA, base_count=0) == []


async def test_register_agent_tools_on_registry_and_execute():
    registry = ToolRegistry()
    state, seen = _state()
    names = register_agent_tools(registry, state, caps=GEMMA, include=("update_focus",))
    assert names == ["update_focus"] and "update_focus" in registry
    out = await registry.execute_batch(
        [ToolCallRequest(id="1", name="update_focus",
                         arguments=json.dumps({"focus": "fixing the flaky test"}))],
        caps=GEMMA,
    )
    assert out[0].content == "Focus: fixing the flaky test" and not out[0].is_error
    assert seen[-1][0] == "focus_updated"


def test_agent_tool_schemas_are_valid_openai_tools():
    for schema in agent_tool_schemas(AGENT_TOOL_NAMES):
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"


# -- condenser pins the task list ------------------------------------------------------------


async def test_condenser_pins_task_tracking_into_summary():
    state, _ = _state()
    await state.task_tracker(command="plan", task_list=["Parse", "Test"])

    async def summarize(_prompt: str) -> str:
        return "## Goal\nShip the parser"

    condenser = LLMSummarizingCondenser(
        summarize, keep_recent_fraction=0.3, task_tracking=state.tracking_block
    )
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(10):
        msgs += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    out = await condenser.condense(msgs, target_tokens=10)
    summary = out[1]["content"]
    assert f"## {TASK_TRACKING_HEADING}" in summary and "[ ] 1. Parse" in summary


# -- chat toolkit ----------------------------------------------------------------------------


async def test_toolkit_dispatches_agent_tools(tmp_path):
    state, seen = _state()
    toolkit = WorkspaceToolkit(tmp_path, agent_state=state)
    out = await toolkit.dispatch("update_steps", json.dumps({"steps": ["a", "b", "c"]}))
    assert out == "Steps updated (0/3 done)."
    assert seen[-1][0] == "steps_updated"


async def test_toolkit_strips_queries_and_records_verify_exit(monkeypatch, tmp_path):
    async def fake_run(_ws: Path, cmd: str, *, timeout_seconds: int = 60) -> str:
        return "exit_code=1\nstdout:\n\x1b[6n\x1b[31m1 failed\x1b[0m"

    async def approve(*_: Any) -> str:
        return "yes"

    monkeypatch.setattr(tui_tools, "_run_command_tool", fake_run)
    toolkit = WorkspaceToolkit(tmp_path, approval_cb=approve)
    out = await toolkit.dispatch("run_command", json.dumps({"command": "pytest -q"}))
    assert "\x1b[6n" not in out and "1 failed" in out
    assert (toolkit.last_verify_command, toolkit.last_verify_exit_code) == ("pytest -q", 1)


# -- local builds (opt-in `agent_tools`) -----------------------------------------------------


async def test_local_build_offers_and_runs_agent_tools_when_enabled(tmp_path):
    from test_local_openai_adapter import (  # type: ignore[import-not-found]
        _candidate,
        _sse_text_turn,
        _sse_tool_turn,
        _start_mock_openai_server,
    )

    from atlas.harnesses.local_openai import LocalOpenAIAdapter

    app_dir = tmp_path / "app"
    app_dir.mkdir()
    seen: list[dict[str, Any]] = []
    usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}

    def handler(_path: str, payload: dict[str, Any]):
        seen.append(payload)
        if len(seen) == 1:
            args = json.dumps({"steps": [{"title": "Write app", "status": "in_progress"},
                                         {"title": "Test", "status": "pending"},
                                         {"title": "Report", "status": "pending"}]})
            return 200, "text/event-stream", _sse_tool_turn("c1", "update_steps", args,
                                                            usage=usage)
        if len(seen) == 2:
            args = json.dumps({"path": "app.py", "content": "print(1)\n"})
            return 200, "text/event-stream", _sse_tool_turn("c2", "write_file", args,
                                                            usage=usage)
        return 200, "text/event-stream", _sse_text_turn("Done.", usage=usage)

    bus = events.RunEventBus(persist=False)
    events.attach(bus)
    base_url, srv, thread = _start_mock_openai_server(handler)
    try:
        await LocalOpenAIAdapter().run_workspace_task(
            candidate=_candidate(base_url),
            prompt_text="Write app.py",
            app_dir=app_dir,
            allow_shell=False,
            stall_seconds=None,
            agent_tools=True,
        )
    finally:
        events.detach(bus)
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    names = [t["function"]["name"] for t in seen[0]["tools"]]
    assert names[-3:] == ["update_steps", "update_focus", "task_tracker"]
    assert "run_command" not in names and len(names) <= MAX_LOCAL_TOOLS
    tool_msgs = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs[-1]["content"] == "Steps updated (0/3 done)."
    assert any(e["kind"] == "steps_updated" for e in bus.events_after(0))
    assert (app_dir / "app.py").read_text(encoding="utf-8") == "print(1)\n"


async def test_local_build_tool_list_unchanged_by_default(tmp_path):
    from test_local_openai_adapter import (  # type: ignore[import-not-found]
        _candidate,
        _sse_text_turn,
        _start_mock_openai_server,
    )

    from atlas.harnesses.local_openai import LocalOpenAIAdapter

    seen: list[dict[str, Any]] = []
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    def handler(_path: str, payload: dict[str, Any]):
        seen.append(payload)
        return 200, "text/event-stream", _sse_text_turn("Done.", usage=usage)

    base_url, srv, thread = _start_mock_openai_server(handler)
    try:
        await LocalOpenAIAdapter().run_workspace_task(
            candidate=_candidate(base_url), prompt_text="x", app_dir=tmp_path / "a",
            allow_shell=True, stall_seconds=None,
        )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)
    names = [t["function"]["name"] for t in seen[0]["tools"]]
    assert names == ["list_files", "read_file", "write_file", "edit_file", "run_command"]
