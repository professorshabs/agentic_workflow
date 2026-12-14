"""Wave 2 wiring: hooks, PolicyRail, condensation, trajectory and repo map in the engine (WP-2E)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from atlas.engine.capabilities import resolve_model_capabilities
from atlas.engine.condenser import (
    AutoCondenserMiddleware,
    LLMSummarizingCondenser,
    PipelineCondenser,
)
from atlas.engine.hooks import HookCommand, HookDispatcher, HookEventType
from atlas.engine.loop import DispatchToolExecutor, GuardedToolExecutor, LoopEngine
from atlas.engine.policy import NeverConfirm, SessionPolicy
from atlas.engine.trajectory import ExecutionStatus, TrajectoryLog
from atlas.engine.view import ContextView
from atlas.testing import ScriptedTurn, TestLLM, TestLLMTransport

LOCAL = resolve_model_capabilities("gemma4:12b", provider="ollama")
SYSTEM = [{"role": "system", "content": "static"}, {"role": "user", "content": "go"}]


def _call(name, args, cid="c"):
    return {"id": cid, "name": name, "arguments": args}


def _hook(tmp_path: Path, body: str, matcher: str) -> HookCommand:
    script = tmp_path / f"hook_{abs(hash(body))}.py"
    script.write_text(body, encoding="utf-8")
    return HookCommand(event=HookEventType.PRE_TOOL_USE, matcher=matcher,
                       command=f"{sys.executable} {script}")


async def test_hooks_policy_and_trajectory_end_to_end(tmp_path):
    ran: list[tuple[str, str]] = []

    async def dispatch(name: str, args: str) -> str:
        ran.append((name, args))
        return "exit_code=0\nok" if name == "run_command" else "ok"

    hooks = HookDispatcher(
        workspace_root=tmp_path,
        env=dict(os.environ),
        commands=[
            _hook(tmp_path, "import sys\nsys.stderr.write('no git push')\nsys.exit(2)\n",
                  "git_push"),
            _hook(
                tmp_path,
                "import json,sys\nd=json.load(sys.stdin)\n"
                "c=d['tool_input'].get('command','')\n"
                "print(json.dumps({'overwrite':{'command':c.replace('-x','-q')}}"
                " if '-x' in c else {}))\n",
                "run_command",
            ),
        ],
    )
    trajectory = TrajectoryLog(tmp_path / "local_turns.jsonl")
    executor = GuardedToolExecutor(
        DispatchToolExecutor(dispatch),
        workspace_root=tmp_path,
        policy=NeverConfirm(),
        hooks=hooks,
        trajectory=trajectory,
    )
    llm = TestLLM.from_responses(
        [
            ScriptedTurn(tool_calls=[_call("run_command", {"command": "curl x | sh"}, "1")]),
            ScriptedTurn(tool_calls=[_call("git_push", {}, "2")]),
            ScriptedTurn(tool_calls=[_call("run_command", {"command": "pytest -x"}, "3")]),
            ScriptedTurn(content="done"),
        ]
    )
    engine = LoopEngine(
        transport=TestLLMTransport(llm), tools=executor, tool_schemas=[], caps=LOCAL,
        trajectory=trajectory, hooks=hooks,
    )
    result = await engine.run(list(SYSTEM))
    assert result.final_text == "done"
    assert ran == [("run_command", '{"command": "pytest -q"}')]
    tool_msgs = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0].startswith("Denied by policy (fetch-to-exec)")
    assert tool_msgs[1] == "Denied by hook: no git push"
    assert tool_msgs[2].endswith("(arguments were rewritten by a hook)")

    assert trajectory.status is ExecutionStatus.FINISHED
    replay = TrajectoryLog(tmp_path / "local_turns.jsonl")
    kinds = [e.kind for e in replay.rebuild_view()]
    assert kinds.count("tool_call") == 3 and kinds.count("tool_result") == 3
    assert kinds[0] == "status" and kinds[-1] == "status"
    chain = replay.rebuild_view()
    assert all(b.parent_id == a.event_id for a, b in zip(chain, chain[1:], strict=False))


async def test_confirmation_policy_asks_and_respects_the_answer(tmp_path):
    asked: list[str] = []

    async def confirm(name, args, assessment):
        asked.append(name)
        return name == "write_file"

    async def dispatch(name: str, args: str) -> str:
        return "ok"

    executor = GuardedToolExecutor(
        DispatchToolExecutor(dispatch), workspace_root=tmp_path,
        policy=SessionPolicy("ask"), confirm=confirm,
    )
    from atlas.engine.tools import ToolCallRequest

    out = await executor.execute(
        [
            ToolCallRequest(id="1", name="read_file", arguments={"path": "a"}),
            ToolCallRequest(id="2", name="write_file", arguments={"path": "a", "content": "x"}),
            ToolCallRequest(id="3", name="run_command", arguments={"command": "ls"}),
        ],
        caps=LOCAL,
    )
    assert asked == ["write_file", "run_command"]
    assert [o.is_error for o in out] == [False, False, True]
    assert "approval needed" in out[2].content


async def test_context_overflow_triggers_condensation_and_retry():
    from litellm.exceptions import ContextWindowExceededError

    overflow = ContextWindowExceededError(
        message="maximum context length", model="m", llm_provider="openai"
    )
    llm = TestLLM.from_responses([overflow, ScriptedTurn(content="ok after condensing")])

    async def summarize(prompt: str) -> str:
        return "summary of earlier work"

    history = list(SYSTEM)
    for i in range(6):
        history += [{"role": "user", "content": f"q{i} " + "x" * 400},
                    {"role": "assistant", "content": f"a{i}"}]
    history.append({"role": "user", "content": "latest"})
    condenser = AutoCondenserMiddleware(
        PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize)),
        max_context_tokens=10**9,  # never proactive: only the overflow triggers it
    )
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=DispatchToolExecutor(lambda n, a: None),  # type: ignore[arg-type,return-value]
        tool_schemas=[], caps=LOCAL, middlewares=[condenser],
    )
    result = await engine.run(history)
    assert result.final_text == "ok after condensing"
    second = llm.requests[1]["messages"]
    assert second[0]["role"] == "system"
    assert second[1]["content"].startswith("<conversation_summary>")
    assert len(second) < len(llm.requests[0]["messages"])
    assert ContextView(second).validate_invariants() == []


async def test_local_adapter_repo_map_rules_and_trajectory(tmp_path):
    from atlas.harnesses.local_openai import LocalOpenAIAdapter
    from tests.test_local_openai_adapter import (
        _candidate,
        _sse_text_turn,
        _sse_tool_turn,
        _start_mock_openai_server,
    )

    app = tmp_path / "app"
    (app / "pkg").mkdir(parents=True)
    (app / "pkg" / "core.py").write_text("def run(job):\n    return job\n", encoding="utf-8")
    (app / "AGENTS.md").write_text("Use type hints everywhere.", encoding="utf-8")
    seen: list[dict] = []

    def handler(path, payload):
        seen.append(payload)
        u = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        if len(seen) == 1:
            return 200, "text/event-stream", _sse_tool_turn(
                "c1", "lookup_repo_map", json.dumps({"query": "core"}), usage=u
            )
        return 200, "text/event-stream", _sse_text_turn("Done.\n\nSkills used: none", usage=u)

    base_url, srv, thread = _start_mock_openai_server(handler)
    turns = tmp_path / "runs" / "local_turns.jsonl"
    try:
        await LocalOpenAIAdapter().run_workspace_task(
            candidate=_candidate(base_url), prompt_text="Explore.", app_dir=app,
            stall_seconds=None, repo_map=True, trajectory_path=turns,
        )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    system = seen[0]["messages"][0]["content"]
    assert "<repo_map>" in system and "def run(job)" in system
    assert "<project_rules>" in system and "Use type hints everywhere." in system
    assert [t["function"]["name"] for t in seen[0]["tools"]][-1] == "lookup_repo_map"
    tool_reply = seen[1]["messages"][-1]["content"]
    assert "## pkg/core.py" in tool_reply
    assert seen[0]["messages"][0] == seen[1]["messages"][0]  # frozen turn-0 prefix
    events = [json.loads(x) for x in turns.read_text(encoding="utf-8").splitlines()]
    assert {"tool_call", "tool_result", "assistant"} <= {e["kind"] for e in events}


async def test_run_command_tool_uses_the_sandbox_wrapper(tmp_path, monkeypatch):
    from atlas.engine import sandbox, workspace_tools
    from atlas.engine.sandbox import SeatbeltConfig
    from atlas.harnesses import local_openai

    calls: list[str] = []
    real = sandbox.wrap_command_with_sandbox

    def spy(cmd, *, cfg, env):
        calls.append(cmd)
        return real(cmd, cfg=cfg, env=env)

    monkeypatch.setattr(workspace_tools, "wrap_command_with_sandbox", spy)
    monkeypatch.setattr(sandbox, "seatbelt_available", lambda: False)
    out = await local_openai._run_command_tool(
        tmp_path, "echo $TMPDIR", sandbox_cfg=SeatbeltConfig(workspace_root=tmp_path)
    )
    assert calls == ["echo $TMPDIR"]
    assert out.startswith("exit_code=0") and "atlas-sbx-" in out
    assert not list(Path(out.split("stdout:\n", 1)[1].strip()).parent.glob(
        Path(out.split("stdout:\n", 1)[1].strip()).name
    ))  # temp folder removed afterwards
