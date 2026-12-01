"""`LoopEngine`, middleware and transports, driven by the scripted `TestLLM` (WP-1D)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from atlas.engine.capabilities import resolve_model_capabilities
from atlas.engine.loop import DispatchToolExecutor, LoopEngine, RegistryToolExecutor
from atlas.engine.metrics import BudgetExceededError, EngineTokenUsage, RunMetrics
from atlas.engine.middleware import (
    LoopState,
    StuckDetector,
    TruncationGuardMiddleware,
    TurnLimitMiddleware,
    VerifyOnStopMiddleware,
    is_verify_command,
)
from atlas.engine.secrets import SecretRegistry
from atlas.engine.tools import ToolAnnotations, ToolRegistry, ToolSpec
from atlas.engine.transport import (
    LiteLLMTransport,
    OpenAICompatTransport,
    TransportError,
)
from atlas.testing import ScriptedTurn, TestLLM, TestLLMTransport

LOCAL = resolve_model_capabilities("gemma4:12b", provider="ollama")
SYSTEM = [{"role": "system", "content": "static"}, {"role": "user", "content": "go"}]


def _call(name: str, args: dict | str, cid: str = "c") -> dict:
    return {"id": cid, "name": name, "arguments": args}


def _dispatcher(log: list[tuple[str, str]], replies: dict[str, str] | None = None):
    async def dispatch(name: str, args: str) -> str:
        log.append((name, args))
        if replies and name in replies:
            return replies[name]
        if name == "run_command":
            return "exit_code=0\nstdout:\nok"
        return f"ok {name}"

    return dispatch


def _engine(turns, *, middlewares=None, log=None, replies=None, max_turns=10, **kw):
    llm = TestLLM.from_responses(turns)
    calls: list[tuple[str, str]] = [] if log is None else log
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=DispatchToolExecutor(_dispatcher(calls, replies)),
        tool_schemas=[{"type": "function", "function": {"name": "write_file"}}],
        caps=LOCAL,
        middlewares=middlewares,
        max_turns=max_turns,
        **kw,
    )
    return engine, llm, calls


async def test_length_finish_runs_no_tool_calls_and_asks_again():
    engine, llm, calls = _engine(
        [
            ScriptedTurn(
                tool_calls=[_call("write_file", {"path": "a.py", "content": "x"})],
                finish_reason="length",
            ),
            ScriptedTurn(content="done"),
        ]
    )
    messages = list(SYSTEM)
    result = await engine.run(messages)
    assert calls == []
    assert result.final_text == "done"
    nudge = llm.requests[1]["messages"][-1]
    assert nudge["role"] == "user" and "output token limit" in nudge["content"]
    assert not any(m.get("tool_calls") for m in llm.requests[1]["messages"])


async def test_invalid_json_calls_are_never_replayed_but_valid_ones_run():
    engine, llm, calls = _engine(
        [
            ScriptedTurn(
                tool_calls=[
                    _call("write_file", '{"path": "a.py", "content": "unterminated', "c1"),
                    _call("write_file", {"path": "b.py", "content": "y"}, "c2"),
                ],
                finish_reason="tool_calls",
            ),
            ScriptedTurn(content="done"),
        ]
    )
    await engine.run(list(SYSTEM))
    assert [name for name, _ in calls] == ["write_file"]
    second = llm.requests[1]["messages"]
    replayed = [tc for m in second for tc in (m.get("tool_calls") or [])]
    assert [tc["id"] for tc in replayed] == ["c2"]
    assert "truncated/invalid JSON" in second[-1]["content"]


async def test_turn_prefix_is_byte_stable_and_arguments_are_canonical():
    engine, llm, _ = _engine(
        [
            ScriptedTurn(tool_calls=[_call("write_file", '{ "path":"a.py",  "content": "x" }')]),
            ScriptedTurn(tool_calls=[_call("write_file", '{"content":"y","path":"b.py"}', "c2")]),
            ScriptedTurn(content="done"),
        ]
    )
    await engine.run(list(SYSTEM))
    snaps = [json.dumps(s, sort_keys=True) for s in llm.message_snapshots]
    for earlier, later in zip(llm.message_snapshots, llm.message_snapshots[1:], strict=False):
        prefix = json.dumps(later[: len(earlier)], sort_keys=True)
        assert prefix == json.dumps(earlier, sort_keys=True)
    replayed = llm.requests[1]["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert replayed == '{"content":"x","path":"a.py"}'
    assert len(snaps) == 3


async def test_stuck_detector_nudges_once_then_halts():
    same = _call("write_file", {"path": "a.py", "content": "x"})
    stuck_seen: list[str] = []
    detector = StuckDetector(on_stuck=stuck_seen.append)
    engine, llm, calls = _engine(
        [ScriptedTurn(tool_calls=[same]) for _ in range(8)],
        middlewares=[TruncationGuardMiddleware(), detector],
    )
    result = await engine.run(list(SYSTEM))
    assert result.stuck and result.stuck_scenario == "repeated_action"
    assert stuck_seen == ["repeated_action"]
    nudges = [
        m for m in llm.requests[-1]["messages"]
        if m["role"] == "user" and "same `write_file` call" in m["content"]
    ]
    assert len(nudges) == 1
    assert len(calls) == 6  # 4 to trip, nudge, 2 more to confirm
    assert "still stuck" in (result.halted_reason or "")


async def test_mark_resumed_ignores_old_events():
    detector = StuckDetector()
    state = LoopState(messages=[])
    for _ in range(4):
        state.add_event(kind="tool", name="t", args_hash="a", result_hash="r")
    assert (await detector.after_turn(state, None)).action == "nudge"
    detector.mark_resumed(state)
    assert detector.detect(state) is None
    state.add_event(kind="tool", name="t", args_hash="a", result_hash="r")
    assert detector.detect(state) is None


@pytest.mark.parametrize(
    ("events", "scenario"),
    [
        ([{"kind": "tool", "name": "x", "is_error": True, "fingerprint": "x: boom"}] * 3,
         "repeated_error"),
        ([{"kind": "tool", "name": "a", "args_hash": "1"},
          {"kind": "tool", "name": "b", "args_hash": "2"}] * 3, "alternating"),
        ([{"kind": "text", "result_hash": "h"}] * 3, "monologue"),
        ([{"kind": "empty"}] * 3, "empty_turns"),
    ],
)
def test_stuck_scenarios(events, scenario):
    state = LoopState(messages=[])
    for ev in events:
        state.add_event(**ev)
    found = StuckDetector().detect(state)
    assert found is not None and found[0] == scenario


def test_failure_fingerprint_matches_fix_loop_normalization():
    a = StuckDetector.failure_fingerprint("run_command", "Error at /tmp/x1/a.py line 12")
    b = StuckDetector.failure_fingerprint("run_command", "Error at /tmp/y9/a.py line 98")
    assert a == b and a.startswith("run_command: Error at <tmp>")


async def test_verify_on_stop_vetoes_once_after_an_edit():
    engine, llm, calls = _engine(
        [
            ScriptedTurn(tool_calls=[_call("write_file", {"path": "a.py", "content": "x"})]),
            ScriptedTurn(content="done"),
            ScriptedTurn(tool_calls=[_call("run_command", {"command": "pytest -q"})]),
            ScriptedTurn(content="tests pass, done"),
        ],
        middlewares=[VerifyOnStopMiddleware(max_vetoes=1)],
    )
    result = await engine.run(list(SYSTEM))
    assert result.final_text == "tests pass, done"
    assert "have not run the tests" in llm.requests[2]["messages"][-1]["content"]
    assert result.mutated_since_last_verify is False
    assert result.files_touched == ["a.py"]


async def test_verify_on_stop_ignores_doc_edits_and_gives_up_after_one_veto():
    engine, _, _ = _engine(
        [
            ScriptedTurn(tool_calls=[_call("write_file", {"path": "README.md", "content": "x"})]),
            ScriptedTurn(content="done"),
        ],
        middlewares=[VerifyOnStopMiddleware()],
    )
    assert (await engine.run(list(SYSTEM))).final_text == "done"

    engine, _, _ = _engine(
        [
            ScriptedTurn(tool_calls=[_call("write_file", {"path": "a.py", "content": "x"})]),
            ScriptedTurn(content="done"),
            ScriptedTurn(content="really done"),
        ],
        middlewares=[VerifyOnStopMiddleware(max_vetoes=1)],
    )
    assert (await engine.run(list(SYSTEM))).final_text == "really done"


def test_is_verify_command():
    for cmd in ("pytest -q", "python -m pytest", "npm test", "ruff check .", "cargo test"):
        assert is_verify_command(cmd)
    for cmd in ("ls", "python app.py", "cat notes.txt"):
        assert not is_verify_command(cmd)


async def test_turn_limit_and_budget():
    engine, _, _ = _engine(
        [ScriptedTurn(tool_calls=[_call("write_file", {"path": f"{i}.py"}, f"c{i}")])
         for i in range(5)],
        middlewares=[TurnLimitMiddleware(2)],
    )
    result = await engine.run(list(SYSTEM))
    assert result.halted_reason == "reached 2 turns"

    engine, _, _ = _engine(
        [ScriptedTurn(content="x", usage=EngineTokenUsage(prompt_tokens=10, cost_usd=0.5))],
        metrics=RunMetrics(max_budget_usd=0.1),
    )
    with pytest.raises(BudgetExceededError):
        await engine.run(list(SYSTEM))


async def test_reasoning_content_is_preserved_for_thinking_models():
    llm = TestLLM.from_responses(
        [
            ScriptedTurn(tool_calls=[_call("write_file", {"path": "a.py"})],
                         reasoning_content="think A"),
            ScriptedTurn(content="done", reasoning_content="think B"),
        ]
    )
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=DispatchToolExecutor(_dispatcher([])),
        tool_schemas=[],
        caps=resolve_model_capabilities("qwen3:14b", provider="ollama"),
    )
    messages = list(SYSTEM)
    await engine.run(messages)
    assert messages[2]["reasoning_content"] == "think A"
    assert messages[-1]["reasoning_content"] == "think B"


async def test_registry_executor_runs_reads_in_parallel_and_writes_serially(tmp_path):
    order: list[str] = []
    registry = ToolRegistry()

    async def read(path: str) -> str:
        order.append(f"read {path} start")
        await asyncio.sleep(0.05)
        order.append(f"read {path} end")
        return "data"

    async def write(path: str) -> str:
        order.append(f"write {path}")
        return "ok"

    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    registry.register(
        ToolSpec(name="read_file", description="r", parameters=schema,
                 annotations=ToolAnnotations(read_only_hint=True), untrusted_output=False),
        read,
    )
    registry.register(
        ToolSpec(name="write_file", description="w", parameters=schema, is_mutating=True),
        write,
    )
    llm = TestLLM.from_responses(
        [
            ScriptedTurn(
                tool_calls=[
                    _call("read_file", {"path": "a"}, "1"),
                    _call("read_file", {"path": "b"}, "2"),
                    _call("write_file", {"path": "c"}, "3"),
                ]
            ),
            ScriptedTurn(content="done"),
        ]
    )
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=RegistryToolExecutor(registry, artifact_dir=tmp_path),
        tool_schemas=registry.openai_schemas(),
        caps=LOCAL,
    )
    result = await engine.run(list(SYSTEM))
    assert order[:2] == ["read a start", "read b start"]
    assert order[-1] == "write c"
    tool_msgs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["1", "2", "3"]
    assert result.files_touched == ["c"]


# --- OpenAI-compatible transport ----------------------------------------------------------


def _sse(*chunks: dict) -> bytes:
    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


def _mock_transport(handler, **kw) -> OpenAICompatTransport:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatTransport(
        "http://local/v1", "gemma4:12b", client=client, retry_base_seconds=0.0, **kw
    )


async def test_transport_retries_transient_errors_then_succeeds():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(
                {"choices": [{"delta": {"content": "hi"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
            ),
        )

    transport = _mock_transport(handler)
    resp = await transport.complete(SYSTEM, [], caps=LOCAL)
    assert resp.content == "hi" and resp.usage["prompt_tokens"] == 5
    assert attempts["n"] == 3
    assert len(transport.streams) == 0


async def test_transport_does_not_retry_client_errors():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(TransportError, match="HTTP 400"):
        await _mock_transport(handler).complete(SYSTEM, [], caps=LOCAL)
    assert attempts["n"] == 1


async def test_transport_validates_json_responses_and_keeps_reasoning():
    def bad(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"oops": True})

    with pytest.raises(TransportError, match="no `choices`"):
        await _mock_transport(bad).complete(SYSTEM, [], caps=LOCAL)

    def good(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["max_completion_tokens"] == 64
        assert payload["temperature"] == 0.2
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": "hmm",
                            "tool_calls": [
                                {"id": "t1", "function": {"name": "x", "arguments": {"a": 1}}}
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )

    resp = await _mock_transport(good, max_completion_tokens=64).complete(
        SYSTEM, [{"type": "function"}], caps=LOCAL
    )
    assert resp.reasoning_content == "hmm"
    assert resp.tool_calls[0]["function"]["arguments"] == '{"a": 1}'


async def test_transport_masks_secrets_split_across_stream_chunks():
    secret = "sk-local-SECRET-123456"
    registry = SecretRegistry()
    registry.register("LOCAL_KEY", secret)
    pieces = ["your key is sk-lo", "cal-SECR", "ET-123456 ok"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(*({"choices": [{"delta": {"content": p}}]} for p in pieces)),
        )

    seen: list[str] = []
    transport = _mock_transport(handler, secrets=registry)
    await transport.complete(SYSTEM, [], caps=LOCAL, on_text_delta=seen.append)
    shown = "".join(seen)
    assert secret not in shown and "[REDACTED:LOCAL_KEY]" in shown
    assert all("sk-lo" not in s for s in seen)


async def test_transport_payload_uses_capabilities_for_cloud_reasoning_models():
    transport = OpenAICompatTransport("http://x/v1", "o3-mini", max_completion_tokens=100)
    caps = resolve_model_capabilities("openai/o3-mini")
    payload = transport.build_payload(SYSTEM, [], caps)
    assert "temperature" not in payload and payload["max_completion_tokens"] == 100
    assert "tools" not in payload
    gpt4o = OpenAICompatTransport("http://x/v1", "gpt-4o", max_completion_tokens=100)
    payload = gpt4o.build_payload(SYSTEM, [], resolve_model_capabilities("openai/gpt-4o"))
    assert payload["max_tokens"] == 100 and payload["temperature"] == 0.2


async def test_litellm_transport_maps_responses_and_retries():
    attempts = {"n": 0}

    async def fake_completion(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            err = RuntimeError("rate limit")
            err.status_code = 429  # type: ignore[attr-defined]
            raise err
        assert kwargs["max_tokens"] == 4096 and kwargs["tool_choice"] == "auto"
        msg = SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(id="t1", function=SimpleNamespace(name="x", arguments="{}"))
            ],
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
            usage={"prompt_tokens": 7, "completion_tokens": 2, "cost": 0.001},
            model="openrouter/x",
        )

    transport = LiteLLMTransport(
        "openrouter/x", completion_fn=fake_completion, retry_base_seconds=0.0
    )
    resp = await transport.complete(
        SYSTEM, [{"type": "function"}], caps=resolve_model_capabilities("openrouter/x")
    )
    assert attempts["n"] == 2
    assert resp.tool_calls[0]["function"]["name"] == "x"
    assert resp.usage["prompt_tokens"] == 7 and resp.cost_usd == 0.001


async def test_local_build_registry_repairs_gemma_arguments(tmp_path):
    from atlas.engine.tools import ToolCallRequest
    from atlas.harnesses.local_openai import _build_tool_registry

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    registry = _build_tool_registry(tmp_path.resolve(), allow_shell=False, protected_lower=set())
    out = await registry.execute_batch(
        [
            ToolCallRequest(id="1", name="read_file",
                            arguments={"file_path": '"a.py"', "start_line": "1", "junk": 1}),
            ToolCallRequest(
                id="2",
                name="edit_file",
                arguments={"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"},
            ),
            ToolCallRequest(id="3", name="run_command", arguments={"command": "ls"}),
        ],
        caps=LOCAL,
    )
    assert out[0].content.startswith("1: x = 1") and not out[0].is_error
    assert out[1].mutated and (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    assert out[2].is_error and "run_command is disabled" in out[2].content


async def test_loop_logs_user_dispatch_tools_and_clears_verify_on_wrapped_exit_zero(tmp_path):
    from atlas.engine.trajectory import TrajectoryLog
    from atlas.engine.truncate import wrap_untrusted_tool_result

    traj_path = tmp_path / "traj.jsonl"
    traj = TrajectoryLog(traj_path)
    llm = TestLLM.from_responses(
        [
            ScriptedTurn(
                tool_calls=[_call("write_file", {"path": "app.py", "content": "x=1"}, "1")]
            ),
            ScriptedTurn(tool_calls=[_call("run_command", {"command": "pytest -q"}, "2")]),
            ScriptedTurn(content="all done"),
        ]
    )
    wrapped_ok = wrap_untrusted_tool_result("exit_code=0\nstdout:\n1 passed", source="run_command")
    log: list[tuple[str, str]] = []
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=DispatchToolExecutor(_dispatcher(log, {"run_command": wrapped_ok})),
        tool_schemas=[
            {"type": "function", "function": {"name": "write_file"}},
            {"type": "function", "function": {"name": "run_command"}},
        ],
        caps=LOCAL,
        trajectory=traj,
        max_turns=6,
    )
    res = await engine.run(list(SYSTEM))
    assert res.final_text == "all done"
    assert not res.mutated_since_last_verify
    kinds = [e.kind for e in TrajectoryLog(traj_path).all_events()]
    assert "user" in kinds and "tool_call" in kinds and "tool_result" in kinds


async def test_pre_compact_pre_invocation_terminate_and_stuck_mark_resumed(tmp_path):
    import sys

    from atlas.engine.condenser import (
        AutoCondenserMiddleware,
        LLMSummarizingCondenser,
        PipelineCondenser,
    )
    from atlas.engine.hooks import HookCommand, HookDispatcher, HookEventType

    detector = StuckDetector(error_repeat_threshold=2, min_events_after_nudge=1)
    st = LoopState(messages=[])
    for _ in range(2):
        st.add_event(kind="tool", name="run_command", is_error=True, fingerprint="err1")
    assert (await detector.after_turn(st, None)).action == "nudge"
    detector.mark_resumed()  # no state passed: must still detect future loops
    st.add_event(kind="tool", name="run_command", is_error=True, fingerprint="err2")
    st.add_event(kind="tool", name="run_command", is_error=True, fingerprint="err2")
    assert (await detector.after_turn(st, None)).action == "nudge"

    marker = tmp_path / "pre_compact_seen.txt"
    pre_compact_script = tmp_path / "pc.py"
    pre_compact_script.write_text(
        f"open({str(marker)!r}, 'w').write('ok')\nprint('{{}}')\n", encoding="utf-8"
    )
    pre_inv_script = tmp_path / "pi.py"
    pre_inv_script.write_text(
        "import json; print(json.dumps("
        "{'terminationBehavior': 'terminate', 'reason': 'stop now'}))\n",
        encoding="utf-8",
    )
    hooks = HookDispatcher(
        workspace_root=tmp_path,
        commands=[
            HookCommand(
                event=HookEventType.PRE_COMPACT,
                command=f"{sys.executable} {pre_compact_script}",
            ),
            HookCommand(
                event=HookEventType.PRE_INVOCATION,
                command=f"{sys.executable} {pre_inv_script}",
            ),
        ],
    )

    async def summarize(_p: str) -> str:
        return "summary"

    llm = TestLLM.from_responses([ScriptedTurn(content="should not run")])
    big_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u " * 200},
        {"role": "assistant", "content": "a " * 200},
        {"role": "user", "content": "go"},
    ]
    engine = LoopEngine(
        transport=TestLLMTransport(llm),
        tools=DispatchToolExecutor(_dispatcher([])),
        tool_schemas=[],
        caps=LOCAL,
        hooks=hooks,
        middlewares=[
            AutoCondenserMiddleware(
                PipelineCondenser(summarizer=LLMSummarizingCondenser(summarize)),
                max_context_tokens=10,
                threshold=0.1,
            )
        ],
        max_turns=3,
    )
    res = await engine.run(big_msgs)
    assert marker.read_text(encoding="utf-8") == "ok"
    assert res.halted_reason == "stop now"
    assert llm.calls == 0
