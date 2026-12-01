"""Scope intersection, filtered rollouts, `ask_oracle` and `switch_llm` (C3, C6)."""

from __future__ import annotations

from atlas.engine.delegation import (
    AskOracleTool,
    FilteredRollout,
    SubAgentScope,
    SwitchLLMTool,
    filter_rollout_for_escalation,
)
from atlas.engine.trajectory import TrajectoryLog
from atlas.tui.drivers import _build_handoff_prompt


def test_scope_intersection_never_widens_permissions():
    parent = SubAgentScope(allowed_tools=frozenset({"read_file"}), read_only=True)
    child = SubAgentScope(allowed_tools=frozenset({"read_file", "run_command"}), read_only=False,
                          inherit_mcp_config=True)
    got = parent.intersect(child)
    assert got.allowed_tools == frozenset({"read_file"}) and got.read_only
    assert got.inherit_mcp_config is False
    writer = SubAgentScope(allowed_tools=frozenset({"read_file", "write_file"}), read_only=False)
    assert writer.permits("write_file") and not writer.intersect(parent).permits("write_file")
    ro = SubAgentScope(allowed_tools=frozenset({"read_file", "run_command"}))
    assert not ro.permits("run_command")
    schemas = [{"function": {"name": n}} for n in ("read_file", "run_command", "write_file")]
    assert [s["function"]["name"] for s in ro.filter_schemas(schemas)] == ["read_file"]


def test_filtered_rollout_drops_raw_output():
    log = TrajectoryLog(None)
    log.append("user", {"content": "add login"})
    log.append("tool_call", {"name": "read_file", "arguments": '{"path": "app.py"}'})
    log.append("tool_result", {"name": "read_file", "content": "x" * 50_000})
    log.append("tool_call", {"name": "write_file", "arguments": {"path": "auth.py"}})
    log.append("tool_result", {"name": "run_command",
                               "content": "exit_code=1\nstderr:\nError: 42 tests failed at 0x1f"})
    log.append("tool_result", {"name": "run_command",
                               "content": "exit_code=1\nstderr:\nError: 43 tests failed at 0x2a"})
    log.append("assistant", {"content": "I added a login form but tests fail."})
    rollout = filter_rollout_for_escalation(log.rebuild_view(), user_intent="add login")
    assert rollout.files_touched == ["app.py", "auth.py"]
    assert len(rollout.failing_checks) == 1  # same failure, fingerprinted once
    assert rollout.last_summary.startswith("I added a login form")
    md = rollout.to_markdown(max_tokens=2000)
    assert "x" * 100 not in md and len(md) < 8_000
    tiny = FilteredRollout(user_intent="y" * 10_000).to_markdown(max_tokens=100)
    assert len(tiny) <= 400 and tiny.endswith("[... clipped]")


def test_handoff_prompt_uses_the_filtered_rollout():
    prompt = _build_handoff_prompt(
        "Fix the parser",
        reason="Gemma got stuck",
        guidance=None,
        files_touched=["parser.py"],
        last_error="Error: " + "trace " * 2000,
        command_failures={"pytest -q": 3},
        guidance_max_tokens=500,
    )
    assert "WHAT GEMMA ALREADY TRIED:" in prompt
    assert "**Files touched:** parser.py" in prompt
    assert "pytest -q failed 3x" in prompt
    assert len(prompt) < 6_000


async def test_ask_oracle_is_capped_and_respects_billing_choice():
    asked: list[tuple[str, str]] = []

    async def consult(question: str, context: str) -> str:
        asked.append((question, context))
        return " use a trie "

    oracle = AskOracleTool(consult, max_calls_per_turn=2, max_context_chars=10)
    assert await oracle(question="how?", context="c" * 50) == "use a trie"
    assert asked[0][1] == "c" * 10
    await oracle(question="again?")
    assert "limit reached" in await oracle(question="third?")
    oracle.new_turn()
    assert await oracle(question="fourth?") == "use a trie"
    assert "must not be empty" in await oracle(question="  ")
    never = AskOracleTool(consult, openrouter_fallback="never", backend_is_openrouter=True)
    assert "fallback is 'never'" in await never(question="x")
    ask_no_cb = AskOracleTool(consult, openrouter_fallback="ask", backend_is_openrouter=True)
    assert "confirmation handler" in await ask_no_cb(question="x")

    async def decline(_q: str) -> bool:
        return False

    async def approve(_q: str) -> bool:
        return True

    ask_decline = AskOracleTool(
        consult, openrouter_fallback="ask", backend_is_openrouter=True, confirm_openrouter=decline
    )
    assert "declined" in await ask_decline(question="x")
    ask_allow = AskOracleTool(
        consult, openrouter_fallback="ask", backend_is_openrouter=True, confirm_openrouter=approve
    )
    assert await ask_allow(question="x") == "use a trie"


def test_filter_rollout_extracts_wrapped_failed_command():
    from atlas.engine.delegation import filter_rollout_for_escalation
    from atlas.engine.truncate import wrap_untrusted_tool_result

    wrapped_fail = wrap_untrusted_tool_result(
        "exit_code=1\nstdout:\n1 failed", source="run_command"
    )
    rollout = filter_rollout_for_escalation(
        [
            {
                "kind": "tool_call",
                "payload": {"name": "write_file", "arguments": '{"path": "a.py"}'},
            },
            {"kind": "tool_result", "payload": {"name": "run_command", "content": wrapped_fail}},
        ],
        user_intent="fix tests",
    )
    assert rollout.files_touched == ["a.py"]
    assert len(rollout.failing_checks) == 1 and "run_command" in rollout.failing_checks[0]


async def test_switch_llm_asks_the_session():
    decisions: list[tuple[str, str]] = []

    async def switch(profile: str, reason: str) -> bool:
        decisions.append((profile, reason))
        return profile == "sonnet"

    tool = SwitchLLMTool(switch, allowed_profiles=["sonnet", "neon-medium"])
    assert "Switching to sonnet" in await tool(profile="Sonnet", reason="hard bug")
    assert "not approved" in await tool(profile="neon-medium", reason="x")
    assert "unknown profile" in await tool(profile="gpt-9", reason="x")
    assert decisions == [("sonnet", "hard bug"), ("neon-medium", "x")]
