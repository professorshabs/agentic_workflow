"""`agy -p --output-format stream-json` as Antigravity documents it (docs/cli/headless.md):
each line names its type in `event`, carries its data under a key of the same name, and the
reply is `result.response` (`step_update.text_delta` only streams it).

Before this, Atlas read a `type` field and flat events, so with the real `agy` every streamed
chat turn ended in "Antigravity CLI returned empty output for chat turn."
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from atlas.harnesses import HarnessError
from atlas.harnesses import antigravity as agy_mod
from atlas.harnesses.antigravity import (
    AntigravityCLIAdapter,
    _extract_agy_stream_delta,
    _extract_agy_stream_event,
    _parse_agy_stream,
)
from atlas.harnesses.quota_guard import DEFAULT_QUOTA_GUARD

CONV = "c0ffee00-1111-2222-3333-444455556666"


def _line(event: str, payload: dict[str, Any]) -> str:
    return json.dumps({"event": event, "conversation_id": CONV, event: payload})


INIT = _line("init", {"cwd": "/w", "tools": ["view_file", "run_command"],
                      "permission_mode": "request-review", "model": "gemini-4-neon-high"})
USER = _line("step_update", {"conversation_id": CONV, "step_index": 0, "state": "DONE",
                             "step_type": "user_input", "text_delta": "delete the horse plan"})
TOOL = _line("step_update", {"conversation_id": CONV, "step_index": 1, "state": "DONE",
                             "step_type": "tool", "tool_name": "run_command",
                             "tool_info": {"name": "run_command",
                                           "parameters": {"command": "rm PLAN.md"},
                                           "output": ""}})
TEXT1 = _line("step_update", {"conversation_id": CONV, "step_index": 2, "state": "ACTIVE",
                              "step_type": "agent_response", "text_delta": "I removed "})
TEXT2 = _line("step_update", {"conversation_id": CONV, "step_index": 2, "state": "DONE",
                              "step_type": "agent_response", "text_delta": "the plan."})
RESULT = _line("result", {"conversation_id": CONV, "status": "SUCCESS",
                          "response": "I removed the plan.", "duration_seconds": 3.2,
                          "num_turns": 1,
                          "usage": {"input_tokens": 100, "output_tokens": 20,
                                    "thinking_tokens": 5, "cache_read_tokens": 40,
                                    "total_tokens": 120}})
STREAM = [INIT, USER, TOOL, TEXT1, TEXT2, RESULT]


# -- the parsers -------------------------------------------------------------------------------


def test_the_reply_comes_from_result_response() -> None:
    text, meta = _parse_agy_stream("\n".join(STREAM), requested_model="gemini-4-neon-high")
    assert text == "I removed the plan."
    assert meta["conversation_id"] == CONV
    assert meta["prompt_tokens"] == 100 and meta["completion_tokens"] == 20


def test_without_a_result_the_agent_text_deltas_are_the_reply() -> None:
    text, meta = _parse_agy_stream(
        "\n".join([INIT, USER, TOOL, TEXT1, TEXT2]), requested_model="m"
    )
    assert text == "I removed the plan."  # never the user's own words
    assert meta["conversation_id"] == CONV


def test_a_failed_run_raises_its_error_and_starts_the_quota_cooldown() -> None:
    DEFAULT_QUOTA_GUARD._cooldowns.pop("agy", None)
    failed = _line("result", {"conversation_id": CONV, "status": "ERROR",
                              "error": "Individual quota reached. Please upgrade."})
    with pytest.raises(HarnessError, match="Individual quota reached"):
        _parse_agy_stream("\n".join([INIT, failed]), requested_model="m")
    assert DEFAULT_QUOTA_GUARD.is_in_cooldown("agy")
    DEFAULT_QUOTA_GUARD._cooldowns.pop("agy", None)


def test_live_text_and_tool_rows_read_the_nested_payload() -> None:
    assert _extract_agy_stream_delta(TEXT1) == "I removed "
    assert _extract_agy_stream_delta(USER) == ""  # the prompt is not the reply
    assert _extract_agy_stream_delta(RESULT) == ""
    assert _extract_agy_stream_event(INIT) == {"type": "init", "model": "gemini-4-neon-high"}
    ev = _extract_agy_stream_event(TOOL)
    assert ev is not None and ev["type"] == "tool_use" and ev["tool_name"] == "run_command"
    assert "rm PLAN.md" in ev["summary"]


def test_the_older_flat_type_format_still_parses() -> None:
    flat = [
        json.dumps({"type": "step_update", "text_delta": "Part 1 "}),
        json.dumps({"type": "result", "status": "SUCCESS", "response": "Part 1 Part 2"}),
    ]
    text, _ = _parse_agy_stream("\n".join(flat), requested_model="m")
    assert text == "Part 1 Part 2"
    assert _extract_agy_stream_delta(flat[0]) == "Part 1 "


# -- a whole chat turn -------------------------------------------------------------------------


async def _value(v: Any) -> Any:
    return v


def _adapter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stdout_lines: list[str],
             stderr: str = "") -> AntigravityCLIAdapter:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "agy" else None)
    monkeypatch.setattr(
        agy_mod, "_agy_help_flags", lambda _b, _e: _value(frozenset({"stream-json"}))
    )

    async def fake_stream(args: list[str], *, on_stdout_line: Any = None, **_kw: Any) -> Any:
        for ln in stdout_lines:
            if on_stdout_line:
                on_stdout_line(ln)
        return 0, "\n".join(stdout_lines), stderr

    monkeypatch.setattr(agy_mod, "run_streaming_lines", fake_stream)
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b: _value("1.5.15"))
    return adapter


async def test_a_chat_turn_with_the_documented_stream_returns_the_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = _adapter(monkeypatch, tmp_path, STREAM)
    deltas: list[str] = []
    events: list[dict[str, Any]] = []
    text, conv, inv = await adapter.run_chat_turn(
        model="gemini-4-neon-high", prompt_text="delete the horse plan", cwd=tmp_path,
        stream_json=True, on_text_delta=deltas.append, on_event=events.append,
    )
    assert text == "I removed the plan."
    assert conv == CONV
    assert deltas == ["I removed ", "the plan."]
    assert [e["type"] for e in events] == ["init", "tool_use"]
    assert inv.prompt_tokens == 100


async def test_an_empty_reply_says_what_agy_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    DEFAULT_QUOTA_GUARD._cooldowns.pop("agy", None)
    adapter = _adapter(
        monkeypatch, tmp_path, [INIT],
        stderr="Error: Individual quota reached. Please upgrade your plan.\n",
    )
    with pytest.raises(HarnessError) as err:
        await adapter.run_chat_turn(
            model="m", prompt_text="hi", cwd=tmp_path, stream_json=True,
            on_text_delta=lambda _d: None,
        )
    assert "Individual quota reached" in str(err.value)
    assert DEFAULT_QUOTA_GUARD.is_in_cooldown("agy")
    DEFAULT_QUOTA_GUARD._cooldowns.pop("agy", None)


async def test_real_agy_active_and_done_tool_updates_do_not_duplicate_event_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real agy 1.5.15 emits ACTIVE then DONE/ERROR per tool with the same step_index."""
    lines = [
        INIT,
        _line("step_update", {"conversation_id": CONV, "step_index": 2, "state": "ACTIVE",
                              "step_type": "tool", "tool_name": "write_file",
                              "tool_info": {"name": "write_file", "parameters": {"Path": "a.py"}}}),
        _line("step_update", {"conversation_id": CONV, "step_index": 2, "state": "DONE",
                              "step_type": "tool", "tool_name": "write_file",
                              "tool_info": {"name": "write_file", "parameters": {"Path": "a.py"}}}),
        RESULT,
    ]
    adapter = _adapter(monkeypatch, tmp_path, lines)
    events: list[dict[str, Any]] = []
    text, _, _ = await adapter.run_chat_turn(
        model="gemini-4-neon-low", prompt_text="write a.py", cwd=tmp_path,
        stream_json=True, on_event=events.append,
    )
    assert text == "I removed the plan."
    tool_events = [e for e in events if e["type"] == "tool_use"]
    assert len(tool_events) == 1
    assert tool_events[0]["tool_name"] == "write_file"
    assert tool_events[0]["summary"] == "a.py"


async def test_real_agy_denied_action_with_empty_response_names_command_and_permissions_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When headless agy auto-denies a tool with response="", name it + /permissions."""
    lines = [
        INIT,
        _line("step_update", {"conversation_id": CONV, "step_index": 2, "state": "ACTIVE",
                              "step_type": "tool", "tool_name": "run_command",
                              "tool_info": {"name": "run_command",
                                            "parameters": {"CommandLine": "brain context"}}}),
        _line("step_update", {
            "conversation_id": CONV, "step_index": 2, "state": "ERROR",
            "step_type": "tool", "tool_name": "run_command",
            "tool_info": {
                "name": "run_command",
                "parameters": {"CommandLine": "brain context"},
                "error": {
                    "type": "TOOL_ERROR",
                    "message": (
                        'permission check failed for command "brain context": '
                        "user denied permission to run command:\nbrain context"
                    ),
                },
            },
        }),
        _line("result", {
            "conversation_id": CONV, "status": "SUCCESS", "response": "",
            "duration_seconds": 24.0, "num_turns": 1,
            "usage": {"input_tokens": 25255, "output_tokens": 420, "total_tokens": 25675},
            "denied_actions": [{"action": "command", "display_name": "Bash"}],
        }),
    ]
    stderr = (
        'jetski: no output produced — a tool required the "command" permission that headless '
        "mode cannot prompt for, so it was auto-denied. Add an allow-rule under "
        "permissions.allow in settings.json (e.g. command(<target>)). Alternatively, re-run "
        "with --dangerously-skip-permissions to auto-approve all tools.\n"
    )
    adapter = _adapter(monkeypatch, tmp_path, lines, stderr=stderr)
    skipped: list[str] = []
    with pytest.raises(HarnessError) as err:
        await adapter.run_chat_turn(
            model="gemini-4-neon-low", prompt_text="Reply OK", cwd=tmp_path,
            stream_json=True, on_event=lambda _e: None, skipped=skipped,
        )
    msg = str(err.value)
    assert "brain context" in msg
    assert "/permissions allow" in msg
    assert "--dangerously-skip-permissions" not in msg
    assert any("brain context" in item for item in skipped)


async def test_real_agy_ok_trace_parses_deltas_response_usage_and_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verbatim agy 1.5.15 accept-edits stream-json trace."""
    cid = "1005c2bd-6ef8-42ca-b465-47b73cb1043d"
    lines = [
        json.dumps({"event": "init", "conversation_id": cid,
                    "init": {"model": "gemini-4-neon-low", "cwd": "/tmp",
                             "permission_mode": "request-review"}}),
        json.dumps({"event": "step_update",
                    "step_update": {"conversation_id": cid, "step_index": 0,
                                    "state": "DONE", "step_type": "user_input"}}),
        json.dumps({"event": "step_update",
                    "step_update": {"conversation_id": cid, "step_index": 1,
                                    "state": "ACTIVE", "step_type": "agent_response",
                                    "text_delta": "OK"}}),
        json.dumps({"event": "step_update",
                    "step_update": {"conversation_id": cid, "step_index": 1,
                                    "state": "DONE", "step_type": "agent_response",
                                    "text_delta": "\n", "duration_seconds": 4.24}}),
        json.dumps({"event": "result",
                    "result": {"conversation_id": cid, "status": "SUCCESS", "response": "OK\n",
                               "duration_seconds": 22.06, "num_turns": 1,
                               "usage": {"input_tokens": 24485, "output_tokens": 86,
                                         "thinking_tokens": 84, "cache_read_tokens": 0,
                                         "total_tokens": 24571}}}),
    ]
    adapter = _adapter(monkeypatch, tmp_path, lines)
    deltas: list[str] = []
    text, conv, inv = await adapter.run_chat_turn(
        model="gemini-4-neon-low", prompt_text="Reply OK", cwd=tmp_path,
        stream_json=True, on_text_delta=deltas.append,
    )
    assert text == "OK"
    assert conv == cid
    assert deltas == ["OK", "\n"]
    assert inv.prompt_tokens == 24485 and inv.completion_tokens == 86 and inv.reasoning_tokens == 84


async def test_on_agy_line_parses_each_stream_line_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses import antigravity as agy_mod

    cid = "single-parse-cid"
    lines = [
        json.dumps({"event": "init", "conversation_id": cid, "init": {"model": "neon"}}),
        json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "tool_name": "read_file",
                "tool_info": {"parameters": {"path": "README.md"}},
                "text_delta": "hi",
            },
        }),
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "hi"}}),
    ]
    adapter = _adapter(monkeypatch, tmp_path, lines)
    real_json_line = agy_mod._json_line
    live_parse_calls = 0

    def counting_json_line(line: str):
        nonlocal live_parse_calls
        live_parse_calls += 1
        return real_json_line(line)

    # Count only calls during streaming (before final _parse_agy_stream runs).
    events: list[dict[str, object]] = []
    deltas: list[str] = []
    monkeypatch.setattr(agy_mod, "_json_line", counting_json_line)
    # Capture count as soon as the final line callback finishes.
    seen_during_stream: list[int] = []

    def track_event(ev: dict[str, object]) -> None:
        events.append(ev)
        seen_during_stream.append(live_parse_calls)

    await adapter.run_chat_turn(
        model="gemini-4-neon-low",
        prompt_text="hi",
        cwd=tmp_path,
        stream_json=True,
        on_text_delta=deltas.append,
        on_event=track_event,
    )
    # 3 lines streamed: at most 1 parse per line while streaming (line 2 triggers 2nd event).
    assert seen_during_stream == [1, 2]
    assert deltas == ["hi"]
    assert len(events) == 2
