"""The local OpenAI-compatible tool loop that the Gemma chat driver runs on.

`run_openai_tool_loop` streams `/chat/completions` from LM Studio or Ollama, assembles tool
calls split across SSE chunks, dispatches them, and sums usage. These tests drive it against a
local mock server, with the hints the Gemma driver passes. (Until 2026-12-17 they went through
`LocalOpenAIAdapter.run_workspace_task`, the pipeline-era build, which was removed.)
"""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
from pathlib import Path
from typing import Any

from atlas.harnesses import LocalOpenAIAdapter, get_local_harness_adapter
from atlas.harnesses.local_openai import _has_repetition_loop, run_openai_tool_loop

MODEL = "google/gemma-4-12b-qat"
# The hints `LocalGemmaDriver` passes (src/atlas/tui/drivers.py).
GEMMA_REPETITION_HINT = (
    "Your `{names}` call entered a repetition loop and was stopped. "
    "Use concise edits or call `consult_supervisors` for guidance."
)
GEMMA_TRUNCATED_HINT = (
    "Your previous message hit the output token cap. Continue concisely or finish."
)


def _start_mock_openai_server(
    handler_fn: Any,
) -> tuple[str, Any, threading.Thread]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            status, ctype, chunks = handler_fn(self.path, payload)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
                self.wfile.flush()

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _Srv(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1", srv, thread


def _sse_tool_turn(
    tool_id: str,
    name: str,
    args_str: str,
    *,
    usage: dict[str, Any],
) -> list[str]:
    mid = max(1, len(args_str) // 2)
    c1 = {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": tool_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args_str[:mid]},
                        }
                    ],
                },
            }
        ]
    }
    c2 = {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": args_str[mid:]},
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": usage,
    }
    return [f"data: {json.dumps(c1)}\n\n", f"data: {json.dumps(c2)}\n\n", "data: [DONE]\n\n"]


def _sse_text_turn(text: str, *, finish_reason: str = "stop", usage: dict[str, Any]) -> list[str]:
    c1 = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}]}
    c2 = {"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}], "usage": usage}
    return [f"data: {json.dumps(c1)}\n\n", f"data: {json.dumps(c2)}\n\n", "data: [DONE]\n\n"]


def _schema(name: str, *props: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string"} for p in props},
                "required": list(props),
            },
        },
    }


TOOLS = [
    _schema("list_files", "path"),
    _schema("read_file", "path"),
    _schema("write_file", "path", "content"),
    _schema("edit_file", "path", "old_text", "new_text"),
]


def _recording_dispatch(root: Path, calls: list[tuple[str, dict[str, Any]]]) -> Any:
    async def dispatch(name: str, raw_args: str) -> str:
        args = json.loads(raw_args)
        calls.append((name, args))
        if name == "write_file":
            (root / args["path"]).write_text(args["content"], encoding="utf-8")
        return "ok"

    return dispatch


def _messages() -> list[dict[str, Any]]:
    return [{"role": "system", "content": "You build apps."}, {"role": "user", "content": "go"}]


async def _run_loop(handler: Any, **kw: Any) -> tuple[str, dict[str, Any]]:
    base_url, srv, thread = _start_mock_openai_server(handler)
    try:
        return await run_openai_tool_loop(
            base_url=base_url,
            model=MODEL,
            messages=_messages(),
            tools=TOOLS,
            timeout_seconds=30.0,
            **kw,
        )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


async def test_local_tool_loop_streams_tool_calls_and_sums_usage(tmp_path: Path) -> None:
    requests_seen: list[dict[str, Any]] = []
    steps = [
        ("call_1", "list_files", {"path": "."}),
        ("call_2", "read_file", {"path": "BRIEF.md"}),
        ("call_3", "write_file", {"path": "app.py", "content": "print('hi')\n"}),
        ("call_4", "edit_file", {"path": "app.py", "old_text": "hi", "new_text": "hello"}),
    ]

    def handler(path: str, payload: dict[str, Any]):
        assert path == "/v1/chat/completions"
        requests_seen.append(payload)
        turn = len(requests_seen)
        u = {
            "prompt_tokens": 100 * turn,
            "completion_tokens": 20,
            "total_tokens": 100 * turn + 20,
            "completion_tokens_details": {"reasoning_tokens": 5},
        }
        if turn <= len(steps):
            tool_id, name, args = steps[turn - 1]
            # Each call's arguments arrive split across two SSE chunks.
            return (
                200,
                "text/event-stream",
                _sse_tool_turn(tool_id, name, json.dumps(args), usage=u),
            )
        return 200, "text/event-stream", _sse_text_turn("Created app.py.", usage=u)

    calls: list[tuple[str, dict[str, Any]]] = []
    text, totals = await _run_loop(
        handler,
        dispatch_tool=_recording_dispatch(tmp_path, calls),
        reasoning_effort="none",
        max_completion_tokens=4096,
    )

    assert text == "Created app.py."
    assert calls == [(name, args) for _, name, args in steps]
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "print('hi')\n"
    assert len(requests_seen) == 5
    assert [t["function"]["name"] for t in requests_seen[0]["tools"]] == [
        "list_files",
        "read_file",
        "write_file",
        "edit_file",
    ]
    assert requests_seen[0]["reasoning_effort"] == "none"
    assert requests_seen[0]["max_completion_tokens"] == 4096
    # Every tool result went back to the model with its call id.
    replies = [m for m in requests_seen[-1]["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["call_1", "call_2", "call_3", "call_4"]
    assert totals["usage_reported"] is True
    assert totals["prompt_tokens"] == 1500
    assert totals["completion_tokens"] == 100
    assert totals["reasoning_tokens"] == 25
    assert totals["total_tokens"] == 1600


async def test_local_tool_loop_never_replays_truncated_arguments_and_nudges_a_cut_off_reply(
    tmp_path: Path,
) -> None:
    payloads: list[dict[str, Any]] = []

    def handler(path: str, payload: dict[str, Any]):
        payloads.append(payload)
        u = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        if len(payloads) == 1:
            # The model ran out of tokens in the middle of a call's JSON arguments.
            args = '{"path": "ok.py", "content": "unterminated'
            return 200, "text/event-stream", _sse_tool_turn("c1", "write_file", args, usage=u)
        if len(payloads) == 2:
            for msg in payload["messages"]:
                for tc in msg.get("tool_calls") or []:
                    json.loads(tc["function"]["arguments"])  # only valid JSON is replayed
            return (
                200,
                "text/event-stream",
                _sse_text_turn("Thinking out loud...", finish_reason="length", usage=u),
            )
        return 200, "text/event-stream", _sse_text_turn("Done.", usage=u)

    calls: list[tuple[str, dict[str, Any]]] = []
    text, _ = await _run_loop(
        handler,
        dispatch_tool=_recording_dispatch(tmp_path, calls),
        truncated_text_hint=GEMMA_TRUNCATED_HINT,
    )

    assert text == "Done."
    assert calls == []  # the broken call was never run
    assert not (tmp_path / "ok.py").exists()
    assert not any(msg.get("tool_calls") for msg in payloads[1]["messages"])
    assert len(payloads) == 3
    assert GEMMA_TRUNCATED_HINT in json.dumps(payloads[2]["messages"][-1])


async def test_local_tool_loop_breaks_a_repetition_loop_and_recovers(tmp_path: Path) -> None:
    assert _has_repetition_loop("prefix " + "6c5JPQ0aHBwgGB" * 10) is True
    assert _has_repetition_loop("/" * 120) is False
    assert _has_repetition_loop("<div><p>Hello Claremont home</p></div>" * 3) is False

    payloads: list[dict[str, Any]] = []

    def handler(path: str, payload: dict[str, Any]):
        payloads.append(payload)
        u = {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
        if len(payloads) == 1:
            repeated = "6c5JPQ0aHBwgGB" * 30
            args_str = '{"path": "index.html", "content": "<img src=\\"' + repeated
            first = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "loop_1",
                                    "type": "function",
                                    "function": {"name": "write_file", "arguments": args_str[:60]},
                                }
                            ],
                        },
                    }
                ]
            }
            rest = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"arguments": args_str[60:]}}]
                        },
                    }
                ]
            }
            chunks = [f"data: {json.dumps(first)}\n\n", f"data: {json.dumps(rest)}\n\n"]
            return 200, "text/event-stream", [*chunks, "data: [DONE]\n\n"]
        if len(payloads) == 2:
            clean = {"path": "index.html", "content": "<h1>Clean</h1>\n"}
            return (
                200,
                "text/event-stream",
                _sse_tool_turn("ok_1", "write_file", json.dumps(clean), usage=u),
            )
        return 200, "text/event-stream", _sse_text_turn("Finished index.html.", usage=u)

    calls: list[tuple[str, dict[str, Any]]] = []
    repetitions: list[bool] = []
    text, _ = await _run_loop(
        handler,
        dispatch_tool=_recording_dispatch(tmp_path, calls),
        repetition_recovery_hint=GEMMA_REPETITION_HINT,
        on_repetition=lambda: repetitions.append(True),
    )

    assert text == "Finished index.html."
    assert repetitions == [True]
    # The looping call was dropped, never replayed, and the model was told why.
    assert not any(msg.get("tool_calls") for msg in payloads[1]["messages"])
    last = json.dumps(payloads[1]["messages"][-1])
    assert "write_file" in last and "entered a repetition loop" in last
    assert calls == [("write_file", {"path": "index.html", "content": "<h1>Clean</h1>\n"})]
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<h1>Clean</h1>\n"


async def test_local_harness_is_reported_by_doctor() -> None:
    adapter = get_local_harness_adapter("local_openai")
    assert isinstance(adapter, LocalOpenAIAdapter)
    status = await adapter.check_auth()
    assert status.available and status.authenticated and status.auth_mode == "local"
    assert not hasattr(adapter, "run_workspace_task")  # the pipeline-era build is gone
