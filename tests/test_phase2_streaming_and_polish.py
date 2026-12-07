"""Phase 2 tests: streaming, diffstat, theme pickers, acp:<preset>, JSON -p, and README curl."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from rich.console import Console

from atlas.engine.capabilities import resolve_model_capabilities
from atlas.engine.transport import LiteLLMTransport
from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.harnesses.claude_code import CLAUDE_CONVERSATION_NOT_FOUND, ClaudeCodeAdapter
from atlas.router import ModelRouter
from atlas.tui import app as app_mod
from atlas.tui.branding import BUILTIN_THEMES, BrandIdentity
from atlas.tui.drivers import DriverTurnResult, HarnessChatDriver
from atlas.tui.models import resolve_harness_model
from atlas.tui.pickers import (
    PickerOption,
    PickerState,
    _render_picker_fragments,
    picker_accent_style,
)
from atlas.tui.renderer import TUIRenderer, summarize_unified_diff

_MINIMAL_YAML = """
roles:
  parser: [model-a]
limits:
  max_parallel_calls: 2
  max_tokens: 100
  timeout_seconds: 10
  attempts_per_model: 1
"""


async def _async_val(val: Any) -> Any:
    return val


def test_readme_includes_curl_install_command():
    readme = Path("README.md").read_text(encoding="utf-8")
    expected = (
        "curl -fsSL "
        "https://raw.githubusercontent.com/professorshabs/agentic_workflow/main/scripts/install.sh"
        " | sh"
    )
    assert expected in readme


async def test_claude_chat_turn_streams_deltas_and_preserves_resume_fallback(tmp_path, monkeypatch):
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "claude" else None)

    calls: list[list[str]] = []

    async def fake_stream(
        args, *, env, cwd=None, timeout_seconds=300.0, input_text=None,
        paused_seconds=None, on_stdout_line=None, registry_path=None,
    ):
        del env, cwd, timeout_seconds, input_text, paused_seconds, registry_path
        calls.append(list(args))
        if len(calls) == 1:
            line = json.dumps(
                {
                    "type": "result",
                    "is_error": True,
                    "result": f"{CLAUDE_CONVERSATION_NOT_FOUND} s0",
                }
            )
            if on_stdout_line:
                on_stdout_line(line)
            return 1, line + "\n", ""

        lines = [
            json.dumps(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Hello "},
                    },
                }
            ),
            json.dumps(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "world!"},
                    },
                }
            ),
            json.dumps(
                {
                    "type": "result",
                    "result": "Hello world!",
                    "session_id": "new-sid-9",
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                }
            ),
        ]
        for ln in lines:
            if on_stdout_line:
                on_stdout_line(ln)
        return 0, "\n".join(lines) + "\n", ""

    monkeypatch.setattr("atlas.harnesses.claude_code.run_streaming_lines", fake_stream)
    adapter = ClaudeCodeAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b, _e: _async_val("2.1.331"))

    deltas: list[str] = []
    text, next_sid, inv = await adapter.run_chat_turn(
        model="sonnet",
        prompt_text="hi",
        cwd=tmp_path,
        session_id="s0",
        on_text_delta=deltas.append,
    )
    assert deltas == ["Hello ", "world!"]
    assert text == "Hello world!"
    assert next_sid == "new-sid-9"
    assert inv.resumed_fresh is True
    assert "--include-partial-messages" in calls[0]
    assert "stream-json" in calls[0]
    assert "--resume" not in calls[1]


async def test_agy_chat_turn_streams_deltas_incrementally(tmp_path, monkeypatch):
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "agy" else None)
    monkeypatch.setattr(
        "atlas.harnesses.antigravity._agy_help_flags",
        lambda _b, _e: _async_val(frozenset({"stream-json"})),
    )

    async def fake_stream(
        args, *, env, cwd=None, timeout_seconds=300.0, input_text=None,
        paused_seconds=None, on_stdout_line=None, registry_path=None,
    ):
        del args, env, cwd, timeout_seconds, input_text, paused_seconds, registry_path
        lines = [
            json.dumps({"type": "step_update", "text_delta": "Part 1 "}),
            json.dumps({"type": "delta", "delta": "Part 2"}),
            json.dumps({"type": "result", "status": "SUCCESS", "response": "Part 1 Part 2"}),
        ]
        for ln in lines:
            if on_stdout_line:
                on_stdout_line(ln)
        return 0, "\n".join(lines) + "\n", ""

    monkeypatch.setattr("atlas.harnesses.antigravity.run_streaming_lines", fake_stream)
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b: _async_val("1.5.20"))

    deltas: list[str] = []
    text, _, inv = await adapter.run_chat_turn(
        model="gemini-4-neon-medium",
        prompt_text="hi",
        cwd=tmp_path,
        stream_json=True,
        on_text_delta=deltas.append,
    )
    assert deltas == ["Part 1 ", "Part 2"]
    assert text == "Part 1 Part 2"
    assert inv.used_model == "gemini-4-neon-medium"


async def test_litellm_transport_streams_chunks_and_collects_usage():
    captured_kwargs: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any):
        captured_kwargs.append(kwargs)

        async def _gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="Hi ", tool_calls=None, reasoning_content=None
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="there",
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="read_file", arguments='{"path": "a.py"}'
                                    ),
                                )
                            ],
                            reasoning_content=None,
                        ),
                        finish_reason="tool_calls",
                    )
                ],
                usage={"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            )

        return _gen()

    transport = LiteLLMTransport(
        "openrouter/test", completion_fn=fake_acompletion, stream=True
    )
    deltas: list[str] = []
    resp = await transport.complete(
        [{"role": "user", "content": "hi"}],
        [],
        caps=resolve_model_capabilities("openrouter/test"),
        on_text_delta=deltas.append,
    )
    assert captured_kwargs[0]["stream"] is True
    assert deltas == ["Hi ", "there"]
    assert resp.content == "Hi there"
    assert resp.finish_reason == "tool_calls"
    assert resp.tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
        }
    ]
    assert resp.usage["total_tokens"] == 16


def test_diffstat_summary_and_expandable_long_diff():
    diff = (
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1,2 +1,3 @@\n"
        "-old\n"
        "+new1\n"
        "+new2\n"
        + "\n".join(f"+line {i}" for i in range(90))
    )
    stats = summarize_unified_diff(diff)
    assert stats == [("foo.py", 92, 1)]

    buf = io.StringIO()
    renderer = TUIRenderer(BrandIdentity(), Console(file=buf, force_terminal=False, width=100))
    renderer.render_diff(diff, title="Edit foo.py", max_inline_lines=20)
    out = buf.getvalue()
    assert "1 file · +92 / -1" in out
    assert "foo.py (+92 -1)" in out
    assert "(ctrl+o to expand)" in out
    assert len(renderer.expandable_details) == 1
    assert renderer.expandable_details[0][1] == diff


def test_picker_accent_style_tracks_theme():
    assert picker_accent_style(BUILTIN_THEMES["lungisi-light"]) == "bold #1e5210"
    assert picker_accent_style(BUILTIN_THEMES["terminal"]) == "bold reverse"

    state = PickerState([PickerOption(value="a", label="Alpha")])
    frags = _render_picker_fragments(
        "Pick",
        state,
        allow_filter=False,
        allow_hotkeys=False,
        accent_style=picker_accent_style(BUILTIN_THEMES["lungisi-light"]),
    )
    assert frags[1][0] == "bold #1e5210"


async def test_resolve_acp_preset_and_driver_routing(tmp_path, monkeypatch):
    assert resolve_harness_model("acp:agy") == ("acp", "agy", "acp:agy")
    assert resolve_harness_model("acp:unknown") is None

    cfg = tmp_path / "models.yaml"
    cfg.write_text(_MINIMAL_YAML, encoding="utf-8")
    router = ModelRouter(cfg)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("x = 1\n", encoding="utf-8")

    class _FakeACPAdapter:
        def __init__(self, *, preset=None, **_kw):
            self.preset = preset

        @classmethod
        def from_config(cls, cfg: dict[str, Any] | None):
            return cls(preset=(cfg or {}).get("preset"))

        async def run_workspace_task(self, **kwargs):
            from atlas.harnesses.base import HarnessInvocationResult
            from atlas.schemas import WorkspaceBuildResult

            assert self.preset == "agy"
            assert kwargs["role"] == "builder"
            return (
                WorkspaceBuildResult(
                    summary="ACP done",
                    app_dir=str(kwargs["app_dir"]),
                    harness="acp:agy",
                    model=kwargs["model"],
                ),
                HarnessInvocationResult(text="ACP reply", used_model="agy", harness="acp:agy"),
            )

    monkeypatch.setattr("atlas.tui.drivers.ACPAdapter", _FakeACPAdapter)
    drv = HarnessChatDriver(driver_name="acp:agy", router=router)
    res = await drv.run_turn(
        user_text="hi",
        workspace=ws,
        session_workspace=tmp_path / "sess_ws",
    )
    assert res.text == "ACP reply"
    assert res.harness == "acp:agy"


def test_run_headless_prompt_json_output_format(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(_MINIMAL_YAML, encoding="utf-8")

    async def fake_turn(self, user_text: str):
        self._record_turn(
            user_text,
            DriverTurnResult(
                text="JSON hello",
                driver="openrouter/test",
                model="openrouter/test",
                harness="litellm",
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        )

    monkeypatch.setattr(app_mod.AtlasInteractiveSession, "handle_chat_turn", fake_turn)
    code = app_mod.run_headless_prompt(
        "say hi",
        workspace=tmp_path,
        config_path=cfg,
        driver="openrouter/test",
        no_local_start=True,
        session_root=tmp_path / "sessions",
        output_format="json",
    )
    assert code == 0
    captured = capsys.readouterr().out.strip()
    payload = json.loads(captured)
    assert payload["text"] == "JSON hello"
    assert payload["driver"] == "openrouter/test"
    assert payload["tokens"]["total_tokens"] == 15
