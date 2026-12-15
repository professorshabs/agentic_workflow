"""Tests for the injected `CLIRunner` port and `HarnessDispatcher` seam (Phase 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.harnesses.base import HarnessError, HarnessInvocationResult, HarnessUnavailableError
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.harnesses.dispatcher import HarnessDispatcher
from atlas.harnesses.process_group import (
    IdleTimeoutError,
    MockCLIRunner,
    run_streaming_or_raise,
    write_temp_json_settings,
)
from atlas.schemas import WorkspaceBuildResult


def test_write_temp_json_settings_creates_private_file_and_cleans_up(tmp_path: Path) -> None:
    created: Path | None = None
    with write_temp_json_settings(
        {"permissions": {"allow": ["command(ls)"]}}, directory=tmp_path
    ) as p:
        created = p
        assert p.is_file()
        assert (p.stat().st_mode & 0o777) == 0o600
        assert "command(ls)" in p.read_text(encoding="utf-8")
    assert created is not None and not created.exists()


async def test_run_streaming_or_raise_maps_idle_total_and_os_errors(tmp_path: Path) -> None:
    idle_runner = MockCLIRunner(responses=[IdleTimeoutError("idle")])
    with pytest.raises(HarnessError, match="produced no output"):
        await run_streaming_or_raise(
            ["claude", "-p"],
            env={},
            cwd=tmp_path,
            timeout_seconds=120.0,
            idle_timeout_seconds=60.0,
            cli_name="Claude Code",
            runner=idle_runner,
        )

    timeout_runner = MockCLIRunner(responses=[TimeoutError("slow")])
    with pytest.raises(HarnessError, match="timed out"):
        await run_streaming_or_raise(
            ["agy", "-p"],
            env={},
            cwd=tmp_path,
            timeout_seconds=120.0,
            idle_timeout_seconds=60.0,
            cli_name="Antigravity CLI",
            runner=timeout_runner,
        )

    os_runner = MockCLIRunner(responses=[FileNotFoundError("no binary")])
    with pytest.raises(HarnessUnavailableError, match="Could not start"):
        await run_streaming_or_raise(
            ["agy", "-p"],
            env={},
            cwd=tmp_path,
            timeout_seconds=120.0,
            cli_name="Antigravity CLI",
            runner=os_runner,
        )


async def test_adapters_use_injected_cli_runner_for_binary_and_version() -> None:
    c_runner = MockCLIRunner(
        binaries={"claude": "/mock/bin/claude"},
        responses=[(0, "claude 2.1.5\n", "")],
    )
    claude = ClaudeCodeAdapter(runner=c_runner)
    assert claude._find_binary() == "/mock/bin/claude"
    assert await claude._version("/mock/bin/claude") == "claude 2.1.5"

    a_runner = MockCLIRunner(
        binaries={"agy": "/mock/bin/agy"},
        responses=[(0, "1.6.0\n", "")],
    )
    agy = AntigravityCLIAdapter(runner=a_runner)
    assert agy._find_binary() == "/mock/bin/agy"
    assert await agy._version("/mock/bin/agy") == "1.6.0"


async def test_harness_dispatcher_routes_structured_review_and_workspace_tasks(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    class FakeClaude(ClaudeCodeAdapter):
        async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
            calls.append(("claude", "structured", kwargs))
            return HarnessInvocationResult(
                harness="claude_code", used_model=kwargs["model"], text='{"ok": true}'
            )

        async def run_review_task(self, **kwargs: Any) -> HarnessInvocationResult:
            calls.append(("claude", "review", kwargs))
            return HarnessInvocationResult(
                harness="claude_code", used_model=kwargs["model"], text='{"ok": true}'
            )

        async def run_workspace_task(
            self, **kwargs: Any
        ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
            calls.append(("claude", "workspace", kwargs))
            return (
                WorkspaceBuildResult(
                    harness="claude_code",
                    model=kwargs["model"],
                    app_dir=str(kwargs["app_dir"]),
                    summary="done",
                ),
                HarnessInvocationResult(
                    harness="claude_code", used_model=kwargs["model"], text="done"
                ),
            )

    class FakeAgy(AntigravityCLIAdapter):
        async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
            # Verify settings_path exists during the call when agy_settings was passed.
            sp = kwargs.get("settings_path")
            if sp is not None:
                assert Path(sp).is_file()
            calls.append(("agy", "structured", kwargs))
            return HarnessInvocationResult(
                harness="agy", used_model=kwargs["model"], text='{"ok": true}'
            )

        async def run_workspace_task(
            self, **kwargs: Any
        ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
            calls.append(("agy", "workspace", kwargs))
            return (
                WorkspaceBuildResult(
                    harness="agy",
                    model=kwargs["model"],
                    app_dir=str(kwargs["app_dir"]),
                    summary="done",
                ),
                HarnessInvocationResult(harness="agy", used_model=kwargs["model"], text="done"),
            )

    dispatcher = HarnessDispatcher(claude=FakeClaude(), agy=FakeAgy())

    await dispatcher.run_structured(
        "claude_code", "sonnet", role="chat_supervisor", system="s", user="u", cwd=tmp_path
    )
    await dispatcher.run_structured(
        "agy", "gemini-4-neon-medium", role="chat_supervisor", system="s", user="u", cwd=tmp_path
    )
    await dispatcher.run_review_task(
        "agy",
        "gemini-4-neon-medium",
        role="chat_supervisor",
        system="s",
        user="u",
        json_schema={"type": "object"},
        cwd=tmp_path,
        agy_settings={"permissions": {"allow": ["command(ls)"], "deny": []}},
    )
    await dispatcher.run_workspace_task(
        "claude_code", "sonnet", role="builder", prompt_text="fix", app_dir=tmp_path
    )
    assert [(c[0], c[1]) for c in calls] == [
        ("claude", "structured"),
        ("agy", "structured"),
        ("agy", "structured"),
        ("claude", "workspace"),
    ]
    # Temp settings file created for agy review task was cleaned up on exit.
    agy_review_settings = calls[2][2]["settings_path"]
    assert agy_review_settings is not None and not Path(agy_review_settings).exists()


async def test_mock_cli_runner_covers_non_streaming_claude_and_agy_methods(
    tmp_path: Path,
) -> None:
    claude_json = json.dumps({"type": "result", "result": "structured ok", "session_id": "s1"})
    claude_runner = MockCLIRunner(
        binaries={"claude": "/fake/claude"},
        responses=[
            (0, "2.1.0\n", ""),  # --version
            (0, "--safe-mode\n", ""),  # --help
            (0, claude_json, ""),  # run_structured
            (0, "2.1.0\n", ""),  # --version
            (0, claude_json, ""),  # non-streaming run_chat_turn
        ],
    )
    claude = ClaudeCodeAdapter(runner=claude_runner)
    res = await claude.run_structured(role="judge", model="sonnet", system="s", user="u")
    assert res.text == "structured ok"
    reply, sid, _ = await claude.run_chat_turn(model="sonnet", prompt_text="hi", cwd=tmp_path)
    assert reply == "structured ok" and sid == "s1"
    assert len(claude_runner.calls) == 5

    agy_json = json.dumps({"response": "agy ok", "conversation_id": "c1"})
    agy_runner = MockCLIRunner(
        binaries={"agy": "/fake/agy"},
        responses=[
            (0, "gemini-4-neon-medium  Gemini 4 Neon\n", ""),  # list_models
            (0, "1.9.0\n", ""),  # --version
            (0, agy_json, ""),  # run_structured
            (0, "1.9.0\n", ""),  # --version
            (0, agy_json, ""),  # non-streaming run_chat_turn
        ],
    )
    agy = AntigravityCLIAdapter(runner=agy_runner)
    models = await agy.list_models()
    assert models and models[0][0] == "gemini-4-neon-medium"
    agy_res = await agy.run_structured(
        role="judge", model="gemini-4-neon-medium", system="s", user="u"
    )
    assert agy_res.text == "agy ok"
    agy_reply, conv, _ = await agy.run_chat_turn(
        model="gemini-4-neon-medium", prompt_text="hi", cwd=tmp_path
    )
    assert agy_reply == "agy ok" and conv == "c1"


async def test_harness_dispatcher_rejects_unknown_provider_and_enforces_agy_read_only(
    tmp_path: Path,
) -> None:
    seen_calls: list[tuple[str | None, bool | None]] = []

    class FakeAgy:
        async def run_structured(self, **kw: Any) -> HarnessInvocationResult:
            seen_calls.append((kw.get("mode"), kw.get("allow_changes")))
            return HarnessInvocationResult(text="ok", used_model="m", harness="agy")

    dispatcher = HarnessDispatcher(agy=FakeAgy())  # type: ignore[arg-type]
    await dispatcher.run_structured(
        "agy", "gemini-4-neon-medium", role="chat_side", system="s", user="u", read_only_tools=False
    )
    await dispatcher.run_structured(
        "agy", "gemini-4-neon-medium", role="chat_supervisor", system="s", user="u",
        read_only_tools=True, cwd=tmp_path,
    )
    # Never passes --mode plan (which clashes with --disable-slash-commands); relies on
    # allow_changes=False -> --settings read-only deny rules.
    assert seen_calls == [(None, False), (None, False)]

    with pytest.raises(ValueError, match="Unsupported harness provider"):
        await dispatcher.run_structured(
            "unknown_provider", "m", role="chat_side", system="s", user="u"
        )


async def test_run_streaming_or_raise_supports_seconds_timeout_unit(tmp_path: Path) -> None:
    timeout_runner = MockCLIRunner(responses=[TimeoutError("slow")])
    with pytest.raises(HarnessError, match=r"timed out after 45s\."):
        await run_streaming_or_raise(
            ["claude", "-p"],
            env={},
            cwd=tmp_path,
            timeout_seconds=45.0,
            cli_name="Claude Code CLI",
            runner=timeout_runner,
            timeout_unit="s",
        )


async def test_run_cli_and_run_agy_share_cli_runner_path_and_agy_slot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import contextlib
    from collections.abc import AsyncIterator

    from atlas.harnesses import antigravity as agy_mod
    from atlas.harnesses import claude_code as claude_mod

    # 1. _run_cli routes through an injected CLIRunner and formats non-chat timeouts in seconds.
    c_runner = MockCLIRunner(responses=[TimeoutError("slow")])
    with pytest.raises(HarnessError, match=r"Claude Code CLI timed out after 30s\."):
        await claude_mod._run_cli(
            ["claude", "-p"], env={}, timeout_seconds=30.0, cwd=tmp_path, runner=c_runner
        )
    assert len(c_runner.calls) == 1

    # 2. AntigravityCLIAdapter(runner=...) routes through _run_agy and acquires the slot.
    slot_entered = 0

    @contextlib.asynccontextmanager
    async def fake_slot() -> AsyncIterator[None]:
        nonlocal slot_entered
        slot_entered += 1
        yield

    monkeypatch.setattr(agy_mod, "agy_concurrency_slot", fake_slot)
    agy_json = json.dumps({"response": "ok", "conversation_id": "c1"})
    a_runner = MockCLIRunner(
        binaries={"agy": "/fake/agy"},
        responses=[(0, "1.9.0\n", ""), (0, agy_json, "")],
    )
    agy = AntigravityCLIAdapter(runner=a_runner)
    res = await agy.run_structured(
        role="judge", model="gemini-4-neon-medium", system="s", user="u"
    )
    assert res.text == "ok"
    assert slot_entered == 2  # --version probe + run_structured both went through _run_agy

    # 3. Default production path (runner=None) uses SubprocessCLIRunner instead of duplicate code.
    from atlas.harnesses import process_group as pg

    seen_subprocess_runner: list[list[str]] = []

    async def fake_run_streaming(
        self: pg.SubprocessCLIRunner, args: list[str], **_kw: Any
    ) -> tuple[int, str, str]:
        seen_subprocess_runner.append(list(args))
        return 0, "ok", ""

    monkeypatch.setattr(pg.SubprocessCLIRunner, "run_streaming", fake_run_streaming)
    rc_c, out_c, _ = await claude_mod._run_cli(["claude", "--version"], env={}, timeout_seconds=5.0)
    rc_a, out_a, _ = await agy_mod._run_agy(["agy", "--version"], env={}, timeout_seconds=5.0)
    assert (rc_c, out_c) == (0, "ok")
    assert (rc_a, out_a) == (0, "ok")
    assert seen_subprocess_runner == [["claude", "--version"], ["agy", "--version"]]


async def test_run_streaming_lines_enforces_timeout_during_large_stdin_drain(
    tmp_path: Path,
) -> None:
    import sys

    from atlas.harnesses.process_group import run_streaming_lines

    # Child sleeps without reading stdin; >256 KB exceeds the macOS pipe buffer (~64 KB).
    # Before the fix, `proc.stdin.drain()` ran before timeout enforcement and hung indefinitely.
    large_input = "x" * (512 * 1024)
    with pytest.raises(TimeoutError):
        await run_streaming_lines(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            env={},
            cwd=tmp_path,
            timeout_seconds=0.4,
            input_text=large_input,
        )


async def test_scripted_ui_rejects_unmatched_picker_options_and_deduplicates_multi_pick() -> None:
    from atlas.tui.pickers import PickerOption
    from atlas.tui.ui_port import ScriptedUI

    opts = [
        PickerOption("sonnet", "Claude Sonnet"),
        PickerOption("opus", "Claude Opus"),
    ]
    ui = ScriptedUI(
        picks=["nonexistent", "claude opus"],
        multi_picks=[["sonnet", "missing", "sonnet"], ["unknown"]],
        interactive=True,
    )
    assert await ui.pick_option("Model?", opts) is None
    matched = await ui.pick_option("Model?", opts)
    assert matched is not None and matched.value == "opus"

    multi = await ui.pick_multiple_options("Models?", opts)
    assert multi is not None and [o.value for o in multi] == ["sonnet"]
    assert await ui.pick_multiple_options("Models?", opts) is None
    assert await ui.pick_multiple_options("Models?", []) is None
