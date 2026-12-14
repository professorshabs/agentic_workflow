"""Tests for the injected `CLIRunner` port and `HarnessDispatcher` seam (Phase 5)."""

from __future__ import annotations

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
