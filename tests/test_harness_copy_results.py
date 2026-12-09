"""Claude Code / agy chat turns work in a copy of the folder under ~/.atlas/sessions/; the
result must land in the user's folder and the copy must not stay behind.

No `claude` or `agy` runs: a stand-in adapter writes into the copy it is given.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from atlas.harnesses import HarnessInvocationResult
from atlas.harnesses.base import HarnessError
from atlas.router import ModelRouter
from atlas.tui.drivers import HarnessChatDriver, prune_harness_workspaces

CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _router(tmp_path: Path) -> ModelRouter:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    return ModelRouter(cfg)


class _Builds:
    """Writes source files and what `npm install`, `npm run build` and `uv venv` leave."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.cwd: Path | None = None

    async def run_chat_turn(self, **kwargs: Any) -> Any:
        cwd = Path(kwargs["cwd"])
        self.cwd = cwd
        (cwd / "src").mkdir(exist_ok=True)
        (cwd / "src" / "main.js").write_text("import * as THREE from 'three';\n")
        (cwd / "package.json").write_text('{"name": "horse"}\n')
        (cwd / "node_modules" / "three").mkdir(parents=True)
        (cwd / "node_modules" / "three" / "index.js").write_text("export {};\n")
        (cwd / "dist").mkdir()
        (cwd / "dist" / "index.html").write_text("<html></html>\n")
        (cwd / ".venv").mkdir()
        (cwd / ".venv" / "pyvenv.cfg").write_text("home = /x\n")
        if self.fail:
            raise HarnessError("Claude Code timed out after 600 s")
        inv = HarnessInvocationResult(
            text="Built it.", used_model="opus", harness="claude_code", auth_mode="subscription"
        )
        return "Built it.", "sid", inv


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "project"
    ws.mkdir()
    (ws / "PLAN.md").write_text("# Plan\n")
    return ws


def _driver(tmp_path: Path, adapter: _Builds) -> HarnessChatDriver:
    return HarnessChatDriver(
        driver_name="opus",
        router=_router(tmp_path),
        claude_adapter=adapter,  # type: ignore[arg-type]
    )


async def test_build_lands_in_the_folder_and_the_copy_is_removed(tmp_path):
    ws = _workspace(tmp_path)
    adapter = _Builds()
    session_ws = tmp_path / "sessions" / "s1" / "harness-workspaces" / "opus"

    res = await _driver(tmp_path, adapter).run_turn(
        user_text="build", workspace=ws, permission_mode="auto-edit",
        session_workspace=session_ws,
    )

    assert (ws / "src" / "main.js").is_file()
    assert (ws / "node_modules" / "three" / "index.js").is_file()  # npm install's result
    assert (ws / "dist" / "index.html").is_file()  # the build output
    assert not (ws / ".venv").exists()  # a venv can't be moved: its paths point at the copy
    assert ".venv" in res.text
    assert not session_ws.exists()  # no empty copy left behind either


async def test_declined_changes_leave_the_folder_alone_and_still_clean_up(tmp_path):
    ws = _workspace(tmp_path)
    session_ws = tmp_path / "sessions" / "s1" / "harness-workspaces" / "opus"

    async def decline(_title: str, _diff: str) -> bool:
        return False

    await _driver(tmp_path, _Builds()).run_turn(
        user_text="build", workspace=ws, permission_mode="ask",
        session_workspace=session_ws, diff_approval_cb=decline,
    )

    assert not (ws / "src").exists() and not (ws / "node_modules").exists()
    assert not session_ws.exists()


async def test_work_done_before_a_failure_is_kept_in_auto_edit(tmp_path):
    ws = _workspace(tmp_path)
    session_ws = tmp_path / "sessions" / "s1" / "harness-workspaces" / "opus"

    with pytest.raises(HarnessError) as exc:
        await _driver(tmp_path, _Builds(fail=True)).run_turn(
            user_text="build", workspace=ws, permission_mode="auto-edit",
            session_workspace=session_ws,
        )

    assert (ws / "src" / "main.js").is_file()
    assert (ws / "node_modules" / "three" / "index.js").is_file()
    assert "timed out" in str(exc.value) and "before it stopped" in str(exc.value)
    assert not session_ws.exists()


async def test_work_done_before_a_failure_is_offered_in_ask_mode(tmp_path):
    ws = _workspace(tmp_path)
    session_ws = tmp_path / "sessions" / "s1" / "harness-workspaces" / "opus"
    asked: list[str] = []

    async def decline(title: str, _diff: str) -> bool:
        asked.append(title)
        return False

    with pytest.raises(HarnessError) as exc:
        await _driver(tmp_path, _Builds(fail=True)).run_turn(
            user_text="build", workspace=ws, permission_mode="ask",
            session_workspace=session_ws, diff_approval_cb=decline,
        )

    assert asked and "stopped" in asked[0]
    assert not (ws / "src").exists()
    assert "discarded" in str(exc.value)
    assert not session_ws.exists()


def test_prune_removes_leftover_copies_but_not_a_running_turn(tmp_path):
    sessions = tmp_path / "sessions"
    leftover = sessions / "old" / "harness-workspaces" / "opus"
    leftover.mkdir(parents=True)
    (leftover / "big.bin").write_bytes(b"x" * 10)
    running = sessions / "busy" / "harness-workspaces"
    (running / "opus").mkdir(parents=True)
    (running / f".turn-{os.getpid()}").write_text("")  # a turn in this (live) process
    mine = sessions / "current" / "harness-workspaces" / "opus-skills"
    mine.mkdir(parents=True)
    (sessions / "current" / "transcript.jsonl").write_text("{}\n")

    removed = prune_harness_workspaces(sessions, keep_session="current")

    assert removed == 1
    assert not (sessions / "old" / "harness-workspaces").exists()
    assert (sessions / "old").is_dir()  # the session itself (for --resume) stays
    assert running.is_dir()
    assert mine.is_dir()
