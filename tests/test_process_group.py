"""Tests for shared process-group spawning, descendant termination, and PID reaping."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.harnesses.antigravity import _run_agy
from atlas.harnesses.claude_code import _run_cli
from atlas.harnesses.process_group import (
    _signal_group,
    forget_pid,
    process_start_time,
    reap_stale_pids,
    record_pid,
    spawn_in_group,
    stop_group,
)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _spawn_grandchild_script(tmp_path: Path, *, ignore_sigint: bool = False) -> Path:
    script = tmp_path / "spawn_child.py"
    ignore_line = "signal.signal(signal.SIGINT, signal.SIG_IGN)\n" if ignore_sigint else ""
    script.write_text(
        f"""
import signal, subprocess, sys, time
{ignore_line}child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
time.sleep(60)
""",
        encoding="utf-8",
    )
    return script


async def test_spawn_in_group_and_stop_group_kills_grandchild_and_forgets_pid(tmp_path):
    script = _spawn_grandchild_script(tmp_path, ignore_sigint=True)
    reg = tmp_path / "harness-pids.jsonl"
    proc = await spawn_in_group(
        sys.executable,
        str(script),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        registry_path=reg,
    )
    assert proc.stdout is not None
    grandchild_pid = int((await proc.stdout.readline()).decode().strip())
    assert _pid_alive(proc.pid)
    assert _pid_alive(grandchild_pid)
    assert reg.is_file() and str(proc.pid) in reg.read_text(encoding="utf-8")

    await stop_group(
        proc,
        interrupt_grace=0.1,
        term_grace=0.2,
        prefer_sigint=True,
        registry_path=reg,
    )
    await asyncio.sleep(0.05)
    assert not _pid_alive(proc.pid)
    assert not _pid_alive(grandchild_pid)
    assert reg.read_text(encoding="utf-8").strip() == ""


async def test_cancelled_run_cli_and_run_agy_kill_grandchild(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    script = _spawn_grandchild_script(tmp_path)
    pid_file = tmp_path / "grandchild.pid"
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(
        f"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(pid_file)!r}, "w") as f:
    f.write(str(child.pid))
time.sleep(60)
""",
        encoding="utf-8",
    )

    for runner in (
        lambda: _run_cli(
            [sys.executable, str(wrapper)], env=dict(os.environ), timeout_seconds=30.0
        ),
        lambda: _run_agy(
            [sys.executable, str(wrapper)], env=dict(os.environ), timeout_seconds=30.0
        ),
    ):
        if pid_file.exists():
            pid_file.unlink()
        task = asyncio.create_task(runner())
        for _ in range(50):
            if pid_file.exists() and pid_file.read_text().strip():
                break
            await asyncio.sleep(0.05)
        gc_pid = int(pid_file.read_text().strip())
        assert _pid_alive(gc_pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        assert not _pid_alive(gc_pid)
    assert script.exists()


def test_reap_stale_pids_preserves_live_sibling_kills_orphan_skips_recycled(tmp_path):
    reg = tmp_path / "harness-pids.jsonl"
    orphan = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    sibling_child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    recycled = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    dead_owner = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_owner_start = process_start_time(dead_owner.pid) or "Thu Jan  1 00:00:00 1970"
    dead_owner.wait()

    try:
        # 1) Child belonging to a DEAD Atlas owner -> should be reaped
        record_pid(
            reg,
            orphan.pid,
            "fake-claude-orphan",
            owner_pid=dead_owner.pid,
            owner_start_time=dead_owner_start,
        )
        # 2) Child belonging to a LIVE sibling Atlas session (current pid) -> MUST survive
        record_pid(reg, sibling_child.pid, "fake-claude-live")
        # 3) Dead owner + mismatched child start_time (recycled PID) -> MUST NOT be killed
        pgid_rec = os.getpgid(recycled.pid)
        with reg.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "pid": recycled.pid,
                        "pgid": pgid_rec,
                        "start_time": "Mon Jan  1 00:00:00 1990",
                        "argv0": "recycled-proc",
                        "owner_pid": dead_owner.pid,
                        "owner_start_time": dead_owner_start,
                    }
                )
                + "\n"
            )

        reaped = reap_stale_pids(reg)
        assert reaped == 1
        time.sleep(0.05)
        assert orphan.poll() is not None
        assert sibling_child.poll() is None  # sibling session's harness is untouched
        assert recycled.poll() is None  # recycled PID is untouched
        assert process_start_time(recycled.pid) is not None
        assert str(sibling_child.pid) in reg.read_text(encoding="utf-8")
        forget_pid(reg, sibling_child.pid)
    finally:
        for p in (orphan, sibling_child, recycled):
            if p.poll() is None:
                with contextlib.suppress(OSError):
                    p.kill()
                p.wait()


def test_signal_group_never_killpgs_atlas_own_process_group(monkeypatch):
    killpg_calls: list[tuple[int, int]] = []
    kill_calls: list[tuple[int, int]] = []

    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killpg_calls.append((pgid, sig)))
    monkeypatch.setattr(os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))

    fake_proc = SimpleNamespace(returncode=None, pid=999991, _atlas_pgid=os.getpgrp())
    _signal_group(fake_proc, signal.SIGTERM)  # type: ignore[arg-type]
    assert killpg_calls == []
    assert kill_calls == [(999991, signal.SIGTERM)]
