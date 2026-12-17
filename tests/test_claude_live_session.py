"""TDD tests for long-lived SDK-free Claude Code live sessions (Phase B / Roadmap L48a).

All tests here run 100% offline against an in-process fake async stdio process (zero real
`claude` spawns or API calls). Covers multi-turn reuse, fingerprint recycling, per-turn idle
and total timeouts (excluding ApprovalBridge wait), crash & resume-not-found recovery, Esc
cancellation without frame desync, mid-turn steering + `[queued]` toolbar badge, ApprovalBridge
handler isolation between turns, config validation, and TUI session lifecycle teardown.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console


class _FakeStdin:
    def __init__(self, on_line: Callable[[str], None]) -> None:
        self._on_line = on_line
        self._buf = bytearray()
        self.lines: list[str] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        if self.closed:
            raise BrokenPipeError("stdin closed")
        self._buf.extend(data)
        while b"\n" in self._buf:
            idx = self._buf.index(b"\n")
            raw = bytes(self._buf[:idx]).decode("utf-8")
            del self._buf[: idx + 1]
            self.lines.append(raw)
            self._on_line(raw)

    async def drain(self) -> None:
        await asyncio.sleep(0)

    def close(self) -> None:
        self.closed = True


class _FakeLiveProcess:
    """In-memory stand-in for an `asyncio.subprocess.Process` speaking Claude stream-json."""

    def __init__(
        self,
        args: list[str],
        *,
        on_user_message: Callable[[_FakeLiveProcess, dict[str, Any]], Awaitable[None]],
        pid: int = 42000,
        replay: bool = True,
    ) -> None:
        self.args = list(args)
        self.pid = pid
        self.returncode: int | None = None
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self._on_user_message = on_user_message
        # Like `claude --replay-user-messages`: echo each user frame when it is taken.
        self._replay = replay and "--replay-user-messages" in self.args
        self._tasks: list[asyncio.Task[Any]] = []
        self.terminated = False
        self.stdin = _FakeStdin(self._handle_stdin_line)
        self._wait_event = asyncio.Event()

    def _handle_stdin_line(self, raw: str) -> None:
        msg = json.loads(raw)
        if self._replay and self.returncode is None:
            self.emit_replay(msg["message"]["content"])
        task = asyncio.create_task(self._on_user_message(self, msg))
        self._tasks.append(task)

    def emit_replay(self, content: str) -> None:
        self.emit_stdout(
            {
                "type": "user",
                "message": {"role": "user", "content": content},
                "isReplay": True,
                "session_id": "sid-replay",
            }
        )

    def emit_stdout(self, obj: dict[str, Any] | str) -> None:
        line = obj if isinstance(obj, str) else json.dumps(obj)
        self.stdout.feed_data((line + "\n").encode("utf-8"))

    def emit_stderr(self, text: str) -> None:
        self.stderr.feed_data(text.encode("utf-8"))

    def finish(self, rc: int = 0) -> None:
        if self.returncode is None:
            self.returncode = rc
        self.stdout.feed_eof()
        self.stderr.feed_eof()
        self._wait_event.set()

    async def wait(self) -> int:
        await self._wait_event.wait()
        return self.returncode if self.returncode is not None else 0

    def terminate(self) -> None:
        self.terminated = True
        self.finish(143)

    def kill(self) -> None:
        self.terminated = True
        self.finish(137)


def _result_envelope(
    text: str, *, session_id: str = "sid-1", is_error: bool = False
) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "error" if is_error else "success",
        "is_error": is_error,
        "result": text,
        "session_id": session_id,
        "total_cost_usd": 0.001,
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "modelUsage": {"claude-sonnet": {"inputTokens": 10, "outputTokens": 5, "costUSD": 0.001}},
    }


def _delta_event(text: str) -> dict[str, Any]:
    return {
        "type": "stream_event",
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
    }


async def test_live_session_reuses_one_process_and_bridge_across_multiple_turns(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalRequest
    from atlas.harnesses.claude_live import ClaudeLiveConfig, ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []
    turn_counter = 0

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        nonlocal turn_counter
        turn_counter += 1
        content = msg["message"]["content"]
        if turn_counter == 1:
            proc.emit_stdout({"type": "system", "subtype": "init", "session_id": "sid-live-1"})
        proc.emit_stdout(_delta_event(f"echo:{content}"))
        proc.emit_stdout(_result_envelope(f"echo:{content}", session_id="sid-live-1"))

    async def fake_spawn(args: list[str], *, cwd: Path, env: dict[str, str]) -> _FakeLiveProcess:
        del cwd, env
        proc = _FakeLiveProcess(args, on_user_message=responder, pid=50000 + len(spawned))
        spawned.append(proc)
        return proc

    async def allow_all(_req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(True)

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=fake_spawn,
        terminate_fn=lambda proc: asyncio.sleep(0, result=proc.finish(0)),
    )
    cfg = ClaudeLiveConfig(
        model="sonnet",
        cwd=tmp_path.resolve(),
        permission_mode="default",
        tools=("Read", "Grep", "Glob", "Edit", "Write", "Bash"),
        allowed_tools=("Read", "Grep", "Glob"),
        has_approver=True,
    )

    deltas: list[str] = []
    events: list[dict[str, Any]] = []
    try:
        t1, sid1, inv1 = await mgr.run_turn(
            cfg,
            "first",
            approver=allow_all,
            on_text_delta=deltas.append,
            on_event=events.append,
        )
        t2, sid2, inv2 = await mgr.run_turn(cfg, "second", approver=allow_all)
        t3, sid3, inv3 = await mgr.run_turn(cfg, "third", approver=allow_all)
    finally:
        await mgr.close()

    assert len(spawned) == 1
    assert "--input-format" in spawned[0].args and "stream-json" in spawned[0].args
    assert "--output-format" in spawned[0].args
    assert "--include-partial-messages" in spawned[0].args
    assert "--permission-prompt-tool" in spawned[0].args
    assert [json.loads(line)["message"]["content"] for line in spawned[0].stdin.lines] == [
        "first",
        "second",
        "third",
    ]
    assert (t1, t2, t3) == ("echo:first", "echo:second", "echo:third")
    assert sid1 == sid2 == sid3 == "sid-live-1"
    assert deltas == ["echo:first"]
    assert any(ev.get("type") == "init" for ev in events)
    assert inv1.total_tokens == 15 and inv2.total_tokens == 15 and inv3.total_tokens == 15


async def test_live_session_recycles_with_resume_when_config_fingerprint_changes(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.claude_live import ClaudeLiveConfig, ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        proc.emit_stdout(_result_envelope("ok:" + msg["message"]["content"], session_id="sid-rec"))

    async def fake_spawn(args: list[str], *, cwd: Path, env: dict[str, str]) -> _FakeLiveProcess:
        del cwd, env
        proc = _FakeLiveProcess(args, on_user_message=responder, pid=51000 + len(spawned))
        spawned.append(proc)
        return proc

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=fake_spawn,
        terminate_fn=lambda proc: asyncio.sleep(0, result=proc.finish(0)),
    )
    cfg_sonnet = ClaudeLiveConfig(
        model="sonnet",
        effort="medium",
        cwd=tmp_path.resolve(),
        permission_mode="acceptEdits",
        tools=("Read", "Grep", "Glob", "Edit", "Write"),
    )
    cfg_opus = ClaudeLiveConfig(
        model="opus",
        effort="high",
        cwd=tmp_path.resolve(),
        permission_mode="acceptEdits",
        tools=("Read", "Grep", "Glob", "Edit", "Write"),
    )
    try:
        _, sid1, _ = await mgr.run_turn(cfg_sonnet, "turn 1")
        assert sid1 == "sid-rec"
        _, sid2, _ = await mgr.run_turn(cfg_opus, "turn 2", session_id=sid1)
        assert sid2 == "sid-rec"
    finally:
        await mgr.close()

    assert len(spawned) == 2
    assert spawned[0].stdin.closed
    assert "--resume" in spawned[1].args
    assert spawned[1].args[spawned[1].args.index("--resume") + 1] == "sid-rec"
    assert spawned[1].args[spawned[1].args.index("--model") + 1] == "opus"
    assert spawned[1].args[spawned[1].args.index("--effort") + 1] == "high"


async def test_live_session_enforces_per_turn_idle_timeout_and_recovers_on_next_turn(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.base import HarnessError
    from atlas.harnesses.claude_live import ClaudeLiveConfig, ClaudeLiveSessionManager
    from atlas.harnesses.process_group import IdleTimeoutError

    spawned: list[_FakeLiveProcess] = []

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        if msg["message"]["content"] == "hang":
            proc.emit_stdout({"type": "system", "subtype": "init", "session_id": "sid-t"})
            return  # never emits result -> triggers idle timeout
        proc.emit_stdout(_result_envelope("recovered", session_id="sid-t"))

    async def fake_spawn(args: list[str], *, cwd: Path, env: dict[str, str]) -> _FakeLiveProcess:
        del cwd, env
        proc = _FakeLiveProcess(args, on_user_message=responder, pid=52000 + len(spawned))
        spawned.append(proc)
        return proc

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=fake_spawn,
        terminate_fn=lambda proc: asyncio.sleep(0, result=proc.finish(143)),
    )
    cfg = ClaudeLiveConfig(
        model="sonnet",
        cwd=tmp_path.resolve(),
        permission_mode="acceptEdits",
        tools=("Read",),
    )
    try:
        with pytest.raises((IdleTimeoutError, HarnessError)):
            await mgr.run_turn(cfg, "hang", idle_timeout_seconds=0.05, timeout_seconds=5.0)
        # Process #1 was torn down cleanly; next turn spawns fresh and succeeds.
        assert not mgr.is_alive
        text, sid, _ = await mgr.run_turn(cfg, "next", session_id="sid-t")
        assert text == "recovered" and sid == "sid-t"
        assert len(spawned) == 2
    finally:
        await mgr.close()


async def test_live_session_handles_conversation_not_found_and_cancellation(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.claude_code import CLAUDE_CONVERSATION_NOT_FOUND
    from atlas.harnesses.claude_live import ClaudeLiveConfig, ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []
    block_ev = asyncio.Event()

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        if "--resume" in proc.args and "bad-sid" in proc.args:
            proc.emit_stdout(
                _result_envelope(
                    f"{CLAUDE_CONVERSATION_NOT_FOUND} bad-sid",
                    session_id="bad-sid",
                    is_error=True,
                )
            )
            proc.finish(1)
            return
        if msg["message"]["content"] == "wait-for-cancel":
            proc.emit_stdout({"type": "system", "subtype": "init", "session_id": "sid-fresh"})
            block_ev.set()
            return
        proc.emit_stdout(
            _result_envelope("ok:" + msg["message"]["content"], session_id="sid-fresh")
        )

    async def fake_spawn(args: list[str], *, cwd: Path, env: dict[str, str]) -> _FakeLiveProcess:
        del cwd, env
        proc = _FakeLiveProcess(args, on_user_message=responder, pid=53000 + len(spawned))
        spawned.append(proc)
        return proc

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=fake_spawn,
        terminate_fn=lambda proc: asyncio.sleep(0, result=proc.finish(130)),
    )
    cfg = ClaudeLiveConfig(
        model="sonnet",
        cwd=tmp_path.resolve(),
        permission_mode="acceptEdits",
        tools=("Read",),
    )
    try:
        # 1) Stale session_id -> retries fresh with fallback_context and marks resumed_fresh=True.
        text, sid, inv = await mgr.run_turn(
            cfg,
            "hello",
            session_id="bad-sid",
            fallback_context="PRIOR SUMMARY",
        )
        assert inv.resumed_fresh is True
        assert sid == "sid-fresh"
        assert "PRIOR SUMMARY" in spawned[1].stdin.lines[0]
        assert "hello" in text

        # 2) Cancelling a turn tears down the live process so no stale frames leak to next turn.
        task = asyncio.create_task(mgr.run_turn(cfg, "wait-for-cancel", session_id="sid-fresh"))
        await asyncio.wait_for(block_ev.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not mgr.is_alive
    finally:
        await mgr.close()


async def test_live_session_mid_turn_steer_and_queued_toolbar_badge(tmp_path: Path) -> None:
    from atlas.harnesses.claude_live import ClaudeLiveConfig, ClaudeLiveSessionManager
    from atlas.tui.ui_helpers import format_bottom_toolbar

    spawned: list[_FakeLiveProcess] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        content = msg["message"]["content"]
        if content == "initial":
            started.set()
            await release.wait()
            proc.emit_stdout(_result_envelope("done-with-steer", session_id="sid-steer"))

    async def fake_spawn(args: list[str], *, cwd: Path, env: dict[str, str]) -> _FakeLiveProcess:
        del cwd, env
        proc = _FakeLiveProcess(args, on_user_message=responder, pid=54000 + len(spawned))
        spawned.append(proc)
        return proc

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=fake_spawn,
        terminate_fn=lambda proc: asyncio.sleep(0, result=proc.finish(0)),
    )
    cfg = ClaudeLiveConfig(
        model="sonnet",
        cwd=tmp_path.resolve(),
        permission_mode="acceptEdits",
        tools=("Read",),
    )
    try:
        # Outside an active turn, steer() returns False.
        assert mgr.steer("too early") is False

        turn_task = asyncio.create_task(mgr.run_turn(cfg, "initial"))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert mgr.steer("also check edge cases") is True
        assert mgr.queued_steer_count == 1
        bar = format_bottom_toolbar(
            permissions="ask",
            plan_next=False,
            driver="Claude Sonnet",
            ctx_pct=10,
            branch="main",
            stashed=False,
            bg_count=0,
            multiline=False,
            queued_steers=mgr.queued_steer_count,
        )
        assert "[queued]" in bar
        release.set()
        text, _, _ = await turn_task
        assert text == "done-with-steer"
        assert mgr.queued_steer_count == 0
        assert [json.loads(line)["message"]["content"] for line in spawned[0].stdin.lines] == [
            "initial",
            "also check edge cases",
        ]
    finally:
        await mgr.close()


async def test_driver_uses_live_manager_only_in_folder_and_when_enabled(tmp_path: Path) -> None:
    from atlas.harnesses.base import HarnessInvocationResult
    from atlas.harnesses.claude_live import ClaudeLiveConfig, ClaudeLiveSessionManager
    from atlas.router import ModelRouter
    from atlas.tui.drivers import HarnessChatDriver

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  claude_live_session: true\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg_path)
    ws = tmp_path / "repo"
    ws.mkdir()
    sess_ws = tmp_path / "sessions" / "s1" / "harness-workspaces" / "sonnet"

    live_calls: list[tuple[ClaudeLiveConfig, str]] = []
    oneshot_calls: list[str] = []

    class _FakeLiveMgr(ClaudeLiveSessionManager):
        async def run_turn(  # type: ignore[override]
            self, config: ClaudeLiveConfig, prompt_text: str, **_kw: Any
        ) -> tuple[str, str | None, HarnessInvocationResult]:
            live_calls.append((config, prompt_text))
            return (
                "from-live",
                "sid-live",
                HarnessInvocationResult(
                    text="from-live",
                    used_model="sonnet",
                    harness="claude_code",
                    auth_mode="subscription",
                    elapsed_ms=1.0,
                    exit_code=0,
                ),
            )

    class _FakeClaude:
        async def run_chat_turn(self, **kw: Any) -> tuple[str, str | None, HarnessInvocationResult]:
            oneshot_calls.append(str(kw["prompt_text"]))
            return (
                "from-oneshot",
                "sid-one",
                HarnessInvocationResult(
                    text="from-oneshot",
                    used_model="sonnet",
                    harness="claude_code",
                    auth_mode="subscription",
                    elapsed_ms=1.0,
                    exit_code=0,
                ),
            )

    async def allow_all(_req: Any) -> Any:
        from atlas.harnesses.approval_bridge import ApprovalDecision

        return ApprovalDecision(True)

    def approver_factory(_ws: Path) -> Any:
        return allow_all

    mgr = _FakeLiveMgr(binary="/fake/claude", version_str="2.1.332")
    drv = HarnessChatDriver(
        driver_name="sonnet",
        router=router,
        claude_adapter=_FakeClaude(),  # type: ignore[arg-type]
        claude_live_manager=mgr,
    )

    # 1) Trusted / in-folder (`direct=True`) routes to ClaudeLiveSessionManager.
    r_live = await drv.run_turn(
        user_text="hi live",
        workspace=ws,
        permission_mode="ask",
        session_workspace=sess_ws,
        approver_factory=approver_factory,
        direct=True,
    )
    assert r_live.text == "from-live"
    assert len(live_calls) == 1 and not oneshot_calls
    live_cfg, live_prompt = live_calls[0]
    assert live_cfg.cwd == ws.resolve() and live_cfg.has_approver is True
    assert live_cfg.model == "sonnet" and live_cfg.permission_mode == "default"
    assert "Bash" in live_cfg.tools and "Edit" not in live_cfg.allowed_tools  # edits ask
    assert live_cfg.disallowed_tools  # credential files stay unreadable in the folder
    assert live_prompt.endswith("hi live")

    # 2) Untrusted copy mode (`direct=False`) stays on one-shot `claude.run_chat_turn`.
    r_copy = await drv.run_turn(
        user_text="hi copy",
        workspace=ws,
        permission_mode="ask",
        session_workspace=sess_ws,
        approver_factory=approver_factory,
        direct=False,
    )
    assert r_copy.text == "from-oneshot"
    assert len(oneshot_calls) == 1

    # 3) `chat.claude_live_session: false` disables live session even when `direct=True`.
    cfg_path.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  claude_live_session: false\n",
        encoding="utf-8",
    )
    drv_off = HarnessChatDriver(
        driver_name="sonnet",
        router=ModelRouter(cfg_path),
        claude_adapter=_FakeClaude(),  # type: ignore[arg-type]
        claude_live_manager=mgr,
    )
    r_off = await drv_off.run_turn(
        user_text="hi off",
        workspace=ws,
        permission_mode="ask",
        session_workspace=sess_ws,
        approver_factory=approver_factory,
        direct=True,
    )
    assert r_off.text == "from-oneshot"
    assert len(live_calls) == 1 and len(oneshot_calls) == 2


def test_config_validation_for_claude_live_session(tmp_path: Path) -> None:
    from atlas.router import ModelRouter

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  claude_live_session: 'yes'\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="claude_live_session"):
        ModelRouter(bad)


async def test_session_teardown_closes_live_claude_on_clear_and_trust_off(tmp_path: Path) -> None:
    from atlas.router import ModelRouter
    from atlas.tui import app as app_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

    ws = tmp_path / "repo"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="sonnet", permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(
            BrandIdentity(), Console(file=io.StringIO(), no_color=True, width=160)
        ),
    )

    closed = 0

    async def fake_close() -> None:
        nonlocal closed
        closed += 1

    sess._claude_live.close = fake_close  # type: ignore[method-assign]
    await sess.handle_slash("clear", [], "")
    assert closed == 1
    await sess.handle_slash("trust", ["off"], "off")
    assert closed == 2


# --- Protocol behaviour measured on `claude 2.1.332` (mock API, throwaway HOME) -------------
#
# A steer written while a text-only turn runs is answered as a turn of its own after the
# first `result` (several queued steers are echoed as one message joined with newlines); one
# written during a tool turn joins that turn. `--replay-user-messages` echoes each user frame
# when Claude takes it. The live session must read until every steer was taken, so no frame
# of the steer's turn is read as the next turn's.


def _spawner(
    spawned: list[_FakeLiveProcess],
    responder: Callable[[_FakeLiveProcess, dict[str, Any]], Awaitable[None]],
    *,
    replay: bool = True,
) -> Callable[..., Awaitable[_FakeLiveProcess]]:
    async def fake_spawn(args: list[str], *, cwd: Path, env: dict[str, str]) -> _FakeLiveProcess:
        del cwd, env
        proc = _FakeLiveProcess(
            args, on_user_message=responder, pid=60000 + len(spawned), replay=replay
        )
        spawned.append(proc)
        return proc

    return fake_spawn


def _finish_on_terminate(proc: _FakeLiveProcess) -> Awaitable[None]:
    proc.terminate()
    return asyncio.sleep(0)


def _live_cfg(tmp_path: Path, **kw: Any) -> Any:
    from atlas.harnesses.claude_live import ClaudeLiveConfig

    base: dict[str, Any] = {
        "model": "sonnet",
        "cwd": tmp_path.resolve(),
        "permission_mode": "acceptEdits",
        "tools": ("Read",),
    }
    base.update(kw)
    return ClaudeLiveConfig(**base)


async def test_live_session_reads_through_steers_answered_as_their_own_turn(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        content = msg["message"]["content"]
        if content == "initial":
            proc.emit_stdout({"type": "system", "subtype": "init", "session_id": "sid-s"})
            started.set()
            await release.wait()
            proc.emit_replay("initial")
            proc.emit_stdout(_delta_event("first answer"))
            proc.emit_stdout(_result_envelope("first answer", session_id="sid-s"))
            # The turn ended before the steers could join it: Claude takes both as one
            # message and answers them in a turn of their own.
            proc.emit_stdout({"type": "system", "subtype": "init", "session_id": "sid-s"})
            proc.emit_replay("steer one\nsteer two")
            proc.emit_stdout(_delta_event("steer answer"))
            proc.emit_stdout(_result_envelope("steer answer", session_id="sid-s"))
        elif content == "next":
            proc.emit_replay("next")
            proc.emit_stdout(_result_envelope("next answer", session_id="sid-s"))

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder, replay=False),
        terminate_fn=_finish_on_terminate,
        steer_settle_seconds=5.0,
    )
    cfg = _live_cfg(tmp_path)
    deltas: list[str] = []
    try:
        turn = asyncio.create_task(mgr.run_turn(cfg, "initial", on_text_delta=deltas.append))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert mgr.steer("steer one") is True
        assert mgr.steer("steer two") is True
        assert mgr.queued_steer_count == 2
        release.set()
        text, sid, _ = await asyncio.wait_for(turn, timeout=5.0)
        assert text == "first answer\n\nsteer answer"
        assert deltas == ["first answer", "steer answer"]
        assert sid == "sid-s" and mgr.queued_steer_count == 0 and mgr.is_alive

        # The next turn reads only its own frames, on the same process.
        text2, _, _ = await asyncio.wait_for(mgr.run_turn(cfg, "next"), timeout=5.0)
        assert text2 == "next answer"
        assert len(spawned) == 1
    finally:
        await mgr.close()


async def test_live_session_retires_the_process_when_a_steer_is_never_taken(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        content = msg["message"]["content"]
        if content == "initial":
            started.set()
            await release.wait()
            proc.emit_stdout(_result_envelope("answer", session_id="sid-u"))
        elif content == "again":
            proc.emit_stdout(_result_envelope("again answer", session_id="sid-u"))

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder, replay=False),
        terminate_fn=_finish_on_terminate,
        steer_settle_seconds=0.05,
    )
    cfg = _live_cfg(tmp_path)
    try:
        turn = asyncio.create_task(mgr.run_turn(cfg, "initial"))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert mgr.steer("never echoed") is True
        release.set()
        text, sid, _ = await asyncio.wait_for(turn, timeout=5.0)
        # Claude may still answer the steer later: that process can't serve the next turn.
        assert text == "answer" and sid == "sid-u"
        assert not mgr.is_alive and spawned[0].terminated
        text2, _, _ = await mgr.run_turn(cfg, "again", session_id=sid)
        assert text2 == "again answer"
        assert len(spawned) == 2
        assert spawned[1].args[spawned[1].args.index("--resume") + 1] == "sid-u"
    finally:
        await mgr.close()


async def test_live_session_error_result_and_crash_retire_the_process(tmp_path: Path) -> None:
    from atlas.harnesses.base import HarnessError
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        content = msg["message"]["content"]
        if content == "boom":
            env = _result_envelope("Internal server error", session_id="sid-e", is_error=True)
            env["api_error_status"] = 500
            proc.emit_stdout(env)
        elif content == "crash":
            proc.emit_stdout({"type": "system", "subtype": "init", "session_id": "sid-e"})
            proc.emit_stderr("claude: fatal internal fault\n")
            proc.finish(3)
        else:
            proc.emit_stdout(_result_envelope("fine", session_id="sid-e"))

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder),
        terminate_fn=_finish_on_terminate,
    )
    cfg = _live_cfg(tmp_path)
    try:
        with pytest.raises(HarnessError, match="Internal server error"):
            await mgr.run_turn(cfg, "boom")
        assert not mgr.is_alive
        with pytest.raises(HarnessError, match="fatal internal fault"):
            await mgr.run_turn(cfg, "crash", session_id="sid-e")
        assert not mgr.is_alive
        text, sid, _ = await mgr.run_turn(cfg, "ok", session_id="sid-e")
        assert (text, sid) == ("fine", "sid-e")
        assert len(spawned) == 3
        assert all("--resume" in p.args for p in spawned[1:])
    finally:
        await mgr.close()


async def _ask_bridge(proc: _FakeLiveProcess, tool_name: str) -> dict[str, Any]:
    """Do what `approval_mcp.py` does for Claude: ask Atlas's bridge over its socket."""
    cfg_path = Path(proc.args[proc.args.index("--mcp-config") + 1])
    server = json.loads(cfg_path.read_text(encoding="utf-8"))["mcpServers"]["atlas"]
    reader, writer = await asyncio.open_unix_connection(server["env"]["ATLAS_APPROVAL_SOCKET"])
    payload = {
        "token": server["env"]["ATLAS_APPROVAL_TOKEN"],
        "tool_name": tool_name,
        "input": {"command": "pytest"},
    }
    writer.write((json.dumps(payload) + "\n").encode("utf-8"))
    await writer.drain()
    answer = json.loads((await reader.readline()).decode("utf-8"))
    writer.close()
    return answer


async def test_live_bridge_asks_the_turns_approver_and_denies_between_turns(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalRequest
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []
    answers: list[str] = []

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        answer = await _ask_bridge(proc, "Bash")
        answers.append(answer["behavior"])
        proc.emit_stdout(_result_envelope(f"{msg['message']['content']}:{answer['behavior']}"))

    asked: list[str] = []

    async def slow_allow(req: ApprovalRequest) -> ApprovalDecision:
        asked.append(req.tool_name)
        await asyncio.sleep(0.4)  # the user reads the card longer than the idle limit
        return ApprovalDecision(True)

    async def deny(req: ApprovalRequest) -> ApprovalDecision:
        asked.append(req.tool_name)
        return ApprovalDecision(False, "no")

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder),
        terminate_fn=_finish_on_terminate,
    )
    cfg = _live_cfg(
        tmp_path,
        permission_mode="default",
        tools=("Read", "Grep", "Glob", "Bash"),
        allowed_tools=("Read", "Grep", "Glob"),
        has_approver=True,
    )
    try:
        # An open approval card is not silence: the 0.1 s idle limit must not stop the turn.
        t1, _, _ = await mgr.run_turn(
            cfg, "one", approver=slow_allow, idle_timeout_seconds=0.1, timeout_seconds=5.0
        )
        assert t1 == "one:allow"
        # Between turns nobody is asked, and nothing is allowed.
        between = await _ask_bridge(spawned[0], "Bash")
        assert between["behavior"] == "deny"
        t2, _, _ = await mgr.run_turn(cfg, "two", approver=deny)
        assert t2 == "two:deny"
        assert asked == ["Bash", "Bash"] and len(spawned) == 1
    finally:
        await mgr.close()


async def test_bridge_paused_seconds_counts_a_prompt_still_open() -> None:
    from atlas.harnesses.approval_bridge import ApprovalBridge, ApprovalDecision, ApprovalRequest

    release = asyncio.Event()

    async def waiting(_req: ApprovalRequest) -> ApprovalDecision:
        await release.wait()
        return ApprovalDecision(True)

    async with ApprovalBridge(waiting) as bridge:
        task = asyncio.create_task(bridge._decide(ApprovalRequest(tool_name="Bash")))
        await asyncio.sleep(0.2)
        assert bridge.waiting_seconds == 0.0
        assert bridge.paused_seconds() >= 0.15
        release.set()
        assert (await task).allow is True
        assert bridge.waiting_seconds >= 0.15
        assert abs(bridge.paused_seconds() - bridge.waiting_seconds) < 1e-6


async def test_live_session_never_continues_another_owners_conversation(tmp_path: Path) -> None:
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        sid = "sid-b" if len(spawned) > 1 else "sid-a"
        proc.emit_stdout(_result_envelope(msg["message"]["content"], session_id=sid))

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder),
        terminate_fn=_finish_on_terminate,
    )
    try:
        _, sid_a, _ = await mgr.run_turn(_live_cfg(tmp_path, owner="session-1/sonnet"), "a")
        # `/clear` made a new Atlas session: no session id, and it must start afresh.
        _, sid_b, _ = await mgr.run_turn(_live_cfg(tmp_path, owner="session-2/sonnet"), "b")
    finally:
        await mgr.close()
    assert (sid_a, sid_b) == ("sid-a", "sid-b")
    assert len(spawned) == 2 and "--resume" not in spawned[1].args


def test_live_config_validation_and_cli_args(tmp_path: Path) -> None:
    cfg = _live_cfg(
        tmp_path,
        tools=["Read", "Edit"],
        add_dirs=[tmp_path / "extra"],
        effort="high",
        disallowed_tools=["Read(./.env)"],
    )
    assert cfg == _live_cfg(
        tmp_path,
        tools=("Read", "Edit"),
        add_dirs=((tmp_path / "extra").resolve(),),
        effort="high",
        disallowed_tools=("Read(./.env)",),
    )
    args = cfg.cli_args("/bin/claude", resume="sid-9")
    assert args[:2] == ["/bin/claude", "-p"]
    for flag in ("--replay-user-messages", "--restricted", "--include-partial-messages"):
        assert flag in args
    assert args[args.index("--resume") + 1] == "sid-9"
    assert args[args.index("--add-dir") + 1] == str((tmp_path / "extra").resolve())
    with pytest.raises(ValueError, match="effort"):
        _live_cfg(tmp_path, effort="extreme").validate()
    with pytest.raises(ValueError, match="disallowed tools"):
        _live_cfg(tmp_path, tools=("Read", "Bash")).validate()  # Bash needs the approver
    with pytest.raises(ValueError, match="approval"):
        _live_cfg(
            tmp_path, tools=("Read", "Bash"), allowed_tools=("Bash",), has_approver=True
        ).validate()


# --- Review follow-ups (2026-12-17) -------------------------------------------------------


async def test_live_close_cleans_up_even_when_stopping_fails_or_is_cut_short(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalRequest
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []
    release = asyncio.Event()

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        proc.emit_stdout(_result_envelope("ok", session_id="sid-c"))

    async def slow_failing_terminate(proc: _FakeLiveProcess) -> None:
        await release.wait()
        proc.finish(143)
        raise OSError("could not signal the process group")

    async def allow(_req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(True)

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder),
        terminate_fn=slow_failing_terminate,
    )
    cfg = _live_cfg(tmp_path, permission_mode="default", tools=("Read", "Bash"), has_approver=True)
    await mgr.run_turn(cfg, "hi", approver=allow)
    args = spawned[0].args
    bridge_dir = Path(args[args.index("--mcp-config") + 1]).parent  # holds the tokens
    assert bridge_dir.is_dir()

    first = asyncio.create_task(mgr.close())
    await asyncio.sleep(0.05)
    first.cancel()  # a second Esc, or run_tui's time limit at exit
    with pytest.raises(asyncio.CancelledError):
        await first
    again = asyncio.create_task(mgr.close())
    await asyncio.sleep(0.05)
    assert not again.done()  # waits for the close that is still running
    release.set()
    await asyncio.wait_for(again, timeout=2.0)  # a failed signal doesn't escape close()
    assert not bridge_dir.exists()
    assert not mgr.is_alive


async def test_live_errors_use_only_this_turns_stderr(tmp_path: Path) -> None:
    from atlas.harnesses.base import HarnessError
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager
    from atlas.harnesses.quota_guard import DEFAULT_QUOTA_GUARD

    spawned: list[_FakeLiveProcess] = []

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        if msg["message"]["content"] == "first":
            proc.emit_stderr("warning: upstream said 429 Too Many Requests, retried\n")
            await asyncio.sleep(0.05)
            proc.emit_stdout(_result_envelope("fine", session_id="sid-q"))
        else:
            env = _result_envelope("", session_id="sid-q", is_error=True)
            env["subtype"] = "error_max_turns"
            proc.emit_stdout(env)

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder),
        terminate_fn=_finish_on_terminate,
    )
    cfg = _live_cfg(tmp_path)
    try:
        await mgr.run_turn(cfg, "first")
        with pytest.raises(HarnessError) as info:
            await mgr.run_turn(cfg, "second")
        # The earlier turn's stderr is not this turn's error, and no quota pause follows.
        assert "429" not in str(info.value)
        assert DEFAULT_QUOTA_GUARD.is_in_cooldown("claude") is None
    finally:
        await mgr.close()


async def test_live_echo_matching_takes_rewritten_steers_but_not_strangers(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        content = msg["message"]["content"]
        if content == "rewritten":
            started.set()
            await release.wait()
            proc.emit_replay("rewritten")
            proc.emit_replay(
                "The user sent a new message while you were working:\ncheck the docs\n\n"
                "IMPORTANT: address the message above as you continue this turn."
            )
            proc.emit_stdout(_result_envelope("took the steer", session_id="sid-r"))
        elif content == "stranger":
            started.set()
            await release.wait()
            proc.emit_replay("stranger")
            proc.emit_replay("a message Atlas never sent")
            proc.emit_stdout(_result_envelope("answer", session_id="sid-r"))

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder, replay=False),
        terminate_fn=_finish_on_terminate,
        steer_settle_seconds=0.05,
    )
    cfg = _live_cfg(tmp_path)
    try:
        turn = asyncio.create_task(mgr.run_turn(cfg, "rewritten"))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert mgr.steer("check the docs") is True
        release.set()
        text, _, _ = await asyncio.wait_for(turn, timeout=5.0)
        assert text == "took the steer" and mgr.is_alive  # Claude's wrapper text still matches

        started.clear()
        release.clear()
        turn = asyncio.create_task(mgr.run_turn(cfg, "stranger"))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert mgr.steer("unrelated steer") is True
        release.set()
        text, _, _ = await asyncio.wait_for(turn, timeout=5.0)
        # An echo that isn't the steer doesn't count as taking it: the process is retired.
        assert text == "answer" and not mgr.is_alive
    finally:
        await mgr.close()


async def test_live_session_total_time_limit(tmp_path: Path) -> None:
    from atlas.harnesses.base import HarnessError
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager

    spawned: list[_FakeLiveProcess] = []

    async def responder(proc: _FakeLiveProcess, msg: dict[str, Any]) -> None:
        while proc.returncode is None:  # busy forever: output, but never a result
            proc.emit_stdout(_delta_event("."))
            await asyncio.sleep(0.02)

    mgr = ClaudeLiveSessionManager(
        binary="/fake/claude",
        version_str="2.1.332",
        spawn_fn=_spawner(spawned, responder),
        terminate_fn=_finish_on_terminate,
    )
    try:
        with pytest.raises(HarnessError, match="timed out"):
            await mgr.run_turn(
                _live_cfg(tmp_path), "go", timeout_seconds=0.3, idle_timeout_seconds=5.0
            )
        assert not mgr.is_alive and spawned[0].terminated
    finally:
        await mgr.close()


def _app_session(tmp_path: Path) -> Any:
    from atlas.router import ModelRouter
    from atlas.tui import app as app_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

    ws = tmp_path / "repo"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="sonnet", permissions="ask")
    return app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(file=io.StringIO(), no_color=True)),
    )


async def test_switching_away_from_claude_closes_the_live_process(tmp_path: Path) -> None:
    sess = _app_session(tmp_path)
    closed = 0

    async def fake_close() -> None:
        nonlocal closed
        closed += 1

    sess._claude_live.close = fake_close  # type: ignore[method-assign]
    assert await sess.switch_model("opus", validate=False, announce=False)
    assert closed == 0  # still Claude Code: the next turn recycles it with --resume
    assert await sess.switch_model("neon-medium", validate=False, announce=False)
    assert closed == 1


def test_headless_prompt_closes_the_live_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses.claude_live import ClaudeLiveSessionManager
    from atlas.tui import app as app_mod

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    closed: list[bool] = []

    async def fake_turn(self: Any, user_text: str) -> None:
        del self, user_text

    async def fake_close(self: Any) -> None:
        closed.append(True)

    monkeypatch.setattr(app_mod.AtlasInteractiveSession, "handle_chat_turn", fake_turn)
    monkeypatch.setattr(ClaudeLiveSessionManager, "close", fake_close)
    code = app_mod.run_headless_prompt(
        "hi",
        workspace=tmp_path,
        config_path=cfg,
        driver="sonnet",
        no_local_start=True,
        session_root=tmp_path / "sessions",
    )
    assert code == 0 and closed == [True]
