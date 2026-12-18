"""Regression tests for the interactive-CLI review fixes (2026-11-28).

2. Esc / Ctrl+C cancels a running chat turn.
3. Esc pressed earlier never cancels the next turn.
5. Declined edits are not counted as Gemma failures.
6. Symlinks to data outside the workspace don't break supervisors / hand-off.
7. Empty answers, repetition loops and the per-request time limit escalate.
8. Local start-up never unloads a model it didn't load without asking.
9. Supervisor and hand-off calls reach the chat ledger.
Plus: Neon Medium consolidates supervisor advice by default (`always_neon`).
"""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import json
import os
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from rich.console import Console

from atlas.harnesses.base import HarnessInvocationResult, snapshot_file_hashes
from atlas.local_bootstrap import ensure_local_brain
from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.schemas import WorkspaceBuildResult
from atlas.tui import app as app_module
from atlas.tui import handoff as handoff_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import EscalationConfig, LocalGemmaDriver
from atlas.tui.keys import InterruptWatcher
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.supervisors import (
    AnswerReview,
    ConflictMergeOutput,
    ReviewedAnswer,
    ReviewerReport,
    SupervisorAdvice,
    consult_supervisors_parallel,
)
from atlas.tui.tools import WorkspaceToolkit

REPOS = Path(__file__).resolve().parents[1]
REPO = REPOS
MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _router(tmp_path: Path) -> ModelRouter:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    return ModelRouter(cfg)


def _usage(model: str, harness: str, tokens: int = 100) -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text="{}",
        used_model=model,
        harness=harness,
        auth_mode="subscription",
        prompt_tokens=tokens,
        completion_tokens=tokens // 2,
        total_tokens=tokens + tokens // 2,
        cost_source="subscription",
        usage_reported=True,
    )


ADVICE = SupervisorAdvice(
    root_cause="The token is saved before the expiry check",
    recommended_steps=["Check expiry before save_token()"],
    target_files=["auth.py"],
)
MERGED = ConflictMergeOutput(
    diagnosis="Expiry is checked after saving",
    steps=["Move the expiry check above save_token()"],
    chosen_approach="Both advisors agree",
)


class FakeClaude:
    def __init__(self) -> None:
        self.structured: list[dict[str, Any]] = []
        self.workspace_tasks: list[dict[str, Any]] = []

    async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
        self.structured.append(kwargs)
        res = _usage(kwargs["model"], "claude_code")
        payload = MERGED if kwargs.get("role") == "chat_consolidator" else ADVICE
        return res.model_copy(update={"text": payload.model_dump_json()})

    async def run_workspace_task(self, **kwargs: Any):
        self.workspace_tasks.append(kwargs)
        app_dir: Path = kwargs["app_dir"]
        (app_dir / "main.py").write_text("print('fixed')\n", encoding="utf-8")
        return (
            WorkspaceBuildResult(
                summary="fixed by sonnet",
                harness="claude_code",
                model="sonnet",
                app_dir=str(app_dir),
                modified_files=["main.py"],
                files_snapshot=["main.py"],
            ),
            _usage("sonnet", "claude_code", 300),
        )


class FakeAgy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run_structured(self, **kwargs: Any) -> HarnessInvocationResult:
        self.calls.append(kwargs)
        res = _usage(kwargs["model"], "agy")
        payload = MERGED if kwargs.get("role") == "chat_consolidator" else ADVICE
        return res.model_copy(update={"text": payload.model_dump_json()})

    async def run_workspace_task(self, **kwargs: Any):
        raise AssertionError("Neon Medium hand-off should not be needed")


def _session(tmp_path: Path, *, driver: str = "sonnet") -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver)
    console = Console(record=True, width=120)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=_router(tmp_path),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    return sess, console


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
async def test_cancelled_harness_and_shell_calls_kill_their_process(tmp_path):
    from atlas.engine.workspace_tools import run_command_in_workspace as _run_command_tool
    from atlas.harnesses.claude_code import _run_cli

    def pid_from(path: Path) -> int:
        for _ in range(50):
            if path.is_file() and path.read_text().strip():
                return int(path.read_text())
            time.sleep(0.05)
        raise AssertionError("child never started")

    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        # A killed child may linger as a zombie until reaped; check its state.
        stat = Path(f"/proc/{pid}/stat")
        return not (stat.is_file() and stat.read_text().split()[2] == "Z")

    for label, coro_factory in (
        (
            "claude cli",
            lambda f: _run_cli(
                ["/bin/sh", "-c", f"echo $$ > {f}; exec sleep 30"],
                env=dict(os.environ),
                timeout_seconds=60,
                cwd=tmp_path,
            ),
        ),
        (
            "chat shell tool",
            lambda f: _run_command_tool(tmp_path, f"echo $$ > {f}; exec sleep 30"),
        ),
    ):
        pid_file = tmp_path / f"{label.replace(' ', '_')}.pid"
        task = asyncio.create_task(coro_factory(pid_file))
        pid = await asyncio.to_thread(pid_from, pid_file)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.3)
        assert not alive(pid), f"{label}: child process still running after cancel"


# ---------------------------------------------------------------------------------------------
# 2-3. Esc / Ctrl+C during a turn; stale Esc never cancels the next turn
# ---------------------------------------------------------------------------------------------


def test_interrupt_watcher_maps_keys_and_keeps_typed_text():
    seen: list[str] = []
    watcher = InterruptWatcher(seen.append, enabled=False)
    watcher.handle_keys(
        [
            KeyPress("h", "h"),
            KeyPress("i", "i"),
            KeyPress("x", "x"),
            KeyPress(Keys.ControlH, "\x7f"),
            KeyPress(Keys.Escape, "\x1b"),
            KeyPress(Keys.ControlC, "\x03"),
            KeyPress(Keys.Up, "\x1b[A"),
        ]
    )
    assert seen == ["esc", "ctrl-c"]
    assert watcher.take_typed_ahead() == "hi"
    assert watcher.take_typed_ahead() == ""


async def test_esc_cancels_running_turn_and_session_continues(tmp_path):
    sess, console = _session(tmp_path)
    finished = asyncio.Event()

    async def long_turn() -> str:
        await asyncio.sleep(30)
        finished.set()
        return "done"

    async def press_esc_soon() -> None:
        await asyncio.sleep(0.2)
        sess._on_interrupt("esc")

    pressing = asyncio.create_task(press_esc_soon())
    started = time.monotonic()
    result = await sess._run_interruptible(long_turn())
    await pressing
    assert result is None
    assert not finished.is_set()
    assert time.monotonic() - started < 5
    assert "Turn cancelled" in console.export_text()
    # The session is still usable afterwards.
    assert await sess._run_interruptible(asyncio.sleep(0, result="next")) == "next"


async def test_esc_pressed_earlier_does_not_cancel_the_next_turn(tmp_path):
    sess, _ = _session(tmp_path)
    sess.cancel_event.set()  # e.g. Esc pressed while typing, or left over from a past turn

    async def turn_checks_cancel() -> str:
        await asyncio.sleep(0.05)
        return "cancelled" if sess.cancel_event.is_set() else "ran"

    assert await sess._run_interruptible(turn_checks_cancel()) == "ran"


# ---------------------------------------------------------------------------------------------
# 5. Declined edits are not failures
# ---------------------------------------------------------------------------------------------


async def test_declined_edits_do_not_escalate(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    async def always_no(action: str, title: str, preview: str) -> str:
        return "no"

    tk = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=always_no)
    for i in range(4):
        out = await tk.dispatch(
            "edit_file",
            json.dumps({"path": "a.py", "old_text": "x = 1", "new_text": f"x = {i + 2}"}),
        )
        assert out.startswith("Denied:")
    assert tk.tool_error_streak == 0
    assert tk.declined_count == 4
    cand = LocalModelCandidate(provider="lm_studio", name="g", base_url="http://x/v1")
    driver = LocalGemmaDriver(candidate=cand, router=_router(tmp_path))
    assert driver._should_escalate(tk) is None


async def test_real_tool_errors_still_escalate(tmp_path):
    tk = WorkspaceToolkit(tmp_path, permission_mode="auto-edit")
    for _ in range(3):
        await tk.dispatch(
            "edit_file", json.dumps({"path": "missing.py", "old_text": "a", "new_text": "b"})
        )
    cand = LocalModelCandidate(provider="lm_studio", name="g", base_url="http://x/v1")
    driver = LocalGemmaDriver(candidate=cand, router=_router(tmp_path))
    assert "consecutive tool errors" in (driver._should_escalate(tk) or "")


async def test_time_waiting_for_the_user_is_not_counted(tmp_path):
    async def slow_yes(action: str, title: str, preview: str) -> str:
        await asyncio.sleep(0.6)
        return "yes"

    tk = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=slow_yes)
    started = time.monotonic()
    await tk.dispatch("write_file", json.dumps({"path": "b.py", "content": "y = 2\n"}))
    assert tk.active_seconds(started) < 0.4
    assert (tmp_path / "b.py").read_text() == "y = 2\n"


# ---------------------------------------------------------------------------------------------
# 6. Symlinks to data outside the workspace
# ---------------------------------------------------------------------------------------------


def _workspace_with_outside_link(tmp_path: Path) -> Path:
    ws = tmp_path / "project"
    ws.mkdir()
    (ws / "main.py").write_text("print('hi')\n", encoding="utf-8")
    outside = tmp_path / "shared-data"
    outside.mkdir()
    (outside / "big.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    os.symlink(outside, ws / "data")
    return ws


async def test_supervisors_and_handoff_tolerate_outside_symlinks(tmp_path):
    ws = _workspace_with_outside_link(tmp_path)
    guidance = await consult_supervisors_parallel(
        question="why?", workspace=ws, claude_adapter=FakeClaude(), agy_adapter=FakeAgy()
    )
    assert guidance is not None

    async def approve(_title: str, _diff: str) -> bool:
        return True

    res = await handoff_module.run_scratch_handoff(
        prompt_text="fix main.py",
        workspace=ws,
        approval_cb=approve,
        claude_adapter=FakeClaude(),
        agy_adapter=FakeAgy(),
    )
    assert res.applied is True
    assert (ws / "main.py").read_text() == "print('fixed')\n"
    assert (ws / "data").is_symlink() and (ws / "data" / "big.csv").is_file()


def test_builder_snapshot_still_rejects_escaping_symlinks(tmp_path):
    ws = _workspace_with_outside_link(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        snapshot_file_hashes(ws)


# ---------------------------------------------------------------------------------------------
# 7. Gemma failure signals
# ---------------------------------------------------------------------------------------------


def _mock_openai(handler) -> tuple[str, Any]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            delay, chunks = handler(payload)
            time.sleep(delay)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for chunk in chunks:
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _Srv(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1", srv


def _sse_text(text: str) -> list[str]:
    chunk = {
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return [f"data: {json.dumps(chunk)}\n\n", "data: [DONE]\n\n"]


async def _gemma_turn(
    tmp_path: Path, handler, *, escalation: EscalationConfig, permission: str = "auto-edit"
):
    (tmp_path / "main.py").write_text("print('broken')\n", encoding="utf-8")
    base_url, srv = _mock_openai(handler)
    claude, agy = FakeClaude(), FakeAgy()
    try:
        cand = LocalModelCandidate(provider="lm_studio", name="gemma", base_url=base_url)
        driver = LocalGemmaDriver(
            candidate=cand,
            router=_router(tmp_path),
            escalation=escalation,
            claude_adapter=claude,  # type: ignore[arg-type]
            agy_adapter=agy,  # type: ignore[arg-type]
            gemma_reviews="auto",  # these tests cover the automatic consult / hand-off
        )
        notices: list[str] = []
        tk = WorkspaceToolkit(tmp_path, permission_mode=permission, allow_shell=False)
        res = await driver.run_turn(
            user_text="fix main.py", history=[], toolkit=tk, notify=notices.append
        )
        return res, notices, claude, agy
    finally:
        srv.shutdown()
        srv.server_close()


async def test_empty_gemma_answer_escalates_to_supervisors_then_handoff(tmp_path):
    res, notices, claude, _ = await _gemma_turn(
        tmp_path, lambda _p: (0, _sse_text("")), escalation=EscalationConfig()
    )
    assert any("without an answer" in n for n in notices)
    assert res.guidance is not None
    assert claude.workspace_tasks, "expected a hand-off to Sonnet"
    assert res.handoff is not None and res.handoff.applied is True
    roles = [c["role"] for c in res.extra_calls]
    assert "chat_supervisor" in roles and "chat_handoff" in roles


async def test_repetition_loop_escalates(tmp_path):
    looping = "abcdefghijklmnop " * 30
    res, notices, claude, _ = await _gemma_turn(
        tmp_path, lambda _p: (0, _sse_text(looping)), escalation=EscalationConfig()
    )
    assert any("repeating itself" in n for n in notices)
    assert claude.workspace_tasks


async def test_request_time_limit_escalates(tmp_path):
    res, notices, claude, _ = await _gemma_turn(
        tmp_path,
        lambda _p: (3.0, _sse_text("too late")),
        escalation=EscalationConfig(request_timeout_seconds=1.0, idle_seconds=60),
    )
    assert any("took longer" in n for n in notices)
    assert claude.workspace_tasks


async def test_read_only_mode_never_hands_off_or_offers_openrouter(tmp_path):
    res, notices, claude, _ = await _gemma_turn(
        tmp_path,
        lambda _p: (0, _sse_text("")),
        escalation=EscalationConfig(),
        permission="read-only",
    )
    assert claude.workspace_tasks == []
    assert res.handoff is None
    assert "read-only" in res.text
    assert any("hand-off is off in read-only mode" in n for n in notices)


# ---------------------------------------------------------------------------------------------
# 8. Local start-up asks before unloading
# ---------------------------------------------------------------------------------------------


def _lm(name: str, *, loaded: bool, size_b: float, ctx: int = 49152) -> LocalModelCandidate:
    return LocalModelCandidate(
        provider="lm_studio",
        name=name,
        base_url="http://localhost:1234/v1",
        parameter_size_b=size_b,
        context_length=ctx,
        supports_tools=True,
        loaded=loaded,
    )


def _builder_cfg() -> dict[str, Any]:
    return {
        "type": "local_harness",
        "local_providers": {"lm_studio": "http://localhost:1234/v1"},
        "preferred": ["google/gemma-4-12b-qat"],
        "only_preferred": True,
        "max_parameter_size_b": 14,
        "min_context_tokens": 49152,
    }


async def _bootstrap(monkeypatch, tmp_path, other: LocalModelCandidate, confirm):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))
    state = {"other_loaded": True, "target_loaded": False}
    cmds: list[list[str]] = []

    async def probe(_url: str, _t: float):
        return [
            _lm("google/gemma-4-12b-qat", loaded=state["target_loaded"], size_b=12),
            other.model_copy(update={"loaded": state["other_loaded"]}),
        ], None

    async def run_cmd(args: list[str], **_kw: Any):
        cmds.append(args)
        if args[1] == "unload":
            state["other_loaded"] = False
        if args[1] == "load":
            state["target_loaded"] = True
        return 0, "", ""

    async def ok_smoke(_c):
        return True, "ok"

    async def ctx(_c):
        return 49152

    async def no_ollama(_u, _t):
        return []

    async def no_sleep(_s):
        return None

    res = await ensure_local_brain(
        _builder_cfg(),
        {"order": ["lm_studio"]},
        run_cmd_fn=run_cmd,
        probe_lm_studio_fn=probe,
        smoke_check_fn=ok_smoke,
        runtime_context_fn=ctx,
        ollama_ps_fn=no_ollama,
        sleep_fn=no_sleep,
        find_lms_fn=lambda: "/fake/lms",
        confirm_unload_fn=confirm,
    )
    return res, cmds


async def test_small_other_model_is_kept_without_asking_when_non_interactive(monkeypatch, tmp_path):
    res, cmds = await _bootstrap(
        monkeypatch, tmp_path, _lm("qwen/qwen3-8b", loaded=True, size_b=8), None
    )
    assert res.ready is True
    assert not any(c[1] == "unload" for c in cmds)
    assert any("qwen/qwen3-8b" in w and "left it loaded" in w for w in res.warnings)


async def test_small_other_model_is_unloaded_only_after_yes(monkeypatch, tmp_path):
    asked: list[str] = []

    async def yes(message: str) -> bool:
        asked.append(message)
        return True

    res, cmds = await _bootstrap(
        monkeypatch, tmp_path, _lm("qwen/qwen3-8b", loaded=True, size_b=8), yes
    )
    assert res.ready is True
    assert asked and "qwen/qwen3-8b" in asked[0]
    assert ["/fake/lms", "unload", "qwen/qwen3-8b"] in cmds


async def test_oversized_model_is_never_unloaded_without_yes(monkeypatch, tmp_path):
    async def no(_message: str) -> bool:
        return False

    big = _lm("google/gemma-4-26b-a4b-qat", loaded=True, size_b=26)
    for confirm in (None, no):
        res, cmds = await _bootstrap(monkeypatch, tmp_path, big, confirm)
        assert res.ready is False
        assert not any(c[1] == "unload" for c in cmds)
        assert "lms unload google/gemma-4-26b-a4b-qat" in res.reason


# ---------------------------------------------------------------------------------------------
# 9. Ledger coverage
# ---------------------------------------------------------------------------------------------


async def test_supervise_and_handoff_reach_the_chat_ledger(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)

    reviewed = ReviewedAnswer(
        better_answer="Check the expiry before saving the token.",
        consolidator="agy/gemini-4-neon-medium",
        reviewers=[
            ReviewerReport(
                name="sonnet",
                model="sonnet",
                harness="claude_code",
                review=AnswerReview(better_answer="a"),
                usage=_usage("sonnet", "claude_code"),
            ),
            ReviewerReport(
                name="neon-medium",
                model="gemini-4-neon-medium",
                harness="agy",
                review=AnswerReview(better_answer="b"),
                usage=_usage("gemini-4-neon-medium", "agy"),
            ),
        ],
        arbiter_usage=_usage("gemini-4-neon-medium", "agy", 50),
    )

    async def fake_review(**_kw: Any) -> ReviewedAnswer:
        return reviewed

    async def fake_handoff(**_kw: Any) -> handoff_module.HandoffResult:
        return handoff_module.HandoffResult(
            applied=False,
            harness="claude_code",
            model="sonnet",
            diff_text="",
            summary="nothing to change",
            usage=_usage("sonnet", "claude_code", 400),
        )

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    monkeypatch.setattr(handoff_module, "run_scratch_handoff", fake_handoff)

    sess.history = [
        {"role": "user", "content": "why does login fail?"},
        {"role": "assistant", "content": "The token is saved early."},
    ]
    await sess.handle_slash("supervise", ["why?"], "why?")
    await sess.handle_slash("handoff", ["sonnet", "fix", "it"], "sonnet fix it")

    roles = [c["role"] for c in sess.session_calls]
    assert roles.count("chat_supervisor") == 2
    assert "chat_consolidator" in roles
    assert "chat_handoff" in roles
    expected_total = sum(int(c["total_tokens"]) for c in sess.session_calls)
    assert sess.meta.total_tokens == expected_total

    from atlas.state_paths import default_ledger_path

    sess._flush_chat_ledger()
    assert not (sess.workspace / "usage" / "ledger.jsonl").exists()
    ledger = default_ledger_path()
    entry = json.loads(ledger.read_text().strip().splitlines()[-1])
    assert entry["mode"] == "chat"
    assert entry["total_tokens"] == expected_total
    assert entry["workspace"] == str(sess.real_workspace.resolve())


# ---------------------------------------------------------------------------------------------
# Consolidation default
# ---------------------------------------------------------------------------------------------


async def test_neon_medium_consolidates_even_when_supervisors_agree(tmp_path):
    agy = FakeAgy()
    guidance = await consult_supervisors_parallel(
        question="why?", workspace=tmp_path, claude_adapter=FakeClaude(), agy_adapter=agy
    )
    assert guidance is not None
    assert any(c.get("role") == "chat_consolidator" for c in agy.calls)
    assert guidance.consolidator == "agy/gemini-4-neon-medium"


def test_shipped_config_uses_neon_medium_everywhere_and_always_neon():
    import yaml

    from atlas.tui.models import resolve_harness_model

    for name in ("harness.yaml", "models.yaml"):
        cfg_router = ModelRouter(REPO / "config" / name)
        assert "hydrogen" not in yaml.safe_dump(cfg_router.cfg).lower(), (
            f"Residual 'hydrogen' in config/{name}"
        )

    router = ModelRouter(REPO / "config" / "harness.yaml")
    chat_cfg = router.chat_config()
    assert chat_cfg.get("supervisors") == ["sonnet", "neon-medium"]
    assert chat_cfg.get("consolidator") == "always_neon"
    assert chat_cfg.get("handoff") == ["sonnet", "neon-medium"]
    resolved = resolve_harness_model("neon-medium")
    assert resolved is not None and resolved[:2] == ("agy", "gemini-4-neon-medium")


async def test_live_streaming_does_not_duplicate_reply_but_renders_handoff_summary(
    monkeypatch, tmp_path
):
    from atlas.local_bootstrap import BootstrapResult
    from atlas.tui.drivers import DriverTurnResult

    sess, console = _session(tmp_path, driver="gemma")
    cand = LocalModelCandidate(provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1")
    sess.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)

    async def fake_stream_turn(self, **kwargs):
        cb = kwargs.get("on_text_delta")
        assert cb is not None
        cb("Hello ")
        cb("world!")
        return DriverTurnResult(
            text="Hello world!",
            driver="gemma",
            model="lm_studio/google/gemma-4-12b-qat",
            harness="local_openai",
        )

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_stream_turn)
    await sess.handle_chat_turn("hi")
    out = console.export_text()
    assert out.count("Hello world!") == 1

    async def fake_handoff_turn(self, **kwargs):
        cb = kwargs.get("on_text_delta")
        assert cb is not None
        cb("partial thought")
        return DriverTurnResult(
            text="Handoff completed fix.",
            driver="gemma",
            model="lm_studio/google/gemma-4-12b-qat",
            harness="local_openai",
            handoff=handoff_module.HandoffResult(
                applied=True,
                harness="claude_code",
                model="sonnet",
                diff_text="",
                summary="Handoff completed fix.",
            ),
        )

    monkeypatch.setattr(LocalGemmaDriver, "run_turn", fake_handoff_turn)
    await sess.handle_chat_turn("fix bug")
    assert "Handoff completed fix." in console.export_text()


async def test_compact_summarizes_with_local_llm_and_falls_back_extractively(monkeypatch, tmp_path):
    from atlas.local_bootstrap import BootstrapResult

    # 1. Local LLM unavailable -> extractive summary preserves concrete earlier topics
    sess, _ = _session(tmp_path, driver="gemma")
    sess.history = [
        {"role": "user", "content": "Inspect auth_tokens.py expiry logic"},
        {"role": "assistant", "content": "Found off-by-one check in auth_tokens.py"},
        {"role": "user", "content": "Fix payment retry backoff"},
        {"role": "assistant", "content": "Updated retry.py"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Ack 3"},
        {"role": "user", "content": "Turn 4"},
        {"role": "assistant", "content": "Ack 4"},
    ]
    await sess.handle_slash("compact", [], "")
    # Summary goes in a user message plus an assistant ack, never a mid-history system
    # message (local Gemma chat templates reject one after index 0).
    assert len(sess.history) == 6
    assert [m["role"] for m in sess.history[:2]] == ["user", "assistant"]
    assert sess.history[0]["content"].startswith("<conversation_summary>")
    assert "auth_tokens.py" in sess.history[0]["content"]
    assert "payment retry" in sess.history[0]["content"]
    assert all(m["role"] != "system" for m in sess.history)

    # 2. Local LLM ready -> calls local endpoint and uses returned summary + records usage
    (tmp_path / "llm").mkdir()
    sess2, _ = _session(tmp_path / "llm", driver="gemma")
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    sess2.bootstrap_result = BootstrapResult(ready=True, provider="lm_studio", candidate=cand)
    sess2.history = [
        {"role": "user", "content": "Refactor billing module"},
        {"role": "assistant", "content": "Split invoice.py"},
        {"role": "user", "content": "Recent question"},
        {"role": "assistant", "content": "Recent answer"},
        {"role": "user", "content": "Latest"},
        {"role": "assistant", "content": "Done"},
    ]

    class _Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [{"message": {"content": "- Refactored billing in invoice.py"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            }

    class _Client:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def post(self, _url: str, json: dict[str, Any]):
            assert "Refactor billing module" in json["messages"][1]["content"]
            return _Resp()

    monkeypatch.setattr("atlas.tui.app.httpx.AsyncClient", _Client)
    await sess2.handle_slash("compact", [], "")
    assert "Refactored billing in invoice.py" in sess2.history[0]["content"]
    assert any(
        c.get("role") == "chat_compact" and c.get("total_tokens") == 62
        for c in sess2.session_calls
    )


async def test_chat_supervisors_config_controls_which_supervisors_run(tmp_path):
    claude_only = FakeClaude()
    agy_unused = FakeAgy()
    g1 = await consult_supervisors_parallel(
        question="why?",
        workspace=tmp_path,
        supervisors=["sonnet"],
        claude_adapter=claude_only,
        agy_adapter=agy_unused,
    )
    assert g1 is not None
    assert len(claude_only.structured) == 1
    assert len(agy_unused.calls) == 0

    claude_unused = FakeClaude()
    agy_only = FakeAgy()
    g2 = await consult_supervisors_parallel(
        question="why?",
        workspace=tmp_path,
        supervisors=["neon-medium"],
        claude_adapter=claude_unused,
        agy_adapter=agy_only,
    )
    assert g2 is not None
    assert len(claude_unused.structured) == 0
    assert [c.get("model") for c in agy_only.calls] == ["gemini-4-neon-medium"]

    claude_both = FakeClaude()
    agy_both = FakeAgy()
    g3 = await consult_supervisors_parallel(
        question="why?",
        workspace=tmp_path,
        supervisors=["sonnet", "neon-medium"],
        claude_adapter=claude_both,
        agy_adapter=agy_both,
    )
    assert g3 is not None
    assert len(claude_both.structured) == 1
    assert [c.get("model") for c in agy_both.calls] == [
        "gemini-4-neon-medium",
        "gemini-4-neon-medium",
    ]
    assert agy_both.calls[1].get("role") == "chat_consolidator"


async def test_handoff_prompt_includes_supervisor_guidance_and_prior_attempts(
    monkeypatch, tmp_path
):
    cand = LocalModelCandidate(
        provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://localhost:1234/v1"
    )
    router = _router(tmp_path)
    drv = LocalGemmaDriver(
        candidate=cand,
        router=router,
        escalation=EscalationConfig(
            tool_error_streak=3,
            repeat_failure=2,
            idle_seconds=5,
            request_timeout_seconds=10,
        ),
        claude_adapter=FakeClaude(),  # type: ignore[arg-type]
        agy_adapter=FakeAgy(),  # type: ignore[arg-type]
        gemma_reviews="auto",
    )
    toolkit = WorkspaceToolkit(tmp_path, permission_mode="auto-edit")
    toolkit.files_touched.append("broken.py")
    toolkit.last_error = "Error: syntax error in broken.py"

    # Both Gemma passes return empty output -> triggers supervision, then enriched handoff.
    async def empty_loop(**_kw: Any):
        return "", []

    seen_prompts: list[str] = []

    async def fake_handoff(**kwargs: Any) -> handoff_module.HandoffResult:
        seen_prompts.append(str(kwargs["prompt_text"]))
        return handoff_module.HandoffResult(
            applied=True,
            harness="claude_code",
            model="sonnet",
            diff_text="",
            summary="Fixed broken.py",
        )

    monkeypatch.setattr("atlas.tui.drivers.run_openai_tool_loop", empty_loop)
    monkeypatch.setattr("atlas.tui.drivers.run_scratch_handoff", fake_handoff)

    res = await drv.run_turn(
        user_text="Fix the parser bug",
        history=[],
        toolkit=toolkit,
        notify=lambda _m: None,
    )
    assert "Fixed broken.py" in res.text
    assert len(seen_prompts) == 1
    prompt = seen_prompts[0]
    assert "Fix the parser bug" in prompt
    assert "broken.py" in prompt
    assert "SUPERVISOR GUIDANCE" in prompt
    assert MERGED.diagnosis in prompt
