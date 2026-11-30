"""Run `runner.run_build` from chat: worker-thread build, inline progress, cancellable.

The pipeline runs in a worker thread with its own event loop. Everything that talks to the
user (progress lines, clarifying questions, the cancel question) stays on the chat's event
loop, so Esc / Ctrl+C reach it while a build is running. Earlier this whole function ran inside
`asyncio.to_thread`, where Ctrl+C is never delivered: the build could not be cancelled and the
chat crashed when it finished.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from atlas.events import RunEventBus, attach, detach
from atlas.pipeline.build import default_app_dir
from atlas.pipeline.clarify import ClarificationCancelledError
from atlas.runner import run_build

from .renderer import TUIRenderer

AskFn = Callable[[str], Awaitable[str]]
ConfirmFn = Callable[[], Awaitable[bool]]

_POLL_SECONDS = 0.15


async def run_build_from_chat(
    *,
    spec_path: Path,
    config_path: Path,
    workspace: Path,
    renderer: TUIRenderer,
    ask_fn: AskFn,
    confirm_cancel_fn: ConfirmFn,
    interrupt_event: asyncio.Event | None = None,
    skip_research: bool = False,
    clean: bool = False,
    local_model: str | None = None,
    stop_wait_seconds: float = 60.0,
) -> tuple[Path | None, Path, str]:
    """Run the Atlas build for `spec_path`; returns `(run_dir, app_dir, status)`.

    `ask_fn` answers the pipeline's clarifying questions; raising KeyboardInterrupt or EOFError
    there means the user pressed Ctrl+C / Ctrl+D. `interrupt_event` is set by Esc / Ctrl+C while
    the build runs. Either way `confirm_cancel_fn` decides whether to cancel.
    """
    runs_out = workspace / "runs"
    app_dir = default_app_dir(spec_path, workspace / "app")
    interrupts = interrupt_event or asyncio.Event()
    bus = RunEventBus(persist=True)
    attach(bus)

    q_req: queue.Queue[str | None] = queue.Queue()
    q_ans: queue.Queue[tuple[bool, str]] = queue.Queue()
    cancel_requested = threading.Event()
    result_box: dict[str, Any] = {}
    worker_loop_holder: dict[str, asyncio.AbstractEventLoop] = {}
    worker_task_holder: dict[str, asyncio.Task[Path]] = {}

    def worker_ask_fn(prompt_msg: str) -> str:
        """Called by the pipeline (worker thread); blocks until the chat answers."""
        if cancel_requested.is_set():
            raise ClarificationCancelledError("Build cancelled by user")
        q_req.put(prompt_msg)
        cancelled, answer = q_ans.get()
        if cancelled:
            raise ClarificationCancelledError("Build cancelled by user")
        return answer

    def _worker() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        worker_loop_holder["loop"] = loop

        async def _go() -> Path:
            task = asyncio.create_task(
                run_build(
                    spec_path,
                    runs_out,
                    app_dir,
                    config_path=config_path,
                    skip_research=skip_research,
                    clean_app_dir=clean,
                    local_model=local_model,
                    interactive_clarify=True,
                    ask_fn=worker_ask_fn,
                )
            )
            worker_task_holder["task"] = task
            if cancel_requested.is_set():
                task.cancel()
            return await task

        try:
            result_box["run_dir"] = loop.run_until_complete(_go())
        except (ClarificationCancelledError, asyncio.CancelledError):
            result_box["cancelled"] = True
        except Exception as exc:
            result_box["error"] = exc
        finally:
            with contextlib.suppress(Exception):
                loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()
            q_req.put(None)

    def request_cancel() -> None:
        if cancel_requested.is_set():
            return
        cancel_requested.set()
        # Unblock a pending clarifying question, then cancel the pipeline task.
        q_ans.put((True, ""))
        loop = worker_loop_holder.get("loop")
        task = worker_task_holder.get("task")
        if loop is not None and task is not None:
            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(task.cancel)

    thread = threading.Thread(target=_worker, name="atlas-chat-build", daemon=True)
    thread.start()

    last_seq = 0
    run_dir_hint: Path | None = None
    cancel_started: float | None = None

    def _drain_events() -> None:
        nonlocal last_seq, run_dir_hint
        for ev in bus.events_after(last_seq, timeout=0.0):
            last_seq = max(last_seq, int(ev.get("seq") or last_seq))
            if ev.get("kind") == "run" and isinstance(ev.get("data"), dict):
                out_dir = ev["data"].get("out_dir")
                if out_dir:
                    run_dir_hint = Path(str(out_dir))
            renderer.render_build_event(ev)

    async def _ask_to_cancel() -> None:
        nonlocal cancel_started
        if cancel_requested.is_set():
            return
        if await confirm_cancel_fn():
            request_cancel()
            cancel_started = time.monotonic()
            renderer.render_notice("Stopping the build...", style="yellow")

    try:
        while True:
            # Clarifying questions from the pipeline.
            while True:
                try:
                    prompt_msg = q_req.get_nowait()
                except queue.Empty:
                    break
                if prompt_msg is None:  # worker finished
                    continue
                if cancel_requested.is_set():
                    q_ans.put((True, ""))
                    continue
                try:
                    answer = await ask_fn(prompt_msg)
                except (KeyboardInterrupt, EOFError, ClarificationCancelledError):
                    await _ask_to_cancel()
                    if not cancel_requested.is_set():
                        q_ans.put((False, ""))  # kept going: treat as "no answer"
                else:
                    q_ans.put((False, answer))

            _drain_events()
            if not thread.is_alive() and q_req.empty():
                break

            if interrupts.is_set():
                interrupts.clear()
                await _ask_to_cancel()

            if cancel_started is not None and time.monotonic() - cancel_started > stop_wait_seconds:
                renderer.render_notice(
                    "The build is still stopping in the background; its run folder will say "
                    "'cancelled' when it has.",
                    style="yellow",
                )
                break

            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(interrupts.wait(), timeout=_POLL_SECONDS)
    except asyncio.CancelledError:
        # The chat itself is shutting down: stop the build rather than orphan it.
        request_cancel()
        raise
    finally:
        _drain_events()
        bus.close()
        detach(bus)

    run_dir: Path | None = result_box.get("run_dir") or run_dir_hint
    if result_box.get("cancelled") or cancel_requested.is_set():
        return run_dir, app_dir, "cancelled"
    if "error" in result_box:
        raise result_box["error"]
    status = "unknown"
    if run_dir is not None and (run_dir / "manifest.json").is_file():
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            status = str(manifest.get("status") or "unknown")
        except Exception:
            pass
    return run_dir, app_dir, status
