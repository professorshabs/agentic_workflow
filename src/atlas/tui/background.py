"""Background `!command` task manager and user-only status line runner."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from atlas.engine.escape_filter import strip_pty_queries
from atlas.verify import credential_free_env

MAX_FINISHED_JOBS = 20


def _own_process_group(process: asyncio.subprocess.Process) -> int | None:
    """Return `process`'s PGID when it leads its own group distinct from ours."""
    if process.returncode is not None:
        return None
    try:
        pgid = os.getpgid(process.pid)
        if pgid == process.pid and pgid > 0 and pgid != os.getpgrp():
            return pgid
    except (ProcessLookupError, PermissionError, OSError):
        return None
    return None


def _pgrp_alive(pgid: int) -> bool:
    """Return True if any process in `pgid` is still alive (never probes our own group)."""
    if pgid <= 0 or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, OSError):
        return False


def signal_process_group(
    process: asyncio.subprocess.Process, sig: int, *, pgid: int | None = None
) -> None:
    """Send `sig` to the job's whole process group (its shell and everything it started).

    `!commands` start in their own process group (`process_group=0`), so killing the group
    also stops the dev server or watcher a shell script launched. When `pgid` is supplied,
    signals the group even after the leader has exited (POSIX keeps a PGID reserved while any
    member survives). Falls back to the single process when the group is gone or not ours.
    """
    if pgid is not None and pgid > 0 and pgid != os.getpgrp():
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, sig)
        return
    if process.returncode is not None:
        return
    try:
        if os.getpgid(process.pid) == process.pid and process.pid != os.getpgrp():
            os.killpg(process.pid, sig)
            return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    with contextlib.suppress(ProcessLookupError):
        process.send_signal(sig)


_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def _sanitize_line(text: str, mask_fn: Callable[[str], str] | None = None) -> str:
    cleaned = strip_pty_queries(text)
    if mask_fn is not None:
        cleaned = mask_fn(cleaned)
    return cleaned


@dataclass
class BackgroundJob:
    """Tracked detached `!command` subprocess with bounded masked output."""

    job_id: int
    command: str
    process: asyncio.subprocess.Process
    max_lines: int = 512
    max_chars: int = 65_536
    status: str = "running"  # "running" | "exited" | "killed"
    exit_code: int | None = None
    output_lines: deque[str] = field(default_factory=lambda: deque(maxlen=512))
    # Runs once when the job ends (e.g. removes a sandbox temp folder).
    cleanup: Callable[[], None] | None = None
    pgid: int | None = None
    _task: asyncio.Task[None] | None = None
    _done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        if self.output_lines.maxlen != self.max_lines:
            self.output_lines = deque(self.output_lines, maxlen=self.max_lines)

    def append_chunk(self, text: str, mask_fn: Callable[[str], str] | None = None) -> None:
        sanitized = _sanitize_line(text, mask_fn)
        for line in sanitized.splitlines():
            self.output_lines.append(line[:2000])
        while (
            sum(len(x) + 1 for x in self.output_lines) > self.max_chars
            and len(self.output_lines) > 1
        ):
            self.output_lines.popleft()

    async def wait(self) -> int | None:
        await self._done_event.wait()
        return self.exit_code


class BackgroundTaskManager:
    """Manage backgrounded shell processes cleanly across turns and session shutdown."""

    def __init__(self, *, max_lines: int = 512, max_chars: int = 65_536) -> None:
        self.max_lines = max_lines
        self.max_chars = max_chars
        self._next_id = 1
        self._jobs: dict[int, BackgroundJob] = {}

    def adopt(
        self,
        process: asyncio.subprocess.Process,
        command: str,
        *,
        initial_bytes: bytes = b"",
        mask_fn: Callable[[str], str] | None = None,
        on_complete: Callable[[BackgroundJob], None] | None = None,
        cleanup: Callable[[], None] | None = None,
    ) -> BackgroundJob:
        """Take ownership of a running subprocess and stream its output asynchronously."""
        self._prune_finished()
        jid = self._next_id
        self._next_id += 1
        safe_cmd = mask_fn(command) if mask_fn is not None else command
        job = BackgroundJob(
            job_id=jid,
            command=safe_cmd,
            process=process,
            max_lines=self.max_lines,
            max_chars=self.max_chars,
            cleanup=cleanup,
            pgid=_own_process_group(process),
        )
        if initial_bytes:
            job.append_chunk(initial_bytes.decode("utf-8", errors="replace"), mask_fn)
        self._jobs[jid] = job
        job._task = asyncio.create_task(
            self._watch_job(job, mask_fn=mask_fn, on_complete=on_complete)
        )
        return job

    async def _watch_job(
        self,
        job: BackgroundJob,
        *,
        mask_fn: Callable[[str], str] | None,
        on_complete: Callable[[BackgroundJob], None] | None,
    ) -> None:
        try:
            if job.process.stdout is not None:
                pending = ""
                while True:
                    chunk = await job.process.stdout.read(4096)
                    if not chunk:
                        break
                    pending += chunk.decode("utf-8", errors="replace")
                    if "\n" in pending:
                        head, pending = pending.rsplit("\n", 1)
                        job.append_chunk(head + "\n", mask_fn)
                if pending:
                    job.append_chunk(pending, mask_fn)
            rc = await job.process.wait()
            job.exit_code = rc
            if job.status == "running":
                job.status = "exited"
            if on_complete is not None and job.status == "exited":
                with contextlib.suppress(Exception):
                    on_complete(job)
        except asyncio.CancelledError:
            raise
        finally:
            self._run_cleanup(job)
            job._done_event.set()

    @staticmethod
    def _run_cleanup(job: BackgroundJob) -> None:
        cleanup, job.cleanup = job.cleanup, None
        if cleanup is not None:
            with contextlib.suppress(Exception):
                cleanup()

    def _prune_finished(self) -> None:
        """Forget the oldest finished jobs beyond `MAX_FINISHED_JOBS` (running ones stay)."""
        finished = [k for k in sorted(self._jobs) if self._jobs[k].status != "running"]
        for key in finished[: max(0, len(finished) - MAX_FINISHED_JOBS)]:
            del self._jobs[key]

    def running_count(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status == "running")

    def list_jobs(self) -> list[BackgroundJob]:
        return [self._jobs[k] for k in sorted(self._jobs)]

    def get(self, job_id: int) -> BackgroundJob | None:
        return self._jobs.get(job_id)

    async def _reap_surviving_group(self, pgid: int, *, grace_seconds: float) -> None:
        """Wait briefly for `pgid` to exit after SIGTERM; escalate to SIGKILL if any survive."""
        deadline = time.monotonic() + grace_seconds
        while _pgrp_alive(pgid) and time.monotonic() < deadline:
            await asyncio.sleep(0.025)
        if _pgrp_alive(pgid):
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pgid, signal.SIGKILL)
            kill_deadline = time.monotonic() + 0.2
            while _pgrp_alive(pgid) and time.monotonic() < kill_deadline:
                await asyncio.sleep(0.025)

    async def kill(self, job_id: int, *, timeout: float = 2.0) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        pgid = job.pgid if job.pgid is not None else _own_process_group(job.process)
        if job.status != "running" or job.process.returncode is not None:
            if pgid is not None and _pgrp_alive(pgid):
                signal_process_group(job.process, signal.SIGTERM, pgid=pgid)
                await self._reap_surviving_group(
                    pgid, grace_seconds=min(max(timeout * 0.25, 0.2), 0.5)
                )
            job.status = "killed" if job.status == "running" else job.status
            return True
        job.status = "killed"
        signal_process_group(job.process, signal.SIGTERM, pgid=pgid)
        try:
            await asyncio.wait_for(job.process.wait(), timeout=timeout)
        except TimeoutError:
            signal_process_group(job.process, signal.SIGKILL, pgid=pgid)
            with contextlib.suppress(Exception):
                await job.process.wait()
        if pgid is not None and _pgrp_alive(pgid):
            await self._reap_surviving_group(
                pgid, grace_seconds=min(max(timeout * 0.25, 0.2), 0.5)
            )
        job.exit_code = job.process.returncode
        if job._task is not None:
            job._task.cancel()
            with contextlib.suppress(BaseException):
                await job._task
        self._run_cleanup(job)
        job._done_event.set()
        return True

    async def shutdown_all(self, *, timeout: float = 1.5) -> None:
        for job in list(self._jobs.values()):
            if job.status == "running":
                await self.kill(job.job_id, timeout=timeout)

    def kill_all_now(self) -> None:
        """SIGTERM every running job's process group without awaiting (signal handlers)."""
        for job in self._jobs.values():
            if job.status == "running":
                job.status = "killed"
                signal_process_group(job.process, signal.SIGTERM, pgid=job.pgid)


def load_user_status_line_command(home: Path | None = None) -> str | None:
    """Load optional `status_line_command` strictly from env or `~/.atlas/config.yaml`.

    Never loads from workspace/repo configs so untrusted repositories cannot trigger execution.
    """
    env_cmd = os.environ.get("ATLAS_STATUS_LINE_CMD", "").strip()
    if env_cmd:
        return env_cmd
    user_cfg = (home or Path.home()).expanduser() / ".atlas" / "config.yaml"
    if not user_cfg.is_file():
        return None
    try:
        raw = yaml.safe_load(user_cfg.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    chat = raw.get("chat")
    if not isinstance(chat, dict):
        return None
    cmd = chat.get("status_line_command")
    if isinstance(cmd, str) and cmd.strip():
        return cmd.strip()
    return None


async def run_status_line_command(
    cmd: str, payload: dict[str, Any], *, timeout: float = 0.5
) -> str | None:
    """Run user-configured status line command with JSON on stdin and return one safe line."""
    try:
        proc = await asyncio.create_subprocess_shell(
            cmd,
            env=credential_free_env(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except Exception:
        return None
    try:
        stdin_bytes = json.dumps(payload).encode("utf-8")
        out_bytes, _ = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=timeout)
    except (TimeoutError, asyncio.CancelledError, Exception):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        return None
    if proc.returncode != 0:
        return None
    raw = strip_pty_queries(_ANSI_CSI_RE.sub("", out_bytes.decode("utf-8", errors="replace")))
    first = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    return first[:240] if first else None
