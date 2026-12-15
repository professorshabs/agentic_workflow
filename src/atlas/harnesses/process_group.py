"""Shared process-group lifecycle, PID orphan reaping, and binary version cache."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None  # type: ignore[assignment]

_REGISTRY_LOCK = threading.Lock()
_VERSION_CACHE: dict[tuple[str, int, int], str | None] = {}
_OWNER_START_TIME: str | None = None


def default_pid_registry_path() -> Path:
    """Return the global harness PID registry file path (or `ATLAS_PID_REGISTRY`)."""
    env_reg = os.environ.get("ATLAS_PID_REGISTRY", "").strip()
    if env_reg:
        return Path(env_reg).expanduser()
    return Path.home() / ".atlas" / "harness-pids.jsonl"


def process_start_time(pid: int) -> str | None:
    """Return the OS process start-time string for `pid`, or None if gone."""
    try:
        proc = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip()
    return text or None


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_registry_locked(registry_path: Path) -> list[dict[str, Any]]:
    if not registry_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for raw in registry_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("pid"), int):
            entries.append(obj)
    return entries


def _self_start_time() -> str:
    global _OWNER_START_TIME
    if _OWNER_START_TIME is None:
        _OWNER_START_TIME = process_start_time(os.getpid()) or ""
    return _OWNER_START_TIME


def _safe_pgid(pid: int) -> int:
    try:
        return os.getpgid(pid)
    except OSError:
        return pid


@contextlib.contextmanager
def _registry_file_lock(registry_path: Path) -> Iterator[None]:
    """Serialize registry updates across threads and concurrent Atlas processes."""
    with _REGISTRY_LOCK:
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = registry_path.with_name(f".{registry_path.name}.lock")
        if _fcntl is None:
            yield
            return
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            os.close(fd)


def _write_registry_locked(registry_path: Path, entries: list[dict[str, Any]]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = registry_path.with_name(
        f".{registry_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    body = "".join(json.dumps(e) + "\n" for e in entries)
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(registry_path)


def record_pid(
    registry_path: Path,
    pid: int,
    argv0: str,
    *,
    pgid: int | None = None,
    owner_pid: int | None = None,
    owner_start_time: str | None = None,
) -> None:
    """Record a spawned process group leader and its owning Atlas session."""
    resolved_pgid = pgid if pgid is not None else _safe_pgid(pid)
    entry = {
        "pid": pid,
        "pgid": resolved_pgid,
        "start_time": process_start_time(pid) or "",
        "argv0": argv0,
        "owner_pid": os.getpid() if owner_pid is None else owner_pid,
        "owner_start_time": _self_start_time() if owner_start_time is None else owner_start_time,
    }
    with _registry_file_lock(registry_path):
        entries = [e for e in _read_registry_locked(registry_path) if e.get("pid") != pid]
        entries.append(entry)
        _write_registry_locked(registry_path, entries)


def forget_pid(registry_path: Path, pid: int) -> None:
    """Remove `pid` from `registry_path` once the process group has terminated."""
    with _registry_file_lock(registry_path):
        if not registry_path.is_file():
            return
        entries = [e for e in _read_registry_locked(registry_path) if e.get("pid") != pid]
        _write_registry_locked(registry_path, entries)


def reap_stale_pids(registry_path: Path | None = None) -> int:
    """Terminate live orphaned process groups left behind by crashed Atlas sessions.

    Preserves children whose owning Atlas session is still alive, and verifies both owner
    death/PID reuse and child `start_time` before signalling so sibling sessions and
    recycled OS PIDs are never touched.
    """
    path = registry_path or default_pid_registry_path()
    my_pid = os.getpid()
    my_pgid = os.getpgrp()
    with _registry_file_lock(path):
        entries = _read_registry_locked(path)
        if not entries:
            return 0
        kept: list[dict[str, Any]] = []
        reaped = 0
        for entry in entries:
            pid = int(entry["pid"])
            pgid = int(entry.get("pgid") or pid)
            recorded_start = str(entry.get("start_time") or "")
            if not _pid_is_alive(pid):
                continue

            owner_pid = entry.get("owner_pid")
            owner_start = str(entry.get("owner_start_time") or "")
            if not isinstance(owner_pid, int) or isinstance(owner_pid, bool):
                # Legacy entry without owner identity: never kill blindly.
                kept.append(entry)
                continue
            if owner_pid == my_pid:
                kept.append(entry)
                continue
            if _pid_is_alive(owner_pid):
                live_owner_start = process_start_time(owner_pid)
                if not owner_start or live_owner_start == owner_start:
                    # Sibling Atlas session is still alive: preserve its child process.
                    kept.append(entry)
                    continue

            live_start = process_start_time(pid)
            if not recorded_start or live_start != recorded_start:
                # Child PID was recycled (or lacked a verifiable start time): never kill it.
                continue

            if pgid != my_pgid and pgid > 0:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pgid, signal.SIGTERM)
            else:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 0.3
            while time.monotonic() < deadline and _pid_is_alive(pid):
                time.sleep(0.03)
            if _pid_is_alive(pid):
                if pgid != my_pgid and pgid > 0:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(pgid, signal.SIGKILL)
                else:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.kill(pid, signal.SIGKILL)
            reaped += 1
        _write_registry_locked(path, kept)
        return reaped


async def spawn_in_group(
    *args: str,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    stdin: Any = asyncio.subprocess.DEVNULL,
    stdout: Any = asyncio.subprocess.PIPE,
    stderr: Any = asyncio.subprocess.PIPE,
    limit: int | None = None,
    registry_path: Path | None = None,
) -> asyncio.subprocess.Process:
    """Launch a subprocess in its own POSIX session/process group and optionally record its PID."""
    kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd is not None else None,
        "env": dict(env) if env is not None else None,
        "stdin": stdin,
        "stdout": stdout,
        "stderr": stderr,
        "start_new_session": True,
    }
    if limit is not None:
        kwargs["limit"] = limit
    proc = await asyncio.create_subprocess_exec(*args, **kwargs)
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int):
        # With start_new_session=True the child leads its own process group (`pgid == pid`).
        launch_pgid = _safe_pgid(pid)
        proc._atlas_pgid = launch_pgid  # type: ignore[attr-defined]
        if registry_path is not None:
            with contextlib.suppress(OSError):
                await asyncio.to_thread(
                    record_pid,
                    registry_path,
                    pid,
                    Path(args[0]).name if args else "",
                    pgid=launch_pgid,
                )
    return proc


def _signal_group(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    if proc.returncode is not None:
        return
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            proc.kill()
        return
    recorded = getattr(proc, "_atlas_pgid", None)
    pgid = recorded if isinstance(recorded, int) else _safe_pgid(pid)
    if pgid == os.getpgrp():
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, sig)
        return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, sig)


async def stop_group(
    proc: asyncio.subprocess.Process,
    *,
    interrupt_grace: float = 5.0,
    term_grace: float = 2.0,
    prefer_sigint: bool = True,
    registry_path: Path | None = None,
) -> None:
    """Stop `proc`'s entire process group via SIGINT -> SIGTERM -> SIGKILL escalation."""
    try:
        if proc.returncode is None and prefer_sigint:
            _signal_group(proc, signal.SIGINT)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=interrupt_grace)
        if proc.returncode is None:
            _signal_group(proc, signal.SIGTERM)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=term_grace)
        if proc.returncode is None:
            _signal_group(proc, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError, OSError):
                await proc.wait()
    finally:
        pid = getattr(proc, "pid", None)
        if registry_path is not None and isinstance(pid, int):
            with contextlib.suppress(OSError):
                await asyncio.to_thread(forget_pid, registry_path, pid)


async def cached_binary_version(
    binary: str,
    probe: Callable[[], Awaitable[str | None]],
) -> str | None:
    """Cache `--version` output keyed by `(realpath, mtime_ns, size)`."""
    try:
        real = os.path.realpath(binary)
        st = os.stat(real)
        key = (real, st.st_mtime_ns, st.st_size)
    except OSError:
        return await probe()
    if key in _VERSION_CACHE:
        return _VERSION_CACHE[key]
    version = await probe()
    if version is not None:
        _VERSION_CACHE[key] = version
    return version


def resolve_cli_binary(
    name: str,
    *,
    extra_dirs: Sequence[Path] = (),
    which_fn: Callable[[str], str | None] = shutil.which,
) -> str | None:
    """Resolve `name` on `PATH` first, then standard local/Homebrew binary locations (P1.1)."""
    found = which_fn(name)
    if found:
        return found
    if os.environ.get("ATLAS_DISABLE_BINARY_FALLBACK") == "1":
        return None
    candidates = [
        *extra_dirs,
        Path.home() / ".local" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ]
    for directory in candidates:
        cand = Path(directory).expanduser() / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def clear_version_cache() -> None:
    """Clear the cached binary version table (useful in tests)."""
    _VERSION_CACHE.clear()


class IdleTimeoutError(TimeoutError):
    """The process wrote nothing for `idle_timeout_seconds` (`run_streaming_lines`)."""


async def run_streaming_lines(
    args: list[str],
    *,
    env: Mapping[str, str],
    cwd: Path | None = None,
    timeout_seconds: float = 300.0,
    input_text: str | None = None,
    paused_seconds: Callable[[], float] | None = None,
    on_stdout_line: Callable[[str], None] | None = None,
    registry_path: Path | None = None,
    idle_timeout_seconds: float | None = None,
) -> tuple[int, str, str]:
    """Run a process-group subprocess and stream `stdout` lines incrementally.

    Stops it (raising `TimeoutError`) after `timeout_seconds` in all, or (raising
    `IdleTimeoutError`) after `idle_timeout_seconds` without a line on stdout or stderr
    output. Time in `paused_seconds()` (waiting for the user's approval) counts for neither.
    """
    reg = registry_path if registry_path is not None else default_pid_registry_path()
    proc = await spawn_in_group(
        *args,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.PIPE if input_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=16 * 1024 * 1024,
        registry_path=reg,
    )
    stdout_chunks: list[str] = []
    stdout_raw_chunks: list[bytes] = []
    suppress_callbacks = False
    # (monotonic time, paused seconds) at the last output, for `idle_timeout_seconds`.
    activity = [time.monotonic(), paused_seconds() if paused_seconds is not None else 0.0]

    def _mark_activity() -> None:
        activity[0] = time.monotonic()
        activity[1] = paused_seconds() if paused_seconds is not None else 0.0

    async def _write_stdin() -> None:
        if input_text is None or proc.stdin is None:
            return
        try:
            proc.stdin.write(input_text.encode("utf-8"))
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with contextlib.suppress(Exception):
                proc.stdin.close()

    async def _read_stdout() -> None:
        if proc.stdout is None:
            return
        if on_stdout_line is None:
            while True:
                chunk = await proc.stdout.read(65536)
                if not chunk:
                    break
                _mark_activity()
                if not suppress_callbacks:
                    stdout_raw_chunks.append(chunk)
            return
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            _mark_activity()
            if suppress_callbacks:
                continue
            line = raw.decode("utf-8", errors="replace")
            stdout_chunks.append(line)
            on_stdout_line(line.rstrip("\r\n"))

    async def _read_stderr() -> bytes:
        if proc.stderr is None:
            return b""
        chunks: list[bytes] = []
        while True:
            chunk = await proc.stderr.read(65536)
            if not chunk:
                break
            _mark_activity()
            if not suppress_callbacks:
                chunks.append(chunk)
        return b"".join(chunks)

    async def _collect() -> bytes:
        _, _, stderr_b, _ = await asyncio.gather(
            _write_stdin(), _read_stdout(), _read_stderr(), proc.wait()
        )
        return stderr_b

    task: asyncio.Task[bytes] | None = None
    try:
        task = asyncio.ensure_future(_collect())
        started = time.monotonic()
        if paused_seconds is None and idle_timeout_seconds is None:
            done, _ = await asyncio.wait({task}, timeout=timeout_seconds)
            if not done:
                raise TimeoutError
            stderr_b = task.result()
        else:
            while True:
                now = time.monotonic()
                paused = paused_seconds() if paused_seconds is not None else 0.0
                remaining = timeout_seconds + paused - (now - started)
                if remaining <= 0:
                    raise TimeoutError
                wait = min(remaining, 5.0)
                if idle_timeout_seconds is not None:
                    silent = (now - activity[0]) - (paused - activity[1])
                    idle_left = idle_timeout_seconds - silent
                    if idle_left <= 0:
                        raise IdleTimeoutError
                    wait = min(wait, idle_left)
                done, _ = await asyncio.wait({task}, timeout=max(wait, 0.05))
                if done:
                    stderr_b = task.result()
                    break
    except BaseException as exc:
        # Keep stdout/stderr draining with callbacks suppressed while stop_group sends
        # SIGINT so the child cannot block on a full pipe before exiting.
        suppress_callbacks = True
        interrupt_grace = 5.0 if isinstance(exc, asyncio.CancelledError) else 1.0
        if proc.returncode is None:
            await stop_group(
                proc,
                interrupt_grace=interrupt_grace,
                term_grace=1.0,
                prefer_sigint=True,
                registry_path=reg,
            )
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        raise
    finally:
        pid = getattr(proc, "pid", None)
        if proc.returncode is not None and isinstance(pid, int):
            with contextlib.suppress(OSError):
                await asyncio.to_thread(forget_pid, reg, pid)

    stdout_text = (
        b"".join(stdout_raw_chunks).decode("utf-8", errors="replace")
        if on_stdout_line is None
        else "".join(stdout_chunks)
    )
    return (
        proc.returncode or 0,
        stdout_text,
        stderr_b.decode("utf-8", errors="replace"),
    )


HARNESS_MIN_VERSIONS: dict[str, tuple[int, int, int]] = {
    "claude_code": (2, 1, 248),
    "antigravity": (1, 5, 20),
    "acp:agy": (1, 5, 15),
}

_SEMVER_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def parse_semver_tuple(raw: str | None) -> tuple[int, int, int] | None:
    """Extract the first `MAJOR.MINOR.PATCH` version triple from CLI output."""
    if not raw:
        return None
    m = _SEMVER_RE.search(str(raw))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def check_version_floor(provider: str, version: str | None) -> str | None:
    """Return a non-fatal upgrade warning if `version` is below `HARNESS_MIN_VERSIONS`."""
    floor = HARNESS_MIN_VERSIONS.get(provider)
    if floor is None:
        return None
    parsed = parse_semver_tuple(version)
    if parsed is None or parsed >= floor:
        return None
    floor_str = ".".join(str(x) for x in floor)
    cur_str = ".".join(str(x) for x in parsed)
    return (
        f"{provider} {cur_str} is below recommended minimum {floor_str}; "
        "consider upgrading for full compatibility."
    )


class CLIRunner(Protocol):
    """Port for CLI binary lookup and process execution (real subprocess vs mock test adapter)."""

    def which(self, binary: str) -> str | None: ...

    async def run_streaming(
        self,
        args: list[str],
        *,
        env: dict[str, str],
        cwd: Path | None,
        timeout_seconds: float,
        idle_timeout_seconds: float | None = None,
        input_text: str | None = None,
        paused_seconds: Callable[[], float] | None = None,
        on_stdout_line: Callable[[str], None] | None = None,
    ) -> tuple[int, str, str]: ...


class SubprocessCLIRunner:
    """Production `CLIRunner` adapter backed by `shutil.which` and `run_streaming_lines`."""

    def __init__(self, *, stream_fn: Callable[..., Any] | None = None) -> None:
        self._stream_fn = stream_fn

    def which(self, binary: str) -> str | None:
        return shutil.which(binary)

    async def run_streaming(
        self,
        args: list[str],
        *,
        env: dict[str, str],
        cwd: Path | None,
        timeout_seconds: float,
        idle_timeout_seconds: float | None = None,
        input_text: str | None = None,
        paused_seconds: Callable[[], float] | None = None,
        on_stdout_line: Callable[[str], None] | None = None,
    ) -> tuple[int, str, str]:
        idle_kw: dict[str, Any] = (
            {"idle_timeout_seconds": idle_timeout_seconds}
            if idle_timeout_seconds is not None
            else {}
        )
        fn = self._stream_fn or run_streaming_lines
        return await fn(
            args,
            env=env,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            input_text=input_text,
            paused_seconds=paused_seconds,
            on_stdout_line=on_stdout_line,
            **idle_kw,
        )


class MockCLIRunner:
    """In-memory `CLIRunner` adapter for offline tests without patching private adapter methods."""

    def __init__(
        self,
        *,
        binaries: dict[str, str] | None = None,
        responses: list[tuple[int, str, str] | BaseException] | None = None,
    ) -> None:
        self.binaries: dict[str, str] = dict(binaries or {})
        self._responses: list[tuple[int, str, str] | BaseException] = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def which(self, binary: str) -> str | None:
        return self.binaries.get(binary)

    async def run_streaming(
        self,
        args: list[str],
        *,
        env: dict[str, str],
        cwd: Path | None,
        timeout_seconds: float,
        idle_timeout_seconds: float | None = None,
        input_text: str | None = None,
        paused_seconds: Callable[[], float] | None = None,
        on_stdout_line: Callable[[str], None] | None = None,
    ) -> tuple[int, str, str]:
        self.calls.append(
            {
                "args": list(args),
                "cwd": cwd,
                "timeout_seconds": timeout_seconds,
                "idle_timeout_seconds": idle_timeout_seconds,
                "input_text": input_text,
            }
        )
        if not self._responses:
            return 0, "", ""
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        rc, out, err = nxt
        if on_stdout_line is not None and out:
            for line in out.splitlines():
                on_stdout_line(line)
        return rc, out, err


async def run_streaming_or_raise(
    args: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None,
    timeout_seconds: float,
    cli_name: str,
    idle_timeout_seconds: float | None = None,
    input_text: str | None = None,
    paused_seconds: Callable[[], float] | None = None,
    on_stdout_line: Callable[[str], None] | None = None,
    runner: CLIRunner | None = None,
    total_timeout_seconds: float | None = None,
    stream_fn: Callable[..., Any] | None = None,
    timeout_unit: Literal["s", "min"] = "min",
) -> tuple[int, str, str]:
    """Run a streaming CLI command and translate idle/total timeouts and OSErrors consistently."""
    from .base import HarnessError, HarnessUnavailableError

    effective_total = (
        timeout_seconds if total_timeout_seconds is None else total_timeout_seconds
    )
    effective_runner: CLIRunner = (
        runner if runner is not None else SubprocessCLIRunner(stream_fn=stream_fn)
    )
    # TimeoutError is an OSError: catch timeouts before start failures.
    try:
        return await effective_runner.run_streaming(
            args,
            env=env,
            cwd=cwd,
            timeout_seconds=effective_total,
            idle_timeout_seconds=idle_timeout_seconds,
            input_text=input_text,
            paused_seconds=paused_seconds,
            on_stdout_line=on_stdout_line,
        )
    except IdleTimeoutError:
        raise HarnessError(
            f"{cli_name} produced no output for {(idle_timeout_seconds or 0) / 60:.0f} min, "
            "so Atlas stopped it (chat.turn_idle_minutes)."
        ) from None
    except TimeoutError:
        if timeout_unit == "s":
            raise HarnessError(
                f"{cli_name} timed out after {timeout_seconds:.0f}s."
            ) from None
        raise HarnessError(
            f"{cli_name} timed out after {timeout_seconds / 60:.0f} min "
            "(chat.turn_timeout_minutes)."
        ) from None
    except OSError as exc:
        raise HarnessUnavailableError(f"Could not start {cli_name}: {exc}") from exc


@contextlib.contextmanager
def write_temp_json_settings(
    payload: dict[str, Any],
    *,
    directory: Path | None = None,
    prefix: str = "atlas-agy-",
) -> Iterator[Path]:
    """Write a private `0o600` JSON settings file and always remove it on context exit."""
    import tempfile

    parent = directory.resolve() if directory is not None else Path(tempfile.gettempdir())
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, raw_path = tempfile.mkstemp(prefix=prefix, suffix=".json", dir=str(parent))
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.chmod(path, 0o600)
            json.dump(payload, fh)
        yield path
    finally:
        with contextlib.suppress(OSError):
            path.unlink()
