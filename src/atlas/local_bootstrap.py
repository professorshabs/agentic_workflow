"""Exclusive local-brain bootstrapper (LM Studio first, Ollama fallback, never both)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from atlas.local_models import (
    DEFAULT_LM_STUDIO_URL,
    DEFAULT_OLLAMA_URL,
    LocalModelCandidate,
    _check_suitability,
    _matches_model,
    _strip_v1_root,
    local_resolution_kwargs,
    local_runtime_context,
    probe_lm_studio,
    probe_ollama,
    run_tool_smoke_check,
    system_memory_bytes,
)
from atlas.schemas import StrictModel

RunCmdFn = Callable[..., Awaitable[tuple[int, str, str]]]
SpawnFn = Callable[..., int | None]
ProbeFn = Callable[[str, float], Awaitable[tuple[list[LocalModelCandidate], str | None]]]
OllamaPsFn = Callable[[str, float], Awaitable[list[str]]]
SmokeCheckFn = Callable[[LocalModelCandidate], Awaitable[tuple[bool, str]]]
ConfirmFn = Callable[[str], Awaitable[bool]]
RuntimeContextFn = Callable[[LocalModelCandidate], Awaitable[int | None]]
SleepFn = Callable[[float], Awaitable[None]]
BinaryLookupFn = Callable[[], str | None]


def atlas_home() -> Path:
    """Return `~/.atlas` (or `$ATLAS_HOME` override) without touching the active project repo."""
    override = os.environ.get("ATLAS_HOME", "").strip()
    return Path(override).expanduser() if override else Path.home() / ".atlas"


def runtime_state_path() -> Path:
    return atlas_home() / "runtime.json"


def logs_dir() -> Path:
    return atlas_home() / "logs"


class RuntimeState(StrictModel):
    """Ownership record for a local inference server/model started or loaded by Atlas."""

    provider: Literal["lm_studio", "ollama"]
    pid: int | None = None
    started_by_atlas: bool = False
    model_loaded_by_atlas: str | None = None
    base_url: str
    context_length: int | None = None
    log_path: str | None = None
    started_at: str


class BootstrapResult(StrictModel):
    """Outcome of ensuring one local brain backend is warm and ready."""

    ready: bool
    provider: Literal["lm_studio", "ollama"] | None = None
    candidate: LocalModelCandidate | None = None
    started_by_atlas: bool = False
    warnings: list[str] = []
    reason: str = ""
    log_path: str | None = None
    can_fallback: bool = True


def _ensure_secure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _ensure_secure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
        with contextlib.suppress(OSError):
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def load_runtime_state(path: Path | None = None) -> RuntimeState | None:
    target = path or runtime_state_path()
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return RuntimeState.model_validate(data)
    except Exception:
        return None


def save_runtime_state(state: RuntimeState, path: Path | None = None) -> None:
    _atomic_write_json(path or runtime_state_path(), state.model_dump(mode="json"))


def clear_runtime_state(path: Path | None = None) -> None:
    target = path or runtime_state_path()
    with contextlib.suppress(OSError):
        target.unlink()


def find_lms_binary() -> str | None:
    """Locate LM Studio CLI (`lms`) on PATH or at `~/.lmstudio/bin/lms`."""
    on_path = shutil.which("lms")
    if on_path:
        return on_path
    home_bin = Path.home() / ".lmstudio" / "bin" / "lms"
    if home_bin.is_file() and os.access(home_bin, os.X_OK):
        return str(home_bin)
    return None


def find_ollama_binary() -> str | None:
    """Locate Ollama CLI binary on PATH or common macOS Homebrew locations."""
    on_path = shutil.which("ollama")
    if on_path:
        return on_path
    for candidate in (Path("/opt/homebrew/bin/ollama"), Path("/usr/local/bin/ollama")):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _lm_studio_app_path() -> Path | None:
    if sys.platform != "darwin":
        return None
    app = Path("/Applications/LM Studio.app")
    return app if app.exists() else None


async def _default_run_cmd(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 60.0,
    log_path: Path | None = None,
) -> tuple[int, str, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        return 127, "", str(exc)
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        return 124, "", f"Command timed out after {timeout:.0f}s: {' '.join(args)}"
    out = out_b.decode("utf-8", errors="replace")
    err = err_b.decode("utf-8", errors="replace")
    if log_path is not None:
        _ensure_secure_dir(log_path.parent)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"$ {' '.join(args)}\n")
            if out:
                fh.write(out + ("\n" if not out.endswith("\n") else ""))
            if err:
                fh.write(err + ("\n" if not err.endswith("\n") else ""))
    return proc.returncode or 0, out, err


def _default_spawn(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
) -> int | None:
    log_file = None
    if log_path is not None:
        _ensure_secure_dir(log_path.parent)
        log_file = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            args,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file or subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log_file is not None else subprocess.DEVNULL,
            start_new_session=True,
        )
        return proc.pid
    finally:
        if log_file is not None:
            log_file.close()


async def _default_ollama_ps(base_url: str, timeout: float = 0.5) -> list[str]:
    """Read-only check for models currently held in Ollama RAM (never starts Ollama)."""
    root = _strip_v1_root(base_url)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{root}/api/ps")
        if resp.status_code != 200:
            return []
        data = resp.json()
        models = data.get("models") if isinstance(data, dict) else None
        return [
            str(m.get("name") or m.get("model"))
            for m in (models or [])
            if isinstance(m, dict) and (m.get("name") or m.get("model"))
        ]
    except Exception:
        return []


def _tail_log(log_path: Path, lines: int = 20) -> str:
    if not log_path.is_file():
        return ""
    try:
        raw = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(raw[-lines:])


def _pick_preferred_installed(
    candidates: list[LocalModelCandidate],
    preferred: list[str],
    *,
    only_preferred: bool,
    max_param_b: float | None,
) -> LocalModelCandidate | None:
    eligible: list[LocalModelCandidate] = []
    for cand in candidates:
        if (
            max_param_b is not None
            and cand.parameter_size_b is not None
            and cand.parameter_size_b > max_param_b
        ):
            continue
        if only_preferred and preferred and not any(_matches_model(cand, p) for p in preferred):
            continue
        eligible.append(cand)
    if not eligible:
        return None
    for pref in preferred:
        for cand in eligible:
            if _matches_model(cand, pref):
                return cand
    return eligible[0]


async def _verify_candidate(
    candidate: LocalModelCandidate,
    *,
    builder_cfg: dict[str, Any],
    min_context_tokens: int,
    require_smoke_check: bool,
    smoke_check_fn: SmokeCheckFn | None,
    runtime_context_fn: RuntimeContextFn | None,
) -> tuple[bool, str]:
    kwargs = local_resolution_kwargs(builder_cfg)
    bad = _check_suitability(
        candidate,
        require_tools=bool(kwargs.get("require_tools", True)),
        min_context_tokens=min_context_tokens,
        max_model_size_gb=kwargs.get("max_model_size_gb"),
        memory_budget_fraction=kwargs.get("memory_budget_fraction"),
        total_memory_bytes=system_memory_bytes(),
        max_parameter_size_b=kwargs.get("max_parameter_size_b"),
    )
    if bad:
        return False, f"{candidate.name}: {bad}"

    if not require_smoke_check:
        return True, f"Selected local {candidate.provider} model '{candidate.name}'."

    smoke_timeout = float(kwargs.get("smoke_timeout_seconds") or 90.0)
    if smoke_check_fn is not None:
        passed, msg = await smoke_check_fn(candidate)
    else:
        passed, msg = await run_tool_smoke_check(candidate, timeout=smoke_timeout)
    if not passed:
        return False, f"{candidate.name} tool smoke check failed: {msg}"

    ctx_fn = runtime_context_fn or local_runtime_context
    runtime_ctx = await ctx_fn(candidate)
    if runtime_ctx is not None:
        candidate.context_length = runtime_ctx
        if runtime_ctx < min_context_tokens:
            return False, (
                f"{candidate.name} loaded with {runtime_ctx}-token context "
                f"(< required {min_context_tokens})."
            )
    candidate.tool_smoke_passed = True
    return True, f"Selected local {candidate.provider} model '{candidate.name}'."


async def _ensure_lm_studio(
    *,
    lm_url: str,
    ollama_url: str,
    builder_cfg: dict[str, Any],
    bootstrap_cfg: dict[str, Any],
    require_smoke_check: bool,
    emit: Callable[[str], None],
    run_cmd_fn: RunCmdFn,
    probe_lm_fn: ProbeFn,
    ollama_ps_fn: OllamaPsFn,
    smoke_check_fn: SmokeCheckFn | None,
    runtime_context_fn: RuntimeContextFn | None,
    sleep_fn: SleepFn,
    find_lms_fn: BinaryLookupFn,
    confirm_unload_fn: ConfirmFn | None = None,
) -> BootstrapResult:
    emit("[Local Brain] Checking LM Studio (primary)...")
    log_path = logs_dir() / "lm_studio.log"
    min_ctx = int(
        bootstrap_cfg.get("lm_studio_context")
        or builder_cfg.get("min_context_tokens")
        or 49152
    )
    ttl_seconds = int(bootstrap_cfg.get("lm_studio_ttl_seconds") or 1800)
    max_param_b = float(builder_cfg.get("max_parameter_size_b") or 14.0)
    preferred = list(builder_cfg.get("preferred") or ["google/gemma-4-12b-qat"])
    only_preferred = bool(builder_cfg.get("only_preferred", True))
    started_by_atlas = False
    model_loaded_by_atlas: str | None = None

    candidates, err = await probe_lm_fn(lm_url, 1.5)
    lms_bin = find_lms_fn()

    async def failed(reason: str, *, can_fallback: bool = True) -> BootstrapResult:
        """Release Atlas-owned LM Studio resources before trying another backend."""
        nonlocal started_by_atlas, model_loaded_by_atlas
        cleanup_errors: list[str] = []
        if lms_bin and started_by_atlas:
            rc, _, detail = await run_cmd_fn(
                [lms_bin, "server", "stop"], timeout=20.0, log_path=log_path
            )
            if rc == 0:
                started_by_atlas = False
                model_loaded_by_atlas = None
            else:
                cleanup_errors.append(
                    f"could not stop Atlas-started LM Studio server: {detail or f'exit={rc}'}"
                )
        elif lms_bin and model_loaded_by_atlas:
            rc, _, detail = await run_cmd_fn(
                [lms_bin, "unload", model_loaded_by_atlas],
                timeout=20.0,
                log_path=log_path,
            )
            if rc == 0:
                model_loaded_by_atlas = None
            else:
                cleanup_errors.append(
                    f"could not unload Atlas-loaded model '{model_loaded_by_atlas}': "
                    f"{detail or f'exit={rc}'}"
                )
        full_reason = reason
        if cleanup_errors:
            full_reason += " Cleanup failed: " + "; ".join(cleanup_errors)
        return BootstrapResult(
            ready=False,
            log_path=str(log_path) if log_path.is_file() else None,
            reason=full_reason,
            can_fallback=can_fallback and not cleanup_errors,
        )

    if err is not None:
        if not lms_bin:
            return BootstrapResult(
                ready=False,
                reason=f"LM Studio unreachable and `lms` binary not found ({err}).",
            )
        emit("  Starting LM Studio server (`lms server start`)...")
        rc, _, cmd_err = await run_cmd_fn(
            [lms_bin, "server", "start"], timeout=15.0, log_path=log_path
        )
        if rc != 0 and _lm_studio_app_path() is not None:
            await run_cmd_fn(
                ["open", "-g", "-j", "-a", "LM Studio"], timeout=10.0, log_path=log_path
            )
            await sleep_fn(1.5)
            rc, _, cmd_err = await run_cmd_fn(
                [lms_bin, "server", "start"], timeout=15.0, log_path=log_path
            )
        if rc != 0:
            tail = _tail_log(log_path)
            return BootstrapResult(
                ready=False,
                log_path=str(log_path),
                reason=f"Could not start LM Studio server: {cmd_err or tail or f'exit={rc}'}",
            )
        started_by_atlas = True
        for _ in range(40):
            candidates, err = await probe_lm_fn(lm_url, 1.5)
            if err is None:
                break
            await sleep_fn(0.5)
        if err is not None:
            return await failed(f"Timed out waiting for LM Studio on {lm_url}: {err}")

    # Guard unified memory: unload any >14B model already resident in LM Studio.
    oversized_loaded = [
        c
        for c in candidates
        if c.loaded and c.parameter_size_b is not None and c.parameter_size_b > max_param_b
    ]
    if oversized_loaded:
        names = ", ".join(c.name for c in oversized_loaded)
        if not lms_bin:
            return BootstrapResult(
                ready=False,
                reason=f"LM Studio holds >{max_param_b:g}B model ({names}) and `lms` CLI missing.",
                can_fallback=False,
            )
        # Never unload a model the user loaded without asking them first.
        approved = confirm_unload_fn is not None and await confirm_unload_fn(
            f"LM Studio has {names} loaded (over {max_param_b:g}B), which leaves no room for "
            "Gemma 4 12B. Unload it?"
        )
        if not approved:
            return await failed(
                f"LM Studio has {names} loaded; Atlas does not unload models it did not load "
                f"without asking. Run `lms unload {oversized_loaded[0].name}` to use the "
                "local model.",
                can_fallback=False,
            )
        emit(f"  Unloading {names} (you approved)...")
        for candidate in oversized_loaded:
            rc, _, unload_err = await run_cmd_fn(
                [lms_bin, "unload", candidate.name], timeout=20.0, log_path=log_path
            )
            if rc != 0:
                return await failed(
                    f"Could not unload oversized LM Studio model '{candidate.name}': "
                    f"{unload_err or f'exit={rc}'}.",
                    can_fallback=False,
                )
        candidates, probe_err = await probe_lm_fn(lm_url, 1.5)
        if probe_err is not None:
            return await failed(f"Could not verify LM Studio after unloading: {probe_err}")
        oversized_names = {candidate.name for candidate in oversized_loaded}
        still_loaded = [
            candidate.name
            for candidate in candidates
            if candidate.loaded and candidate.name in oversized_names
        ]
        if still_loaded:
            return await failed(
                "LM Studio still reports oversized model(s) loaded: "
                + ", ".join(still_loaded),
                can_fallback=False,
            )

    target = _pick_preferred_installed(
        candidates, preferred, only_preferred=only_preferred, max_param_b=max_param_b
    )
    if target is None:
        reason = (
            "No preferred <=14B LM Studio model installed "
            f"(expected one of {', '.join(preferred)})."
        )
        return await failed(
            reason,
            can_fallback=started_by_atlas or not any(candidate.loaded for candidate in candidates),
        )

    other_loaded = [
        candidate for candidate in candidates if candidate.loaded and candidate.name != target.name
    ]
    kept_models_warning: str | None = None
    if other_loaded:
        other_names = ", ".join(candidate.name for candidate in other_loaded)
        unload_others = (
            lms_bin is not None
            and confirm_unload_fn is not None
            and await confirm_unload_fn(
                f"LM Studio also has {other_names} loaded. Unload it to free memory for "
                "Gemma 4 12B? (No keeps it loaded alongside.)"
            )
        )
        if not unload_others:
            kept_models_warning = (
                f"LM Studio also has {other_names} loaded; Atlas left it loaded. "
                "Unload it in LM Studio if memory gets tight."
            )
            other_loaded = []
        else:
            emit(f"  Unloading {other_names} (you approved)...")
    if other_loaded:
        assert lms_bin is not None
        for candidate in other_loaded:
            rc, _, unload_err = await run_cmd_fn(
                [lms_bin, "unload", candidate.name], timeout=20.0, log_path=log_path
            )
            if rc != 0:
                return await failed(
                    f"Could not unload other LM Studio model '{candidate.name}': "
                    f"{unload_err or f'exit={rc}'}",
                    can_fallback=False,
                )
        candidates, probe_err = await probe_lm_fn(lm_url, 1.5)
        if probe_err is not None:
            return await failed(
                f"Could not verify LM Studio after unloading other models: {probe_err}"
            )
        target = _pick_preferred_installed(
            candidates, preferred, only_preferred=only_preferred, max_param_b=max_param_b
        )
        remaining = [
            candidate.name
            for candidate in candidates
            if candidate.loaded and (target is None or candidate.name != target.name)
        ]
        if target is None or remaining:
            detail = f": {', '.join(remaining)}" if remaining else ""
            return await failed(
                f"LM Studio still has another model loaded{detail}.",
                can_fallback=False,
            )

    needs_load = (not target.loaded) or (
        target.context_length is not None and target.context_length < min_ctx
    )
    if needs_load:
        if not lms_bin:
            return await failed(
                f"LM Studio model '{target.name}' needs loading at context {min_ctx}, "
                "`lms` binary was not found.",
                can_fallback=not target.loaded and not started_by_atlas,
            )
        if target.loaded and target.context_length is not None and target.context_length < min_ctx:
            emit(
                f"  Reloading '{target.name}' (ctx={target.context_length} < {min_ctx})..."
            )
            rc, _, unload_err = await run_cmd_fn(
                [lms_bin, "unload", target.name], timeout=20.0, log_path=log_path
            )
            if rc != 0:
                return await failed(
                    f"Could not unload '{target.name}' for context reload: "
                    f"{unload_err or f'exit={rc}'}",
                    can_fallback=False,
                )
        else:
            emit(f"  Loading '{target.name}' in LM Studio (ctx={min_ctx})...")
        load_args = [
            lms_bin,
            "load",
            target.name,
            "--context-length",
            str(min_ctx),
            "-y",
        ]
        if ttl_seconds > 0:
            load_args.extend(["--ttl", str(ttl_seconds)])
        rc, _, load_err = await run_cmd_fn(load_args, timeout=120.0, log_path=log_path)
        if rc != 0:
            refreshed, _ = await probe_lm_fn(lm_url, 1.5)
            if any(candidate.loaded and candidate.name == target.name for candidate in refreshed):
                model_loaded_by_atlas = target.name
            return await failed(
                f"`lms load {target.name}` failed (exit={rc}): {load_err}".strip()
            )
        model_loaded_by_atlas = target.name
        refreshed, _ = await probe_lm_fn(lm_url, 1.5)
        refreshed_target = _pick_preferred_installed(
            refreshed, preferred, only_preferred=only_preferred, max_param_b=max_param_b
        )
        if refreshed_target is not None:
            target = refreshed_target
        else:
            target.loaded = True
            target.context_length = None

    ok, reason = await _verify_candidate(
        target,
        builder_cfg=builder_cfg,
        min_context_tokens=min_ctx,
        require_smoke_check=require_smoke_check,
        smoke_check_fn=smoke_check_fn,
        runtime_context_fn=runtime_context_fn,
    )
    if not ok:
        was_preexisting_loaded = target.loaded and model_loaded_by_atlas is None
        return await failed(
            reason,
            can_fallback=started_by_atlas or not was_preexisting_loaded,
        )

    warnings: list[str] = [kept_models_warning] if kept_models_warning else []
    other_models = await ollama_ps_fn(ollama_url, 0.5)
    if other_models:
        warnings.append(
            f"Ollama also has {', '.join(other_models)} in RAM; "
            f"run `ollama stop {other_models[0]}` to free memory."
        )

    save_runtime_state(
        RuntimeState(
            provider="lm_studio",
            pid=None,
            started_by_atlas=started_by_atlas,
            model_loaded_by_atlas=model_loaded_by_atlas,
            base_url=target.base_url,
            context_length=target.context_length,
            log_path=str(log_path) if started_by_atlas or model_loaded_by_atlas else None,
            started_at=datetime.now(UTC).isoformat(),
        )
    )
    emit(
        f"  ✓ LM Studio ready: {target.name} "
        f"(ctx={target.context_length or min_ctx:,} · Ollama skipped)"
    )
    return BootstrapResult(
        ready=True,
        provider="lm_studio",
        candidate=target,
        started_by_atlas=started_by_atlas,
        warnings=warnings,
        reason=reason,
        log_path=str(log_path) if started_by_atlas else None,
    )


async def _ensure_ollama(
    *,
    ollama_url: str,
    builder_cfg: dict[str, Any],
    bootstrap_cfg: dict[str, Any],
    require_smoke_check: bool,
    emit: Callable[[str], None],
    spawn_fn: SpawnFn,
    probe_ollama_fn: ProbeFn,
    smoke_check_fn: SmokeCheckFn | None,
    runtime_context_fn: RuntimeContextFn | None,
    sleep_fn: SleepFn,
    find_ollama_fn: BinaryLookupFn,
    kill_fn: Callable[[int, int], None],
    is_ollama_pid_fn: Callable[[int], bool],
) -> BootstrapResult:
    emit("[Local Brain] Checking Ollama (fallback)...")
    log_path = logs_dir() / "ollama.log"
    ollama_ctx = int(
        bootstrap_cfg.get("ollama_context")
        or builder_cfg.get("min_context_tokens")
        or 64000
    )
    min_ctx = int(builder_cfg.get("min_context_tokens") or 49152)
    keep_alive = str(bootstrap_cfg.get("ollama_keep_alive") or "15m")
    max_param_b = float(builder_cfg.get("max_parameter_size_b") or 14.0)
    preferred = list(builder_cfg.get("preferred") or ["gemma4:12b-mlx", "gemma4:12b"])
    only_preferred = bool(builder_cfg.get("only_preferred", True))
    started_by_atlas = False
    pid: int | None = None

    async def failed(reason: str) -> BootstrapResult:
        nonlocal started_by_atlas
        cleanup_error = ""
        if started_by_atlas:
            if pid is None:
                cleanup_error = " Atlas started Ollama but did not return a process ID."
            elif not is_ollama_pid_fn(pid):
                cleanup_error = f" Refused to stop unverified PID {pid}."
            else:
                try:
                    kill_fn(pid, signal.SIGTERM)
                    started_by_atlas = False
                except ProcessLookupError:
                    started_by_atlas = False
                except OSError as exc:
                    cleanup_error = f" Could not stop Atlas-started Ollama PID {pid}: {exc}"
        return BootstrapResult(
            ready=False,
            log_path=str(log_path) if started_by_atlas or pid is not None else None,
            reason=reason + cleanup_error,
            can_fallback=not cleanup_error,
        )

    candidates, err = await probe_ollama_fn(ollama_url, 1.5)
    if err is not None:
        ollama_bin = find_ollama_fn()
        if not ollama_bin:
            return BootstrapResult(
                ready=False,
                reason=f"Ollama unreachable and `ollama` binary not found ({err}).",
            )
        emit(
            f"  Starting `ollama serve` (OLLAMA_CONTEXT_LENGTH={ollama_ctx}, "
            f"OLLAMA_KEEP_ALIVE={keep_alive})..."
        )
        env = dict(os.environ)
        env["OLLAMA_CONTEXT_LENGTH"] = str(ollama_ctx)
        env["OLLAMA_KEEP_ALIVE"] = keep_alive
        pid = spawn_fn([ollama_bin, "serve"], env=env, log_path=log_path)
        started_by_atlas = True
        for _ in range(30):
            candidates, err = await probe_ollama_fn(ollama_url, 1.5)
            if err is None:
                break
            await sleep_fn(0.5)
        if err is not None:
            tail = _tail_log(log_path)
            return await failed(
                f"Timed out waiting for Ollama on {ollama_url}: {err}"
                + (f"\n{tail}" if tail else "")
            )

    target = _pick_preferred_installed(
        candidates, preferred, only_preferred=only_preferred, max_param_b=max_param_b
    )
    if target is None:
        pull_model = next((p for p in preferred if "/" not in p), "gemma4:12b-mlx")
        return await failed(
            f"No preferred Ollama model installed. Run: ollama pull {pull_model}"
        )

    ok, reason = await _verify_candidate(
        target,
        builder_cfg=builder_cfg,
        min_context_tokens=min_ctx,
        require_smoke_check=require_smoke_check,
        smoke_check_fn=smoke_check_fn,
        runtime_context_fn=runtime_context_fn,
    )
    if not ok:
        return await failed(reason)

    save_runtime_state(
        RuntimeState(
            provider="ollama",
            pid=pid,
            started_by_atlas=started_by_atlas,
            model_loaded_by_atlas=None,
            base_url=target.base_url,
            context_length=target.context_length,
            log_path=str(log_path) if started_by_atlas else None,
            started_at=datetime.now(UTC).isoformat(),
        )
    )
    emit(
        f"  ✓ Ollama ready: {target.name} "
        f"(ctx={target.context_length or ollama_ctx:,})"
    )
    return BootstrapResult(
        ready=True,
        provider="ollama",
        candidate=target,
        started_by_atlas=started_by_atlas,
        reason=reason,
        log_path=str(log_path) if started_by_atlas else None,
    )


async def ensure_local_brain(
    builder_cfg: dict[str, Any],
    bootstrap_cfg: dict[str, Any] | None = None,
    *,
    require_smoke_check: bool = True,
    on_status: Callable[[str], None] | None = None,
    run_cmd_fn: RunCmdFn | None = None,
    spawn_fn: SpawnFn | None = None,
    probe_lm_studio_fn: ProbeFn | None = None,
    probe_ollama_fn: ProbeFn | None = None,
    ollama_ps_fn: OllamaPsFn | None = None,
    smoke_check_fn: SmokeCheckFn | None = None,
    runtime_context_fn: RuntimeContextFn | None = None,
    sleep_fn: SleepFn | None = None,
    find_lms_fn: BinaryLookupFn | None = None,
    find_ollama_fn: BinaryLookupFn | None = None,
    kill_fn: Callable[[int, int], None] | None = None,
    is_ollama_pid_fn: Callable[[int], bool] | None = None,
    confirm_unload_fn: ConfirmFn | None = None,
) -> BootstrapResult:
    """Ensure exactly one local backend (LM Studio first, Ollama second) is ready.

    Models already loaded in LM Studio that Atlas did not load are only unloaded when
    `confirm_unload_fn` is given and returns True; without it they are left alone.
    """
    b_cfg = dict(bootstrap_cfg or {})
    emit = on_status or (lambda _msg: None)
    providers_cfg = builder_cfg.get("local_providers")
    lm_url = (
        str(providers_cfg.get("lm_studio") or DEFAULT_LM_STUDIO_URL)
        if isinstance(providers_cfg, dict)
        else DEFAULT_LM_STUDIO_URL
    )
    ollama_url = (
        str(providers_cfg.get("ollama") or DEFAULT_OLLAMA_URL)
        if isinstance(providers_cfg, dict)
        else DEFAULT_OLLAMA_URL
    )
    order = list(b_cfg.get("order") or ["lm_studio", "ollama"])
    run_cmd = run_cmd_fn or _default_run_cmd
    spawner = spawn_fn or _default_spawn
    probe_lm = probe_lm_studio_fn or (lambda url, t: probe_lm_studio(url, timeout=t))
    probe_ol = probe_ollama_fn or (lambda url, t: probe_ollama(url, timeout=t))
    ol_ps = ollama_ps_fn or _default_ollama_ps
    sleeper = sleep_fn or asyncio.sleep
    lms_lookup = find_lms_fn or find_lms_binary
    ol_lookup = find_ollama_fn or find_ollama_binary
    killer = kill_fn or os.kill
    pid_check = is_ollama_pid_fn or _is_ollama_pid

    reasons: list[str] = []
    for idx, prov in enumerate(order):
        if prov == "lm_studio":
            result = await _ensure_lm_studio(
                lm_url=lm_url,
                ollama_url=ollama_url,
                builder_cfg=builder_cfg,
                bootstrap_cfg=b_cfg,
                require_smoke_check=require_smoke_check,
                emit=emit,
                run_cmd_fn=run_cmd,
                probe_lm_fn=probe_lm,
                ollama_ps_fn=ol_ps,
                smoke_check_fn=smoke_check_fn,
                runtime_context_fn=runtime_context_fn,
                sleep_fn=sleeper,
                find_lms_fn=lms_lookup,
                confirm_unload_fn=confirm_unload_fn,
            )
        elif prov == "ollama":
            result = await _ensure_ollama(
                ollama_url=ollama_url,
                builder_cfg=builder_cfg,
                bootstrap_cfg=b_cfg,
                require_smoke_check=require_smoke_check,
                emit=emit,
                spawn_fn=spawner,
                probe_ollama_fn=probe_ol,
                smoke_check_fn=smoke_check_fn,
                runtime_context_fn=runtime_context_fn,
                sleep_fn=sleeper,
                find_ollama_fn=ol_lookup,
                kill_fn=killer,
                is_ollama_pid_fn=pid_check,
            )
        else:
            continue

        if result.ready:
            return result
        reasons.append(f"{prov}: {result.reason}")
        if not result.can_fallback:
            return BootstrapResult(
                ready=False,
                reason=f"No safe fallback after {prov} failed: {result.reason}",
                log_path=result.log_path,
                can_fallback=False,
            )
        if idx + 1 < len(order):
            emit(f"  ⚠️  {prov} unavailable ({result.reason}); trying {order[idx + 1]}...")

    return BootstrapResult(
        ready=False,
        reason="No local brain available (" + "; ".join(reasons) + ")",
    )


def _is_ollama_pid(pid: int) -> bool:
    """Confirm `pid` is actually an `ollama` process before sending SIGTERM."""
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "comm="],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return "ollama" in proc.stdout.lower()
    except Exception:
        return False


async def stop_local_brain(
    *,
    state_path: Path | None = None,
    run_cmd_fn: RunCmdFn | None = None,
    find_lms_fn: BinaryLookupFn | None = None,
    is_ollama_pid_fn: Callable[[int], bool] | None = None,
    kill_fn: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Stop or unload only the local model/server started by Atlas."""
    state = load_runtime_state(state_path)
    if state is None:
        return ["No Atlas-managed local brain state found."]

    run_cmd = run_cmd_fn or _default_run_cmd
    lms_lookup = find_lms_fn or find_lms_binary
    pid_check = is_ollama_pid_fn or _is_ollama_pid
    killer = kill_fn or os.kill
    actions: list[str] = []

    if state.provider == "lm_studio":
        lms_bin = lms_lookup()
        if lms_bin and state.model_loaded_by_atlas:
            await run_cmd([lms_bin, "unload", state.model_loaded_by_atlas], timeout=20.0)
            actions.append(f"Unloaded LM Studio model '{state.model_loaded_by_atlas}'.")
        if lms_bin and state.started_by_atlas:
            await run_cmd([lms_bin, "server", "stop"], timeout=20.0)
            actions.append("Stopped Atlas-started LM Studio server.")
        if not actions:
            actions.append("Left pre-existing LM Studio server untouched (not started by Atlas).")
    elif state.provider == "ollama":
        if state.started_by_atlas and state.pid is not None:
            if pid_check(state.pid):
                try:
                    killer(state.pid, signal.SIGTERM)
                    actions.append(f"Stopped Atlas-started Ollama server (PID {state.pid}).")
                except ProcessLookupError:
                    actions.append(f"Ollama server (PID {state.pid}) already exited.")
            else:
                actions.append(
                    f"Skipped PID {state.pid}: process is no longer an Ollama daemon."
                )
        else:
            actions.append("Left pre-existing Ollama server untouched (not started by Atlas).")

    clear_runtime_state(state_path)
    return actions
