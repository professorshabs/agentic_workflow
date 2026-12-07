"""Lightweight native Python OpenAI tool-loop harness for local model servers."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import posixpath
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from atlas.engine.agent_tools import (
    AgentToolState,
    agent_tool_schemas,
    register_agent_tools,
    select_agent_tools,
)
from atlas.engine.capabilities import (
    ModelCapabilities,
    is_context_window_exceeded,
    resolve_model_capabilities,
)
from atlas.engine.condenser import (
    AutoCondenserMiddleware,
    LLMSummarizingCondenser,
    ObservationMaskingCondenser,
    PipelineCondenser,
)
from atlas.engine.edit import (
    EditError,
    FileHistoryManager,
    atomic_write_text,
    resolve_unique_edit,
)
from atlas.engine.hooks import HookDispatcher
from atlas.engine.loop import (
    DispatchToolExecutor,
    GuardedToolExecutor,
    LoopEngine,
    LoopResult,
    RegistryToolExecutor,
    ToolExecutor,
    empty_totals,
    merge_usage,
)
from atlas.engine.metrics import RunMetrics
from atlas.engine.middleware import StuckDetector, TruncationGuardMiddleware, TurnMiddleware
from atlas.engine.policy import NeverConfirm
from atlas.engine.prompts import CacheTier, PromptRegistry, TextSection
from atlas.engine.sandbox import (
    SeatbeltConfig,
    cleanup_sandbox_temp,
    seatbelt_active,
    wrap_command_with_sandbox,
)
from atlas.engine.secrets import SecretRegistry, active_secret_registry, set_active_secret_registry
from atlas.engine.tools import (
    TERMINAL_RESOURCE,
    ToolAnnotations,
    ToolRegistry,
    ToolSpec,
    check_local_tool_budget,
    file_resource,
)
from atlas.engine.trajectory import TrajectoryLog
from atlas.engine.transport import (
    OpenAICompatTransport,
    TransportError,
    extract_usage,
    has_repetition_loop,
)
from atlas.engine.truncate import wrap_untrusted_tool_result
from atlas.local_models import LocalModelCandidate
from atlas.repo_map import LOOKUP_REPO_MAP_SCHEMA, build_or_load_repo_map, lookup_repo_map
from atlas.rules import discover_hierarchy_rules, render_rules_block
from atlas.schemas import WorkspaceBuildResult
from atlas.verify import credential_free_env

from .base import (
    _WORKSPACE_IGNORED_DIRS,
    AuthStatus,
    HarnessError,
    HarnessInvocationResult,
    capture_workspace_build_result,
    find_git_changes_outside_app,
    snapshot_file_hashes,
    snapshot_git_status,
    workspace_signature,
)


async def _wait_for_stall(app_dir: Path, stall_seconds: float, poll_seconds: float) -> float:
    """Return (seconds idle) once no file in `app_dir` has changed for `stall_seconds`."""
    last = workspace_signature(app_dir)
    last_change = time.monotonic()
    while True:
        await asyncio.sleep(poll_seconds)
        current = workspace_signature(app_dir)
        now = time.monotonic()
        if current != last:
            last, last_change = current, now
        elif now - last_change >= stall_seconds:
            return now - last_change


async def _cancel_quietly(task: asyncio.Future[Any], grace_seconds: float = 10.0) -> None:
    if task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(task, timeout=grace_seconds)

logger = logging.getLogger("atlas.harnesses.local_openai")

_MAX_READ_CHARS = 28_000
_MAX_CMD_OUTPUT_CHARS = 8_000
_MAX_LIST_ENTRIES = 200

_TINY_JPEG_URI = (
    "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP"
    "//////////////////////////////////////////////////////////////////////////////////////"
    "wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
)

_SYSTEM_PROMPT_BASE = """\
You are a senior software engineer building a complete, minimal, runnable, and tested
application inside the current project folder.

Follow these steps:
1. First read `BUILD_BRIEF.md` and any pre-existing `tests/test_e2e*` files using `read_file`
   before writing files.
2. Pre-seeded files (`BUILD_BRIEF.md`, `PLAN.md`, `tests/test_e2e*`) are read-only — never
   modify or overwrite them; write the application files so those tests pass.
3. Write concise, complete files directly to disk one at a time (`pyproject.toml`, `README.md`,
   main application files, etc.) keeping each file compact (under ~3,000 tokens). Use
   workspace tools (`list_files`, `read_file`, `write_file`, `edit_file`{shell_hint}) with paths
   relative to the project root. Never paste whole files in chat and never leave `TODO` or `...`.
4. If images are needed without image files or a generator tool, reuse this tiny valid 1x1 JPEG
   data URI instead of inventing base64:
   `{tiny_jpeg_uri}`
   and note it in `README.md`.
5. Once finished, reply briefly with what you built and end with
   `Skills used: <comma-separated names or none>`.
"""


def _resolve_workspace_path(
    resolved_app_dir: Path,
    raw_path: str,
    *,
    allow_skill_symlink: bool = False,
    for_write: bool = False,
) -> tuple[Path, str]:
    """Validate `raw_path` stays in `resolved_app_dir`, returning `(resolved, rel_posix)`."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Path must be a non-empty string.")
    cleaned = raw_path.strip()
    candidate = Path(cleaned)
    joined = candidate if candidate.is_absolute() else (resolved_app_dir / candidate)
    logical = Path(os.path.normpath(str(joined)))
    try:
        rel_logical = logical.relative_to(resolved_app_dir)
    except ValueError as exc:
        raise ValueError(f"Path '{raw_path}' escapes workspace directory.") from exc

    rel_posix = "." if rel_logical == Path(".") else rel_logical.as_posix()
    if for_write:
        if rel_posix == ".":
            raise ValueError("Target path must name a file inside the workspace, not '.'")
        if rel_logical.parts and rel_logical.parts[0] == ".agents":
            raise ValueError("Modifying files inside '.agents/' is not permitted.")

    in_skills = len(rel_logical.parts) >= 2 and rel_logical.parts[:2] == (".agents", "skills")
    resolved = logical.resolve()
    if allow_skill_symlink and in_skills:
        return resolved, rel_posix

    try:
        resolved.relative_to(resolved_app_dir)
    except ValueError as exc:
        raise ValueError(f"Path '{raw_path}' resolves outside workspace directory.") from exc
    return resolved, rel_posix


def _tool_schemas(*, allow_shell: bool) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files inside the workspace folder with sizes in bytes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative directory path (default '.').",
                        }
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read lines from a UTF-8 file in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path to the file."},
                        "start_line": {
                            "type": "integer",
                            "description": "1-based first line to read (default 1).",
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "1-based inclusive last line to read (default 500).",
                        },
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file in the workspace with complete content.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "content": {"type": "string", "description": "Complete file contents."},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": (
                    "Replace old_text with new_text. old_text must match exactly one place; "
                    "include surrounding lines if it is not unique."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "old_text": {"type": "string", "description": "Exact text to replace."},
                        "new_text": {"type": "string", "description": "Replacement text."},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
    ]
    if allow_shell:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run a shell command inside the workspace root directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to run."},
                            "timeout_seconds": {
                                "type": "integer",
                                "description": "Command timeout in seconds (5-120, default 60).",
                            },
                        },
                        "required": ["command"],
                    },
                },
            }
        )
    return tools


def _list_files_tool(resolved_app_dir: Path, raw_path: str = ".") -> str:
    target, rel_posix = _resolve_workspace_path(
        resolved_app_dir, raw_path or ".", allow_skill_symlink=True
    )
    if not target.exists():
        return f"Directory not found: {rel_posix}"
    if target.is_file():
        return f"{rel_posix} ({target.stat().st_size} bytes)"

    include_agents = rel_posix == ".agents" or rel_posix.startswith(".agents/")
    rows: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _WORKSPACE_IGNORED_DIRS or (include_agents and d == ".agents")
        )
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            try:
                rel_entry = full.relative_to(target).as_posix()
                display = (
                    rel_entry
                    if rel_posix == "."
                    else posixpath.join(rel_posix.rstrip("/"), rel_entry)
                )
                size = full.stat().st_size
            except OSError:
                continue
            rows.append(f"{display} ({size} B)")
            if len(rows) >= _MAX_LIST_ENTRIES:
                truncated = True
                break
        if truncated:
            break
    if not rows:
        return f"(no files in {rel_posix})"
    if truncated:
        rows.append(f"... (truncated after {_MAX_LIST_ENTRIES} entries)")
    return "\n".join(rows)


def _read_file_tool(
    resolved_app_dir: Path,
    raw_path: str,
    *,
    start_line: int = 1,
    end_line: int = 500,
) -> str:
    target, rel_posix = _resolve_workspace_path(
        resolved_app_dir, raw_path, allow_skill_symlink=True
    )
    if not target.is_file():
        return f"File not found: {rel_posix}"

    start = max(1, int(start_line or 1))
    end = max(start, int(end_line or (start + 499)))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    if total == 0:
        return f"{rel_posix} is empty (0 lines)."
    if start > total:
        return f"{rel_posix} has only {total} lines (requested start_line={start})."

    slice_end = min(end, total)
    selected = lines[start - 1 : slice_end]
    body = "\n".join(f"{idx}: {line}" for idx, line in enumerate(selected, start=start))
    if len(body) > _MAX_READ_CHARS:
        body = body[:_MAX_READ_CHARS].rstrip()
        last_shown = start + body.count("\n")
        body += (
            f"\n... [truncated at {_MAX_READ_CHARS} chars; "
            f"read next range with start_line={last_shown + 1}]"
        )
    elif slice_end < total:
        body += f"\n... [lines {start}-{slice_end} of {total}; next start_line={slice_end + 1}]"
    return body


def _normalize_protected_set(
    before_hashes: dict[str, str],
    protected_files: set[str] | list[str] | tuple[str, ...] | None,
) -> set[str]:
    """Return normalized lowercase workspace-relative paths that must stay read-only."""
    protected: set[str] = set()
    for raw in protected_files or ():
        norm = posixpath.normpath(str(raw).replace("\\", "/").lstrip("./"))
        if norm and norm != ".":
            protected.add(norm.lower())
    for rel in before_hashes:
        rel_low = rel.replace("\\", "/").lower()
        base = posixpath.basename(rel_low)
        if rel_low in ("build_brief.md", "plan.md") or rel_low.startswith("tests/test_e2e") or (
            base.startswith("test_e2e")
        ):
            protected.add(rel_low)
    return protected


def _protected_error(rel_posix: str) -> str:
    logger.warning("[build] Blocked modification of read-only pre-seeded file: %s", rel_posix)
    return (
        f"Error: '{rel_posix}' is a pre-seeded read-only file and cannot be modified. "
        "Use read_file to inspect it and write the application files instead."
    )


def _write_file_tool(
    resolved_app_dir: Path,
    raw_path: str,
    content: str,
    *,
    protected_lower: set[str] | None = None,
    history: FileHistoryManager | None = None,
) -> str:
    if not isinstance(content, str):
        raise ValueError("'content' must be a string.")
    target, rel_posix = _resolve_workspace_path(resolved_app_dir, raw_path, for_write=True)
    if protected_lower and rel_posix.lower() in protected_lower:
        return _protected_error(rel_posix)
    if history is not None and target.is_file():
        with contextlib.suppress(OSError):
            history.record(target, target.read_text(encoding="utf-8", errors="replace"))
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = content.encode("utf-8")
    target.write_bytes(encoded)
    line_count = len(content.splitlines())
    logger.info("[build] local write_file: %s (%d bytes)", rel_posix, len(encoded))
    return f"Wrote {rel_posix} ({len(encoded)} bytes, {line_count} lines)."


def _edit_file_tool(
    resolved_app_dir: Path,
    raw_path: str,
    old_text: str,
    new_text: str,
    *,
    protected_lower: set[str] | None = None,
    history: FileHistoryManager | None = None,
) -> str:
    if not isinstance(old_text, str) or not old_text:
        raise ValueError("'old_text' must be a non-empty string.")
    if not isinstance(new_text, str):
        raise ValueError("'new_text' must be a string.")
    target, rel_posix = _resolve_workspace_path(resolved_app_dir, raw_path, for_write=True)
    if protected_lower and rel_posix.lower() in protected_lower:
        return _protected_error(rel_posix)
    if not target.is_file():
        return f"Error: file not found: {rel_posix}"
    original = target.read_text(encoding="utf-8", errors="replace")
    try:
        resolution = resolve_unique_edit(original, old_text, new_text)
    except EditError as exc:
        return f"Error: {exc} (in {rel_posix}). Read the file to verify the exact text."
    updated = resolution.new_content
    if history is not None:
        with contextlib.suppress(OSError):
            history.record(target, original)
    atomic_write_text(target, updated)
    size = len(updated.encode("utf-8"))
    logger.info("[build] local edit_file: %s (%d bytes)", rel_posix, size)
    fuzzy = "" if resolution.stage.value == "exact" else f", matched {resolution.stage.value}"
    return f"Edited {rel_posix} ({size} bytes{fuzzy})."


async def _run_command_tool(
    resolved_app_dir: Path,
    command: str,
    *,
    timeout_seconds: int = 60,
    sandbox_cfg: SeatbeltConfig | None = None,
) -> str:
    """Run `command` in the workspace with a credential-free environment.

    With `sandbox_cfg` (macOS), the command runs under Seatbelt: writes only inside the
    workspace and a private temp folder, no reads of credential folders, no network.
    """
    if not isinstance(command, str) or not command.strip():
        raise ValueError("'command' must be a non-empty string.")
    timeout = float(min(max(int(timeout_seconds or 60), 5), 120))
    env = credential_free_env()
    argv = ["/bin/sh", "-c", command]
    temp_dir: Path | None = None
    if sandbox_cfg is not None:
        argv, env, temp_dir = wrap_command_with_sandbox(command, cfg=sandbox_cfg, env=env)
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(resolved_app_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            return f"Error: command timed out after {timeout:.0f}s."
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            raise
    finally:
        if temp_dir is not None:
            cleanup_sandbox_temp(temp_dir)
    out = stdout_b.decode("utf-8", errors="replace")
    err = stderr_b.decode("utf-8", errors="replace")
    combined = f"exit_code={proc.returncode}\n"
    if out:
        combined += f"stdout:\n{out}"
    if err:
        combined += f"\nstderr:\n{err}"
    if len(combined) > _MAX_CMD_OUTPUT_CHARS:
        combined = combined[:_MAX_CMD_OUTPUT_CHARS] + "\n... [output truncated]"
    return combined.strip()


# Re-exported for callers and tests written before the engine existed.
_extract_usage = extract_usage
_merge_usage = merge_usage
_has_repetition_loop = has_repetition_loop


def make_local_summarizer(
    base_url: str,
    model: str,
    caps: ModelCapabilities,
    *,
    reasoning_effort: str | None = None,
) -> Callable[[str], Awaitable[str]]:
    """Summarize a prompt via the local OpenAI server, falling back extractively on error."""

    async def _summarize(prompt: str) -> str:
        transport = OpenAICompatTransport(
            base_url,
            model,
            timeout_seconds=60.0,
            reasoning_effort=reasoning_effort,
            max_completion_tokens=900,
            max_retries=1,
        )
        try:
            resp = await transport.complete(
                [
                    {"role": "system", "content": "Summarize this coding session concisely."},
                    {"role": "user", "content": prompt},
                ],
                [],
                caps=caps,
            )
            if resp.content.strip():
                return resp.content.strip()
        except Exception as exc:
            if is_context_window_exceeded(exc):
                raise
        finally:
            await transport.aclose()
        marker = "<transcript>"
        tail = prompt.split(marker, 1)[1] if marker in prompt else prompt
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        return "\n".join(lines[-12:])[:1500] or "Earlier turns compacted."

    return _summarize


async def run_openai_tool_loop(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    dispatch_tool: Callable[[str, str], Awaitable[str]] | None = None,
    timeout_seconds: float = 600.0,
    idle_seconds: float | None = None,
    reasoning_effort: str | None = None,
    max_completion_tokens: int | None = None,
    max_turns: int = 24,
    on_text_delta: Callable[[str], None] | None = None,
    on_tool_call: Callable[[str, str], None] | None = None,
    cancel_event: asyncio.Event | None = None,
    repetition_recovery_hint: str | None = None,
    truncated_text_hint: str | None = None,
    totals: dict[str, Any] | None = None,
    log_prefix: str = "[build]",
    on_repetition: Callable[[], None] | None = None,
    caps: ModelCapabilities | None = None,
    middlewares: list[TurnMiddleware] | None = None,
    metrics: RunMetrics | None = None,
    secrets: SecretRegistry | None = None,
    temperature: float | None = 0.2,
    result_sink: list[LoopResult] | None = None,
    tool_executor: ToolExecutor | None = None,
    trajectory: TrajectoryLog | None = None,
    hooks: HookDispatcher | None = None,
    on_turn: Callable[[Any, Any], None] | None = None,
    on_activity: Callable[[Any], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Streaming OpenAI `/chat/completions` tool loop for builds and DIY chat.

    A thin facade over `atlas.engine.loop.LoopEngine` that keeps the original signature.
    The default middleware is the truncation guard; pass `middlewares` to add stuck
    detection or verify-on-stop. `result_sink`, when given, receives the `LoopResult`.
    """
    if totals is None:
        totals = empty_totals()
    if tool_executor is None:
        if dispatch_tool is None:
            raise ValueError("run_openai_tool_loop needs dispatch_tool or tool_executor.")
        tool_executor = DispatchToolExecutor(dispatch_tool, on_tool_call=on_tool_call)
    resolved_caps = caps or resolve_model_capabilities(model, provider="local")
    transport = OpenAICompatTransport(
        base_url,
        model,
        timeout_seconds=timeout_seconds,
        idle_seconds=idle_seconds,
        reasoning_effort=reasoning_effort,
        max_completion_tokens=max_completion_tokens,
        temperature=temperature,
        secrets=secrets,
    )
    engine = LoopEngine(
        transport=transport,
        tools=tool_executor,
        tool_schemas=tools,
        caps=resolved_caps,
        middlewares=middlewares if middlewares is not None else [TruncationGuardMiddleware()],
        max_turns=max_turns,
        metrics=metrics,
        totals=totals,
        on_text_delta=on_text_delta,
        on_repetition=on_repetition,
        repetition_recovery_hint=repetition_recovery_hint,
        truncated_text_hint=truncated_text_hint,
        log_prefix=log_prefix,
        trajectory=trajectory,
        hooks=hooks,
        on_turn=on_turn,
        on_activity=on_activity,
    )
    try:
        result = await engine.run(messages, cancel_event=cancel_event)
    except TransportError as exc:
        usage = dict(totals) if totals.get("usage_reported") else None
        raise HarnessError(str(exc), usage=usage) from exc
    finally:
        await transport.aclose()
    if result_sink is not None:
        result_sink.append(result)
    return result.final_text, totals


def _build_tool_registry(
    resolved_app_dir: Path,
    *,
    allow_shell: bool,
    protected_lower: set[str] | None,
    sandbox_cfg: SeatbeltConfig | None = None,
    repo_map: bool = False,
    history: FileHistoryManager | None = None,
    include_undo: bool = False,
) -> ToolRegistry:
    """The build tools as a `ToolRegistry`: reads run in parallel, writes take file locks."""
    registry = ToolRegistry()
    schemas = {t["function"]["name"]: t["function"] for t in _tool_schemas(allow_shell=True)}

    def spec(name: str, **kw: Any) -> ToolSpec:
        fn = schemas[name]
        return ToolSpec(
            name=name,
            description=str(fn.get("description") or ""),
            parameters=dict(fn.get("parameters") or {}),
            **kw,
        )

    def file_lock(args: dict[str, Any]) -> list[str]:
        return [file_resource(str(args.get("path") or "."), resolved_app_dir)]

    async def list_files(path: str = ".", **_extra: Any) -> str:
        return _list_files_tool(resolved_app_dir, str(path or "."))

    async def read_file(
        path: str = "", start_line: int = 1, end_line: int = 500, **_extra: Any
    ) -> str:
        return _read_file_tool(
            resolved_app_dir,
            str(path or ""),
            start_line=int(start_line or 1),
            end_line=int(end_line or 500),
        )

    async def write_file(path: str = "", content: Any = "", **_extra: Any) -> str:
        return _write_file_tool(
            resolved_app_dir,
            str(path or ""),
            content,
            protected_lower=protected_lower,
            history=history,
        )

    async def edit_file(
        path: str = "", old_text: Any = "", new_text: Any = "", **_extra: Any
    ) -> str:
        return _edit_file_tool(
            resolved_app_dir,
            str(path or ""),
            old_text,
            new_text,
            protected_lower=protected_lower,
            history=history,
        )

    read_only = ToolAnnotations(read_only_hint=True, idempotent_hint=True)
    # Workspace files are the model's own work: it must see their exact bytes to edit them,
    # so file tools are not taint-wrapped. `read_file` paginates itself (28k chars).
    registry.register(spec("list_files", annotations=read_only, untrusted_output=False),
                      list_files)
    registry.register(
        spec("read_file", annotations=read_only, untrusted_output=False,
             max_output_chars=_MAX_READ_CHARS + 2_000),
        read_file,
    )
    registry.register(
        spec("write_file", is_mutating=True, untrusted_output=False,
             declared_resources_fn=file_lock),
        write_file,
    )
    registry.register(
        spec("edit_file", is_mutating=True, untrusted_output=False,
             declared_resources_fn=file_lock),
        edit_file,
    )
    # `run_command` is always registered so a call to it gets a clear refusal, but its
    # schema is only offered to the model when the shell is allowed.
    async def run_command(
        command: str = "", timeout_seconds: int = 60, **_extra: Any
    ) -> str:
        if not allow_shell:
            return "Error: run_command is disabled; use file tools only."
        return await _run_command_tool(
            resolved_app_dir,
            str(command or ""),
            timeout_seconds=int(timeout_seconds or 60),
            sandbox_cfg=sandbox_cfg,
        )

    registry.register(
        spec(
            "run_command",
            is_mutating=True,
            annotations=ToolAnnotations(destructive_hint=True),
            declared_resources_fn=lambda _args: [TERMINAL_RESOURCE],
            terminal_output=True,
        ),
        run_command,
    )
    if repo_map:

        async def lookup(query: str = "", **_extra: Any) -> str:
            return lookup_repo_map(resolved_app_dir, str(query or ""))

        fn = LOOKUP_REPO_MAP_SCHEMA["function"]
        registry.register(
            ToolSpec(
                name="lookup_repo_map",
                description=str(fn["description"]),
                parameters=dict(fn["parameters"]),
                annotations=read_only,
                untrusted_output=False,  # already wrapped by lookup_repo_map
            ),
            lookup,
        )
    if include_undo and history is not None:

        async def undo_edit(path: str = "", **_extra: Any) -> str:
            target, rel_posix = _resolve_workspace_path(
                resolved_app_dir, str(path or ""), for_write=True
            )
            if protected_lower and rel_posix.lower() in protected_lower:
                return _protected_error(rel_posix)
            try:
                prev = history.undo(target)
            except EditError as exc:
                return f"Error: {exc}"
            atomic_write_text(target, prev)
            return f"Restored {rel_posix} ({len(prev.encode('utf-8'))} bytes)."

        registry.register(
            ToolSpec(
                name="undo_edit",
                description="Restore a file to its content before the last edit or write.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                is_mutating=True,
                untrusted_output=False,
                declared_resources_fn=file_lock,
            ),
            undo_edit,
        )
    return registry


class LocalOpenAIAdapter:
    """Lightweight native Python tool-calling loop over local OpenAI-compatible servers."""

    harness = "local_openai"

    def package_version(self) -> str | None:
        return f"httpx/{httpx.__version__}"

    async def check_auth(self) -> AuthStatus:
        version = self.package_version()
        return AuthStatus(
            provider=self.harness,
            available=True,
            authenticated=True,
            auth_mode="local",
            version=version,
            details=f"Native local OpenAI tool-loop ready ({version}).",
        )

    async def run_workspace_task(
        self,
        *,
        candidate: LocalModelCandidate,
        prompt_text: str,
        app_dir: Path,
        timeout_seconds: float = 600.0,
        sandbox: bool = True,  # accepted for parity with AntigravitySDKAdapter
        allow_shell: bool = False,
        skill_dirs: list[Path] | None = None,
        stall_seconds: float | None = None,
        stall_poll_seconds: float = 10.0,
        reasoning_effort: str | None = None,
        max_completion_tokens: int | None = None,
        max_turns: int = 24,
        protected_files: set[str] | list[str] | tuple[str, ...] | None = None,
        raise_on_stuck: bool = False,
        sandbox_allow_localhost: bool = False,
        repo_map: bool = False,
        trajectory_path: Path | None = None,
        hooks: HookDispatcher | None = None,
        agent_tools: bool = False,
    ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
        """Run a multi-turn OpenAI tool-calling loop inside `app_dir` without `os.chdir`.

        `sandbox=True` runs `run_command` under macOS Seatbelt (network off unless
        `sandbox_allow_localhost`). `repo_map=True` adds a frozen repo digest to the
        system prompt and a `lookup_repo_map` tool. `trajectory_path` records every turn
        (`runs/<id>/local_turns.jsonl`). `agent_tools=True` offers `update_steps`,
        `update_focus` and `task_tracker` (a live plan in the workflow UI) within the
        local tool budget.
        """
        del skill_dirs  # skill paths are indexed in prompt_text & readable under .agents/
        app_dir.mkdir(parents=True, exist_ok=True)
        resolved_app_dir = app_dir.resolve()
        before_hashes = snapshot_file_hashes(resolved_app_dir)
        # When allow_shell=False, every write goes through in-process path-jailed file tools,
        # so diffing the parent repo's git status would only catch unrelated concurrent edits.
        before_git = snapshot_git_status(resolved_app_dir) if allow_shell else None
        protected_lower = _normalize_protected_set(before_hashes, protected_files)

        shell_hint = ", `run_command`" if allow_shell else ""
        registry_prompt = PromptRegistry("build")
        registry_prompt.register(
            TextSection(
                "role",
                _SYSTEM_PROMPT_BASE.format(shell_hint=shell_hint, tiny_jpeg_uri=_TINY_JPEG_URI),
            )
        )
        rules = discover_hierarchy_rules(resolved_app_dir, resolved_app_dir)
        if rules:
            registry_prompt.register(
                TextSection(
                    "rules",
                    render_rules_block(rules, root=resolved_app_dir),
                    tier=CacheTier.DYNAMIC,
                )
            )
        if repo_map:
            digest = build_or_load_repo_map(resolved_app_dir)
            registry_prompt.register(
                TextSection(
                    "repo_map",
                    "<repo_map>\n"
                    + wrap_untrusted_tool_result(digest.markdown, source="repo_map")
                    + "\nUse `lookup_repo_map` for details on a file or symbol.\n</repo_map>",
                    tier=CacheTier.DYNAMIC,
                )
            )
        system_prompt = registry_prompt.render({})
        caps = resolve_model_capabilities(candidate.name, provider=candidate.provider)
        tools = _tool_schemas(allow_shell=allow_shell)
        if repo_map:
            tools = [*tools, LOOKUP_REPO_MAP_SCHEMA]
        sandbox_cfg = (
            SeatbeltConfig(
                workspace_root=resolved_app_dir, allow_localhost_network=sandbox_allow_localhost
            )
            if sandbox and allow_shell
            else None
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_text},
        ]
        totals: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "usage_reported": False,
        }

        run_base = trajectory_path.parent if trajectory_path is not None else None
        artifact_dir = (run_base / "artifacts") if run_base is not None else None
        file_history = (
            FileHistoryManager(run_base / "file_history") if run_base is not None else None
        )
        secrets = SecretRegistry()
        secrets.register_env(os.environ)

        # Tool schemas offered to the model are unchanged (prompt-prefix stable); calls run
        # through the engine's registry (argument repair, parallel reads, file locks).
        registry = _build_tool_registry(
            resolved_app_dir,
            allow_shell=allow_shell,
            protected_lower=protected_lower,
            sandbox_cfg=sandbox_cfg,
            repo_map=repo_map,
            history=file_history,
        )
        agent_state: AgentToolState | None = None
        if agent_tools:
            # The registry also holds `run_command` when the shell is off (to refuse it),
            # so the budget is counted on the schemas the model is actually offered.
            chosen = select_agent_tools(
                caps=caps,
                base_count=len(tools),
                include=("update_steps", "update_focus", "task_tracker"),
            )
            agent_state = AgentToolState(stage="build")
            register_agent_tools(registry, agent_state, caps=caps,
                                 include=chosen, max_tools=len(registry) + len(chosen))
            tools = [*tools, *agent_tool_schemas(chosen)]
        check_local_tool_budget(len(tools), caps)
        ctx_window = int(candidate.context_length or caps.max_context_tokens)
        condenser = AutoCondenserMiddleware(
            PipelineCondenser(
                masking=ObservationMaskingCondenser(),
                summarizer=LLMSummarizingCondenser(
                    make_local_summarizer(
                        candidate.base_url,
                        candidate.name,
                        caps,
                        reasoning_effort=reasoning_effort,
                    ),
                    task_tracking=agent_state.tracking_block if agent_state is not None else None,
                ),
            ),
            max_context_tokens=ctx_window,
        )
        trajectory = (
            TrajectoryLog(trajectory_path, secrets=secrets) if trajectory_path is not None else None
        )
        hook_dispatcher = hooks if hooks is not None else HookDispatcher(
            workspace_root=resolved_app_dir
        )
        # Builds run unattended: no confirmations, but PolicyRail's hard-deny floor holds.
        executor = GuardedToolExecutor(
            RegistryToolExecutor(registry, artifact_dir=artifact_dir, secrets=secrets),
            workspace_root=resolved_app_dir,
            policy=NeverConfirm(),
            hooks=hook_dispatcher or None,
            in_sandbox=sandbox_cfg is not None and seatbelt_active(sandbox_cfg),
            trajectory=trajectory,
        )

        def _on_turn(state: Any, resp: Any) -> None:
            del state, resp

        loop_results: list[LoopResult] = []
        stuck_detector = StuckDetector()

        async def _run_loop() -> str:
            text, _ = await run_openai_tool_loop(
                base_url=candidate.base_url,
                model=candidate.name,
                messages=messages,
                tools=tools,
                tool_executor=executor,
                trajectory=trajectory,
                hooks=hook_dispatcher or None,
                on_turn=_on_turn,
                timeout_seconds=timeout_seconds,
                reasoning_effort=reasoning_effort,
                max_completion_tokens=max_completion_tokens,
                max_turns=max_turns,
                totals=totals,
                log_prefix="[build]",
                caps=caps,
                secrets=secrets,
                middlewares=[TruncationGuardMiddleware(), condenser, stuck_detector],
                result_sink=loop_results,
            )
            return text

        started = time.monotonic()
        prev_secrets = active_secret_registry()
        set_active_secret_registry(secrets)
        loop_task: asyncio.Future[str] = asyncio.ensure_future(_run_loop())
        watched: set[asyncio.Future[Any]] = {loop_task}
        stall_task: asyncio.Future[float] | None = None
        if stall_seconds is not None and stall_seconds > 0:
            stall_task = asyncio.ensure_future(
                _wait_for_stall(resolved_app_dir, float(stall_seconds), stall_poll_seconds)
            )
            watched.add(stall_task)

        try:
            done, _ = await asyncio.wait(
                watched,
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            set_active_secret_registry(prev_secrets)
            if stall_task is not None:
                await _cancel_quietly(stall_task, grace_seconds=1.0)
            if not loop_task.done():
                await _cancel_quietly(loop_task)

        if loop_task in done:
            try:
                response_text = loop_task.result()
            except HarnessError as exc:
                if not exc.usage and totals.get("usage_reported"):
                    exc.usage = dict(totals)
                raise
            except (httpx.HTTPError, OSError, ValueError) as exc:
                raise HarnessError(
                    f"Local OpenAI build failed ({candidate.name}): {type(exc).__name__}: {exc}",
                    usage=dict(totals) if totals.get("usage_reported") else None,
                ) from exc
        elif stall_task is not None and stall_task in done:
            raise HarnessError(
                f"Local OpenAI build stalled: no file changes for "
                f"{float(stall_seconds or 0):.0f}s (model={candidate.name}).",
                usage=dict(totals) if totals.get("usage_reported") else None,
            )
        else:
            raise HarnessError(
                f"Local OpenAI build timed out after {timeout_seconds:.0f}s "
                f"(model={candidate.name}).",
                usage=dict(totals) if totals.get("usage_reported") else None,
            )

        if raise_on_stuck and loop_results and loop_results[-1].stuck:
            raise HarnessError(
                f"Local OpenAI build stuck ({loop_results[-1].stuck_scenario}) after "
                f"{loop_results[-1].turns} turns (model={candidate.name}); handing over.",
                usage=dict(totals) if totals.get("usage_reported") else None,
            )

        escaped_paths = find_git_changes_outside_app(resolved_app_dir, before_git)
        if escaped_paths:
            raise HarnessError(
                f"Local builder modified files outside '{app_dir}': {', '.join(escaped_paths)}",
                usage=dict(totals) if totals.get("usage_reported") else None,
            )

        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        used_model = f"{candidate.provider}/{candidate.name}"
        build_result = capture_workspace_build_result(
            resolved_app_dir,
            before_hashes,
            summary=response_text.strip() or f"Workspace built locally with {used_model}",
            harness=self.harness,
            harness_version=self.package_version(),
            model=used_model,
            exit_code=0,
        )
        invocation = HarnessInvocationResult(
            text=response_text.strip() or build_result.summary,
            used_model=used_model,
            harness=self.harness,
            harness_version=self.package_version(),
            auth_mode="local",
            elapsed_ms=elapsed_ms,
            prompt_tokens=int(totals["prompt_tokens"]),
            completion_tokens=int(totals["completion_tokens"]),
            cached_tokens=int(totals["cached_tokens"]),
            reasoning_tokens=int(totals["reasoning_tokens"]),
            total_tokens=int(totals["total_tokens"]),
            cost_usd=0.0,
            cost_source="local_free",
            usage_reported=bool(totals["usage_reported"]),
            exit_code=0,
        )
        return build_result, invocation


# Silence unused-type check warning when Callable is only used in helper type hints.
_CallableRef = Callable[[dict[str, int]], None]
_AwaitableRef = Awaitable[str]
