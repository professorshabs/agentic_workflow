"""Claude Code CLI adapter: read-only for Judge/Supervisor and file-scoped for Builder offload."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from atlas.schemas import AuthMode, CostSource, WorkspaceBuildResult

from .approval_bridge import ApprovalBridge, ApprovalHandler
from .base import (
    AuthStatus,
    HarnessAdapter,
    HarnessAuthError,
    HarnessError,
    HarnessInvocationResult,
    HarnessUnavailableError,
    capture_workspace_build_result,
    env_credential_source,
    find_git_changes_outside_app,
    scoped_subprocess_env,
    snapshot_file_hashes,
    snapshot_git_status,
)
from .process_group import (
    CLIRunner,
    cached_binary_version,
    default_pid_registry_path,
    forget_pid,
    resolve_cli_binary,
    run_streaming_lines,
    run_streaming_or_raise,
    spawn_in_group,
    stop_group,
)
from .quota_guard import DEFAULT_QUOTA_GUARD

CLAUDE_CONVERSATION_NOT_FOUND = "No conversation found with session ID:"

ALLOWED_READONLY_TOOLS = {"Read", "Grep", "Glob"}
ALLOWED_WORKSPACE_TOOLS = ("Read", "Grep", "Glob", "Edit", "Write")
# Tools that need the user's live approval (`--permission-prompt-tool`): commands and the web.
APPROVED_TOOLS = ("Bash", "WebFetch", "WebSearch")
ALLOWED_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})

_AUTH_ERROR_MARKERS = (
    "not logged in",
    "please run `claude login`",
    "authentication",
    "unauthorized",
    "api key",
    "oauth",
    "401",
)


def _claude_env(auth: str | None = None) -> dict[str, str]:
    """Billing guard: strip `ANTHROPIC_API_KEY` unless `auth == 'api'` is explicitly set."""
    normalized = (auth or "subscription").strip().lower()
    drop = set() if normalized == "api" else {"ANTHROPIC_API_KEY"}
    env = scoped_subprocess_env(("ANTHROPIC_", "CLAUDE_"), {"NO_COLOR"}, drop_names=drop)
    env.setdefault("DISABLE_AUTOUPDATER", "1")
    return env


def _resolved_auth_mode(auth: str | None, env: dict[str, str]) -> AuthMode:
    mode = (auth or "subscription").strip().lower()
    if mode == "api" and env.get("ANTHROPIC_API_KEY"):
        return "api_key"
    if mode == "oauth_token" or env.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return "oauth_token"
    return "subscription"


def claude_auth_source(
    auth: str | None,
    status: AuthStatus,
    environ: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Masked `whoami` for Claude Code: which credential role calls use, and any shadowing.

    Precedence inside the `claude` CLI is: `CLAUDE_CODE_OAUTH_TOKEN`, then
    `ANTHROPIC_API_KEY` (only passed through when `auth: api`), then the stored login.
    """
    env = os.environ if environ is None else environ
    mode = (auth or "subscription").strip().lower()
    if not status.available:
        return None, None
    warnings: list[str] = []
    api_key_src = env_credential_source("ANTHROPIC_API_KEY", env)
    oauth_src = env_credential_source("CLAUDE_CODE_OAUTH_TOKEN", env)

    if mode == "api":
        source = api_key_src
    elif oauth_src:
        source = oauth_src
        if mode == "subscription":
            warnings.append(
                "CLAUDE_CODE_OAUTH_TOKEN is set and takes precedence over `claude auth login`."
            )
    elif status.auth_mode == "api_key":
        source = "claude login (api key helper)"
    elif status.authenticated:
        source = "subscription (claude auth login)"
    else:
        source = None
    if api_key_src and mode != "api":
        warnings.append(
            "ANTHROPIC_API_KEY is set in this shell. Atlas strips it from role calls "
            f"(`auth: {mode}`), but a plain `claude` run here would bill per token."
        )
    return source, " ".join(warnings) or None


logger = logging.getLogger("atlas.harnesses.claude_code")

# Pipeline role calls (judge, e2e, fixer, supervisor, builder offload) run with
# `--safe-mode` when the installed CLI has it: it turns off CLAUDE.md files (the Atlas
# repo's own agent instructions sit above every `app/<spec>/`), installed plugins, hooks,
# skills and MCP servers, while subscription login keeps working. Interactive chat turns
# are not isolated: there the user's own project setup is wanted.
SAFE_MODE_FLAG = "--safe-mode"
_SAFE_MODE_SUPPORT: dict[str, bool] = {}


async def _supports_safe_mode(
    binary: str, env: dict[str, str], *, runner: CLIRunner | None = None
) -> bool:
    """Return whether `binary --help` lists `--safe-mode` (cached per binary path)."""
    if runner is not None:
        try:
            _rc, out, _err = await runner.run_streaming(
                [binary, "--help"], env=env, cwd=None, timeout_seconds=15.0
            )
            return SAFE_MODE_FLAG in out
        except Exception:
            return False
    if binary in _SAFE_MODE_SUPPORT:
        return _SAFE_MODE_SUPPORT[binary]
    supported = False
    try:
        # Probe in an empty folder so nothing in the caller's directory is touched.
        with tempfile.TemporaryDirectory(prefix="atlas-claude-help-") as tmp:
            proc = await asyncio.create_subprocess_exec(
                binary,
                "--help",
                cwd=tmp,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=15.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                out_b = b""
            supported = SAFE_MODE_FLAG in out_b.decode("utf-8", errors="replace")
    except OSError:
        supported = False
    if not supported:
        logger.warning(
            "Claude Code at %s has no %s: role calls may read CLAUDE.md files above the "
            "product folder and your installed plugins/hooks. Update Claude Code.",
            binary,
            SAFE_MODE_FLAG,
        )
    _SAFE_MODE_SUPPORT[binary] = supported
    return supported


async def role_isolation_args(
    binary: str, env: dict[str, str], *, runner: CLIRunner | None = None
) -> list[str]:
    """Flags that keep a pipeline role call free of the user's ambient Claude Code setup."""
    supported = (
        await _supports_safe_mode(binary, env, runner=runner)
        if runner is not None
        else await _supports_safe_mode(binary, env)
    )
    return [SAFE_MODE_FLAG] if supported else []


async def _communicate_with_pauses(
    proc: asyncio.subprocess.Process,
    stdin_bytes: bytes | None,
    *,
    timeout_seconds: float,
    paused_seconds: Callable[[], float],
) -> tuple[bytes, bytes]:
    """`proc.communicate()` with a time limit that doesn't count `paused_seconds()`.

    Time spent waiting for the user to approve a command must not use up Claude's time.
    """
    task = asyncio.ensure_future(proc.communicate(stdin_bytes))
    started = time.monotonic()
    try:
        while True:
            remaining = timeout_seconds + paused_seconds() - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError
            done, _ = await asyncio.wait({task}, timeout=min(remaining, 5.0))
            if done:
                return task.result()
    except BaseException:
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
        raise


async def _run_cli(
    args: list[str],
    *,
    env: dict[str, str],
    timeout_seconds: float,
    cwd: Path | None = None,
    input_text: str | None = None,
    paused_seconds: Callable[[], float] | None = None,
) -> tuple[int, str, str]:
    registry = default_pid_registry_path()
    is_probe = any(flag in args for flag in ("--version", "--help", "auth"))
    if not is_probe:
        cooldown_reason = DEFAULT_QUOTA_GUARD.is_in_cooldown("claude")
        if cooldown_reason:
            raise HarnessError(f"Claude Code is in quota cooldown: {cooldown_reason}")
    try:
        proc = await spawn_in_group(
            *args,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE if input_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            registry_path=registry,
        )
    except OSError as exc:
        # Missing/non-executable binary, or E2BIG when an argument is too long.
        raise HarnessUnavailableError(f"Could not start Claude Code CLI: {exc}") from exc
    stdin_bytes = input_text.encode("utf-8") if input_text is not None else None
    try:
        if paused_seconds is None:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(stdin_bytes), timeout=timeout_seconds
            )
        else:
            stdout_b, stderr_b = await _communicate_with_pauses(
                proc, stdin_bytes, timeout_seconds=timeout_seconds, paused_seconds=paused_seconds
            )
    except TimeoutError:
        await stop_group(
            proc, interrupt_grace=1.0, term_grace=1.0, prefer_sigint=True, registry_path=registry
        )
        raise HarnessError(
            f"Claude Code CLI timed out after {timeout_seconds:.0f}s."
        ) from None
    except asyncio.CancelledError:
        # A cancelled run (Esc / Ctrl+C in chat) must not leave `claude` or MCP children running.
        await stop_group(
            proc, interrupt_grace=5.0, term_grace=1.0, prefer_sigint=True, registry_path=registry
        )
        raise
    finally:
        pid = getattr(proc, "pid", None)
        if proc.returncode is not None and isinstance(pid, int):
            forget_pid(registry, pid)
    return (
        proc.returncode or 0,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


def _as_count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _parse_envelope(stdout: str) -> dict[str, Any] | None:
    raw = stdout.strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_claude_stream_event(line: str) -> tuple[str | None, dict[str, Any] | None]:
    """Extract `(text_delta, result_envelope)` from one Claude `stream-json` NDJSON line."""
    raw = line.strip()
    if not raw.startswith("{"):
        return None, None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    etype = str(obj.get("type") or "")
    if etype == "result":
        return None, obj
    if etype == "stream_event":
        ev = obj.get("event")
        if isinstance(ev, dict) and ev.get("type") == "content_block_delta":
            delta = ev.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "text_delta":
                txt = delta.get("text")
                if isinstance(txt, str) and txt:
                    return txt, None
    delta = obj.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("text"), str) and delta["text"]:
        return str(delta["text"]), None
    return None, None


def _summarize_tool_input(raw: Any) -> str:
    if isinstance(raw, dict):
        for key in ("file_path", "path", "command", "query", "rel_path", "pattern", "url"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:120]
        for val in raw.values():
            if isinstance(val, str) and val.strip():
                return val.strip()[:120]
    elif isinstance(raw, str):
        return raw.strip()[:120]
    return ""


def _parse_claude_stream_meta_event(line: str) -> dict[str, Any] | None:
    """Extract metadata/tool/rate-limit/subagent event from a Claude `stream-json` line."""
    raw = line.strip()
    if not raw.startswith("{"):
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    etype = str(obj.get("type") or "")
    subtype = str(obj.get("subtype") or "")
    if etype == "system" and subtype == "init":
        tools = obj.get("tools")
        mcps = obj.get("mcp_servers")
        return {
            "type": "init",
            "model": str(obj.get("model") or ""),
            "tools_count": len(tools) if isinstance(tools, list) else 0,
            "mcp_servers": [
                str(m.get("name") or m) if isinstance(m, dict) else str(m)
                for m in (mcps if isinstance(mcps, list) else [])
            ],
        }
    if etype == "system" and subtype == "api_retry":
        return {
            "type": "api_retry",
            "attempt": obj.get("attempt") or 1,
            "error": str(obj.get("error") or obj.get("message") or "retrying API request")[:160],
        }
    if etype == "rate_limit_event":
        raw_info = obj.get("rate_limit_info")
        info: dict[str, Any] = raw_info if isinstance(raw_info, dict) else obj
        util = info.get("utilization")
        pct = 0.0
        if isinstance(util, (int, float)) and not isinstance(util, bool):
            pct = round(float(util) * 100.0 if float(util) <= 1.0 else float(util), 1)
        window = str(info.get("rateLimitType") or info.get("window") or "session")
        resets = str(info.get("resetsAt") or info.get("resets_at") or "")
        return {"type": "rate_limit", "window": window, "pct": pct, "resets_at": resets}
    if etype == "stream_event":
        ev = obj.get("event")
        if isinstance(ev, dict) and ev.get("type") == "content_block_start":
            cb = ev.get("content_block")
            if isinstance(cb, dict) and cb.get("type") == "tool_use":
                name = str(cb.get("name") or "tool")
                return {
                    "type": "subagent" if name in ("Agent", "Task") else "tool_use",
                    "tool_name": name,
                    "summary": _summarize_tool_input(cb.get("input")),
                }
    if etype == "assistant":
        msg = obj.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = str(block.get("name") or "tool")
                    return {
                        "type": "subagent" if name in ("Agent", "Task") else "tool_use",
                        "tool_name": name,
                        "summary": _summarize_tool_input(block.get("input")),
                    }
    return None


def _claude_usage(parsed: dict[str, Any], *, auth_mode: AuthMode) -> dict[str, Any]:
    """Normalise Claude Code token usage and cost from a `--output-format json` result.

    ``modelUsage`` is preferred: it covers every model the run billed (including Claude
    Code's background Haiku calls and sub-agents), whereas top-level ``usage`` covers only
    the main loop and is zeroed on some error results (e.g. ``error_max_budget_usd``).
    Anthropic reports ``input_tokens`` *excluding* cache reads and writes, so prompt tokens
    are the sum of all three, matching LiteLLM's convention that ``cached_tokens`` is a
    subset of ``prompt_tokens``.
    """
    input_tokens = cache_read = cache_write = output = thinking = 0
    reported = False
    model_usage = parsed.get("modelUsage")
    if isinstance(model_usage, dict):
        for entry in model_usage.values():
            if not isinstance(entry, dict):
                continue
            reported = True
            input_tokens += _as_count(entry.get("inputTokens"))
            cache_read += _as_count(entry.get("cacheReadInputTokens"))
            cache_write += _as_count(entry.get("cacheCreationInputTokens"))
            output += _as_count(entry.get("outputTokens"))
            thinking += _as_count(entry.get("thinkingTokens"))
    if not reported:
        raw_usage = parsed.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        if usage:
            reported = True
            input_tokens = _as_count(usage.get("input_tokens"))
            cache_read = _as_count(usage.get("cache_read_input_tokens"))
            cache_write = _as_count(usage.get("cache_creation_input_tokens"))
            output = _as_count(usage.get("output_tokens"))
            details = usage.get("output_tokens_details")
            if isinstance(details, dict):
                thinking = _as_count(details.get("thinking_tokens"))

    prompt_tokens = input_tokens + cache_read + cache_write
    raw = parsed.get("total_cost_usd")
    raw_cost = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None
    cost_usd: float | None = None
    api_cost_usd: float | None = None
    cost_source: CostSource = "unavailable"
    if auth_mode == "api_key":
        if raw_cost is not None:
            cost_usd = round(raw_cost, 6)
            cost_source = "reported"
    else:
        # Flat-rate Pro/Max subscription or OAuth token: keep `cost_usd` None rather than zeroing.
        # Claude Code still prices the tokens at API rates; keep that only as an estimate.
        cost_source = "subscription"
        if raw_cost is not None:
            api_cost_usd = round(raw_cost, 6)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": output,
        "cached_tokens": cache_read,
        "reasoning_tokens": thinking,
        "total_tokens": prompt_tokens + output,
        "cost_usd": cost_usd,
        "cost_source": cost_source,
        "api_cost_usd": api_cost_usd,
        "usage_reported": reported,
    }


def _extract_claude_text_and_usage(
    stdout: str, *, auth_mode: AuthMode
) -> tuple[str, dict[str, Any]]:
    raw = stdout.strip()
    if not raw:
        return "", {}
    parsed = _parse_envelope(raw)
    if parsed is None:
        try:
            return json.dumps(json.loads(raw)), {}
        except json.JSONDecodeError:
            return raw, {}

    if parsed.get("structured_output") is not None:
        so = parsed["structured_output"]
        text = so if isinstance(so, str) else json.dumps(so)
    elif parsed.get("result") is not None:
        res = parsed["result"]
        text = res if isinstance(res, str) else json.dumps(res)
    else:
        text = raw
    return text, _claude_usage(parsed, auth_mode=auth_mode)


def _claude_failure(
    *, role: str, rc: int, stdout: str, stderr: str, auth_mode: AuthMode
) -> HarnessError:
    """Turn a failed `claude -p` run into a typed error that keeps its billed usage.

    On failure the CLI exits non-zero, leaves stderr empty, and prints the JSON result with
    ``is_error``, ``api_error_status``/``api_error_type`` and either ``result`` (the error
    text) or ``errors`` (e.g. ``error_max_budget_usd``). Classify from those fields, never
    from the raw JSON blob, whose UUIDs can contain strings such as ``401``.
    """
    parsed = _parse_envelope(stdout)
    usage: dict[str, Any] = {}
    status: Any = None
    error_type = ""
    if parsed is None:
        msg = stderr.strip() or stdout.strip() or f"claude exited with code {rc}"
        is_auth = any(marker in msg.lower() for marker in _AUTH_ERROR_MARKERS)
    else:
        usage = _claude_usage(parsed, auth_mode=auth_mode)
        errors = parsed.get("errors")
        parts = [str(parsed.get("result") or "").strip(), stderr.strip()]
        if isinstance(errors, list):
            parts.extend(str(e) for e in errors)
        subtype = str(parsed.get("subtype") or "")
        if subtype and subtype != "success":
            parts.append(f"subtype={subtype}")
        msg = "; ".join(p for p in parts if p) or f"claude exited with code {rc}"
        status = parsed.get("api_error_status")
        error_type = str(parsed.get("api_error_type") or "")
        is_auth = status in (401, 403) or error_type in (
            "authentication_error",
            "permission_error",
        )
        if not is_auth and parsed.get("api_error_status") is None and not parsed.get("errors"):
            is_auth = any(marker in msg.lower() for marker in _AUTH_ERROR_MARKERS)
    if is_auth:
        return HarnessAuthError(
            f"Claude Code authentication required for role '{role}': {msg}. "
            "Run `claude auth login` or set `auth: api` with `ANTHROPIC_API_KEY`.",
            usage=usage,
        )
    # The API status decides when the CLI reports one; the text only when it doesn't.
    if status == 429 or error_type == "rate_limit_error":
        DEFAULT_QUOTA_GUARD.record_cooldown("claude", msg)
    elif status is None:
        DEFAULT_QUOTA_GUARD.record_quota_error("claude", msg)
    return HarnessError(f"Claude Code failed for role '{role}' (exit={rc}): {msg}", usage=usage)


class ClaudeCodeAdapter(HarnessAdapter):
    """Read-only harness adapter wrapping the `claude` CLI."""

    provider = "claude_code"

    def __init__(self, *, runner: CLIRunner | None = None) -> None:
        self._runner = runner

    def _find_binary(self) -> str | None:
        which_fn = self._runner.which if self._runner is not None else shutil.which
        return resolve_cli_binary("claude", which_fn=which_fn)

    async def _exec(
        self,
        args: list[str],
        *,
        env: dict[str, str],
        timeout_seconds: float,
        cwd: Path | None = None,
        input_text: str | None = None,
        paused_seconds: Callable[[], float] | None = None,
    ) -> tuple[int, str, str]:
        if self._runner is not None:
            is_probe = any(flag in args for flag in ("--version", "--help", "auth"))
            if not is_probe:
                cooldown_reason = DEFAULT_QUOTA_GUARD.is_in_cooldown("claude")
                if cooldown_reason:
                    raise HarnessError(f"Claude Code is in quota cooldown: {cooldown_reason}")
            return await run_streaming_or_raise(
                args,
                env=env,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                input_text=input_text,
                paused_seconds=paused_seconds,
                cli_name="Claude Code CLI",
                runner=self._runner,
            )
        kw: dict[str, Any] = {}
        if cwd is not None:
            kw["cwd"] = cwd
        if input_text is not None:
            kw["input_text"] = input_text
        if paused_seconds is not None:
            kw["paused_seconds"] = paused_seconds
        return await _run_cli(args, env=env, timeout_seconds=timeout_seconds, **kw)

    async def _version(self, binary: str, env: dict[str, str] | None = None) -> str | None:
        run_env = _claude_env() if env is None else env

        async def _probe() -> str | None:
            try:
                rc, out, _ = await self._exec(
                    [binary, "--version"], env=run_env, timeout_seconds=5.0
                )
                if rc == 0 and out.strip():
                    return out.strip().splitlines()[0]
            except Exception:
                pass
            return None

        if self._runner is not None:
            return await _probe()
        return await cached_binary_version(binary, _probe)

    async def check_auth(self, auth: str | None = None) -> AuthStatus:
        status = await self._check_auth_status(auth)
        source, warning = claude_auth_source(auth, status)
        return status.model_copy(update={"auth_source": source, "env_override_warning": warning})

    async def _check_auth_status(self, auth: str | None = None) -> AuthStatus:
        binary = self._find_binary()
        if not binary:
            return AuthStatus(
                provider=self.provider,
                available=False,
                authenticated=False,
                details="`claude` CLI binary not found on PATH.",
                login_hint=(
                    "Install with `npm install -g @anthropic-ai/claude-code` then run "
                    "`claude auth login` (Pro/Max+), or configure Judge on `agy` "
                    "(`claude-opus-5-5-high`)."
                ),
            )

        env = _claude_env(auth)
        version = await self._version(binary, env)
        auth_mode = _resolved_auth_mode(auth, env)

        if auth == "api":
            has_api = bool(env.get("ANTHROPIC_API_KEY"))
            return AuthStatus(
                provider=self.provider,
                available=True,
                authenticated=has_api,
                auth_mode="api_key",
                binary_path=binary,
                version=version,
                details=(
                    "ANTHROPIC_API_KEY configured (`auth: api`)."
                    if has_api
                    else "`auth: api` configured but ANTHROPIC_API_KEY is missing."
                ),
                login_hint=(
                    ""
                    if has_api
                    else "Set ANTHROPIC_API_KEY or switch `auth: subscription`."
                ),
            )

        try:
            # Prints JSON (`loggedIn`, `authMethod`, ...); exits 0 if logged in, 1 if not.
            rc, out, err = await self._exec(
                [binary, "auth", "status"], env=env, timeout_seconds=15.0
            )
        except HarnessError as exc:
            rc, out, err = 1, "", str(exc)
        combined = f"{out}\n{err}".strip()
        status_json = _parse_envelope(out)
        auth_method = ""
        if status_json is not None and "loggedIn" in status_json:
            logged_in = rc == 0 and status_json.get("loggedIn") is True
            auth_method = str(status_json.get("authMethod") or "")
        else:
            lowered = combined.lower()
            logged_in = rc == 0 and not (
                "not logged" in lowered or '"loggedin":false' in lowered.replace(" ", "")
            )
        if logged_in:
            if auth_method == "api_key":
                # Something other than ANTHROPIC_API_KEY (stripped above), e.g. an
                # `apiKeyHelper` setting, would bill these runs to the API, not the plan.
                return AuthStatus(
                    provider=self.provider,
                    available=True,
                    authenticated=True,
                    auth_mode="api_key",
                    binary_path=binary,
                    version=version,
                    details=(
                        "Claude Code is signed in with an API key (authMethod=api_key) even "
                        f"though `auth: {auth or 'subscription'}` is configured; runs will be "
                        "billed per token."
                    ),
                    login_hint="Run `claude auth login` with your Pro/Max account, or set "
                    "`auth: api` to accept API billing.",
                )
            return AuthStatus(
                provider=self.provider,
                available=True,
                authenticated=True,
                auth_mode=auth_mode,
                binary_path=binary,
                version=version,
                details=(
                    f"Claude Code signed in (authMethod={auth_method})."
                    if auth_method
                    else combined or f"Claude Code authenticated ({auth_mode})."
                ),
            )

        if env.get("CLAUDE_CODE_OAUTH_TOKEN"):
            return AuthStatus(
                provider=self.provider,
                available=True,
                authenticated=True,
                auth_mode="oauth_token",
                binary_path=binary,
                version=version,
                details="CLAUDE_CODE_OAUTH_TOKEN configured (`auth: oauth_token`).",
            )

        return AuthStatus(
            provider=self.provider,
            available=True,
            authenticated=False,
            auth_mode=auth_mode,
            binary_path=binary,
            version=version,
            details=combined or "Claude Code CLI is not signed in.",
            login_hint=(
                "Run `claude auth login` (Pro/Max+), or export `CLAUDE_CODE_OAUTH_TOKEN`."
            ),
        )

    async def run_structured(
        self,
        *,
        role: str,
        model: str,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float = 300.0,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        tools: list[str] | None = None,
        cwd: Path | None = None,
        effort: str | None = None,
    ) -> HarnessInvocationResult:
        """Execute a strictly read-only evaluation (`--tools ""` or `--tools Read,Grep,Glob`)."""
        binary = self._find_binary()
        if not binary:
            raise HarnessUnavailableError(
                "Claude Code CLI (`claude`) is not installed on PATH. "
                "Install it or switch Judge to `antigravity` (`claude-opus-5-5-high`)."
            )

        if effort is not None and effort not in ALLOWED_EFFORT_LEVELS:
            raise ValueError(
                f"Unsupported Claude Code effort level '{effort}'; expected one of "
                f"{sorted(ALLOWED_EFFORT_LEVELS)}"
            )

        if tools is not None:
            disallowed = [t for t in tools if t not in ALLOWED_READONLY_TOOLS]
            if disallowed:
                raise ValueError(
                    f"ClaudeCodeAdapter is strictly read-only; disallowed tools: {disallowed}"
                )
            tools_arg = ",".join(tools)
        else:
            tools_arg = ""

        env = _claude_env(auth)
        auth_mode = _resolved_auth_mode(auth, env)
        version = await self._version(binary, env)
        prompt_text = f"SYSTEM INSTRUCTIONS:\n{system.strip()}\n\nUSER REQUEST:\n{user.strip()}"
        # The prompt goes in on stdin (`claude -p` with no positional prompt reads it, up to
        # 10 MB): judge/supervisor prompts embed app code and can exceed the per-argument
        # argv limit (128 KiB on Linux).
        isolation = (
            await role_isolation_args(binary, env, runner=self._runner)
            if self._runner is not None
            else await role_isolation_args(binary, env)
        )
        args = [
            binary,
            "-p",
            *isolation,
            "--model",
            model,
            *(["--effort", effort] if effort is not None else []),
            "--output-format",
            "json",
            "--tools",
            tools_arg,
            "--no-session-persistence",
        ]
        if json_schema is not None:
            args.extend(["--json-schema", json.dumps(json_schema)])
        if max_budget_usd is not None:
            # `g` keeps small caps exact (`.2f` would turn 0.004 into "0.00").
            args.extend(["--max-budget-usd", format(max_budget_usd, "g")])

        started = time.monotonic()
        rc, out, err = await self._exec(
            args, env=env, timeout_seconds=timeout_seconds, cwd=cwd, input_text=prompt_text
        )
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)

        envelope = _parse_envelope(out)
        if rc != 0 or (envelope is not None and envelope.get("is_error") is True):
            raise _claude_failure(role=role, rc=rc, stdout=out, stderr=err, auth_mode=auth_mode)

        text, usage = _extract_claude_text_and_usage(out, auth_mode=auth_mode)
        if not text.strip():
            raise HarnessError(
                f"Claude Code returned empty output for role '{role}'.", usage=usage
            )

        return HarnessInvocationResult(
            text=text.strip(),
            used_model=model,
            harness=self.provider,
            harness_version=version,
            auth_mode=auth_mode,
            elapsed_ms=elapsed_ms,
            exit_code=rc,
            **usage,
        )

    async def run_workspace_task(
        self,
        *,
        role: str,
        model: str,
        prompt_text: str,
        app_dir: Path,
        timeout_seconds: float = 600.0,
        sandbox: bool = True,
        skill_dirs: list[Path] | None = None,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        effort: str | None = None,
    ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
        """Build or edit workspace files inside `app_dir` using file-only tools (`acceptEdits`)."""
        del skill_dirs
        if role != "builder":
            raise ValueError(
                "ClaudeCodeAdapter.run_workspace_task is only permitted for role 'builder'."
            )
        if effort is not None and effort not in ALLOWED_EFFORT_LEVELS:
            raise ValueError(
                f"Unsupported Claude Code effort level '{effort}'; expected one of "
                f"{sorted(ALLOWED_EFFORT_LEVELS)}"
            )
        binary = self._find_binary()
        if not binary:
            raise HarnessUnavailableError(
                "Claude Code CLI (`claude`) is not installed on PATH. "
                "Install it or configure a different builder offload target."
            )

        env = _claude_env(auth)
        auth_mode = _resolved_auth_mode(auth, env)
        version = await self._version(binary, env)
        app_dir.mkdir(parents=True, exist_ok=True)
        resolved_app_dir = app_dir.resolve()
        before_hashes = snapshot_file_hashes(resolved_app_dir)
        before_git = snapshot_git_status(resolved_app_dir)

        tools_csv = ",".join(ALLOWED_WORKSPACE_TOOLS)
        isolation = (
            await role_isolation_args(binary, env, runner=self._runner)
            if self._runner is not None
            else await role_isolation_args(binary, env)
        )
        args = [
            binary,
            "-p",
            *isolation,
            "--model",
            model,
            *(["--effort", effort] if effort is not None else []),
            "--output-format",
            "json",
            "--permission-mode",
            "acceptEdits",
            *(["--restricted"] if sandbox else []),
            "--tools",
            tools_csv,
            "--no-session-persistence",
        ]
        if max_budget_usd is not None:
            args.extend(["--max-budget-usd", format(max_budget_usd, "g")])

        started = time.monotonic()
        rc, out, err = await self._exec(
            args,
            env=env,
            timeout_seconds=timeout_seconds,
            cwd=resolved_app_dir,
            input_text=prompt_text,
        )
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)

        envelope = _parse_envelope(out)
        if rc != 0 or (envelope is not None and envelope.get("is_error") is True):
            raise _claude_failure(role=role, rc=rc, stdout=out, stderr=err, auth_mode=auth_mode)

        text, usage = _extract_claude_text_and_usage(out, auth_mode=auth_mode)
        escaped_paths = find_git_changes_outside_app(resolved_app_dir, before_git)
        if escaped_paths:
            raise HarnessError(
                f"Harness modified files outside '{app_dir}': {', '.join(escaped_paths)}",
                usage=usage,
            )

        build_result = capture_workspace_build_result(
            resolved_app_dir,
            before_hashes,
            summary=text or f"Workspace built by claude_code ({model})",
            harness=self.provider,
            harness_version=version,
            model=model,
            exit_code=rc,
        )
        invocation = HarnessInvocationResult(
            text=text.strip() or build_result.summary,
            used_model=model,
            harness=self.provider,
            harness_version=version,
            auth_mode=auth_mode,
            elapsed_ms=elapsed_ms,
            exit_code=rc,
            **usage,
        )
        return build_result, invocation

    async def run_chat_turn(
        self,
        *,
        model: str,
        prompt_text: str,
        cwd: Path,
        session_id: str | None = None,
        tools: list[str] | None = None,
        permission_mode: str = "acceptEdits",
        sandbox: bool = True,
        timeout_seconds: float = 300.0,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        effort: str | None = None,
        add_dirs: list[Path] | None = None,
        approver: ApprovalHandler | None = None,
        allowed_tools: list[str] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        extra_mcp_servers: dict[str, dict[str, Any]] | None = None,
        fallback_context: str | None = None,
        idle_timeout_seconds: float | None = None,
        disallowed_tools: list[str] | None = None,
    ) -> tuple[str, str | None, HarnessInvocationResult]:
        """Run one interactive chat turn through `claude -p`, optionally resuming `session_id`.

        `idle_timeout_seconds` (streaming turns): stop Claude after that long without output,
        however long the turn has run; `timeout_seconds` caps the whole turn.

        With `approver`, `Bash`, `WebFetch` and `WebSearch` may be offered: every use that
        Claude's own rules don't allow (`allowed_tools`, its read-only command set) is sent to
        `approver` through `--permission-prompt-tool` while Claude waits, and the time spent
        waiting doesn't count against `timeout_seconds`.
        """
        if effort is not None and effort not in ALLOWED_EFFORT_LEVELS:
            raise ValueError(
                f"Unsupported Claude Code effort level '{effort}'; expected one of "
                f"{sorted(ALLOWED_EFFORT_LEVELS)}"
            )
        binary = self._find_binary()
        if not binary:
            raise HarnessUnavailableError("Claude Code CLI (`claude`) is not installed on PATH.")
        cooldown_reason = DEFAULT_QUOTA_GUARD.is_in_cooldown("claude")
        if cooldown_reason:
            raise HarnessError(f"Claude Code is in quota cooldown: {cooldown_reason}")

        env = _claude_env(auth)
        auth_mode = _resolved_auth_mode(auth, env)
        version = await self._version(binary, env)
        selected_tools = list(tools) if tools is not None else list(ALLOWED_WORKSPACE_TOOLS)
        permitted = set(ALLOWED_WORKSPACE_TOOLS) | (
            set(APPROVED_TOOLS) if approver is not None else set()
        )
        disallowed = [t for t in selected_tools if t not in permitted]
        if disallowed:
            raise ValueError(f"ClaudeCodeAdapter.run_chat_turn disallowed tools: {disallowed}")
        if allowed_tools and any(t in APPROVED_TOOLS for t in allowed_tools):
            raise ValueError("Commands and web tools need the user's approval; don't pre-allow.")

        use_stream = on_text_delta is not None or on_event is not None

        def _build_args(sid: str | None) -> list[str]:
            cmd = [
                binary,
                "-p",
                "--model",
                model,
                *(["--effort", effort] if effort is not None else []),
                *(["--resume", sid] if sid else []),
                "--output-format",
                "stream-json" if use_stream else "json",
                *(["--verbose", "--include-partial-messages"] if use_stream else []),
                "--permission-mode",
                permission_mode,
                *(["--allowedTools", ",".join(allowed_tools)] if allowed_tools else []),
                *(["--disallowedTools", *disallowed_tools] if disallowed_tools else []),
                *(["--restricted"] if sandbox else []),
                "--tools",
                ",".join(selected_tools),
            ]
            if max_budget_usd is not None:
                cmd.extend(["--max-budget-usd", format(max_budget_usd, "g")])
            for directory in add_dirs or []:
                cmd.extend(["--add-dir", str(Path(directory).expanduser().resolve())])
            return cmd

        async def _invoke(
            sid: str | None, turn_input: str
        ) -> tuple[int, str, str, dict[str, Any] | None, str]:
            cmd = _build_args(sid)
            run_env = dict(env)
            stream_deltas: list[str] = []
            result_env: dict[str, Any] | None = None

            def _on_line(line: str) -> None:
                nonlocal result_env
                delta_txt, res_obj = _parse_claude_stream_event(line)
                if delta_txt:
                    stream_deltas.append(delta_txt)
                    if on_text_delta is not None:
                        on_text_delta(delta_txt)
                if on_event is not None:
                    meta_ev = _parse_claude_stream_meta_event(line)
                    if meta_ev is not None:
                        on_event(meta_ev)
                if res_obj is not None:
                    result_env = res_obj

            async with contextlib.AsyncExitStack() as stack:
                paused: Callable[[], float] | None = None
                if approver is not None:
                    bridge = await stack.enter_async_context(
                        ApprovalBridge(approver, extra_mcp_servers=extra_mcp_servers)
                    )
                    cmd.extend(bridge.claude_args())
                    run_env = {**run_env, **bridge.claude_env()}

                    def _paused() -> float:
                        return bridge.waiting_seconds

                    paused = _paused
                elif extra_mcp_servers:
                    mcp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="atlas-mcp-"))
                    cfg_file = Path(mcp_dir) / "mcp.json"
                    fd = os.open(cfg_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        json.dump({"mcpServers": extra_mcp_servers}, fh)
                    cmd.extend(["--mcp-config", str(cfg_file)])
                if use_stream:
                    rc_i, out_i, err_i = await run_streaming_or_raise(
                        cmd,
                        env=run_env,
                        cwd=cwd.resolve(),
                        timeout_seconds=timeout_seconds,
                        idle_timeout_seconds=idle_timeout_seconds,
                        input_text=turn_input,
                        paused_seconds=paused,
                        on_stdout_line=_on_line,
                        cli_name="Claude Code CLI",
                        runner=self._runner,
                        stream_fn=run_streaming_lines,
                    )
                else:
                    rc_i, out_i, err_i = await self._exec(
                        cmd,
                        env=run_env,
                        timeout_seconds=timeout_seconds,
                        cwd=cwd.resolve(),
                        input_text=turn_input,
                        paused_seconds=paused,
                    )
            return rc_i, out_i, err_i, result_env, "".join(stream_deltas)

        started = time.monotonic()
        resumed_fresh = False
        rc, out, err, stream_env, streamed_text = await _invoke(session_id, prompt_text)
        envelope = stream_env if stream_env is not None else _parse_envelope(out)
        if session_id and (rc != 0 or (envelope is not None and envelope.get("is_error") is True)):
            result_msg = str(envelope.get("result") or "") if isinstance(envelope, dict) else ""
            if CLAUDE_CONVERSATION_NOT_FOUND in f"{err}\n{result_msg}\n{out}":
                resumed_fresh = True
                retry_prompt = (
                    f"{fallback_context}\n\nUSER REQUEST:\n{prompt_text}"
                    if fallback_context
                    else prompt_text
                )
                rc, out, err, stream_env, streamed_text = await _invoke(None, retry_prompt)
                envelope = stream_env if stream_env is not None else _parse_envelope(out)
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)

        if rc != 0 or (envelope is not None and envelope.get("is_error") is True):
            err_payload = json.dumps(envelope) if stream_env is not None else out
            raise _claude_failure(
                role="chat_driver", rc=rc, stdout=err_payload, stderr=err, auth_mode=auth_mode
            )

        parse_src = json.dumps(envelope) if stream_env is not None else out
        text, usage = _extract_claude_text_and_usage(parse_src, auth_mode=auth_mode)
        if not text.strip() and streamed_text.strip():
            text = streamed_text
        if not text.strip():
            raise HarnessError("Claude Code returned empty output for chat turn.", usage=usage)
        next_sid = (
            str(envelope["session_id"])
            if isinstance(envelope, dict) and isinstance(envelope.get("session_id"), str)
            else session_id
        )
        invocation = HarnessInvocationResult(
            text=text.strip(),
            used_model=model,
            harness=self.provider,
            harness_version=version,
            auth_mode=auth_mode,
            elapsed_ms=elapsed_ms,
            exit_code=rc,
            resumed_fresh=resumed_fresh,
            **usage,
        )
        return text.strip(), next_sid, invocation

    async def run_review_task(
        self,
        *,
        role: str,
        model: str,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        cwd: Path,
        approver: ApprovalHandler,
        add_dirs: list[Path] | None = None,
        timeout_seconds: float = 600.0,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        read_only: bool = False,
    ) -> HarnessInvocationResult:
        """A role call (e.g. a `/supervise` reviewer) with full tools in a copy (`cwd`).

        Edits land in the copy; commands and web pages go to `approver` live through
        `--permission-prompt-tool`. `--safe-mode` would switch that MCP server off, so the
        call is kept apart from the user's setup with `--restricted --strict-mcp-config`
        and `--no-session-persistence` instead (docs/SUPERVISE_SESSION_DESIGN.md).
        """
        binary = self._find_binary()
        if not binary:
            raise HarnessUnavailableError("Claude Code CLI (`claude`) is not installed on PATH.")
        cooldown_reason = DEFAULT_QUOTA_GUARD.is_in_cooldown("claude")
        if cooldown_reason:
            raise HarnessError(f"Claude Code is in quota cooldown: {cooldown_reason}")
        env = _claude_env(auth)
        auth_mode = _resolved_auth_mode(auth, env)
        version = await self._version(binary, env)
        allowed = ["Read", "Grep", "Glob"] + ([] if read_only else ["Edit", "Write"])
        tools = allowed + ([] if read_only else ["Bash"]) + ["WebFetch", "WebSearch"]
        prompt_text = f"SYSTEM INSTRUCTIONS:\n{system.strip()}\n\nUSER REQUEST:\n{user.strip()}"
        args = [
            binary,
            "-p",
            "--model",
            model,
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(json_schema),
            "--permission-mode",
            "default",
            "--allowedTools",
            ",".join(allowed),
            "--restricted",
            "--tools",
            ",".join(tools),
            "--no-session-persistence",
        ]
        if max_budget_usd is not None:
            args.extend(["--max-budget-usd", format(max_budget_usd, "g")])
        for directory in add_dirs or []:
            args.extend(["--add-dir", str(Path(directory).expanduser().resolve())])

        started = time.monotonic()
        async with ApprovalBridge(approver) as bridge:
            args.extend(bridge.claude_args(strict=True))
            rc, out, err = await self._exec(
                args,
                env={**env, **bridge.claude_env()},
                timeout_seconds=timeout_seconds,
                cwd=cwd.resolve(),
                input_text=prompt_text,
                paused_seconds=lambda: bridge.waiting_seconds,
            )
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        envelope = _parse_envelope(out)
        if rc != 0 or (envelope is not None and envelope.get("is_error") is True):
            raise _claude_failure(role=role, rc=rc, stdout=out, stderr=err, auth_mode=auth_mode)
        text, usage = _extract_claude_text_and_usage(out, auth_mode=auth_mode)
        if not text.strip():
            raise HarnessError(f"Claude Code returned empty output for role '{role}'.", usage=usage)
        return HarnessInvocationResult(
            text=text.strip(),
            used_model=model,
            harness=self.provider,
            harness_version=version,
            auth_mode=auth_mode,
            elapsed_ms=elapsed_ms,
            exit_code=rc,
            **usage,
        )
