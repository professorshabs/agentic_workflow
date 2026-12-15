"""Google Antigravity CLI (`agy`) adapter."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from atlas.engine.policy import agy_readonly_settings
from atlas.schemas import AuthMode, CostSource, WorkspaceBuildResult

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
    resolve_cli_binary,
    run_streaming_lines,
    run_streaming_or_raise,
)
from .quota_guard import DEFAULT_QUOTA_GUARD, agy_concurrency_slot

_AUTH_ERROR_MARKERS = (
    "auth",
    "login",
    "sign in",
    "credential",
    "unauthorized",
    "api key",
    "401",
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def parse_agy_models_output(stdout: str) -> list[tuple[str, str]]:
    """Parse `agy models` stdout into `(model_id, display_label)` pairs.

    Strips ANSI escape sequences and carriage-return spinner frames.
    """
    models: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_line in stdout.splitlines():
        segment = raw_line.split("\r")[-1]
        cleaned = _ANSI_RE.sub("", segment).strip()
        if not cleaned or cleaned.lower().startswith("fetching available models"):
            continue
        match = re.match(r"^([a-z0-9][a-z0-9._:-]+)\s{2,}(.+)$", cleaned)
        if match:
            mid, label = match.group(1).strip(), match.group(2).strip()
        elif re.match(r"^(?:gemini|claude|orchestrator)[a-z0-9._:-]*$", cleaned):
            mid, label = cleaned, cleaned
        else:
            continue
        if mid not in seen:
            seen.add(mid)
            models.append((mid, label))
    return models


_AGY_API_KEY_NAMES = {"GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTIGRAVITY_API_KEY"}
_NO_TOOLS_SETTINGS: dict[str, Any] = {
    "agentMode": "",
    "toolPermission": "strict",
    "allowNonWorkspaceAccess": False,
    "disableSlashCommands": True,
    "permissions": {
        "deny": [
            "command(*)",
            "read_file(*)",
            "write_file(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(*)",
        ]
    },
}
_READ_ONLY_SETTINGS: dict[str, Any] = agy_readonly_settings()


def _antigravity_env(auth: str | None = None) -> dict[str, str]:
    """Scope agy's environment to Google credentials, with a billing guard.

    Atlas (and LiteLLM on import) load `.env` into the process, so a `GEMINI_API_KEY` kept
    there for other tools would otherwise reach `agy` and get every call logged as
    `api_key`. Like the Claude guard, API keys are passed only with `auth: api`; otherwise
    `agy` runs on its cached interactive login.
    """
    normalized = (auth or "subscription").strip().lower()
    drop = set() if normalized == "api" else set(_AGY_API_KEY_NAMES)
    return scoped_subprocess_env(
        ("GEMINI_", "GOOGLE_", "ANTIGRAVITY_"), {"NO_COLOR"}, drop_names=drop
    )


def _agy_auth_mode(env: dict[str, str]) -> AuthMode:
    if any(env.get(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTIGRAVITY_API_KEY")):
        return "api_key"
    return "cached_login"


async def _run_agy(
    args: list[str],
    *,
    env: dict[str, str],
    timeout_seconds: float,
    cwd: Path | None = None,
    runner: CLIRunner | None = None,
) -> tuple[int, str, str]:
    is_probe = any(flag in args for flag in ("--version", "--help", "models"))
    if not is_probe:
        cooldown_reason = DEFAULT_QUOTA_GUARD.is_in_cooldown("agy")
        if cooldown_reason:
            raise HarnessError(f"Antigravity CLI is in quota cooldown: {cooldown_reason}")
    async with agy_concurrency_slot():
        return await run_streaming_or_raise(
            args,
            env=env,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            cli_name="Antigravity CLI",
            runner=runner,
            timeout_unit="s",
        )


def _as_count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _first_count(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        if usage.get(key) is not None:
            return _as_count(usage.get(key))
    return 0


def _parse_json_dict(stdout: str) -> dict[str, Any] | None:
    raw = stdout.strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


_AGY_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "total_tokens",
)


def _merge_agy_continuation_usage(
    first_usage: dict[str, Any],
    second_usage: dict[str, Any],
    *,
    same_conversation: bool,
) -> dict[str, int]:
    """Merge token counts across an `agy` denied-action continuation nudge.

    Live `agy 1.5.15 --conversation <id>` returns cumulative conversation totals on the
    continuation turn; taking `second_usage` directly avoids double-counting Turn 1 while
    still summing non-cumulative per-turn envelopes (e.g. fresh conversations or unit mocks).
    """
    f = {k: int(first_usage.get(k) or 0) for k in _AGY_USAGE_KEYS}
    s = {k: int(second_usage.get(k) or 0) for k in _AGY_USAGE_KEYS}
    if f["total_tokens"] == 0 and (f["prompt_tokens"] or f["completion_tokens"]):
        f["total_tokens"] = f["prompt_tokens"] + f["completion_tokens"]
    if s["total_tokens"] == 0 and (s["prompt_tokens"] or s["completion_tokens"]):
        s["total_tokens"] = s["prompt_tokens"] + s["completion_tokens"]
    is_cumulative = (
        same_conversation
        and s["total_tokens"] > 0
        and s["total_tokens"] >= f["total_tokens"]
        and s["prompt_tokens"] >= f["prompt_tokens"]
        and s["completion_tokens"] >= f["completion_tokens"]
        and s["cached_tokens"] >= f["cached_tokens"]
        and s["reasoning_tokens"] >= f["reasoning_tokens"]
    )
    if is_cumulative:
        return s
    return {k: f[k] + s[k] for k in _AGY_USAGE_KEYS}


def _agy_usage(parsed: dict[str, Any]) -> dict[str, Any]:
    """Map the agy envelope's ``usage`` onto Atlas telemetry fields.

    Documented keys: ``input_tokens`` (includes ``cache_read_tokens``), ``output_tokens``
    (includes ``thinking_tokens``), ``total_tokens`` (= input + output). agy reports no
    cost. Older/alternate key spellings are accepted as fallbacks.
    """
    raw_usage = parsed.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    prompt_tokens = _first_count(
        usage, "input_tokens", "prompt_tokens", "input", "prompt_token_count"
    )
    completion_tokens = _first_count(
        usage, "output_tokens", "completion_tokens", "output", "candidates_token_count"
    )
    cached_tokens = _first_count(
        usage,
        "cache_read_tokens",
        "cached_tokens",
        "cache_read",
        "cached_content_token_count",
        "cache_read_input_tokens",
    )
    reasoning_tokens = _first_count(
        usage, "thinking_tokens", "reasoning_tokens", "thinking", "thoughts_token_count"
    )
    total_tokens = _first_count(usage, "total_tokens", "total", "total_token_count") or (
        prompt_tokens + completion_tokens
    )

    # agy does not emit cost; report real cost only if explicitly included, else None/unavailable.
    raw_cost = parsed.get("cost_usd")
    if raw_cost is None:
        raw_cost = usage.get("cost")
    cost_usd: float | None = None
    cost_source: CostSource = "unavailable"
    if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
        cost_usd = round(float(raw_cost), 6)
        cost_source = "reported"
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "cost_source": cost_source,
        "usage_reported": bool(usage),
    }


def _compact_agy_clauses(stderr: str, detail: str) -> str:
    clauses: list[str] = []
    for raw_line in stderr.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("AGY_ERROR:"):
            payload_raw = line[len("AGY_ERROR:") :].strip()
            try:
                err_obj = json.loads(payload_raw)
            except json.JSONDecodeError:
                err_obj = None
            if isinstance(err_obj, dict):
                short = str(err_obj.get("short_error") or "").strip()
                status = str(err_obj.get("status") or "").strip()
                if short:
                    if status and status.lower() not in short.lower():
                        short = f"{short} [{status}]"
                    clauses.append(short)
                    continue
        for prefix in ("[agy] ", "error: "):
            if line.lower().startswith(prefix):
                line = line[len(prefix) :].strip()
        if line:
            clauses.append(line)

    if detail.strip():
        clauses.append(detail.strip())

    kept: list[str] = []
    for candidate in clauses:
        low = candidate.lower()
        if any(low in existing.lower() for existing in kept):
            continue
        kept = [existing for existing in kept if existing.lower() not in low]
        kept.append(candidate)
    return "; ".join(kept)


def _agy_failure(
    *, role: str, rc: int, stdout: str, stderr: str, action: str = "failed"
) -> HarnessError:
    parsed = _parse_json_dict(stdout)
    usage = _agy_usage(parsed) if parsed is not None else {}
    if parsed is not None:
        detail = str(parsed.get("error") or parsed.get("message") or parsed.get("status") or "")
    else:
        detail = stdout.strip()
    msg = _compact_agy_clauses(stderr, detail) or f"agy exited with code {rc}"
    if any(marker in msg.lower() for marker in _AUTH_ERROR_MARKERS):
        return HarnessAuthError(
            f"Antigravity authentication required for role '{role}': {msg}. "
            "Run `agy` to sign in or set `GEMINI_API_KEY`.",
            usage=usage,
        )
    if rc == 3:
        return HarnessError(
            f"Antigravity CLI timed out for role '{role}' (exit=3): {msg}",
            usage=usage,
        )
    DEFAULT_QUOTA_GUARD.record_quota_error("agy", msg)
    return HarnessError(
        f"Antigravity CLI {action} for role '{role}' (exit={rc}): {msg}", usage=usage
    )


# How headless `agy` reports an action it skipped because it couldn't ask (wording varies by
# version; e.g. "a tool required the "command" permission that headless mode cannot prompt
# for, so it was auto-denied").
_SKIP_MARKERS = re.compile(
    r"auto[- ]?denied|soft[- ]?denied|cannot prompt|can't prompt|denied by permission"
    r"|permission check failed|user denied permission",
    re.IGNORECASE,
)


def agy_skipped_actions(stderr: str, *, limit: int = 5) -> list[str]:
    """Lines of `agy` output saying an action was skipped for lack of an approval."""
    found: list[str] = []
    for line in stderr.splitlines():
        text = line.strip()
        if text and _SKIP_MARKERS.search(text) and text[:200] not in found:
            found.append(text[:200])
            if len(found) >= limit:
                break
    return found


class _AgyStoppedForApproval(HarnessError):
    """agy stopped with no reply after commands it couldn't get approved (`denied`)."""

    def __init__(
        self,
        message: str,
        *,
        usage: dict[str, Any] | None = None,
        denied: list[str],
        conversation_id: str | None,
    ) -> None:
        super().__init__(message, usage=usage)
        self.denied = list(denied)
        self.conversation_id = conversation_id


def _agy_stream_denied_actions(stdout: str, *, limit: int = 5) -> list[str]:
    """Extract denied tool/command labels from `agy --output-format stream-json` output."""
    specific: list[str] = []
    generic: list[str] = []
    for line in stdout.splitlines():
        obj = _json_line(line)
        if obj is None:
            continue
        etype, payload = _agy_stream_parts(obj)
        if etype == "step_update":
            info = payload.get("tool_info")
            if not isinstance(info, dict):
                continue
            err = info.get("error")
            err_msg = str(err.get("message") or "") if isinstance(err, dict) else str(err or "")
            if not err_msg or not _SKIP_MARKERS.search(err_msg):
                continue
            tool_name = str(payload.get("tool_name") or info.get("name") or "tool").strip()
            params = info.get("parameters")
            target = _first_text(params.values()) if isinstance(params, dict) else ""
            label = f"{tool_name}: {target}" if target else tool_name
            label = label[:160]
            if label not in specific:
                specific.append(label)
                if len(specific) >= limit:
                    return specific
        elif etype in _STREAM_RESULT_TYPES or "denied_actions" in payload:
            denied = payload.get("denied_actions")
            if isinstance(denied, list):
                for item in denied:
                    if isinstance(item, dict):
                        display = str(item.get("display_name") or "").strip()
                        action = str(item.get("action") or "").strip()
                        label = f"{display} ({action})" if display and action else display or action
                    else:
                        label = str(item).strip()
                    if label and label not in generic:
                        generic.append(label[:160])
    return specific or generic[:limit]


def _agy_envelope_denied_actions(stdout: str, stderr: str, *, limit: int = 5) -> list[str]:
    """Extract denied action labels from an `agy --output-format json` envelope or stderr."""
    parsed = _parse_json_dict(stdout)
    found: list[str] = []
    if parsed is not None:
        raw_denied = parsed.get("denied_actions")
        if isinstance(raw_denied, list):
            for item in raw_denied:
                if isinstance(item, dict):
                    display = str(item.get("display_name") or "").strip()
                    action = str(item.get("action") or "").strip()
                    label = f"{display} ({action})" if display and action else display or action
                else:
                    label = str(item).strip()
                if label and label[:160] not in found:
                    found.append(label[:160])
                    if len(found) >= limit:
                        return found
    for line in agy_skipped_actions(stderr, limit=limit):
        if line not in found:
            found.append(line)
            if len(found) >= limit:
                break
    return found


def _parse_agy_output(stdout: str, *, requested_model: str) -> tuple[str, dict[str, Any]]:
    raw = stdout.strip()
    if not raw:
        return "", {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw, {}

    if not isinstance(parsed, dict):
        return json.dumps(parsed), {}

    usage = _agy_usage(parsed)
    # Check explicit `status` in agy JSON envelope: exit code 0 still occurs on soft-denies.
    raw_status = parsed.get("status")
    if isinstance(raw_status, str) and raw_status.strip().upper() != "SUCCESS":
        err_msg = str(parsed.get("error") or parsed.get("message") or raw_status)
        if any(marker in err_msg.lower() for marker in _AUTH_ERROR_MARKERS):
            raise HarnessAuthError(f"Antigravity authentication required: {err_msg}", usage=usage)
        DEFAULT_QUOTA_GUARD.record_quota_error("agy", err_msg)
        raise HarnessError(f"Antigravity CLI status={raw_status}: {err_msg}", usage=usage)

    text = raw
    if parsed.get("structured_output") is not None:
        so = parsed["structured_output"]
        text = so if isinstance(so, str) else json.dumps(so)
    else:
        for envelope_key in ("response", "result", "text", "output", "content"):
            if parsed.get(envelope_key) is not None:
                val = parsed[envelope_key]
                text = val if isinstance(val, str) else json.dumps(val)
                break

    used_model = str(parsed.get("model") or requested_model)
    conv_id = parsed.get("conversation_id")
    extra_meta = (
        {"conversation_id": str(conv_id)}
        if isinstance(conv_id, str) and conv_id.strip()
        else {}
    )
    return text, {"used_model": used_model, **extra_meta, **usage}


_AGY_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_AGY_FLAG_RE = re.compile(r"--[a-z][a-z0-9-]*")
# `agy --help` flags per binary path. Optional flags (`--effort`, `--add-dir`, `--settings`,
# `stream-json`) are only passed when the installed CLI lists them, so an older `agy`
# keeps working instead of failing on an unknown flag.
_AGY_HELP_FLAGS: dict[str, frozenset[str]] = {}
_AGY_WARNED: set[str] = set()


async def _agy_help_flags(
    binary: str, env: dict[str, str], *, runner: CLIRunner | None = None
) -> frozenset[str]:
    if runner is None:
        cached = _AGY_HELP_FLAGS.get(binary)
        if cached is not None:
            return cached
    try:
        if runner is not None:
            _rc, out, err = await _run_agy(
                [binary, "--help"], env=env, timeout_seconds=10.0, runner=runner
            )
        else:
            _rc, out, err = await _run_agy([binary, "--help"], env=env, timeout_seconds=10.0)
    except HarnessError:
        return frozenset()  # not cached: the next call may succeed
    text = f"{out}\n{err}"
    flags = set(_AGY_FLAG_RE.findall(text))
    if "stream-json" in text:
        flags.add("stream-json")
    found = frozenset(flags)
    if runner is None:
        _AGY_HELP_FLAGS[binary] = found
    return found


def _warn_once(key: str, message: str) -> None:
    if key not in _AGY_WARNED:
        _AGY_WARNED.add(key)
        logging.getLogger("atlas.harnesses.antigravity").warning(message)


async def _agy_optional_args(
    binary: str,
    env: dict[str, str],
    *,
    effort: str | None = None,
    add_dirs: list[Path] | None = None,
    settings_path: Path | None = None,
    runner: CLIRunner | None = None,
) -> list[str]:
    """Extra `agy` flags for the options that were set; empty when none were.

    `agy --help` is only consulted when at least one option is set, so default calls keep
    exactly the argv they had before.
    """
    if effort is None and not add_dirs and settings_path is None:
        return []
    flags = (
        await _agy_help_flags(binary, env, runner=runner)
        if runner is not None
        else await _agy_help_flags(binary, env)
    )
    out: list[str] = []
    if effort is not None:
        level = str(effort).strip().lower()
        if level not in _AGY_EFFORTS:
            _warn_once(f"effort-value:{level}", f"Ignoring unsupported agy effort {effort!r}.")
        elif "--effort" in flags:
            out += ["--effort", level]
        else:
            _warn_once("effort-flag", "This agy has no --effort flag; effort is ignored.")
    for directory in add_dirs or []:
        if "--add-dir" in flags:
            out += ["--add-dir", str(Path(directory).expanduser().resolve())]
        else:
            _warn_once("add-dir-flag", "This agy has no --add-dir flag; extra dirs ignored.")
            break
    if settings_path is not None:
        if "--settings" in flags:
            out += ["--settings", str(Path(settings_path).expanduser().resolve())]
        else:
            _warn_once("settings-flag", "This agy has no --settings flag; settings ignored.")
    return out


_STREAM_TEXT_TYPES = frozenset(
    {"assistant", "message", "text", "delta", "content_block_delta", "step_update"}
)


def _agy_stream_parts(obj: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """`(event type, payload)` of one `stream-json` line.

    agy documents `{"event": "step_update", "conversation_id": ..., "step_update": {...}}`:
    the type is in `event` and the data under a key of the same name (docs/cli/headless.md).
    Flat lines with a `type` field (older builds, test fakes) are their own payload.
    """
    etype = str(obj.get("event") or obj.get("type") or "").lower()
    nested = obj.get(etype) if etype else None
    if isinstance(nested, dict):
        payload = dict(nested)
        if not payload.get("conversation_id") and obj.get("conversation_id"):
            payload["conversation_id"] = obj["conversation_id"]
        return etype, payload
    return etype, obj


def _agy_reply_text(etype: str, payload: dict[str, Any]) -> str:
    """Reply text carried by one stream event ("" for the user's own prompt, tools, results)."""
    if str(payload.get("step_type") or "").lower() == "user_input":
        return ""
    if isinstance(payload.get("text_delta"), str):
        return str(payload["text_delta"])
    if etype in _STREAM_TEXT_TYPES:
        return _stream_event_text(payload)
    return ""


def _json_line(line: str) -> dict[str, Any] | None:
    raw = line.strip()
    if not raw.startswith("{"):
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _extract_agy_stream_delta(line: str) -> str:
    obj = _json_line(line)
    if obj is None:
        return ""
    return _agy_reply_text(*_agy_stream_parts(obj))


def _first_text(values: Any) -> str:
    return next((str(v) for v in values if isinstance(v, str) and v.strip()), "")


def _extract_agy_stream_event_from_parts(
    etype: str, payload: dict[str, Any]
) -> dict[str, Any] | None:
    """Extract normalized init/tool/subagent event from parsed `(etype, payload)`."""
    if etype == "init":
        return {"type": "init", "model": str(payload.get("model") or "")}
    if etype == "step_update":
        sub = payload.get("subagent_info")
        if sub:
            if isinstance(sub, dict):
                agents = sub.get("subagents")
                first = agents[0] if isinstance(agents, list) and agents else {}
                first = first if isinstance(first, dict) else {}
                summary = str(
                    sub.get("name") or sub.get("task") or first.get("role")
                    or first.get("type_name") or sub.get("status") or "subagent"
                )
            else:
                summary = str(sub)
            return {"type": "subagent", "tool_name": "Subagent", "summary": summary[:120]}
        tool_name = str(payload.get("tool_name") or "").strip()
        if tool_name:
            info = payload.get("tool_info")
            summary = ""
            if isinstance(info, dict):
                params = info.get("parameters")
                summary = _first_text(params.values()) if isinstance(params, dict) else ""
                summary = summary or _first_text(
                    v for k, v in info.items() if k not in ("name", "output")
                )
            elif isinstance(info, str):
                summary = info.strip()
            return {"type": "tool_use", "tool_name": tool_name, "summary": summary[:120]}
    return None


def _extract_agy_stream_event(line: str) -> dict[str, Any] | None:
    """Extract normalized init/tool/subagent event from an `agy stream-json` NDJSON line."""
    obj = _json_line(line)
    if obj is None:
        return None
    return _extract_agy_stream_event_from_parts(*_agy_stream_parts(obj))
_STREAM_RESULT_TYPES = frozenset({"result", "final", "done", "complete"})


def _stream_event_text(event: dict[str, Any]) -> str:
    for key in ("text", "delta", "content"):
        value = event.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and isinstance(value.get("text"), str):
            return str(value["text"])
    message = event.get("message")
    if isinstance(message, dict):
        parts = message.get("content")
        if isinstance(parts, str):
            return parts
        if isinstance(parts, list):
            return "".join(
                str(p.get("text") or "") for p in parts if isinstance(p, dict)
            )
    return ""


def _parse_agy_stream(stdout: str, *, requested_model: str) -> tuple[str, dict[str, Any]]:
    """Parse `--output-format stream-json` (NDJSON) output.

    Falls back to the single-envelope JSON parser when the output is not a stream (an
    older binary, or a mock). Prefers the final `result` event; otherwise joins the
    assistant text deltas.
    """
    events = [obj for line in stdout.splitlines() if (obj := _json_line(line)) is not None]
    if len(events) <= 1 and not any("event" in e for e in events):
        return _parse_agy_output(stdout, requested_model=requested_model)

    parts = [_agy_stream_parts(e) for e in events]
    deltas = "".join(_agy_reply_text(etype, payload) for etype, payload in parts)
    conv_id = next(
        (
            str(p.get("conversation_id") or p.get("session_id"))
            for _etype, p in reversed(parts)
            if p.get("conversation_id") or p.get("session_id")
        ),
        None,
    )
    result = next(
        (
            p
            for etype, p in reversed(parts)
            if etype in _STREAM_RESULT_TYPES or "status" in p
        ),
        None,
    )
    text: str = ""
    meta: dict[str, Any] = {}
    if result is not None:
        envelope = json.dumps(result)
        text, meta = _parse_agy_output(envelope, requested_model=requested_model)
        if text == envelope:  # no text field in the result event
            text = ""
    if not text.strip():
        text = deltas
    if conv_id and "conversation_id" not in meta:
        meta["conversation_id"] = conv_id
    meta.setdefault("used_model", requested_model)
    return text, meta


def agy_auth_source(
    auth: str | None,
    status: AuthStatus,
    environ: dict[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Masked `whoami` for agy: API key (only with `auth: api`) or the cached login."""
    env = dict(os.environ) if environ is None else environ
    mode = (auth or "subscription").strip().lower()
    if not status.available:
        return None, None
    set_keys = [k for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTIGRAVITY_API_KEY")
                if str(env.get(k) or "").strip()]
    if mode == "api":
        source = env_credential_source(set_keys[0], env) if set_keys else None
        warning = (
            f"{' and '.join(set_keys)} are all set; agy may not use the one Atlas reports. "
            "Keep only one."
            if len(set_keys) > 1
            else None
        )
        return source, warning
    source = "cached login (agy)" if status.authenticated else None
    warning = (
        f"{', '.join(set_keys)} set in this shell. Atlas drops it for agy role calls "
        f"(`auth: {mode}`), so agy uses its cached login; a plain `agy` here would bill "
        "the key."
        if set_keys
        else None
    )
    return source, warning


class AntigravityCLIAdapter(HarnessAdapter):
    """Harness adapter wrapping Google Antigravity CLI (`agy`)."""

    provider = "antigravity"

    def __init__(self, *, runner: CLIRunner | None = None) -> None:
        self._runner = runner

    def _find_binary(self) -> str | None:
        which_fn = self._runner.which if self._runner is not None else shutil.which
        return resolve_cli_binary("agy", which_fn=which_fn)

    async def _exec(
        self,
        args: list[str],
        *,
        env: dict[str, str],
        timeout_seconds: float,
        cwd: Path | None = None,
    ) -> tuple[int, str, str]:
        kw: dict[str, Any] = {}
        if cwd is not None:
            kw["cwd"] = cwd
        if self._runner is not None:
            kw["runner"] = self._runner
        return await _run_agy(args, env=env, timeout_seconds=timeout_seconds, **kw)

    async def _version(self, binary: str) -> str | None:
        async def _probe() -> str | None:
            try:
                rc, out, _ = await self._exec(
                    [binary, "--version"], env=_antigravity_env(), timeout_seconds=5.0
                )
                if rc == 0 and out.strip():
                    return out.strip().splitlines()[0]
            except Exception:
                pass
            return None

        if self._runner is not None:
            return await _probe()
        return await cached_binary_version(binary, _probe)

    async def list_models(
        self, *, auth: str | None = None, timeout_seconds: float = 10.0
    ) -> list[tuple[str, str]]:
        """Discover available Antigravity models via `agy models` (returns `[]` on error)."""
        binary = self._find_binary()
        if not binary:
            return []
        try:
            rc, out, _ = await self._exec(
                [binary, "models"], env=_antigravity_env(auth), timeout_seconds=timeout_seconds
            )
        except Exception:
            return []
        if rc != 0 or not out.strip():
            return []
        return parse_agy_models_output(out)

    async def check_auth(self, auth: str | None = None) -> AuthStatus:
        status = await self._check_auth_status(auth)
        source, warning = agy_auth_source(auth, status)
        return status.model_copy(update={"auth_source": source, "env_override_warning": warning})

    async def _check_auth_status(self, auth: str | None = None) -> AuthStatus:
        binary = self._find_binary()
        if not binary:
            return AuthStatus(
                provider=self.provider,
                available=False,
                authenticated=False,
                details="`agy` CLI binary not found on PATH.",
                login_hint="Install Google Antigravity CLI (`agy`) and sign in interactively.",
            )

        version = await self._version(binary)
        env = _antigravity_env(auth)
        auth_mode = _agy_auth_mode(env)
        try:
            rc, out, err = await self._exec([binary, "models"], env=env, timeout_seconds=15.0)
        except HarnessError as exc:
            rc, out, err = 1, "", str(exc)
        combined = f"{out}\n{err}".strip()
        if rc == 0 and out.strip():
            return AuthStatus(
                provider=self.provider,
                available=True,
                authenticated=True,
                auth_mode=auth_mode,
                binary_path=binary,
                version=version,
                details="Antigravity CLI authenticated (`agy models` succeeded).",
            )

        return AuthStatus(
            provider=self.provider,
            available=True,
            authenticated=False,
            auth_mode=auth_mode,
            binary_path=binary,
            version=version,
            details=combined or f"`agy models` exited with code {rc}",
            login_hint=(
                "Check the Antigravity API key and CLI connectivity; `agy models` did not "
                "succeed."
                if auth_mode == "api_key"
                else "Run `agy` interactively to sign in, or set `auth: api` on this backend "
                "to pass `GEMINI_API_KEY`."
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
        timeout_seconds: float = 180.0,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        tools: list[str] | None = None,
        cwd: Path | None = None,
        effort: str | None = None,
        mode: str | None = None,
        conversation_id: str | None = None,
        add_dirs: list[Path] | None = None,
        settings_path: Path | None = None,
        allow_changes: bool = False,
    ) -> HarnessInvocationResult:
        """One structured (JSON) role call. Read-only unless `allow_changes`: then `cwd` is a
        copy the model may edit (with `mode="accept-edits"`), e.g. a `/supervise` reviewer
        with full access whose changes come back as a diff."""
        del max_budget_usd
        binary = self._find_binary()
        if not binary:
            raise HarnessUnavailableError("Antigravity CLI (`agy`) is not installed on PATH.")

        version = await self._version(binary)
        env = _antigravity_env(auth)
        constraint = (
            "EXECUTION CONSTRAINT: Respond directly in a single turn with ONLY the requested "
            "JSON object. Do NOT call any tools, read or write files, run shell commands, "
            "search the web, or spawn subagents.\n\n"
            if cwd is None
            else (
                "EXECUTION CONSTRAINT: Work only inside the given folders. Finish by returning "
                "ONLY the requested JSON object.\n\n"
            )
            if allow_changes
            else (
                "EXECUTION CONSTRAINT: You are in strictly read-only review mode. Do NOT "
                "create, edit, or delete files, run mutating commands, or spawn subagents; "
                "return ONLY the requested JSON object.\n\n"
            )
        )
        prompt_text = (
            f"SYSTEM INSTRUCTIONS:\n{constraint}{system.strip()}\n\n"
            f"USER REQUEST:\n{user.strip()}"
        )

        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="atlas-agy-") as tmpdir:
            effective_settings = settings_path
            if effective_settings is None and tools == []:
                lockdown_path = Path(tmpdir) / "no_tools_settings.json"
                lockdown_path.write_text(json.dumps(_NO_TOOLS_SETTINGS), encoding="utf-8")
                effective_settings = lockdown_path
            elif effective_settings is None and not allow_changes and cwd is not None:
                ro_path = Path(tmpdir) / "read_only_settings.json"
                ro_path.write_text(
                    json.dumps(agy_readonly_settings(workspace=cwd)), encoding="utf-8"
                )
                effective_settings = ro_path
            optional = (
                await _agy_optional_args(
                    binary,
                    env,
                    effort=effort,
                    add_dirs=add_dirs,
                    settings_path=effective_settings,
                    runner=self._runner,
                )
                if self._runner is not None
                else await _agy_optional_args(
                    binary, env, effort=effort, add_dirs=add_dirs, settings_path=effective_settings
                )
            )
            # `--disable-slash-commands` disables `--mode plan` (and prints a warning to stderr);
            # read-only enforcement uses `--settings` deny rules instead of `--mode plan`.
            effective_mode = None if mode == "plan" else mode
            schema_args: list[str] = []
            if json_schema is not None:
                schema_path = Path(tmpdir) / "schema.json"
                schema_path.write_text(json.dumps(json_schema), encoding="utf-8")
                schema_args = ["--json-schema", str(schema_path)]

            def _build_args(prompt: str, conv_id: str | None) -> list[str]:
                return [
                    binary,
                    "-p",
                    prompt,
                    "--model",
                    model,
                    *optional,
                    *(["--mode", effective_mode] if effective_mode is not None else []),
                    *(["--conversation", conv_id] if conv_id is not None else []),
                    "--sandbox",
                    "--disable-slash-commands",
                    "--output-format",
                    "json",
                    "--print-timeout",
                    f"{max(1, int(timeout_seconds))}s",
                    *schema_args,
                ]

            run_cwd = cwd.resolve() if cwd is not None else Path(tmpdir).resolve()
            rc, out, err = await self._exec(
                _build_args(prompt_text, conversation_id),
                env=env,
                timeout_seconds=timeout_seconds + 10.0,
                cwd=run_cwd,
            )
            if rc != 0:
                raise _agy_failure(role=role, rc=rc, stdout=out, stderr=err)

            text, meta = _parse_agy_output(out, requested_model=model)
            denied: list[str] = []
            if not text.strip():
                denied = _agy_envelope_denied_actions(out, err)
                resume_conv = meta.get("conversation_id") or conversation_id
                if denied and isinstance(resume_conv, str) and resume_conv.strip() and tools != []:
                    nudge = (
                        "These tool actions were denied by the session permission rules: "
                        f"{'; '.join(denied)}. Do NOT attempt them again; finish now and return "
                        "ONLY the requested JSON object."
                    )
                    rc2, out2, err2 = await self._exec(
                        _build_args(nudge, resume_conv.strip()),
                        env=env,
                        timeout_seconds=timeout_seconds + 10.0,
                        cwd=run_cwd,
                    )
                    if rc2 != 0:
                        raise _agy_failure(role=role, rc=rc2, stdout=out2, stderr=err2)
                    text2, meta2 = _parse_agy_output(out2, requested_model=model)
                    conv2 = meta2.get("conversation_id")
                    same_conv = conv2 is None or str(conv2).strip() == resume_conv.strip()
                    merged_toks = _merge_agy_continuation_usage(
                        meta, meta2, same_conversation=same_conv
                    )
                    meta2.update(merged_toks)
                    text, meta = text2, meta2
                    if not text.strip():
                        denied = _agy_envelope_denied_actions(out2, err2) or denied
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)

        if not text.strip():
            detail = f" (denied actions: {'; '.join(denied)})" if denied else ""
            raise HarnessError(
                f"Antigravity CLI returned empty output for role '{role}'{detail} "
                "(check non-TTY stdout support or set `fallback: router`).",
                usage={k: v for k, v in meta.items() if k not in ("used_model", "conversation_id")},
            )

        meta.pop("conversation_id", None)
        used_model = str(meta.pop("used_model", model))
        return HarnessInvocationResult(
            text=text.strip(),
            used_model=used_model,
            harness="agy",
            harness_version=version,
            auth_mode=_agy_auth_mode(env),
            elapsed_ms=elapsed_ms,
            exit_code=rc,
            **meta,
        )

    async def run_chat_turn(
        self,
        *,
        model: str,
        prompt_text: str,
        cwd: Path,
        conversation_id: str | None = None,
        **kwargs: Any,
    ) -> tuple[str, str | None, HarnessInvocationResult]:
        """One chat turn through `agy -p` (see `_chat_turn_once`).

        Headless agy can't ask before a command; when one is refused it often stops with no
        reply. Atlas then asks it once, in the same conversation, to carry on without that
        command, merging usage without double-counting cumulative `--conversation` totals.
        """
        try:
            return await self._chat_turn_once(
                model=model,
                prompt_text=prompt_text,
                cwd=cwd,
                conversation_id=conversation_id,
                **kwargs,
            )
        except _AgyStoppedForApproval as stopped:
            first = stopped
        nudge = (
            "Atlas couldn't approve these commands, so they didn't run: "
            f"{'; '.join(first.denied)}. Carry on with the task without them: use your file "
            "tools and read-only commands. If one of them is essential, finish by naming it so "
            "the user can allow it."
        )
        text, conv, inv = await self._chat_turn_once(
            model=model,
            prompt_text=nudge,
            cwd=cwd,
            conversation_id=first.conversation_id or conversation_id,
            **kwargs,
        )
        inv_usage = {k: int(getattr(inv, k) or 0) for k in _AGY_USAGE_KEYS}
        same_conv = bool(
            (first.conversation_id or conversation_id)
            and (conv is None or conv == (first.conversation_id or conversation_id))
        )
        counted = _merge_agy_continuation_usage(
            first.usage, inv_usage, same_conversation=same_conv
        )
        return text, conv, inv.model_copy(update=counted)

    async def _chat_turn_once(
        self,
        *,
        model: str,
        prompt_text: str,
        cwd: Path,
        conversation_id: str | None = None,
        mode: str = "accept-edits",
        timeout_seconds: float = 300.0,
        auth: str | None = None,
        sandbox: bool = True,
        effort: str | None = None,
        add_dirs: list[Path] | None = None,
        settings_path: Path | None = None,
        stream_json: bool = False,
        skipped: list[str] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        idle_timeout_seconds: float | None = None,
    ) -> tuple[str, str | None, HarnessInvocationResult]:
        """Run one interactive chat turn through `agy -p`, preserving `--conversation`.

        `stream_json=True` asks for NDJSON events (`--output-format stream-json`) when the
        installed `agy` lists it, and still parses a plain JSON reply if it does not.
        Headless `agy` can't ask for approval: actions no allow rule covers are skipped
        ("soft-denied"). Lines that report such a skip are added to `skipped`.
        """
        binary = self._find_binary()
        if not binary:
            raise HarnessUnavailableError("Antigravity CLI (`agy`) is not installed on PATH.")

        version = await self._version(binary)
        env = _antigravity_env(auth)
        optional = (
            await _agy_optional_args(
                binary,
                env,
                effort=effort,
                add_dirs=add_dirs,
                settings_path=settings_path,
                runner=self._runner,
            )
            if self._runner is not None
            else await _agy_optional_args(
                binary, env, effort=effort, add_dirs=add_dirs, settings_path=settings_path
            )
        )
        use_stream = False
        if stream_json:
            help_flags = (
                await _agy_help_flags(binary, env, runner=self._runner)
                if self._runner is not None
                else await _agy_help_flags(binary, env)
            )
            use_stream = "stream-json" in help_flags
        args = [
            binary,
            "-p",
            prompt_text,
            "--model",
            model,
            *optional,
            "--mode",
            mode,
            *(["--conversation", conversation_id] if conversation_id else []),
            *(["--sandbox"] if sandbox else []),
            "--output-format",
            "stream-json" if use_stream else "json",
            "--print-timeout",
            f"{max(1, int(timeout_seconds))}s",
        ]
        started = time.monotonic()
        if use_stream and (on_text_delta is not None or on_event is not None):
            cooldown_reason = DEFAULT_QUOTA_GUARD.is_in_cooldown("agy")
            if cooldown_reason:
                raise HarnessError(f"Antigravity CLI is in quota cooldown: {cooldown_reason}")

            seen_event_steps: set[int] = set()

            def _on_agy_line(line: str) -> None:
                obj = _json_line(line)
                if obj is None:
                    return
                etype, payload = _agy_stream_parts(obj)
                if on_text_delta is not None:
                    chunk = _agy_reply_text(etype, payload)
                    if chunk:
                        on_text_delta(chunk)
                if on_event is not None:
                    ev = _extract_agy_stream_event_from_parts(etype, payload)
                    if ev is not None:
                        step_idx = payload.get("step_index")
                        if etype == "step_update" and isinstance(step_idx, int):
                            if step_idx in seen_event_steps:
                                return
                            seen_event_steps.add(step_idx)
                        on_event(ev)

            async with agy_concurrency_slot():
                rc, out, err = await run_streaming_or_raise(
                    args,
                    env=env,
                    cwd=cwd.resolve(),
                    timeout_seconds=timeout_seconds,
                    total_timeout_seconds=timeout_seconds + 15.0,
                    idle_timeout_seconds=idle_timeout_seconds,
                    on_stdout_line=_on_agy_line,
                    cli_name="Antigravity CLI",
                    runner=self._runner,
                    stream_fn=run_streaming_lines,
                )
        else:
            rc, out, err = await self._exec(
                args, env=env, timeout_seconds=timeout_seconds + 15.0, cwd=cwd.resolve()
            )
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        stream_denied = _agy_stream_denied_actions(out)
        stderr_skipped = agy_skipped_actions(err)
        if skipped is not None:
            for item in (stream_denied or stderr_skipped):
                if item not in skipped:
                    skipped.append(item)
        if rc != 0:
            raise _agy_failure(role="chat_driver", rc=rc, stdout=out, stderr=err)

        text, meta = (
            _parse_agy_stream(out, requested_model=model)
            if use_stream
            else _parse_agy_output(out, requested_model=model)
        )
        if not text.strip():
            denied = stream_denied or stderr_skipped
            if denied:
                raise _AgyStoppedForApproval(
                    "Antigravity CLI stopped with no reply because headless agy cannot prompt "
                    f"for permission ({'; '.join(denied)}). Allow commands ahead with "
                    "`/permissions allow <program>` or `/permissions allow all` (or "
                    "`/permissions allow web`), or switch to a Claude Code model for live "
                    "approval prompts.",
                    usage={
                        k: v for k, v in meta.items() if k not in ("used_model", "conversation_id")
                    },
                    denied=denied,
                    conversation_id=str(meta.get("conversation_id") or "") or None,
                )
            reported = _compact_agy_clauses(err, "")[:400]
            if reported:
                DEFAULT_QUOTA_GUARD.record_quota_error("agy", reported)
            raise HarnessError(
                "Antigravity CLI returned no reply for this chat turn"
                + (f": {reported}" if reported else " (and reported nothing on stderr)."),
                usage={k: v for k, v in meta.items() if k not in ("used_model", "conversation_id")},
            )
        next_conv = meta.pop("conversation_id", conversation_id)
        used_model = str(meta.pop("used_model", model))
        invocation = HarnessInvocationResult(
            text=text.strip(),
            used_model=used_model,
            harness="agy",
            harness_version=version,
            auth_mode=_agy_auth_mode(env),
            elapsed_ms=elapsed_ms,
            exit_code=rc,
            **meta,
        )
        return text.strip(), str(next_conv) if next_conv else None, invocation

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
        add_dirs: list[Path] | None = None,
        settings_path: Path | None = None,
    ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
        del skill_dirs, max_budget_usd
        binary = self._find_binary()
        if not binary:
            raise HarnessUnavailableError("Antigravity CLI (`agy`) is not installed on PATH.")

        version = await self._version(binary)
        env = _antigravity_env(auth)
        optional = (
            await _agy_optional_args(
                binary,
                env,
                effort=effort,
                add_dirs=add_dirs,
                settings_path=settings_path,
                runner=self._runner,
            )
            if self._runner is not None
            else await _agy_optional_args(
                binary, env, effort=effort, add_dirs=add_dirs, settings_path=settings_path
            )
        )
        app_dir.mkdir(parents=True, exist_ok=True)
        resolved_app_dir = app_dir.resolve()
        before_hashes = snapshot_file_hashes(resolved_app_dir)
        before_git = snapshot_git_status(resolved_app_dir)

        args = [
            binary,
            "-p",
            prompt_text,
            "--model",
            model,
            *optional,
            "--mode",
            "auto",
            *(["--sandbox"] if sandbox else []),
            "--output-format",
            "json",
            "--print-timeout",
            f"{max(1, int(timeout_seconds))}s",
        ]
        started = time.monotonic()
        rc, out, err = await self._exec(
            args, env=env, timeout_seconds=timeout_seconds + 15.0, cwd=resolved_app_dir
        )
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)

        if rc != 0:
            raise _agy_failure(role=role, rc=rc, stdout=out, stderr=err, action="build failed")

        text, meta = _parse_agy_output(out, requested_model=model)
        escaped_paths = find_git_changes_outside_app(resolved_app_dir, before_git)
        if escaped_paths:
            raise HarnessError(
                f"Harness modified files outside '{app_dir}': {', '.join(escaped_paths)}",
                usage={k: v for k, v in meta.items() if k != "used_model"},
            )

        used_model = str(meta.pop("used_model", model))
        build_result = capture_workspace_build_result(
            resolved_app_dir,
            before_hashes,
            summary=text or f"Workspace built by agy ({used_model})",
            harness="agy",
            harness_version=version,
            model=used_model,
            exit_code=rc,
        )
        invocation = HarnessInvocationResult(
            text=text.strip() or build_result.summary,
            used_model=used_model,
            harness="agy",
            harness_version=version,
            auth_mode=_agy_auth_mode(env),
            elapsed_ms=elapsed_ms,
            exit_code=rc,
            **meta,
        )
        return build_result, invocation
