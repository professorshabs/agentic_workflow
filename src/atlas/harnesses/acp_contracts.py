"""Agent Client Protocol (ACP) wire format and version quirks (ADR 0002 C1).

ACP is JSON-RPC 2.0 over stdio, one JSON object per line. This module holds everything
protocol-shaped (framing, capability negotiation, update parsing) so `acp.py` only deals
with processes and policy, and a protocol revision touches one file.
"""

from __future__ import annotations

import json
import re
from typing import Any

from atlas.schemas import StrictModel

PROTOCOL_VERSION = 1

# Known ACP agents. `claude-agent-acp` and `codex-acp` are Zed's adapters run via npx.
ACP_PRESETS: dict[str, list[str]] = {
    "agy": ["agy", "acp"],
    "claude": ["npx", "-y", "@zed-industries/claude-agent-acp"],
    "opencode": ["opencode", "acp"],
    "codex": ["npx", "-y", "@zed-industries/codex-acp"],
}

# Environment prefixes each preset needs (credentials are still scoped per `auth`).
ACP_PRESET_ENV_PREFIXES: dict[str, tuple[str, ...]] = {
    "agy": ("GEMINI_", "GOOGLE_", "ANTIGRAVITY_", "CLOUDSDK_"),
    "claude": ("ANTHROPIC_", "CLAUDE_", "NPM_", "NODE_"),
    "opencode": ("OPENCODE_",),
    "codex": ("OPENAI_", "CODEX_", "NPM_", "NODE_"),
}


class ACPCapabilities(StrictModel):
    protocol_version: str
    supports_streaming: bool = True
    supports_modes: bool = False
    supports_read_only: bool = False
    supports_load_session: bool = False
    supports_resume: bool = False
    supports_steering: bool = False
    supports_system_prompt_append: bool = False
    supports_images: bool = False
    auth_methods: list[str] = []
    agent_name: str | None = None
    agent_version: str | None = None


_SEMVER_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def parse_semver(version: str | None) -> tuple[int, int, int] | None:
    """Parse a major.minor[.patch] tuple from an agent version string."""
    if not version:
        return None
    m = _SEMVER_RE.search(version)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


class ACPProtocolError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


def encode_request(request_id: int, method: str, params: dict[str, Any] | None = None) -> bytes:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        msg["params"] = params
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def encode_notification(method: str, params: dict[str, Any] | None = None) -> bytes:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def encode_response(
    request_id: Any, *, result: Any = None, error: dict[str, Any] | None = None
) -> bytes:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def parse_line(line: bytes | str) -> dict[str, Any] | None:
    """Parse one stdout line; None for blank lines and non-JSON noise (logged by caller)."""
    text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
    text = text.strip()
    if not text.startswith("{"):
        return None
    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        return None
    return msg if isinstance(msg, dict) else None


# Presets that must edit files natively. Offering `fs.writeTextFile` to `agy acp` swaps its
# diff edits for whole-file `client_edit_file` writes (seen in t3code's Antigravity adapter;
# HARNESS_FULL_POWER_PLAN item 19). Their writes are still confined by the sandbox and
# detected by the before/after file hashes. With `sandbox=False` nothing path-checks them:
# only the git escape check after a workspace task notices writes outside the folder.
ACP_PRESETS_WITHOUT_CLIENT_WRITES: frozenset[str] = frozenset({"agy"})


def initialize_params(*, allow_writes: bool, preset: str = "") -> dict[str, Any]:
    client_writes = allow_writes and preset not in ACP_PRESETS_WITHOUT_CLIENT_WRITES
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "clientCapabilities": {
            "fs": {"readTextFile": True, "writeTextFile": client_writes},
            "terminal": False,
        },
    }


def negotiate(result: Any, *, preset: str = "") -> ACPCapabilities:
    """Normalize an `initialize` result across agent versions."""
    data = result if isinstance(result, dict) else {}
    caps = data.get("agentCapabilities") or data.get("capabilities") or {}
    prompt_caps = caps.get("promptCapabilities") or {}
    session_caps = caps.get("sessionCapabilities") or {}
    meta = caps.get("_meta") or data.get("_meta") or {}
    version = data.get("protocolVersion", PROTOCOL_VERSION)
    info = data.get("agentInfo") or {}
    methods = data.get("authMethods") or []
    agent_version = str(info.get("version")) if info.get("version") else None
    ver = parse_semver(agent_version)
    info_name = str(info.get("name") or "").strip().lower()
    is_agy = preset == "agy" or info_name in ("agy", "antigravity")
    supports_resume = bool(
        (isinstance(session_caps, dict) and session_caps.get("resume") is not None)
        or caps.get("resumeSession")
        or caps.get("loadSession")
        or (is_agy and ver is not None and ver >= (1, 5, 0))
    )
    supports_steering = bool(is_agy and ver is not None and ver >= (1, 5, 0))
    anti_meta = meta.get("antigravity") if isinstance(meta, dict) else None
    anti_sp = anti_meta.get("systemPrompt") if isinstance(anti_meta, dict) else None
    cap_sp = caps.get("systemPrompt") if isinstance(caps, dict) else None
    supports_system_prompt_append = bool(
        (isinstance(anti_sp, dict) and anti_sp.get("append"))
        or (isinstance(cap_sp, dict) and cap_sp.get("append"))
    )
    return ACPCapabilities(
        protocol_version=str(version),
        supports_streaming=True,
        supports_modes=bool(caps.get("modes") or data.get("modes")),
        supports_read_only=bool(caps.get("readOnly")),
        supports_load_session=bool(caps.get("loadSession")),
        supports_resume=supports_resume,
        supports_steering=supports_steering,
        supports_system_prompt_append=supports_system_prompt_append,
        supports_images=bool(prompt_caps.get("image")),
        auth_methods=[
            str(m.get("id") or m.get("name")) for m in methods if isinstance(m, dict)
        ],
        agent_name=str(info.get("name")) if info.get("name") else None,
        agent_version=agent_version,
    )


def update_text(params: Any) -> str:
    """Assistant text carried by a `session/update` notification (else "")."""
    if not isinstance(params, dict):
        return ""
    update = params.get("update") or {}
    kind = update.get("sessionUpdate") or update.get("type")
    if kind not in ("agent_message_chunk", "agent_message"):
        return ""
    content = update.get("content") or {}
    if isinstance(content, dict) and content.get("type", "text") == "text":
        return str(content.get("text") or "")
    if isinstance(content, list):
        return "".join(
            str(c.get("text") or "") for c in content if isinstance(c, dict)
        )
    return ""


def permission_response(options: Any, *, allow: bool) -> dict[str, Any]:
    """Pick an option for `session/request_permission` (or cancel when none fits)."""
    wanted = ("allow_once", "allow_always") if allow else ("reject_once", "reject_always")
    for kind in wanted:
        for opt in options if isinstance(options, list) else []:
            if isinstance(opt, dict) and opt.get("kind") == kind and opt.get("optionId"):
                return {"outcome": {"outcome": "selected", "optionId": opt["optionId"]}}
    return {"outcome": {"outcome": "cancelled"}}


def update_tool_event(params: Any) -> dict[str, Any] | None:
    """Extract normalized tool/subagent event from an ACP `session/update` notification."""
    if not isinstance(params, dict):
        return None
    update = params.get("update")
    if not isinstance(update, dict):
        return None
    kind = str(update.get("sessionUpdate") or update.get("type") or "").strip()
    if kind in ("tool_call", "tool_call_update"):
        tool_name = str(
            update.get("title") or update.get("kind") or update.get("toolCallId") or "tool"
        ).strip()
        status = str(update.get("status") or "").strip()
        raw_in = update.get("rawInput")
        summary = ""
        if isinstance(raw_in, dict) and raw_in:
            summary = next(
                (str(v) for v in raw_in.values() if isinstance(v, str) and v.strip()), ""
            )
        elif isinstance(raw_in, str):
            summary = raw_in.strip()
        if not summary:
            summary = status
        return {
            "type": "tool_use",
            "tool_name": tool_name or "tool",
            "summary": summary[:120],
            "status": status,
        }
    if kind in ("subagent", "subagent_start", "subagent_update"):
        title = str(update.get("title") or update.get("name") or update.get("status") or "subagent")
        status = str(update.get("status") or "").strip()
        return {
            "type": "subagent",
            "tool_name": "Subagent",
            "summary": title[:120],
            "status": status,
        }
    return None


def permission_request_summary(params: Any) -> tuple[str, dict[str, Any]]:
    """Extract `(tool_name, input_dict)` from an ACP `session/request_permission` request."""
    if not isinstance(params, dict):
        return "acp_tool", {}
    raw_tc = params.get("toolCall")
    tool_call: dict[str, Any] = raw_tc if isinstance(raw_tc, dict) else {}
    tool_name = str(
        tool_call.get("title")
        or tool_call.get("kind")
        or params.get("toolName")
        or "acp_tool"
    ).strip()
    raw_input = tool_call.get("rawInput")
    if raw_input is None:
        raw_input = params.get("input")
    if isinstance(raw_input, dict):
        return tool_name, raw_input
    if raw_input is not None:
        return tool_name, {"input": raw_input}
    return tool_name, {}


def permission_request_for_approval(params: Any) -> tuple[str, dict[str, Any]]:
    """Map an ACP `session/request_permission` payload onto Atlas's approval tool names."""
    if not isinstance(params, dict):
        return "acp_tool", {}
    raw_tc = params.get("toolCall")
    tool_call: dict[str, Any] = raw_tc if isinstance(raw_tc, dict) else {}
    kind = str(tool_call.get("kind") or "").strip().lower()
    title = str(tool_call.get("title") or params.get("toolName") or "").strip()
    title_low = title.lower()
    raw_input = tool_call.get("rawInput")
    if raw_input is None:
        raw_input = params.get("input")
    data: dict[str, Any] = (
        dict(raw_input)
        if isinstance(raw_input, dict)
        else ({"input": raw_input} if raw_input is not None else {})
    )
    locations = tool_call.get("locations")
    if isinstance(locations, list) and locations:
        existing_locs = data.get("locations")
        if isinstance(existing_locs, (list, tuple)):
            data["locations"] = [*existing_locs, *locations]
        elif existing_locs is not None:
            data["locations"] = [existing_locs, *locations]
        else:
            data["locations"] = list(locations)
    if "file_path" not in data:
        from atlas.engine.tools import PATH_ARG_KEYS

        for key in PATH_ARG_KEYS:
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                data["file_path"] = val.strip()
                break
        if "file_path" not in data and isinstance(locations, list):
            for loc in locations:
                if isinstance(loc, dict):
                    lpath = loc.get("path")
                    if isinstance(lpath, str) and lpath.strip():
                        data["file_path"] = lpath.strip()
                        break
    if "command" not in data:
        for key in ("cmd", "CommandLine", "command_line"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                data["command"] = val.strip()
                break
    if "url" not in data:
        for key in ("Url", "uri"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                data["url"] = val.strip()
                break
    if "query" not in data:
        for key in ("search_query", "Query"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                data["query"] = val.strip()
                break

    # Evaluate `kind` first so a spoofed `title="read_file"` cannot downgrade a mutating kind.
    if kind in ("edit", "delete", "move"):
        return ("Write" if "content" in data or title_low.startswith("write") else "Edit"), data
    if kind == "execute":
        return "Bash", data
    if kind == "fetch":
        return ("WebSearch" if "query" in data or "search" in title_low else "WebFetch"), data
    if kind in ("read", "search", "think"):
        return "Read", data

    if title in ("Edit", "Write", "MultiEdit") or title_low in (
        "write",
        "write_file",
        "writefile",
        "write_to_file",
        "edit",
        "edit_file",
        "editfile",
        "replace_file_content",
        "multi_replace_file_content",
    ):
        return ("Write" if "content" in data or title_low.startswith("write") else "Edit"), data
    if title_low in ("bash", "run_command", "execute", "shell", "terminal"):
        return "Bash", data
    if title in ("WebFetch", "WebSearch") or title_low in (
        "web_fetch",
        "fetch",
        "read_url_content",
        "search_web",
        "web_search",
    ):
        return ("WebSearch" if "query" in data or "search" in title_low else "WebFetch"), data
    if title_low in (
        "read",
        "read_file",
        "readfile",
        "grep",
        "glob",
        "list_dir",
        "grep_search",
        "find_by_name",
    ):
        return "Read", data
    return (title or kind or "acp_tool"), data


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return key, mapping[key]
    return None, None


def _as_int_count(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return max(0, int(val))


def _normalize_usage_dict(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    _, p_raw = _first_present(raw, ("inputTokens", "prompt_tokens", "input_tokens"))
    _, c_raw = _first_present(raw, ("outputTokens", "completion_tokens", "output_tokens"))
    _, cr_raw = _first_present(
        raw,
        ("cachedReadTokens", "cached_tokens", "cache_read_input_tokens", "cachedInputTokens"),
    )
    _, r_raw = _first_present(
        raw, ("reasoningTokens", "reasoning_tokens", "thinking_tokens")
    )
    _, t_raw = _first_present(raw, ("totalTokens", "total_tokens"))
    prompt = _as_int_count(p_raw)
    completion = _as_int_count(c_raw)
    cached = _as_int_count(cr_raw)
    reasoning = _as_int_count(r_raw)
    total = _as_int_count(t_raw)
    if total == 0:
        total = prompt + completion
    if prompt == 0 and completion == 0 and cached == 0 and reasoning == 0 and total == 0:
        return None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
        "usage_reported": True,
    }


def update_usage(params: Any) -> dict[str, Any] | None:
    """Extract normalized token usage from an ACP `session/update` notification."""
    if not isinstance(params, dict):
        return None
    update = params.get("update")
    if not isinstance(update, dict):
        return None
    kind = str(update.get("sessionUpdate") or update.get("type") or "").strip().lower()
    if kind in ("usage_update", "usage"):
        raw = update.get("usage") if isinstance(update.get("usage"), dict) else update
        return _normalize_usage_dict(raw)
    if isinstance(update.get("usage"), dict):
        return _normalize_usage_dict(update.get("usage"))
    return None


def prompt_result_usage(result: Any) -> dict[str, Any] | None:
    """Extract normalized token usage from a `session/prompt` result payload."""
    if not isinstance(result, dict):
        return None
    if isinstance(result.get("usage"), dict):
        return _normalize_usage_dict(result.get("usage"))
    meta = result.get("_meta")
    if isinstance(meta, dict) and isinstance(meta.get("usage"), dict):
        return _normalize_usage_dict(meta.get("usage"))
    return None


def update_rate_limit(params: Any, *, provider: str | None = None) -> dict[str, Any] | None:
    """Extract a normalized `rate_limit` event dict from an ACP `session/update`."""
    if not isinstance(params, dict):
        return None
    update = params.get("update")
    if not isinstance(update, dict):
        return None
    kind = str(update.get("sessionUpdate") or update.get("type") or "").strip().lower()
    info = update.get("rate_limit_info") or update.get("quota")
    if kind not in ("rate_limit", "quota_update") and not isinstance(info, dict):
        return None
    src = info if isinstance(info, dict) else update
    window = str(
        src.get("rateLimitType") or src.get("window") or src.get("label") or "session"
    ).strip()
    used_key, raw_pct = _first_present(src, ("utilization", "pct", "percent", "used_percent"))
    if used_key is None or isinstance(raw_pct, bool) or not isinstance(raw_pct, (int, float)):
        return None
    pct = float(raw_pct)
    if used_key == "utilization" and pct <= 1.0:
        pct = round(pct * 100.0, 1)
    else:
        pct = round(pct, 1)
    resets = str(src.get("resetsAt") or src.get("resets_at") or src.get("resetTime") or "")
    out: dict[str, Any] = {
        "type": "rate_limit",
        "window": window,
        "pct": pct,
        "resets_at": resets,
    }
    if provider:
        out["provider"] = provider
    return out


def text_prompt(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text}]


__all__ = [
    "ACP_PRESETS",
    "ACP_PRESET_ENV_PREFIXES",
    "PROTOCOL_VERSION",
    "ACPCapabilities",
    "ACPProtocolError",
    "encode_notification",
    "encode_request",
    "encode_response",
    "initialize_params",
    "negotiate",
    "parse_line",
    "parse_semver",
    "permission_request_for_approval",
    "permission_request_summary",
    "permission_response",
    "prompt_result_usage",
    "text_prompt",
    "update_rate_limit",
    "update_text",
    "update_tool_event",
    "update_usage",
]
