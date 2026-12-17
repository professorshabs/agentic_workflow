"""Prompt helpers that keep the provider's prompt cache warm (ADR 0002 A4).

Local servers (LM Studio/MLX, llama.cpp, Ollama) reuse their KV cache only while the prompt
prefix is byte-identical, and Anthropic's prompt cache works the same way. So tool-call
arguments are re-serialized canonically (models emit the same arguments with different key
order or spacing, which would otherwise break the prefix when the assistant message is
replayed), and `apply_anthropic_cache_control` marks the stable prefix for Anthropic.

The two-tier prompt registry that lived here (`PromptRegistry`, `create_registry`) served only
the pipeline-era local build and was removed with it on 2026-12-17.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from atlas.engine.capabilities import ModelCapabilities


def normalize_tool_call_arguments(raw_args: str | dict[str, Any] | None) -> str:
    """Canonical JSON for tool arguments (sorted keys, no spaces); bad JSON is left as is."""
    if raw_args is None or raw_args == "":
        return "{}"
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return raw_args
    else:
        parsed = raw_args
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalize_assistant_tool_calls(message: dict[str, Any]) -> dict[str, Any]:
    """Copy of an assistant message with every tool call's arguments canonicalized."""
    calls = message.get("tool_calls")
    if not calls:
        return message
    out = dict(message)
    fixed = []
    for call in calls:
        call = dict(call)
        fn = dict(call.get("function") or {})
        fn["arguments"] = normalize_tool_call_arguments(fn.get("arguments"))
        call["function"] = fn
        fixed.append(call)
    out["tool_calls"] = fixed
    return out


_EPHEMERAL = {"type": "ephemeral"}


def _with_cache_marker(content: Any) -> Any:
    if isinstance(content, str):
        return [{"type": "text", "text": content, "cache_control": dict(_EPHEMERAL)}]
    if isinstance(content, list) and content and isinstance(content[-1], dict):
        blocks = [dict(b) if isinstance(b, dict) else b for b in content]
        blocks[-1]["cache_control"] = dict(_EPHEMERAL)
        return blocks
    return content


def apply_anthropic_cache_control(
    payload: dict[str, Any], caps: ModelCapabilities
) -> dict[str, Any]:
    """Mark the system prompt, last tool and last message as cache breakpoints.

    First-party Anthropic only (`caps.apply_anthropic_cache_control`); the payload is
    returned unchanged otherwise. Uses three of Anthropic's four breakpoints.
    """
    if not caps.apply_anthropic_cache_control:
        return payload
    out = copy.deepcopy(payload)
    messages = out.get("messages") or []
    for msg in messages:
        if msg.get("role") == "system":
            msg["content"] = _with_cache_marker(msg.get("content"))
            break
    tools = out.get("tools") or []
    if tools and isinstance(tools[-1], dict):
        tools[-1]["cache_control"] = dict(_EPHEMERAL)
    if messages and messages[-1].get("role") != "system":
        messages[-1]["content"] = _with_cache_marker(messages[-1].get("content"))
    return out


__all__ = [
    "apply_anthropic_cache_control",
    "normalize_assistant_tool_calls",
    "normalize_tool_call_arguments",
]
