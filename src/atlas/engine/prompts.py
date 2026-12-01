"""Cache-friendly prompt assembly (ADR 0002 A4).

Local servers (LM Studio/MLX, llama.cpp, Ollama) reuse their KV cache only while the
prompt prefix is byte-identical, and Anthropic's prompt cache works the same way. So the
system prompt is split into two tiers:

- `STATIC` sections (role, tools, rules) never change within a session;
- `DYNAMIC` sections (workspace, date, repo digest) are rendered once, on turn 0, and
  then frozen so later turns send exactly the same bytes.

Tool-call arguments are also re-serialized canonically, because models emit the same
arguments with different key order or spacing, which would otherwise break the prefix
when the assistant message is replayed.
"""

from __future__ import annotations

import copy
import json
import platform
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from atlas.engine.capabilities import ModelCapabilities


class CacheTier(StrEnum):
    STATIC = "static"
    DYNAMIC = "dynamic"


class PromptSection(Protocol):
    name: str
    tier: CacheTier

    def guard(self, ctx: dict[str, Any]) -> bool: ...

    def render(self, ctx: dict[str, Any]) -> str: ...


class TextSection:
    """A fixed block of text, optionally shown only when `when(ctx)` is true."""

    def __init__(
        self,
        name: str,
        text: str,
        *,
        tier: CacheTier = CacheTier.STATIC,
        when: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self.name = name
        self.tier = tier
        self._text = text
        self._when = when

    def guard(self, ctx: dict[str, Any]) -> bool:
        return self._when(ctx) if self._when is not None else True

    def render(self, ctx: dict[str, Any]) -> str:
        return self._text


class CallableSection:
    """A block computed from the context (for example the environment facts)."""

    def __init__(
        self,
        name: str,
        fn: Callable[[dict[str, Any]], str],
        *,
        tier: CacheTier = CacheTier.DYNAMIC,
        when: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self.name = name
        self.tier = tier
        self._fn = fn
        self._when = when

    def guard(self, ctx: dict[str, Any]) -> bool:
        return self._when(ctx) if self._when is not None else True

    def render(self, ctx: dict[str, Any]) -> str:
        return self._fn(ctx)


class PromptRegistry:
    """Ordered prompt sections; the dynamic block freezes after its first render."""

    def __init__(self, kind: str = "custom") -> None:
        self.kind = kind
        self._sections: list[PromptSection] = []
        self._frozen_dynamic: str | None = None

    def register(self, section: PromptSection) -> None:
        if any(s.name == section.name for s in self._sections):
            raise ValueError(f"Prompt section {section.name!r} is already registered.")
        self._sections.append(section)
        self._frozen_dynamic = None

    @property
    def names(self) -> list[str]:
        return [s.name for s in self._sections]

    def _render_tier(self, tier: CacheTier, ctx: dict[str, Any]) -> str:
        parts = []
        for section in self._sections:
            if section.tier is not tier or not section.guard(ctx):
                continue
            text = section.render(ctx).strip()
            if text:
                parts.append(text)
        return "\n\n".join(parts)

    def render_blocks(self, ctx: dict[str, Any]) -> tuple[str, str]:
        """Return `(static_block, dynamic_block)`. The dynamic block is frozen on turn 0."""
        static = self._render_tier(CacheTier.STATIC, ctx)
        if self._frozen_dynamic is None:
            self._frozen_dynamic = self._render_tier(CacheTier.DYNAMIC, ctx)
        return static, self._frozen_dynamic

    def render(self, ctx: dict[str, Any]) -> str:
        static, dynamic = self.render_blocks(ctx)
        return "\n\n".join(p for p in (static, dynamic) if p)

    def refresh(self) -> None:
        """Re-render dynamic facts on the next call (after `/compact` or a hard reset)."""
        self._frozen_dynamic = None


def _environment_section(ctx: dict[str, Any]) -> str:
    lines = ["<environment>"]
    if ctx.get("workspace"):
        lines.append(f"workspace: {ctx['workspace']}")
    lines.append(f"platform: {ctx.get('platform') or platform.system()}")
    lines.append(f"date: {ctx.get('date') or datetime.now(UTC).date().isoformat()}")
    if ctx.get("repo_digest"):
        lines.append(f"repo map:\n{ctx['repo_digest']}")
    lines.append("</environment>")
    return "\n".join(lines)


_ROLE_TEXT = {
    "build": (
        "You are Atlas's builder. Work only inside the workspace. Read before you edit, "
        "keep edits minimal and unique, and run the tests before you say you are done."
    ),
    "chat": (
        "You are Atlas, a coding assistant working in the user's workspace. Prefer small, "
        "verifiable steps and say what you changed."
    ),
    "plan": (
        "You are Atlas's planner. Produce a short, ordered plan with clear acceptance "
        "checks. Do not edit files."
    ),
}


def create_registry(kind: str, *, role_text: str | None = None) -> PromptRegistry:
    """A registry with the role block (static) and environment facts (dynamic)."""
    if kind not in _ROLE_TEXT and role_text is None:
        raise ValueError(f"Unknown prompt registry kind {kind!r}.")
    registry = PromptRegistry(kind)
    registry.register(TextSection("role", role_text or _ROLE_TEXT[kind]))
    registry.register(CallableSection("environment", _environment_section))
    return registry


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
    "CacheTier",
    "CallableSection",
    "PromptRegistry",
    "PromptSection",
    "TextSection",
    "apply_anthropic_cache_control",
    "create_registry",
    "normalize_assistant_tool_calls",
    "normalize_tool_call_arguments",
]
