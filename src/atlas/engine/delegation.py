"""Safe delegation: scope intersection, filtered rollouts, `ask_oracle`, `switch_llm` (C3, C6).

- `SubAgentScope.intersect()` guarantees a supervisor or escalated helper never gets a
  tool, write access or MCP config that its parent does not have.
- `filter_rollout_for_escalation()` hands a stronger model the *gist* of a local run
  (intent, files touched, failing checks, last summary) instead of raw tool dumps.
- `AskOracleTool` is a stateless one-turn cloud consult with no tools and a hard per-turn
  cap, honouring `chat.openrouter_fallback: never`.
- `SwitchLLMTool` lets the model ask for a different profile mid-run; the caller decides.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import ConfigDict, Field

from atlas.engine.base import EngineModel
from atlas.engine.trajectory import TrajectoryEvent
from atlas.engine.truncate import parse_command_exit_code
from atlas.fingerprints import fingerprint

WRITE_OR_SHELL_TOOLS = frozenset(
    {"write_file", "edit_file", "undo_edit", "delete_file", "run_command"}
)


class SubAgentScope(EngineModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed_tools: frozenset[str]
    read_only: bool = True
    inherit_mcp_config: bool = False

    def intersect(self, child: SubAgentScope) -> SubAgentScope:
        """The child's request, narrowed to what the parent may do."""
        return SubAgentScope(
            allowed_tools=self.allowed_tools & child.allowed_tools,
            read_only=self.read_only or child.read_only,
            inherit_mcp_config=self.inherit_mcp_config and child.inherit_mcp_config,
        )

    def permits(self, tool_name: str) -> bool:
        if tool_name not in self.allowed_tools:
            return False
        return not (self.read_only and tool_name in WRITE_OR_SHELL_TOOLS)

    def filter_schemas(self, schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [s for s in schemas if self.permits(str((s.get("function") or {}).get("name")))]


class FilteredRollout(EngineModel):
    user_intent: str
    files_touched: list[str] = Field(default_factory=list)
    failing_checks: list[str] = Field(default_factory=list)
    last_summary: str = ""

    def to_markdown(self, *, max_tokens: int = 2000) -> str:
        budget = max_tokens * 4
        lines = [f"**User intent:** {self.user_intent.strip()}"]
        if self.files_touched:
            lines.append("**Files touched:** " + ", ".join(self.files_touched[-20:]))
        if self.failing_checks:
            lines.append("**Failing checks:**")
            lines += [f"- {c}" for c in self.failing_checks[-8:]]
        if self.last_summary.strip():
            lines.append("**Last summary:** " + self.last_summary.strip())
        text = "\n".join(lines)
        if len(text) > budget:
            text = text[: budget - 20].rstrip() + "\n[... clipped]"
        return text


def _event_fields(event: TrajectoryEvent | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(event, TrajectoryEvent):
        return event.kind, event.payload
    return str(event.get("kind") or ""), dict(event.get("payload") or event)


def filter_rollout_for_escalation(
    events: Sequence[TrajectoryEvent | dict[str, Any]], *, user_intent: str
) -> FilteredRollout:
    """Intent, touched files, failing checks and last summary; raw tool output dropped."""
    files: list[str] = []
    failing: list[str] = []
    last_summary = ""
    for event in events:
        kind, payload = _event_fields(event)
        if kind == "tool_call":
            args = payload.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            path = args.get("path") if isinstance(args, dict) else None
            if isinstance(path, str) and path and path not in files:
                files.append(path)
        elif kind == "tool_result":
            content = str(payload.get("content") or "")
            exit_code = parse_command_exit_code(content)
            failed = bool(payload.get("is_error")) or (exit_code is not None and exit_code != 0)
            if failed:
                fp = fingerprint(str(payload.get("name") or "tool"), content)
                if fp not in failing:
                    failing.append(fp)
        elif kind == "assistant":
            text = str(payload.get("content") or "").strip()
            if text:
                last_summary = text[:1500]
    return FilteredRollout(
        user_intent=user_intent,
        files_touched=files,
        failing_checks=failing,
        last_summary=last_summary,
    )


ConsultFn = Callable[[str, str], Awaitable[str]]

ASK_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ask_oracle",
        "description": (
            "Ask a stronger cloud model one question (no tools, no memory). Use sparingly "
            "for a hard design or debugging question; include the relevant context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "context": {"type": "string", "description": "Short relevant context."},
            },
            "required": ["question"],
        },
    },
}

SWITCH_LLM_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "switch_llm",
        "description": "Ask to continue this task on a different model profile.",
        "parameters": {
            "type": "object",
            "properties": {
                "profile": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["profile", "reason"],
        },
    },
}


class AskOracleTool:
    """Stateless single-turn cloud consult, capped per turn."""

    def __init__(
        self,
        consult: ConsultFn,
        *,
        max_calls_per_turn: int = 2,
        max_context_chars: int = 8_000,
        openrouter_fallback: str = "ask",
        backend_is_openrouter: bool = False,
        confirm_openrouter: Callable[[str], Awaitable[bool]] | None = None,
    ) -> None:
        self.consult = consult
        self.max_calls_per_turn = max(0, int(max_calls_per_turn))
        self.max_context_chars = max_context_chars
        self.openrouter_fallback = openrouter_fallback
        self.backend_is_openrouter = backend_is_openrouter
        self.confirm_openrouter = confirm_openrouter
        self.calls_this_turn = 0

    def new_turn(self) -> None:
        self.calls_this_turn = 0

    async def __call__(self, question: str = "", context: str = "", **_extra: Any) -> str:
        if self.backend_is_openrouter and self.openrouter_fallback == "never":
            return "Error: ask_oracle is off: it would bill OpenRouter and fallback is 'never'."
        if self.calls_this_turn >= self.max_calls_per_turn:
            return (
                f"Error: ask_oracle limit reached ({self.max_calls_per_turn} per turn). "
                "Continue with what you have."
            )
        if not question.strip():
            return "Error: 'question' must not be empty."
        if self.backend_is_openrouter and self.openrouter_fallback == "ask":
            if self.confirm_openrouter is None:
                return (
                    "Error: ask_oracle paused: OpenRouter fallback is 'ask' and no "
                    "confirmation handler is configured."
                )
            if not await self.confirm_openrouter(question.strip()):
                return "Error: ask_oracle declined by user (OpenRouter billing)."
        self.calls_this_turn += 1
        answer = await self.consult(question.strip(), context[: self.max_context_chars])
        return answer.strip() or "(the oracle returned no answer)"


SwitchFn = Callable[[str, str], Awaitable[bool]]


class SwitchLLMTool:
    """Ask the session to swap to another profile; the session approves or refuses."""

    def __init__(self, switch: SwitchFn, *, allowed_profiles: Sequence[str]) -> None:
        self.switch = switch
        self.allowed_profiles = list(allowed_profiles)
        self.requests: list[tuple[str, str]] = []

    async def __call__(self, profile: str = "", reason: str = "", **_extra: Any) -> str:
        name = profile.strip().lower()
        if name not in self.allowed_profiles:
            return (
                f"Error: unknown profile {profile!r}; choose one of "
                + ", ".join(self.allowed_profiles)
            )
        self.requests.append((name, reason))
        if await self.switch(name, reason):
            return f"Switching to {name}. The conversation so far is kept."
        return f"Switch to {name} was not approved; continue on the current model."


__all__ = [
    "ASK_ORACLE_SCHEMA",
    "SWITCH_LLM_SCHEMA",
    "WRITE_OR_SHELL_TOOLS",
    "AskOracleTool",
    "FilteredRollout",
    "SubAgentScope",
    "SwitchLLMTool",
    "filter_rollout_for_escalation",
]
