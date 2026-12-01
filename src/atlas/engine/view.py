"""Context-window invariants for chat message lists (ADR 0002 B2).

Any trimming or summarizing of a conversation must keep it valid for the server:

1. **Observation uniqueness:** one tool result per `tool_call_id` (crash recovery can
   append a second one).
2. **Tool-call matching:** every tool result follows the assistant message that asked for
   it, and every requested call has a result.
3. **Batch atomicity:** an assistant message and all of its tool results stay together.
4. **Tool-loop atomicity:** a cut never lands inside the model's tool loop for one user
   turn; the only safe cut points are user messages.

Local Gemma chat templates also reject a `system` message anywhere but index 0, so that is
checked too.
"""

from __future__ import annotations

from typing import Any


class ContextView:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.messages = messages

    def validate_invariants(self) -> list[str]:
        """Human-readable violations; an empty list means the sequence is valid."""
        problems: list[str] = []
        seen_results: set[str] = set()
        pending: dict[str, int] = {}
        for idx, msg in enumerate(self.messages):
            role = msg.get("role")
            if role == "system" and idx != 0:
                problems.append(f"system message at index {idx} (only index 0 is allowed)")
            if role == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                if call_id in seen_results:
                    problems.append(f"duplicate tool result for {call_id} at index {idx}")
                seen_results.add(call_id)
                if call_id not in pending:
                    problems.append(f"orphan tool result {call_id} at index {idx}")
                else:
                    pending.pop(call_id)
                continue
            if pending:
                ids = ", ".join(sorted(pending))
                problems.append(f"tool call(s) {ids} have no result before index {idx}")
                pending.clear()
            if role == "assistant":
                for call in msg.get("tool_calls") or []:
                    pending[str(call.get("id") or "")] = idx
        if pending:
            problems.append(f"tool call(s) {', '.join(sorted(pending))} have no result")
        return problems

    def safe_manipulation_indices(self) -> list[int]:
        """Indices where a new segment may start: user messages outside any tool loop."""
        safe: list[int] = []
        in_loop = False
        for idx, msg in enumerate(self.messages):
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                in_loop = True
            elif role == "assistant":
                in_loop = False
            if role == "user" and idx > 0 and not (in_loop and _follows_tool_result(self, idx)):
                safe.append(idx)
                in_loop = False
        return safe

    def safe_batch_boundaries(self) -> list[int]:
        """Assistant-turn boundaries where no earlier tool call is pending.

        Used as a fallback when a session has only one user prompt followed by many
        assistant+tool iterations (typical in local autonomous builds).
        """
        safe: list[int] = []
        pending: set[str] = set()
        for idx, msg in enumerate(self.messages):
            role = msg.get("role")
            if role == "tool":
                pending.discard(str(msg.get("tool_call_id") or ""))
                continue
            if (
                idx > 1
                and role == "assistant"
                and not pending
                and self.messages[idx - 1].get("role") in ("tool", "user", "assistant")
            ):
                safe.append(idx)
            if role == "assistant":
                for call in msg.get("tool_calls") or []:
                    pending.add(str(call.get("id") or ""))
        return safe

    def dedupe_observations(self) -> list[dict[str, Any]]:
        """Drop repeated tool results for the same `tool_call_id` (keeps the first)."""
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for msg in self.messages:
            if msg.get("role") == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                if call_id in seen:
                    continue
                seen.add(call_id)
            out.append(msg)
        return out


def _follows_tool_result(view: ContextView, idx: int) -> bool:
    """A user nudge right after tool results is part of the running tool loop."""
    prev = view.messages[idx - 1] if idx > 0 else {}
    return prev.get("role") == "tool"


__all__ = ["ContextView"]
