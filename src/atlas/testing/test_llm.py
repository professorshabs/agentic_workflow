"""`TestLLM`: a scripted, offline stand-in for a chat model (ADR 0002 A10).

It replays a fixed list of turns (or raises scripted errors) and records every request it
receives, so engine tests can assert on behaviour *and* on the exact bytes sent to the model
(for example that the turn-0 prefix stays identical across turns, which keeps the local
MLX/llama.cpp KV cache warm).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import ConfigDict, Field

from atlas.engine.base import EngineModel
from atlas.engine.metrics import EngineTokenUsage


class ScriptedTurn(EngineModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str = "stop"
    reasoning_content: str | None = None
    usage: EngineTokenUsage = Field(default_factory=EngineTokenUsage)
    raise_error: BaseException | None = None


class TestLLM:
    """Replay scripted turns in order; raise when the script runs out."""

    __test__ = False  # not a pytest test class, despite the name

    def __init__(self, turns: Sequence[ScriptedTurn | BaseException]) -> None:
        self._turns: list[ScriptedTurn | BaseException] = list(turns)
        self._index = 0
        self.requests: list[dict[str, Any]] = []

    @classmethod
    def from_responses(cls, turns: Sequence[ScriptedTurn | BaseException]) -> TestLLM:
        return cls(turns)

    @property
    def calls(self) -> int:
        return len(self.requests)

    @property
    def remaining(self) -> int:
        return len(self._turns) - self._index

    @property
    def message_snapshots(self) -> list[list[dict[str, Any]]]:
        return [req["messages"] for req in self.requests]

    def serialized_request(self, index: int) -> str:
        """Canonical JSON of request `index` (messages + tools), for byte-level comparisons."""
        req = self.requests[index]
        return json.dumps(
            {"messages": req["messages"], "tools": req["tools"]},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> ScriptedTurn:
        self.requests.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(kwargs.get("tools") or []),
                "kwargs": {k: v for k, v in kwargs.items() if k != "tools"},
            }
        )
        if self._index >= len(self._turns):
            raise AssertionError(
                f"TestLLM script exhausted after {len(self._turns)} turn(s); "
                f"call {self.calls} was unexpected."
            )
        turn = self._turns[self._index]
        self._index += 1
        if isinstance(turn, BaseException):
            raise turn
        if turn.raise_error is not None:
            raise turn.raise_error
        return turn


def _openai_tool_call(call: dict[str, Any], index: int) -> dict[str, Any]:
    """Accept `{"name", "arguments"}` shorthand or full OpenAI `tool_calls` entries."""
    if "function" in call:
        return {"type": "function", "id": call.get("id") or f"call_{index}", **call}
    args = call.get("arguments", {})
    return {
        "id": str(call.get("id") or f"call_{index}"),
        "type": "function",
        "function": {
            "name": str(call.get("name") or ""),
            "arguments": args if isinstance(args, str) else json.dumps(args),
        },
    }


class TestLLMTransport:
    """`ModelTransport` over a `TestLLM`, so `LoopEngine` can run fully offline."""

    __test__ = False

    def __init__(self, llm: TestLLM) -> None:
        self.llm = llm

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        caps: Any = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[dict[str, int]], None] | None = None,
        cancel_event: Any = None,
        turn_index: int = 0,
    ) -> Any:
        from atlas.engine.transport import TransportResponse

        turn = await self.llm.complete(messages, tools=tools)
        if turn.content and on_text_delta is not None:
            on_text_delta(turn.content)
        usage = {
            "prompt_tokens": turn.usage.prompt_tokens,
            "completion_tokens": turn.usage.completion_tokens,
            "cached_tokens": turn.usage.cache_read_tokens,
            "cache_write_tokens": turn.usage.cache_write_tokens,
            "reasoning_tokens": 0,
            "total_tokens": turn.usage.prompt_tokens + turn.usage.completion_tokens,
        }
        if on_usage is not None and (usage["prompt_tokens"] or usage["completion_tokens"]):
            on_usage(usage)
        return TransportResponse(
            content=turn.content,
            tool_calls=[_openai_tool_call(c, i) for i, c in enumerate(turn.tool_calls)],
            finish_reason=turn.finish_reason,
            reasoning_content=turn.reasoning_content,
            usage=usage if (usage["prompt_tokens"] or usage["completion_tokens"]) else {},
            cost_usd=turn.usage.cost_usd,
            latency_ms=turn.usage.response_latency_ms,
        )


__all__ = ["ScriptedTurn", "TestLLM", "TestLLMTransport"]
