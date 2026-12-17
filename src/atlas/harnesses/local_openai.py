"""The OpenAI-compatible tool loop for local model servers (LM Studio, Ollama).

`run_openai_tool_loop` is the streaming loop the local Gemma chat driver runs on, and
`LocalOpenAIAdapter` reports the local harness in `atlas doctor`. The pipeline-era build
(`LocalOpenAIAdapter.run_workspace_task`) was removed on 2026-12-17 (owner decision of
2026-12-07, docs/HARNESS_FULL_POWER_PLAN.md section 12).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from atlas.engine.capabilities import (
    ModelCapabilities,
    is_context_window_exceeded,
    resolve_model_capabilities,
)
from atlas.engine.hooks import HookDispatcher
from atlas.engine.loop import (
    DispatchToolExecutor,
    LoopEngine,
    LoopResult,
    ToolExecutor,
    empty_totals,
    merge_usage,
)
from atlas.engine.metrics import RunMetrics
from atlas.engine.middleware import TruncationGuardMiddleware, TurnMiddleware
from atlas.engine.secrets import SecretRegistry
from atlas.engine.trajectory import TrajectoryLog
from atlas.engine.transport import (
    OpenAICompatTransport,
    TransportError,
    extract_usage,
    has_repetition_loop,
)

from .base import (
    AuthStatus,
    HarnessError,
)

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


# Silence unused-type check warning when Callable is only used in helper type hints.
_CallableRef = Callable[[dict[str, int]], None]
_AwaitableRef = Awaitable[str]
