"""Model transports for the engine loop (ADR 0002 A8, A11, B7, B8).

`OpenAICompatTransport` talks to any OpenAI-compatible `/chat/completions` server (LM
Studio, Ollama, llama.cpp, vLLM) with SSE streaming and a JSON fallback, retries
transient failures with exponential backoff, validates the response shape, keeps
`reasoning_content`, masks known secrets in streamed text, and stops a reply that has
fallen into a repetition loop. `LiteLLMTransport` does the same job through LiteLLM for
cloud models.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any, Protocol

import httpx
from pydantic import Field

from atlas.engine.base import EngineModel
from atlas.engine.capabilities import ModelCapabilities, is_transient_http_error
from atlas.engine.secrets import (
    SecretRegistry,
    StreamOutputMask,
    TTLStateMap,
    active_secret_registry,
)

logger = logging.getLogger("atlas.engine.transport")


class TransportResponse(EngineModel):
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str | None = None
    reasoning_content: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    cost_usd: float | None = None
    cost_source: str | None = None
    latency_ms: float = 0.0
    used_model: str | None = None


class TransportError(RuntimeError):
    """A request failed. `retryable` says whether the transport may try again."""

    def __init__(
        self, message: str, *, status_code: int | None = None, retryable: bool = False
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class StreamStalledError(TransportError):
    """The server stopped sending tokens for longer than `idle_seconds`."""


class ModelTransport(Protocol):
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        caps: ModelCapabilities,
        on_text_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[dict[str, int]], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        turn_index: int = 0,
    ) -> TransportResponse: ...


def extract_usage(usage_obj: Any) -> dict[str, int]:
    """Token counts from an OpenAI-style `usage` object (cached = prompt-cache reads)."""
    if not isinstance(usage_obj, dict):
        return {}
    prompt = int(usage_obj.get("prompt_tokens") or 0)
    completion = int(usage_obj.get("completion_tokens") or 0)
    total = int(usage_obj.get("total_tokens") or (prompt + completion))
    p_details = usage_obj.get("prompt_tokens_details") or {}
    c_details = usage_obj.get("completion_tokens_details") or {}
    cached = int((p_details.get("cached_tokens") if isinstance(p_details, dict) else 0) or 0)
    reasoning = int(
        (c_details.get("reasoning_tokens") if isinstance(c_details, dict) else 0)
        or usage_obj.get("reasoning_tokens")
        or 0
    )
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def has_repetition_loop(text: str) -> bool:
    """True when the tail of a stream is stuck in a repeating >=12-char cycle."""
    if len(text) < 96:
        return False
    tail = text[-1000:]
    max_period = min(80, len(tail) // 8)
    for period in range(12, max_period + 1):
        unit = tail[-period:]
        if not unit.strip() or len(set(unit)) < 3:
            continue
        if tail.endswith(unit * 8):
            return True
    return False


def _parse_tool_calls(raw_tcs: Any, turn_index: int) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tcs if isinstance(raw_tcs, list) else []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments")
        parsed.append(
            {
                "id": str(tc.get("id") or f"call_{turn_index}_{idx}"),
                "type": "function",
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": args if isinstance(args, str) else json.dumps(args or {}),
                },
            }
        )
    return parsed


def _backoff_seconds(attempt: int, status_code: int | None, base: float, retry_after: str | None):
    if retry_after:
        try:
            return min(60.0, max(0.0, float(retry_after)))
        except ValueError:
            pass
    factor = 2.0 if status_code == 429 else 1.0
    return min(60.0, base * factor * (2**attempt))


class OpenAICompatTransport:
    """Streaming `/chat/completions` client with retries and stream hygiene."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_seconds: float = 600.0,
        idle_seconds: float | None = None,
        reasoning_effort: str | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = 0.2,
        max_retries: int = 5,
        retry_base_seconds: float = 1.0,
        secrets: SecretRegistry | None = None,
        client: httpx.AsyncClient | None = None,
        tool_choice: str = "auto",
    ) -> None:
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.idle_seconds = idle_seconds
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.temperature = temperature
        self.max_retries = max(0, int(max_retries))
        self.retry_base_seconds = float(retry_base_seconds)
        self.secrets = secrets
        self.tool_choice = tool_choice
        self._client = client
        self._owns_client = client is None
        # Per-request stream state, keyed by a fresh stream key, reaped after 30 minutes.
        self.streams: TTLStateMap[str, dict[str, Any]] = TTLStateMap(
            ttl_seconds=1800.0, max_entries=64
        )

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=15.0,
                    read=max(self.timeout_seconds, 60.0),
                    write=30.0,
                    pool=15.0,
                )
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def build_payload(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], caps: ModelCapabilities
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": self.tool_choice,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not tools:
            payload.pop("tools")
            payload.pop("tool_choice")
        payload.update(caps.sampling_kwargs(self.temperature))
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.max_completion_tokens is not None:
            # Local servers (LM Studio, Ollama, llama.cpp) take `max_completion_tokens`;
            # cloud models get whichever key they accept.
            key = (
                "max_completion_tokens"
                if caps.is_local or caps.uses_max_completion_tokens
                else "max_tokens"
            )
            payload[key] = int(self.max_completion_tokens)
        return payload

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        caps: ModelCapabilities,
        on_text_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[dict[str, int]], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        turn_index: int = 0,
    ) -> TransportResponse:
        payload = self.build_payload(messages, tools, caps)
        attempt = 0
        while True:
            stream_key = uuid.uuid4().hex
            self.streams.reap()
            self.streams.set(stream_key, {"turn": turn_index, "chars": 0})
            emitted = {"any": False}

            def _delta(piece: str, _emitted: dict[str, bool] = emitted) -> None:
                _emitted["any"] = True
                if on_text_delta is not None and piece:
                    on_text_delta(piece)

            started = time.monotonic()
            try:
                resp = await self._stream_once(
                    payload,
                    turn_index=turn_index,
                    on_text_delta=_delta,
                    on_usage=on_usage,
                    cancel_event=cancel_event,
                    stream_key=stream_key,
                )
                resp.latency_ms = round((time.monotonic() - started) * 1000, 1)
                return resp
            except TransportError as exc:
                # Never retry once text reached the user: a replay would duplicate it.
                if not exc.retryable or emitted["any"] or attempt >= self.max_retries:
                    raise
                delay = _backoff_seconds(
                    attempt, exc.status_code, self.retry_base_seconds,
                    getattr(exc, "retry_after", None),
                )
                logger.info(
                    "Transient model error (%s); retry %d/%d in %.1fs",
                    exc, attempt + 1, self.max_retries, delay,
                )
                attempt += 1
                await asyncio.sleep(delay)
            finally:
                self.streams.pop(stream_key)

    async def _stream_once(
        self,
        payload: dict[str, Any],
        *,
        turn_index: int,
        on_text_delta: Callable[[str], None],
        on_usage: Callable[[dict[str, int]], None] | None,
        cancel_event: asyncio.Event | None,
        stream_key: str,
    ) -> TransportResponse:
        reg = self.secrets or active_secret_registry()
        mask = StreamOutputMask(reg) if reg is not None else None

        def emit(piece: str) -> None:
            on_text_delta(mask.feed(piece) if mask is not None else piece)

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        turn_usage: dict[str, int] = {}
        stream_tail = ""
        chars_since_check = 0
        try:
            stream_ctx = self._http().stream("POST", self.url, json=payload)
            resp = await stream_ctx.__aenter__()
        except httpx.TransportError as exc:
            raise TransportError(
                f"Local model request to {self.url} failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        try:
            if resp.status_code >= 400:
                raw_err = (await resp.aread()).decode("utf-8", errors="replace")
                safe_err = reg.mask_text(raw_err[:400]) if reg is not None else raw_err[:400]
                err = TransportError(
                    f"Local model HTTP {resp.status_code} from {self.url}: {safe_err}",
                    status_code=resp.status_code,
                    retryable=is_transient_http_error(resp.status_code, raw_err),
                )
                err.retry_after = resp.headers.get("retry-after")  # type: ignore[attr-defined]
                raise err
            ctype = (resp.headers.get("content-type") or "").lower()
            if "application/json" in ctype and "text/event-stream" not in ctype:
                raw = await resp.aread()
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise TransportError(
                        f"Local model returned invalid JSON: {exc}", retryable=True
                    ) from exc
                if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
                    raise TransportError(
                        "Local model response has no `choices` list "
                        f"(got {str(data)[:200]!r}).",
                        retryable=False,
                    )
                turn_usage = extract_usage(data.get("usage"))
                if turn_usage and on_usage is not None:
                    on_usage(turn_usage)
                choice = (data.get("choices") or [{}])[0]
                if not isinstance(choice, dict):
                    choice = {}
                msg = choice.get("message") or {}
                content = str(msg.get("content") or "")
                if content:
                    emit(content)
                if mask is not None:
                    tail = mask.flush()
                    if tail:
                        on_text_delta(tail)
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                masked_content = reg.mask_text(content) if reg is not None else content
                masked_reasoning = (
                    reg.mask_text(str(reasoning))
                    if reasoning and reg is not None
                    else (str(reasoning) if reasoning else None)
                )
                return TransportResponse(
                    content=masked_content,
                    tool_calls=_parse_tool_calls(msg.get("tool_calls") or [], turn_index),
                    finish_reason=choice.get("finish_reason"),
                    reasoning_content=masked_reasoning,
                    usage=turn_usage,
                )

            line_iter = resp.aiter_lines().__aiter__()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Cancelled by user")
                try:
                    if self.idle_seconds is not None and self.idle_seconds > 0:
                        line = await asyncio.wait_for(
                            line_iter.__anext__(), timeout=self.idle_seconds
                        )
                    else:
                        line = await line_iter.__anext__()
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    raise StreamStalledError(
                        f"Local stream stalled: no tokens received for {self.idle_seconds:.0f}s."
                    ) from None
                except httpx.TransportError as exc:
                    raise TransportError(
                        f"Local model stream broke: {type(exc).__name__}: {exc}",
                        retryable=not content_parts and not tool_calls_by_idx,
                    ) from exc
                stripped = line.strip()
                if not stripped.startswith("data:"):
                    continue
                data_str = stripped[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("usage"), dict):
                    parsed_u = extract_usage(chunk["usage"])
                    if parsed_u:
                        turn_usage = parsed_u
                        if on_usage is not None:
                            on_usage(parsed_u)
                added: list[str] = []
                for choice in chunk.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        continue
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        content_parts.append(piece)
                        added.append(piece)
                        emit(piece)
                    think = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(think, str) and think:
                        reasoning_parts.append(think)
                    for tc_delta in delta.get("tool_calls") or []:
                        if not isinstance(tc_delta, dict):
                            continue
                        idx = tc_delta.get("index")
                        if idx is None:
                            idx = max(len(tool_calls_by_idx) - 1, 0)
                        entry = tool_calls_by_idx.setdefault(
                            int(idx),
                            {
                                "id": f"call_{turn_index}_{int(idx)}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc_delta.get("id"):
                            entry["id"] = str(tc_delta["id"])
                        fn_delta = tc_delta.get("function") or {}
                        if fn_delta.get("name"):
                            entry["function"]["name"] += str(fn_delta["name"])
                        if fn_delta.get("arguments"):
                            arg_piece = str(fn_delta["arguments"])
                            entry["function"]["arguments"] += arg_piece
                            added.append(arg_piece)
                if added:
                    joined = "".join(added)
                    state = self.streams.get(stream_key)
                    if state is not None:
                        state["chars"] = int(state.get("chars", 0)) + len(joined)
                    stream_tail = (stream_tail + joined)[-1200:]
                    chars_since_check += len(joined)
                    if chars_since_check >= 256:
                        chars_since_check = 0
                        if has_repetition_loop(stream_tail):
                            finish_reason = "repetition_loop"
                            logger.warning(
                                "Aborted local turn %d stream after a repetition loop.",
                                turn_index + 1,
                            )
                            break
        finally:
            await stream_ctx.__aexit__(None, None, None)
        if mask is not None:
            tail = mask.flush()
            if tail:
                on_text_delta(tail)
        joined_content = "".join(content_parts)
        joined_reasoning = "".join(reasoning_parts) or None
        if reg is not None:
            joined_content = reg.mask_text(joined_content)
            if joined_reasoning is not None:
                joined_reasoning = reg.mask_text(joined_reasoning)
        return TransportResponse(
            content=joined_content,
            tool_calls=[tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)],
            finish_reason=finish_reason,
            reasoning_content=joined_reasoning,
            usage=turn_usage,
        )


class LiteLLMTransport:
    """LiteLLM call transport per turn (non-streaming default, or streaming when `stream=True`)."""

    def __init__(
        self,
        model: str,
        *,
        max_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        max_retries: int = 2,
        retry_base_seconds: float = 1.0,
        completion_fn: Callable[..., Any] | None = None,
        secrets: SecretRegistry | None = None,
        stream: bool = False,
    ) -> None:
        self.model = model
        self.max_tokens = int(max_tokens)
        self.timeout_seconds = float(timeout_seconds)
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_retries = max(0, int(max_retries))
        self.retry_base_seconds = float(retry_base_seconds)
        self._completion_fn = completion_fn
        self.secrets = secrets
        self.stream = bool(stream)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        caps: ModelCapabilities,
        on_text_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[dict[str, int]], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        turn_index: int = 0,
    ) -> TransportResponse:
        from atlas.telemetry import extract_usage_metrics

        if self._completion_fn is None:
            import litellm

            completion_fn: Callable[..., Any] = litellm.acompletion
        else:
            completion_fn = self._completion_fn
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": self.timeout_seconds,
            **caps.token_limit_kwargs(self.max_tokens),
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.temperature is not None:
            kwargs.update(caps.sampling_kwargs(self.temperature))
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        use_stream = self.stream and on_text_delta is not None
        if use_stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
        attempt = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled by user")
            started = time.monotonic()
            try:
                resp = await completion_fn(**kwargs)
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if attempt >= self.max_retries or not is_transient_http_error(status, exc):
                    raise
                await asyncio.sleep(
                    _backoff_seconds(attempt, status, self.retry_base_seconds, None)
                )
                attempt += 1

        reg = self.secrets or active_secret_registry()
        if hasattr(resp, "__aiter__"):
            # Hold back a possible partial secret between chunks (ADR 0002 B7): masking each
            # chunk on its own lets a key split across two chunks through.
            stream_mask = StreamOutputMask(reg) if reg is not None else None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tcs_by_idx: dict[int, dict[str, Any]] = {}
            stream_finish: str | None = None
            stream_usage: dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
            }
            stream_cost: float | None = None
            stream_cost_src: str | None = None
            used_model_stream: str | None = None
            async for chunk in resp:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Cancelled by user")
                cm = getattr(chunk, "model", None)
                if isinstance(cm, str) and cm:
                    used_model_stream = cm
                cmetrics = extract_usage_metrics(chunk)
                if cmetrics.get("usage_reported"):
                    stream_usage = {
                        k: int(cmetrics.get(k) or 0)
                        for k in stream_usage
                    }
                    if on_usage is not None:
                        on_usage(stream_usage)
                if cmetrics.get("cost_usd") is not None:
                    stream_cost = float(cmetrics["cost_usd"])
                    stream_cost_src = str(cmetrics.get("cost_source") or "") or None
                c_choices = getattr(chunk, "choices", None) or []
                if not c_choices:
                    continue
                ch0 = c_choices[0]
                if getattr(ch0, "finish_reason", None):
                    stream_finish = str(ch0.finish_reason)
                delta = getattr(ch0, "delta", None)
                if delta is None:
                    continue
                dtext = getattr(delta, "content", None)
                if isinstance(dtext, str) and dtext:
                    masked_d = stream_mask.feed(dtext) if stream_mask is not None else dtext
                    if masked_d:
                        content_parts.append(masked_d)
                        if on_text_delta is not None:
                            on_text_delta(masked_d)
                dreason = getattr(delta, "reasoning_content", None)
                if isinstance(dreason, str) and dreason:
                    reasoning_parts.append(dreason)
                for tc in getattr(delta, "tool_calls", None) or []:
                    idx = int(getattr(tc, "index", 0) or 0)
                    slot = tcs_by_idx.setdefault(
                        idx, {"id": "", "function": {"name": "", "arguments": ""}}
                    )
                    tc_id = getattr(tc, "id", None)
                    if tc_id:
                        slot["id"] = str(tc_id)
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        fn_name = getattr(fn, "name", None)
                        if fn_name:
                            slot["function"]["name"] = str(fn_name)
                        fn_args = getattr(fn, "arguments", None)
                        if fn_args:
                            slot["function"]["arguments"] += str(fn_args)
            if stream_mask is not None and (tail := stream_mask.flush()):
                content_parts.append(tail)
                if on_text_delta is not None:
                    on_text_delta(tail)
            full_content = "".join(content_parts)
            full_reasoning: str | None = "".join(reasoning_parts) or None
            if full_reasoning is not None and reg is not None:
                full_reasoning = reg.mask_text(full_reasoning)
            ordered_tcs = [tcs_by_idx[i] for i in sorted(tcs_by_idx)]
            return TransportResponse(
                content=full_content,
                tool_calls=_parse_tool_calls(ordered_tcs, turn_index),
                finish_reason=stream_finish,
                reasoning_content=full_reasoning,
                usage=stream_usage,
                cost_usd=stream_cost,
                cost_source=stream_cost_src,
                latency_ms=round((time.monotonic() - started) * 1000, 1),
                used_model=used_model_stream,
            )

        metrics = extract_usage_metrics(resp)
        usage = {
            k: int(metrics.get(k) or 0)
            for k in (
                "prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens",
                "reasoning_tokens", "total_tokens",
            )
        }
        if on_usage is not None and metrics.get("usage_reported"):
            on_usage(usage)
        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise TransportError("Model response has no choices.", retryable=False)
        choice = choices[0]
        msg = getattr(choice, "message", None)
        content = str(getattr(msg, "content", None) or "")
        if reg is not None:
            content = reg.mask_text(content)
        if content and on_text_delta is not None:
            on_text_delta(content)
        raw_tcs = []
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            raw_tcs.append(
                {
                    "id": str(getattr(tc, "id", "") or ""),
                    "function": {
                        "name": str(getattr(fn, "name", "") or ""),
                        "arguments": str(getattr(fn, "arguments", "") or "{}"),
                    },
                }
            )
        reasoning = getattr(msg, "reasoning_content", None)
        masked_reasoning = (
            reg.mask_text(str(reasoning))
            if reasoning and reg is not None
            else (str(reasoning) if reasoning else None)
        )
        cost = metrics.get("cost_usd")
        return TransportResponse(
            content=content,
            tool_calls=_parse_tool_calls(raw_tcs, turn_index),
            finish_reason=getattr(choice, "finish_reason", None),
            reasoning_content=masked_reasoning,
            usage=usage,
            cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
            cost_source=str(metrics.get("cost_source") or "") or None,
            latency_ms=round((time.monotonic() - started) * 1000, 1),
            used_model=str(getattr(resp, "model", "") or "") or None,
        )


__all__ = [
    "LiteLLMTransport",
    "ModelTransport",
    "OpenAICompatTransport",
    "StreamStalledError",
    "TransportError",
    "TransportResponse",
    "extract_usage",
    "has_repetition_loop",
]
