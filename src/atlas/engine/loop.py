"""`LoopEngine`: the shared model ⇄ tools turn loop (ADR 0002 A1–A11, B5, B7).

One turn: middleware `before_turn` → model call → `after_response` (may drop cut-off
tool calls) → tools run (reads in parallel, writes serialized, outputs clipped, masked
and marked untrusted) → `after_turn` (stuck detection). A text-only reply ends the loop
unless an `on_stop` middleware vetoes it (verify-on-stop).

Tool calls whose arguments are not valid JSON are never replayed into the history: some
local servers (LM Studio) crash on malformed `tool_calls`. Arguments that are replayed
are re-serialized canonically so the prompt prefix stays byte-stable for the KV cache.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import ConfigDict, Field

from atlas.engine.base import EngineModel
from atlas.engine.capabilities import ModelCapabilities, is_context_window_exceeded
from atlas.engine.hooks import HookDispatcher, HookEventType
from atlas.engine.metrics import EngineTokenUsage, RunMetrics
from atlas.engine.middleware import (
    LoopState,
    TruncationGuardMiddleware,
    TurnDecision,
    TurnMiddleware,
    content_hash,
    is_verify_command,
    validated_arguments_hash,
)
from atlas.engine.policy import (
    ConfirmationPolicy,
    EnsembleSecurityAnalyzer,
    NeverConfirm,
    PolicyAssessment,
    SecurityAnalyzer,
)
from atlas.engine.prompts import normalize_tool_call_arguments
from atlas.engine.secrets import SecretRegistry
from atlas.engine.tools import (
    ToolCallOutcome,
    ToolCallRequest,
    ToolRegistry,
    normalize_args_with_aliases,
)
from atlas.engine.trajectory import ExecutionStatus, TrajectoryLog
from atlas.engine.transport import ModelTransport, TransportResponse
from atlas.engine.truncate import parse_command_exit_code
from atlas.fingerprints import fingerprint

logger = logging.getLogger("atlas.engine.loop")

_REPETITION_HINT = (
    "Your `{names}` call entered a repeating output loop (e.g. inventing long base64 data) "
    "and was stopped. Call `write_file` again using the tiny 1x1 JPEG data URI from your "
    "instructions (`data:image/jpeg;base64,...` under 200 chars), never a large base64 blob."
)
_TRUNCATED_TEXT_HINT = (
    "Your response stopped before calling a file tool. Call `write_file` directly with "
    "concise content and continue."
)


class ToolExecutor(Protocol):
    async def execute(
        self, calls: list[ToolCallRequest], *, caps: ModelCapabilities
    ) -> list[ToolCallOutcome]: ...


class RegistryToolExecutor:
    """Run calls through a `ToolRegistry` (parallel reads, locks, clipping, taint)."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        artifact_dir: Path | None = None,
        secrets: SecretRegistry | None = None,
        wrap_untrusted: bool = True,
    ) -> None:
        self.registry = registry
        self.artifact_dir = artifact_dir
        self.secrets = secrets
        self.wrap_untrusted = wrap_untrusted

    def schemas(self) -> list[dict[str, Any]]:
        return self.registry.openai_schemas()

    async def execute(
        self, calls: list[ToolCallRequest], *, caps: ModelCapabilities
    ) -> list[ToolCallOutcome]:
        mask = self.secrets.mask_text if self.secrets is not None else None
        return await self.registry.execute_batch(
            calls,
            caps=caps,
            artifact_dir=self.artifact_dir,
            wrap_untrusted=self.wrap_untrusted,
            mask=mask,
        )


_DOC_SUFFIXES = (".md", ".markdown", ".txt", ".rst", ".adoc")
MUTATING_TOOL_NAMES = frozenset({"write_file", "edit_file", "undo_edit", "delete_file"})
PARALLEL_SAFE_CHAT_TOOLS = frozenset(
    {
        "read_file",
        "list_files",
        "glob_files",
        "grep_search",
        "grep_files",
        "search_brain",
        "read_brain_note",
        "search_qdrant",
        "lookup_repo_map",
    }
)


class DispatchToolExecutor:
    """Adapter for the legacy `dispatch_tool(name, args_json) -> str` callback.

    Calls execute in order, optionally running contiguous `parallel_safe_tools` batches
    concurrently via `asyncio.gather` (closing ADR 0002 A6 in interactive chat).
    """

    def __init__(
        self,
        dispatch_tool: Callable[[str, str], Awaitable[str]],
        *,
        on_tool_call: Callable[[str, str], None] | None = None,
        mutating_tools: frozenset[str] = MUTATING_TOOL_NAMES,
        parallel_safe_tools: frozenset[str] = frozenset(),
    ) -> None:
        self.dispatch_tool = dispatch_tool
        self.on_tool_call = on_tool_call
        self.mutating_tools = mutating_tools
        self.parallel_safe_tools = parallel_safe_tools

    async def _run_one(self, call: ToolCallRequest) -> ToolCallOutcome:
        raw = call.arguments if isinstance(call.arguments, str) else json.dumps(call.arguments)
        if self.on_tool_call is not None:
            self.on_tool_call(call.name, raw)
        text = str(await self.dispatch_tool(call.name, raw))
        is_error = text.startswith(("Error", "Tool error", "Tool argument JSON error"))
        try:
            args = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            args = {}
        return ToolCallOutcome(
            id=call.id,
            name=call.name,
            content=text,
            is_error=is_error,
            mutated=call.name in self.mutating_tools
            and not is_error
            and not text.startswith("Denied"),
            arguments=args if isinstance(args, dict) else {},
        )

    async def execute(
        self, calls: list[ToolCallRequest], *, caps: ModelCapabilities
    ) -> list[ToolCallOutcome]:
        del caps
        if not self.parallel_safe_tools or len(calls) <= 1:
            return [await self._run_one(call) for call in calls]

        outcomes: list[ToolCallOutcome] = []
        batch: list[ToolCallRequest] = []
        for call in calls:
            if call.name in self.parallel_safe_tools:
                batch.append(call)
            else:
                if batch:
                    if len(batch) > 1:
                        outcomes.extend(await asyncio.gather(*(self._run_one(c) for c in batch)))
                    else:
                        outcomes.append(await self._run_one(batch[0]))
                    batch.clear()
                outcomes.append(await self._run_one(call))
        if batch:
            if len(batch) > 1:
                outcomes.extend(await asyncio.gather(*(self._run_one(c) for c in batch)))
            else:
                outcomes.append(await self._run_one(batch[0]))
        return outcomes


ConfirmFn = Callable[[str, dict[str, Any], PolicyAssessment], Awaitable[bool]]


class GuardedToolExecutor:
    """Policy, confirmation and hooks in front of another executor (B3, B6, B8).

    For each call: `PreToolUse` hooks (may deny, ask or rewrite the arguments), then the
    `PolicyRail` assessment and the confirmation policy. `hard_deny` always wins. Denied
    calls never run; the model gets a short refusal instead. `PostToolUse` hooks see each
    result and may inject follow-up steps.
    """

    def __init__(
        self,
        inner: ToolExecutor,
        *,
        workspace_root: Path,
        analyzer: SecurityAnalyzer | None = None,
        policy: ConfirmationPolicy | None = None,
        hooks: HookDispatcher | None = None,
        confirm: ConfirmFn | None = None,
        in_sandbox: bool = False,
        trajectory: TrajectoryLog | None = None,
        schemas: Mapping[str, dict[str, Any]] | None = None,
    ) -> None:
        self.inner = inner
        self.workspace_root = workspace_root
        self.analyzer = analyzer or EnsembleSecurityAnalyzer()
        self.policy: ConfirmationPolicy = policy or NeverConfirm()
        self.hooks = hooks
        self.confirm = confirm
        self.in_sandbox = in_sandbox
        self.trajectory = trajectory
        if schemas is not None:
            self.schemas: dict[str, dict[str, Any]] = dict(schemas)
        elif isinstance(inner, RegistryToolExecutor):
            self.schemas = {
                name: inner.registry.spec(name).parameters for name in inner.registry.names
            }
        else:
            self.schemas = {}
        self.injected_steps: list[str] = []

    @staticmethod
    def _args(call: ToolCallRequest) -> dict[str, Any]:
        if isinstance(call.arguments, dict):
            return dict(call.arguments)
        try:
            parsed = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    async def _gate(
        self, call: ToolCallRequest, *, caps: ModelCapabilities
    ) -> tuple[ToolCallRequest | None, str]:
        # Always fold argument aliases here, whatever the model: the policy must judge the
        # same arguments the tool will run with, and downstream executors (the chat toolkit
        # repairs `cmd` -> `command` for every model) could otherwise rename a key after
        # the check. The normalized call is what the inner executor receives.
        args = normalize_args_with_aliases(
            call.name, self._args(call), self.schemas.get(call.name), apply_aliases=True
        )
        call = call.model_copy(update={"arguments": json.dumps(args)})
        note = ""
        ask = False
        if self.hooks:
            decision = await self.hooks.dispatch(
                HookEventType.PRE_TOOL_USE, {"tool_name": call.name, "tool_input": args}
            )
            if decision.decision == "deny":
                return None, f"Denied by hook: {decision.reason or 'no reason given'}"
            if decision.overwrite is not None:
                args = normalize_args_with_aliases(
                    call.name,
                    dict(decision.overwrite),
                    self.schemas.get(call.name),
                    apply_aliases=True,
                )
                call = call.model_copy(update={"arguments": json.dumps(args)})
                note = " (arguments were rewritten by a hook)"
            ask = decision.decision in ("ask", "force_ask")
        assessment = self.analyzer.analyze(call.name, args, workspace_root=self.workspace_root)
        verdict = self.policy.decision(call.name, args, assessment, in_sandbox=self.in_sandbox)
        if assessment.hard_deny or verdict == "deny":
            reasons = "; ".join(assessment.reasons) or "policy"
            return None, f"Denied by policy ({assessment.rule_id or 'rule'}): {reasons}"
        if ask or verdict == "ask":
            approved = self.confirm is not None and await self.confirm(call.name, args, assessment)
            if not approved:
                return None, f"Denied: approval needed to run {call.name} and none was given."
        return call, note

    async def execute(
        self, calls: list[ToolCallRequest], *, caps: ModelCapabilities
    ) -> list[ToolCallOutcome]:
        gated: list[tuple[ToolCallRequest, ToolCallRequest | None, str]] = []
        for call in calls:
            allowed, note = await self._gate(call, caps=caps)
            gated.append((call, allowed, note))
        runnable = [allowed for _, allowed, _ in gated if allowed is not None]
        results = iter(await self.inner.execute(runnable, caps=caps) if runnable else [])
        outcomes: list[ToolCallOutcome] = []
        for original, allowed, note in gated:
            if allowed is None:
                outcome = ToolCallOutcome(
                    id=original.id, name=original.name, content=note, is_error=True,
                    arguments=self._args(original),
                )
            else:
                outcome = next(results)
                if note:
                    outcome = outcome.model_copy(update={"content": outcome.content + note})
                if self.hooks:
                    post = await self.hooks.dispatch(
                        HookEventType.POST_TOOL_USE,
                        {"tool_name": outcome.name, "tool_input": outcome.arguments,
                         "tool_response": outcome.content[:20_000]},
                    )
                    self.injected_steps.extend(post.inject_steps)
            if self.trajectory is not None:
                self.trajectory.append(
                    "tool_call", {"id": original.id, "name": original.name,
                                  "arguments": original.arguments}
                )
                self.trajectory.append(
                    "tool_result", {"id": outcome.id, "name": outcome.name,
                                    "content": outcome.content[:20_000],
                                    "is_error": outcome.is_error}
                )
            outcomes.append(outcome)
        return outcomes


class LoopResult(EngineModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    final_text: str = ""
    turns: int = 0
    stuck: bool = False
    stuck_scenario: str | None = None
    halted_reason: str | None = None
    totals: dict[str, Any] = Field(default_factory=dict)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    files_touched: list[str] = Field(default_factory=list)
    mutated_since_last_verify: bool = False


def empty_totals() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "usage_reported": False,
    }


def merge_usage(totals: dict[str, Any], turn_usage: dict[str, int]) -> None:
    if not turn_usage:
        return
    totals["usage_reported"] = True
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens",
                "total_tokens"):
        totals[key] = int(totals.get(key) or 0) + int(turn_usage.get(key) or 0)


def _valid_json_object(text: str) -> bool:
    try:
        parsed = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict)


@dataclass(frozen=True)
class TurnActivity:
    """Structured per-turn diagnostic event emitted by `LoopEngine`."""

    timestamp: str
    turn: int
    label: str
    tools: tuple[str, ...]
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str
    kind: str = "turn"


class LoopEngine:
    """Drive a model and its tools until it finishes, halts, or runs out of turns."""

    def __init__(
        self,
        *,
        transport: ModelTransport,
        tools: ToolExecutor,
        tool_schemas: list[dict[str, Any]],
        caps: ModelCapabilities,
        middlewares: list[TurnMiddleware] | None = None,
        max_turns: int = 24,
        metrics: RunMetrics | None = None,
        totals: dict[str, Any] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_repetition: Callable[[], None] | None = None,
        on_turn: Callable[[LoopState, TransportResponse], None] | None = None,
        on_activity: Callable[[TurnActivity], None] | None = None,
        repetition_recovery_hint: str | None = None,
        truncated_text_hint: str | None = None,
        log_prefix: str = "[engine]",
        trajectory: TrajectoryLog | None = None,
        hooks: HookDispatcher | None = None,
    ) -> None:
        self.trajectory = trajectory
        self.hooks = hooks
        self.transport = transport
        self.tools = tools
        self.tool_schemas = tool_schemas
        self.caps = caps
        self.middlewares = (
            list(middlewares) if middlewares is not None else [TruncationGuardMiddleware()]
        )
        self.max_turns = max(1, int(max_turns))
        self.metrics = metrics or RunMetrics()
        self.totals = totals if totals is not None else empty_totals()
        self.on_text_delta = on_text_delta
        self.on_repetition = on_repetition
        self.on_turn = on_turn
        self.on_activity = on_activity
        self.rep_hint = repetition_recovery_hint or _REPETITION_HINT
        self.text_hint = truncated_text_hint or _TRUNCATED_TEXT_HINT
        self.log_prefix = log_prefix
        self.state: LoopState | None = None

    async def _decide(self, hook: str, state: LoopState, turn: Any = None) -> TurnDecision:
        """First non-`continue` decision from the middleware chain (`compact` continues)."""
        for mw in self.middlewares:
            fn = getattr(mw, hook, None)
            if fn is None:
                continue
            should_compact = getattr(mw, "should_compact", None)
            if (
                hook == "before_turn"
                and self.hooks is not None
                and callable(should_compact)
                and should_compact(state)
            ):
                compact_hook = await self.hooks.dispatch(
                    HookEventType.PRE_COMPACT,
                    {"messages": len(state.messages), "reason": "context over threshold"},
                )
                if compact_hook.decision == "deny":
                    continue
            decision = await (fn(state) if hook == "before_turn" else fn(state, turn))
            if decision.action == "compact" and hook == "before_turn":
                self._log(
                    "condensation",
                    {"reason": decision.reason or "context over threshold",
                     "messages": len(state.messages)},
                )
                continue
            if decision.action != "continue" or decision.skip_tools:
                return decision
        return TurnDecision()

    def _record_outcomes(self, state: LoopState, outcomes: list[ToolCallOutcome]) -> None:
        for out in outcomes:
            state.add_event(
                kind="tool",
                name=out.name,
                args_hash=validated_arguments_hash(out.name, out.arguments),
                result_hash=content_hash(out.content),
                is_error=out.is_error,
                fingerprint=fingerprint(out.name, out.content) if out.is_error else "",
            )
            if out.mutated:
                path = out.arguments.get("path")
                # Prose edits (README, notes) do not need a test run before finishing.
                if not (isinstance(path, str) and path.lower().endswith(_DOC_SUFFIXES)):
                    state.mutated_since_last_verify = True
                if isinstance(path, str) and path and path not in state.files_touched:
                    state.files_touched.append(path)
            command = out.arguments.get("command")
            exit_code = (
                out.exit_code if out.exit_code is not None else parse_command_exit_code(out.content)
            )
            if (
                isinstance(command, str)
                and is_verify_command(command)
                and not out.is_error
                and exit_code == 0
            ):
                state.mutated_since_last_verify = False

    def _emit_activity(
        self,
        *,
        turn: int,
        label: str,
        tools: tuple[str, ...],
        usage: dict[str, int],
        finish_reason: str,
        kind: str,
        log_fmt: str,
        log_args: tuple[Any, ...],
    ) -> None:
        if self.on_activity is not None:
            logger.debug(log_fmt, *log_args)
            raw_in = usage.get("prompt_tokens")
            raw_out = usage.get("completion_tokens")
            self.on_activity(
                TurnActivity(
                    timestamp=time.strftime("%H:%M:%S"),
                    turn=turn,
                    label=label,
                    tools=tools,
                    prompt_tokens=int(raw_in) if raw_in is not None else None,
                    completion_tokens=int(raw_out) if raw_out is not None else None,
                    finish_reason=finish_reason,
                    kind=kind,
                )
            )
            return
        logger.info(log_fmt, *log_args)

    def _log(self, kind: str, payload: dict[str, Any]) -> None:
        if self.trajectory is not None:
            self.trajectory.append(kind, payload)

    def _status(self, to: ExecutionStatus, reason: str = "") -> None:
        if self.trajectory is None:
            return
        try:
            self.trajectory.transition(to, reason=reason)
        except Exception:  # a bookkeeping slip must never stop the run
            logger.debug("trajectory transition to %s refused", to)

    async def _complete_with_recovery(
        self,
        state: LoopState,
        messages: list[dict[str, Any]],
        on_usage: Callable[[dict[str, int]], None],
        cancel_event: asyncio.Event | None,
        turn: int,
    ) -> TransportResponse:
        """Call the model; on a context-window overflow, condense once and retry."""
        try:
            return await self.transport.complete(
                messages, self.tool_schemas, caps=self.caps, on_text_delta=self.on_text_delta,
                on_usage=on_usage, cancel_event=cancel_event, turn_index=turn,
            )
        except Exception as exc:
            condenser = next(
                (m for m in self.middlewares if hasattr(m, "condense_in_place")), None
            )
            if condenser is None or not is_context_window_exceeded(exc):
                raise
            logger.info("%s context window exceeded; condensing and retrying", self.log_prefix)
            if self.hooks is not None:
                await self.hooks.dispatch(
                    HookEventType.PRE_COMPACT,
                    {"messages": len(messages), "reason": "context window exceeded"},
                )
            await condenser.condense_in_place(state, force_summarize=True)
            self._log("condensation", {"reason": "context window exceeded",
                                       "messages": len(messages)})
            return await self.transport.complete(
                messages, self.tool_schemas, caps=self.caps, on_text_delta=self.on_text_delta,
                on_usage=on_usage, cancel_event=cancel_event, turn_index=turn,
            )

    async def run(
        self,
        messages: list[dict[str, Any]],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> LoopResult:
        self._status(ExecutionStatus.RUNNING, "loop started")
        if self.hooks:
            await self.hooks.dispatch(HookEventType.SESSION_START, {"messages": len(messages)})
        try:
            result = await self._run(messages, cancel_event=cancel_event)
        except BaseException as exc:
            self._log("error", {"message": f"{type(exc).__name__}: {exc}"})
            self._status(ExecutionStatus.ERROR, type(exc).__name__)
            raise
        self._status(ExecutionStatus.STUCK if result.stuck else ExecutionStatus.FINISHED,
                     result.halted_reason or "")
        return result

    async def _run(
        self,
        messages: list[dict[str, Any]],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> LoopResult:
        state = LoopState(messages=[], max_turns=self.max_turns)
        # Share the caller's list (Pydantic would copy it on validation): middleware such as
        # the auto-condenser rewrites the conversation in place.
        state.messages = messages
        self.state = state
        final_text = ""
        halted: str | None = None
        if messages and messages[-1].get("role") == "user":
            self._log("user", {"content": str(messages[-1].get("content") or "")[:20_000]})

        def _on_usage_factory() -> tuple[Callable[[dict[str, int]], None], dict[str, bool]]:
            counted = {"done": False}

            def _on_usage(u: dict[str, int]) -> None:
                if not counted["done"]:
                    counted["done"] = True
                    merge_usage(self.totals, u)

            return _on_usage, counted

        for turn in range(self.max_turns):
            state.turn = turn
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled by user")
            pre = await self._decide("before_turn", state)
            if pre.action in ("halt_limit", "halt_stuck"):
                halted = pre.reason or pre.action
                break
            if pre.action == "nudge" and pre.message:
                messages.append({"role": "user", "content": pre.message})

            if self.hooks:
                hook_pre = await self.hooks.dispatch(
                    HookEventType.PRE_INVOCATION, {"turn": turn, "messages": len(messages)}
                )
                if hook_pre.inject_steps:
                    steps = "\n".join(f"- {s}" for s in hook_pre.inject_steps)
                    messages.append({"role": "user", "content": f"A project hook adds:\n{steps}"})
                if hook_pre.decision == "deny" or hook_pre.termination_behavior == "terminate":
                    halted = hook_pre.reason or "halted by PreInvocation hook"
                    break
            on_usage, counted = _on_usage_factory()
            resp = await self._complete_with_recovery(
                state, messages, on_usage, cancel_event, turn
            )
            if self.hooks:
                hook_post = await self.hooks.dispatch(
                    HookEventType.POST_INVOCATION,
                    {"turn": turn, "finish_reason": resp.finish_reason,
                     "tool_calls": len(resp.tool_calls)},
                )
                if hook_post.inject_steps and turn + 1 < self.max_turns:
                    steps = "\n".join(f"- {s}" for s in hook_post.inject_steps)
                    messages.append({"role": "user", "content": f"A project hook adds:\n{steps}"})
                if hook_post.decision == "deny" or hook_post.termination_behavior == "terminate":
                    halted = hook_post.reason or "halted by PostInvocation hook"
                    break
            self._log("assistant", {"content": resp.content, "tool_calls": resp.tool_calls,
                                    "finish_reason": resp.finish_reason})
            if resp.usage and not counted["done"]:
                merge_usage(self.totals, resp.usage)
            self.metrics.record(
                EngineTokenUsage(
                    prompt_tokens=int(resp.usage.get("prompt_tokens") or 0),
                    completion_tokens=int(resp.usage.get("completion_tokens") or 0),
                    cache_read_tokens=int(resp.usage.get("cached_tokens") or 0),
                    cache_write_tokens=int(resp.usage.get("cache_write_tokens") or 0),
                    response_latency_ms=resp.latency_ms,
                    cost_usd=resp.cost_usd,
                )
            )
            self.metrics.check_budget()
            if self.on_turn is not None:
                self.on_turn(state, resp)
            if resp.finish_reason == "repetition_loop" and self.on_repetition is not None:
                self.on_repetition()
            usage = resp.usage
            content = resp.content
            last_turn = turn + 1 >= self.max_turns

            if resp.tool_calls:
                gate = await self._decide("after_response", state, resp)
                valid: list[dict[str, Any]] = []
                bad_names: list[str] = []
                for tc in resp.tool_calls:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    args = str(fn.get("arguments") or "")
                    if gate.skip_tools or resp.finish_reason == "repetition_loop":
                        bad_names.append(name or "tool")
                    elif not _valid_json_object(args):
                        bad_names.append(name or "tool")
                    else:
                        valid.append(tc)

                if valid:
                    assistant: dict[str, Any] = {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": [
                            {
                                **tc,
                                "function": {
                                    **(tc.get("function") or {}),
                                    "arguments": normalize_tool_call_arguments(
                                        (tc.get("function") or {}).get("arguments")
                                    ),
                                },
                            }
                            for tc in valid
                        ],
                    }
                    if self.caps.preserve_reasoning_content and resp.reasoning_content:
                        assistant["reasoning_content"] = resp.reasoning_content
                    messages.append(assistant)
                    requests = [
                        ToolCallRequest(
                            id=str(tc.get("id") or f"call_{turn}"),
                            name=str((tc.get("function") or {}).get("name") or ""),
                            arguments=str((tc.get("function") or {}).get("arguments") or ""),
                        )
                        for tc in valid
                    ]
                    outcomes = await self.tools.execute(requests, caps=self.caps)
                    if self.trajectory is not None and not (
                        isinstance(self.tools, GuardedToolExecutor)
                        and self.tools.trajectory is self.trajectory
                    ):
                        for req in requests:
                            self.trajectory.append(
                                "tool_call",
                                {"id": req.id, "name": req.name, "arguments": req.arguments},
                            )
                        for out in outcomes:
                            self.trajectory.append(
                                "tool_result",
                                {
                                    "id": out.id,
                                    "name": out.name,
                                    "content": out.content[:20_000],
                                    "is_error": out.is_error,
                                },
                            )
                    summary: list[str] = []
                    for req, out in zip(requests, outcomes, strict=True):
                        path = out.arguments.get("path")
                        summary.append(f"{out.name}({path})" if path else out.name)
                        messages.append(
                            {"role": "tool", "tool_call_id": req.id, "content": out.content}
                        )
                    self._record_outcomes(state, outcomes)
                    injected = getattr(self.tools, "injected_steps", None)
                    if injected and not last_turn:
                        steps = "\n".join(f"- {s}" for s in injected)
                        messages.append(
                            {"role": "user", "content": f"A project hook adds:\n{steps}"}
                        )
                        injected.clear()
                    if bad_names and not last_turn:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Note: truncated/invalid JSON tool call(s) skipped: "
                                    f"{', '.join(bad_names)}. Retry those cleanly with "
                                    "shorter valid JSON."
                                ),
                            }
                        )
                    self._emit_activity(
                        turn=turn + 1,
                        label=", ".join(summary),
                        tools=tuple(out.name for out in outcomes),
                        usage=usage,
                        finish_reason=resp.finish_reason or "stop",
                        kind="tool",
                        log_fmt="%s local turn %d: %s (in=%s out=%s, finish=%s)",
                        log_args=(
                            self.log_prefix,
                            turn + 1,
                            ", ".join(summary),
                            usage.get("prompt_tokens", "?"),
                            usage.get("completion_tokens", "?"),
                            resp.finish_reason or "stop",
                        ),
                    )
                    post = await self._decide("after_turn", state, resp)
                    if post.action == "halt_stuck":
                        halted = post.reason or "stuck"
                        break
                    if post.action == "nudge" and post.message and not last_turn:
                        messages.append({"role": "user", "content": post.message})
                    continue

                # No runnable call: never replay malformed tool_calls into the history.
                messages.append(
                    {
                        "role": "assistant",
                        "content": content.strip()
                        or "[Incomplete tool call omitted due to output limit.]",
                    }
                )
                state.add_event(kind="empty" if not content.strip() else "text",
                                result_hash=content_hash(content))
                self._emit_activity(
                    turn=turn + 1,
                    label=f"{', '.join(bad_names)} recovered",
                    tools=tuple(bad_names),
                    usage=usage,
                    finish_reason=resp.finish_reason or "error",
                    kind="recovered",
                    log_fmt="%s local turn %d: %s recovered (in=%s out=%s, finish=%s)",
                    log_args=(
                        self.log_prefix,
                        turn + 1,
                        ", ".join(bad_names),
                        usage.get("prompt_tokens", "?"),
                        usage.get("completion_tokens", "?"),
                        resp.finish_reason or "error",
                    ),
                )
                if last_turn:
                    break
                if gate.skip_tools and gate.message:
                    recovery = gate.message
                elif resp.finish_reason == "repetition_loop":
                    recovery = self.rep_hint.format(names=", ".join(bad_names))
                else:
                    recovery = (
                        f"Your `{', '.join(bad_names)}` tool call was truncated before "
                        "producing valid JSON (hit max_completion_tokens). Call the tool "
                        "again with shorter, valid JSON content."
                    )
                messages.append({"role": "user", "content": recovery})
                post = await self._decide("after_turn", state, resp)
                if post.action == "halt_stuck":
                    halted = post.reason or "stuck"
                    break
                continue

            # Text-only reply.
            assistant_text: dict[str, Any] = {"role": "assistant", "content": content or ""}
            if self.caps.preserve_reasoning_content and resp.reasoning_content:
                assistant_text["reasoning_content"] = resp.reasoning_content
            messages.append(assistant_text)
            state.add_event(
                kind="text" if content.strip() else "empty", result_hash=content_hash(content)
            )
            if resp.finish_reason in ("length", "repetition_loop") and not last_turn:
                self._emit_activity(
                    turn=turn + 1,
                    label=f"text {resp.finish_reason}",
                    tools=(),
                    usage=usage,
                    finish_reason=resp.finish_reason,
                    kind="truncated",
                    log_fmt="%s local turn %d: text %s (in=%s out=%s)",
                    log_args=(
                        self.log_prefix,
                        turn + 1,
                        resp.finish_reason,
                        usage.get("prompt_tokens", "?"),
                        usage.get("completion_tokens", "?"),
                    ),
                )
                messages.append({"role": "user", "content": self.text_hint})
                post = await self._decide("after_turn", state, resp)
                if post.action == "halt_stuck":
                    halted = post.reason or "stuck"
                    break
                continue
            if not last_turn:
                stop = await self._decide("on_stop", state, resp)
                if stop.action == "veto_stop" and stop.message:
                    messages.append({"role": "user", "content": stop.message})
                    continue
                if self.hooks:
                    hook = await self.hooks.dispatch(
                        HookEventType.STOP,
                        {"final_text": content[:4000],
                         "continuation_active": bool(state.extra.get("stop_continued"))},
                    )
                    if hook.termination_behavior == "force_continue":
                        state.extra["stop_continued"] = True
                        steps = "\n".join(f"- {s}" for s in hook.inject_steps)
                        messages.append({"role": "user", "content": (
                            "Before finishing, a project hook asks you to continue."
                            + (f"\n{steps}" if steps else "")
                        )})
                        continue
            self._emit_activity(
                turn=turn + 1,
                label="final summary",
                tools=(),
                usage=usage,
                finish_reason=resp.finish_reason or "stop",
                kind="final",
                log_fmt="%s local turn %d: final summary (in=%s out=%s, finish=%s)",
                log_args=(
                    self.log_prefix,
                    turn + 1,
                    usage.get("prompt_tokens", "?"),
                    usage.get("completion_tokens", "?"),
                    resp.finish_reason or "stop",
                ),
            )
            final_text = content
            break
        else:
            halted = halted or f"reached {self.max_turns} turns"

        return LoopResult(
            final_text=final_text,
            turns=state.turn + 1,
            stuck=state.stuck,
            stuck_scenario=state.stuck_scenario,
            halted_reason=halted,
            totals=self.totals,
            metrics=self.metrics,
            files_touched=list(state.files_touched),
            mutated_since_last_verify=state.mutated_since_last_verify,
        )


__all__ = [
    "MUTATING_TOOL_NAMES",
    "ConfirmFn",
    "DispatchToolExecutor",
    "GuardedToolExecutor",
    "LoopEngine",
    "LoopResult",
    "RegistryToolExecutor",
    "ToolExecutor",
    "TurnActivity",
    "empty_totals",
    "merge_usage",
]
