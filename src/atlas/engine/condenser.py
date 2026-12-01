"""Context condensation: mask old observations, then summarize (ADR 0002 B2).

Stage 1 (`ObservationMaskingCondenser`) is free: old, large tool results are replaced by a
one-line pointer while their `tool_call_id` stays, so the sequence stays valid.

Stage 2 (`LLMSummarizingCondenser`) summarizes everything before a safe cut point into an
anchored summary with fixed sections, keeping the newest ~30% verbatim. The summary goes
in a `user` message (plus a short assistant acknowledgement) right after index 0: local
Gemma chat templates reject a `system` message anywhere else, and some insist that user
and assistant turns alternate.

If summarizing itself overflows the context window, `hard_context_reset` retries on a
shrinking slice (0.8^k of the older part, at most 5 tries), always pinning index 0.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from atlas.engine.capabilities import is_context_window_exceeded
from atlas.engine.middleware import CONTINUE, LoopState, TurnDecision, TurnMiddleware
from atlas.engine.view import ContextView

logger = logging.getLogger("atlas.engine.condenser")

SUMMARY_OPEN = "<conversation_summary>"
SUMMARY_CLOSE = "</conversation_summary>"
SUMMARY_ACK = "Understood. I will continue from this summary."
TASK_TRACKING_HEADING = "TASK_TRACKING"
# When the kept tail holds no user message (one long tool loop after a single request,
# as in local builds), the request itself is carried verbatim inside the summary.
CURRENT_REQUEST_HEADING = "CURRENT_REQUEST (verbatim)"
MAX_PINNED_REQUEST_CHARS = 12_000
SUMMARY_SECTIONS = (
    "Objective",
    "Important Details",
    "Work State",
    "TASK_TRACKING",
    "CODE_STATE",
    "TESTS",
    "CHANGES",
    "Failing Checks",
    "Next Move",
)

SummarizeFn = Callable[[str], Awaitable[str]]


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Cheap token estimate (~4 characters per token)."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            content = json.dumps(content)
        total += len(str(content or "")) + 16
        for call in msg.get("tool_calls") or []:
            total += len(json.dumps(call))
    return total // 4


class Condenser(Protocol):
    async def condense(
        self, messages: list[dict[str, Any]], *, target_tokens: int
    ) -> list[dict[str, Any]]: ...


def _tool_names_by_id(messages: list[dict[str, Any]]) -> dict[str, tuple[str, dict[str, Any]]]:
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in messages:
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
            out[str(call.get("id") or "")] = (
                str(fn.get("name") or "tool"),
                args if isinstance(args, dict) else {},
            )
    return out


class ObservationMaskingCondenser:
    """Replace stale large tool results (outside the recent tail) with short pointers."""

    def __init__(self, *, keep_recent_fraction: float = 0.3, min_chars: int = 400) -> None:
        self.keep_recent_fraction = keep_recent_fraction
        self.min_chars = min_chars

    async def condense(
        self, messages: list[dict[str, Any]], *, target_tokens: int
    ) -> list[dict[str, Any]]:
        del target_tokens
        cutoff = int(len(messages) * (1 - self.keep_recent_fraction))
        names = _tool_names_by_id(messages)
        out: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            content = str(msg.get("content") or "")
            if (
                idx < cutoff
                and msg.get("role") == "tool"
                and len(content) > self.min_chars
                and not content.startswith("[observation masked")
            ):
                name, args = names.get(str(msg.get("tool_call_id") or ""), ("tool", {}))
                target = args.get("path") or args.get("command") or ""
                where = f" for {target}" if target else ""
                out.append(
                    {
                        **msg,
                        "content": (
                            f"[observation masked: {len(content)} chars from {name}{where}; "
                            "run the tool again if you need it]"
                        ),
                    }
                )
            else:
                out.append(msg)
        return out


def _previous_summary(messages: list[dict[str, Any]]) -> tuple[int | None, str]:
    for idx, msg in enumerate(messages[:3]):
        content = str(msg.get("content") or "")
        if msg.get("role") == "user" and content.startswith(SUMMARY_OPEN):
            body = content[len(SUMMARY_OPEN) :]
            if body.endswith(SUMMARY_CLOSE):
                body = body[: -len(SUMMARY_CLOSE)]
            return idx, body.strip()
    return None, ""


def _split_pinned(prev: str) -> tuple[str, str]:
    """(summary body, pinned request) from a previous summary's text."""
    markers = [f"\n## {CURRENT_REQUEST_HEADING}\n", f"\n## {TASK_TRACKING_HEADING}\n"]
    text = f"\n{prev}"
    cuts = [text.find(m) for m in markers if text.find(m) != -1]
    body = text[: min(cuts)] if cuts else text
    request = ""
    start = text.find(markers[0])
    if start != -1:
        rest = text[start + len(markers[0]) :]
        end = rest.find(markers[1])
        request = (rest if end == -1 else rest[:end]).strip()
    return body.strip(), request


def _is_request(msg: dict[str, Any]) -> bool:
    return msg.get("role") == "user" and not str(msg.get("content") or "").startswith(
        SUMMARY_OPEN
    )


def _file_sets(messages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    read: list[str] = []
    modified: list[str] = []
    for name, args in _tool_names_by_id(messages).values():
        path = args.get("path")
        if not isinstance(path, str) or not path:
            continue
        bucket = modified if name in ("write_file", "edit_file", "undo_edit") else read
        if name in ("read_file", "list_files", "write_file", "edit_file", "undo_edit"):
            if path not in bucket:
                bucket.append(path)
    return read, modified


def render_transcript(messages: list[dict[str, Any]], *, max_chars: int = 24_000) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user").upper()
        content = str(msg.get("content") or "").strip()
        if msg.get("tool_calls"):
            fns = [c.get("function") or {} for c in msg["tool_calls"]]
            calls = ", ".join(f"{f.get('name')}({f.get('arguments')})" for f in fns)
            content = f"{content}\n[calls: {calls}]".strip()
        if content:
            parts.append(f"{role}: {content[:2000]}")
    text = "\n\n".join(parts)
    return text[-max_chars:]


def build_summary_prompt(older: list[dict[str, Any]], previous_summary: str) -> str:
    read, modified = _file_sets(older)
    sections = "\n".join(f"## {name}" for name in SUMMARY_SECTIONS)
    prior = (
        f"<previous-summary>\n{previous_summary}\n</previous-summary>\n\n"
        if previous_summary
        else ""
    )
    return (
        "Update the running summary of this coding session. Keep every fact a developer "
        "would need to continue: goals, decisions, file paths, commands, test results and "
        "open problems. Use exactly these headings:\n"
        f"{sections}\n\n"
        f"{prior}"
        f"<read-files>{', '.join(read)}</read-files>\n"
        f"<modified-files>{', '.join(modified)}</modified-files>\n\n"
        f"<transcript>\n{render_transcript(older)}\n</transcript>"
    )


def summary_messages(summary: str) -> list[dict[str, Any]]:
    """The summary block placed after index 0 (user, then a short assistant ack)."""
    return [
        {"role": "user", "content": f"{SUMMARY_OPEN}\n{summary.strip()}\n{SUMMARY_CLOSE}"},
        {"role": "assistant", "content": SUMMARY_ACK},
    ]


def _summary_for_tail(summary: str, tail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Omit the assistant ack when `tail` already begins with an assistant turn."""
    if tail and tail[0].get("role") == "assistant":
        return [{"role": "user", "content": f"{SUMMARY_OPEN}\n{summary.strip()}\n{SUMMARY_CLOSE}"}]
    return summary_messages(summary)


def _cut_index(messages: list[dict[str, Any]], keep_recent_fraction: float, start: int) -> int:
    """The earliest safe cut that keeps at least `keep_recent_fraction` of messages."""
    want = int(len(messages) * (1 - keep_recent_fraction))
    view = ContextView(messages)
    safe = [i for i in view.safe_manipulation_indices() if i > start]
    if not safe:
        safe = [i for i in view.safe_batch_boundaries() if i > start]
    after = [i for i in safe if i >= want]
    if after:
        return after[0]
    return safe[-1] if safe else len(messages)


class LLMSummarizingCondenser:
    """Summarize the older part into anchored sections; keep the newest ~30% verbatim."""

    def __init__(
        self,
        summarize_fn: SummarizeFn,
        *,
        keep_recent_fraction: float = 0.3,
        keep_first: int = 1,
        task_tracking: Callable[[], str] | None = None,
    ) -> None:
        self.summarize_fn = summarize_fn
        self.keep_recent_fraction = keep_recent_fraction
        self.keep_first = max(0, keep_first)
        # The live task list (`AgentToolState.tracking_block`), pinned into every summary.
        self.task_tracking = task_tracking

    def pin_tracking(self, summary: str) -> str:
        """Append the current `TASK_TRACKING` block so the plan survives compaction."""
        block = self.task_tracking() if self.task_tracking is not None else ""
        if not block.strip():
            return summary
        return f"{summary.rstrip()}\n\n## {TASK_TRACKING_HEADING}\n{block.strip()}"

    def pin(
        self,
        summary: str,
        *,
        older: list[dict[str, Any]],
        tail: list[dict[str, Any]],
        prev_request: str = "",
    ) -> str:
        """Summary text plus the pinned request (when the tail has none) and task list."""
        body = summary.rstrip()
        if not any(_is_request(m) for m in tail):
            request = next(
                (str(m.get("content") or "") for m in reversed(older) if _is_request(m)),
                prev_request,
            )
            if request.strip():
                body += (
                    f"\n\n## {CURRENT_REQUEST_HEADING}\n"
                    f"{request.strip()[:MAX_PINNED_REQUEST_CHARS]}"
                )
        return self.pin_tracking(body)

    def split(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]], list[dict[str, Any]]]:
        """(pinned head, previous summary, older part, verbatim tail)."""
        head = messages[: self.keep_first]
        prev_idx, prev = _previous_summary(messages)
        start = len(head)
        if prev_idx is not None:
            has_ack = (
                prev_idx + 1 < len(messages)
                and messages[prev_idx + 1].get("role") == "assistant"
                and messages[prev_idx + 1].get("content") == SUMMARY_ACK
            )
            start = max(start, prev_idx + (2 if has_ack else 1))
        cut = _cut_index(messages, self.keep_recent_fraction, start)
        return head, prev, messages[start:cut], messages[cut:]

    async def condense(
        self, messages: list[dict[str, Any]], *, target_tokens: int
    ) -> list[dict[str, Any]]:
        del target_tokens
        head, prev, older, tail = self.split(messages)
        if not older:
            return messages
        prev_body, prev_request = _split_pinned(prev)
        summary = await self.summarize_fn(build_summary_prompt(older, prev_body))
        body = self.pin(summary, older=older, tail=tail, prev_request=prev_request)
        return [*head, *_summary_for_tail(body, tail), *tail]


class PipelineCondenser:
    """Mask first; summarize only if still over target; hard reset if summarizing overflows."""

    def __init__(
        self,
        *,
        masking: ObservationMaskingCondenser | None = None,
        summarizer: LLMSummarizingCondenser | None = None,
        max_reset_attempts: int = 5,
        scaling: float = 0.8,
    ) -> None:
        self.masking = masking or ObservationMaskingCondenser()
        self.summarizer = summarizer
        self.max_reset_attempts = max_reset_attempts
        self.scaling = scaling
        self.condensations = 0

    async def condense(
        self,
        messages: list[dict[str, Any]],
        *,
        target_tokens: int,
        force_hard_reset: bool = False,
        force_summarize: bool = False,
    ) -> list[dict[str, Any]]:
        """`force_summarize`: the server already said the context is full, so summarize
        even when the local estimate looks fine."""
        out = ContextView(messages).dedupe_observations()
        out = await self.masking.condense(out, target_tokens=target_tokens)
        if (
            not force_hard_reset
            and not force_summarize
            and estimate_tokens(out) <= target_tokens
        ):
            if out != messages:
                self.condensations += 1
            return out
        if self.summarizer is None:
            out = self._truncate(out, target_tokens)
            if out != messages:
                self.condensations += 1
            return out
        try:
            if force_hard_reset:
                raise RuntimeError("context window exceeded (forced hard reset)")
            out = await self.summarizer.condense(out, target_tokens=target_tokens)
        except Exception as exc:
            if not is_context_window_exceeded(exc):
                raise
            out = await self.hard_context_reset(out, target_tokens=target_tokens)
        self.condensations += 1
        return out

    async def hard_context_reset(
        self, messages: list[dict[str, Any]], *, target_tokens: int
    ) -> list[dict[str, Any]]:
        """Summarize ever smaller slices of the older part; pin index 0 throughout."""
        assert self.summarizer is not None
        head, prev, older, tail = self.summarizer.split(messages)
        if not older:
            return self._truncate([*head, *tail], target_tokens)
        prev_body, prev_request = _split_pinned(prev)
        keep = len(older)
        for attempt in range(self.max_reset_attempts):
            keep = max(1, int(keep * self.scaling))
            slice_ = older[-keep:]
            try:
                summary = await self.summarizer.summarize_fn(
                    build_summary_prompt(slice_, prev_body)
                )
            except Exception as exc:
                if not is_context_window_exceeded(exc):
                    raise
                logger.info("hard_context_reset attempt %d overflowed; shrinking", attempt + 1)
                continue
            note = f"(Earlier history was dropped: {len(older) - keep} messages.)\n"
            body = self.summarizer.pin(
                note + summary, older=older, tail=tail, prev_request=prev_request
            )
            return [*head, *_summary_for_tail(body, tail), *tail]
        logger.warning("hard_context_reset gave up; keeping only the pinned head and tail")
        return self._truncate([*head, *tail], target_tokens)

    def _truncate(self, messages: list[dict[str, Any]], target_tokens: int) -> list[dict[str, Any]]:
        """Drop whole segments from the front (after index 0) until under target."""
        out = list(messages)
        while estimate_tokens(out) > target_tokens:
            view = ContextView(out)
            safe = [i for i in view.safe_manipulation_indices() if i > 1]
            if safe:
                pinned = [out[0]] if out and out[0].get("role") == "system" else []
                out = [*pinned, *out[safe[0] :]]
                continue
            batch = [i for i in view.safe_batch_boundaries() if i > 2]
            if not batch:
                break
            pinned = [out[0]] if out and out[0].get("role") == "system" else []
            if len(out) > 1 and out[1].get("role") == "user":
                pinned.append(out[1])
            elif out[batch[0]].get("role") == "assistant":
                pinned.append({"role": "user", "content": "[Earlier tool history truncated.]"})
            out = [*pinned, *out[batch[0] :]]
        return out


class AutoCondenserMiddleware(TurnMiddleware):
    """Condense before a turn once the conversation passes ~70% of the context window."""

    def __init__(
        self,
        condenser: PipelineCondenser,
        *,
        max_context_tokens: int,
        threshold: float = 0.7,
        target_fraction: float = 0.5,
    ) -> None:
        self.condenser = condenser
        self.max_context_tokens = max(1, int(max_context_tokens))
        self.threshold = threshold
        self.target_fraction = target_fraction

    @property
    def target_tokens(self) -> int:
        return int(self.max_context_tokens * self.target_fraction)

    def should_compact(self, state: LoopState) -> bool:
        return estimate_tokens(state.messages) > self.max_context_tokens * self.threshold

    async def condense_in_place(
        self,
        state: LoopState,
        *,
        force_hard_reset: bool = False,
        force_summarize: bool = False,
    ) -> None:
        condensed = await self.condenser.condense(
            state.messages,
            target_tokens=self.target_tokens,
            force_hard_reset=force_hard_reset,
            force_summarize=force_summarize,
        )
        state.messages[:] = condensed

    async def before_turn(self, state: LoopState) -> TurnDecision:
        if not self.should_compact(state):
            return CONTINUE
        await self.condense_in_place(state)
        return TurnDecision(action="compact", reason="context over threshold")


__all__ = [
    "CURRENT_REQUEST_HEADING",
    "SUMMARY_SECTIONS",
    "TASK_TRACKING_HEADING",
    "AutoCondenserMiddleware",
    "Condenser",
    "LLMSummarizingCondenser",
    "ObservationMaskingCondenser",
    "PipelineCondenser",
    "build_summary_prompt",
    "estimate_tokens",
    "render_transcript",
    "summary_messages",
]
