"""Turn middleware for the engine loop (ADR 0002 A2, A5, A7).

Each middleware can look at the loop at four points:

- `before_turn`: before the model is called (turn limits);
- `after_response`: after the reply arrives, before any tool runs (truncation guard);
- `after_turn`: after tools ran (stuck detection);
- `on_stop`: when the model wants to finish with text only (verify-on-stop).

Each returns a `TurnDecision`; `continue` means "no opinion".
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import ConfigDict, Field

from atlas.engine.base import EngineModel
from atlas.fingerprints import fingerprint as failure_fingerprint_text

DecisionAction = Literal["continue", "nudge", "veto_stop", "halt_stuck", "halt_limit", "compact"]


class TurnDecision(EngineModel):
    action: DecisionAction = "continue"
    message: str | None = None
    reason: str | None = None
    scenario: str | None = None
    # Drop every tool call in this reply (they may be cut off) instead of running them.
    skip_tools: bool = False


class LoopEvent(EngineModel):
    """One observable step, for stuck detection: a tool call, a text reply, or nothing."""

    id: int
    kind: Literal["tool", "text", "empty"]
    name: str = ""
    args_hash: str = ""
    result_hash: str = ""
    is_error: bool = False
    fingerprint: str = ""


class LoopState(EngineModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    messages: list[dict[str, Any]]
    turn: int = 0
    max_turns: int = 24
    events: list[LoopEvent] = Field(default_factory=list)
    mutated_since_last_verify: bool = False
    files_touched: list[str] = Field(default_factory=list)
    stuck: bool = False
    stuck_scenario: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def last_event_id(self) -> int:
        return self.events[-1].id if self.events else 0

    def add_event(self, **fields: Any) -> LoopEvent:
        event = LoopEvent(id=self.last_event_id + 1, **fields)
        self.events.append(event)
        return event


CONTINUE = TurnDecision()


class TurnMiddleware:
    """Base class: every hook defaults to `continue`."""

    async def before_turn(self, state: LoopState) -> TurnDecision:
        return CONTINUE

    async def after_response(self, state: LoopState, turn: Any) -> TurnDecision:
        return CONTINUE

    async def after_turn(self, state: LoopState, turn: Any) -> TurnDecision:
        return CONTINUE

    async def on_stop(self, state: LoopState, turn: Any) -> TurnDecision:
        return CONTINUE


class TurnLimitMiddleware(TurnMiddleware):
    def __init__(self, max_turns: int) -> None:
        self.max_turns = max(1, int(max_turns))

    async def before_turn(self, state: LoopState) -> TurnDecision:
        if state.turn >= self.max_turns:
            return TurnDecision(action="halt_limit", reason=f"reached {self.max_turns} turns")
        return CONTINUE


class TruncationGuardMiddleware(TurnMiddleware):
    """A2: a reply cut off at the token limit may carry cut-off tool calls. Run none."""

    async def after_response(self, state: LoopState, turn: Any) -> TurnDecision:
        calls = list(getattr(turn, "tool_calls", None) or [])
        if getattr(turn, "finish_reason", None) != "length" or not calls:
            return CONTINUE
        names = ", ".join(
            str((c.get("function") or {}).get("name") or "tool") for c in calls
        )
        return TurnDecision(
            action="nudge",
            skip_tools=True,
            reason="truncated",
            message=(
                f"Your last reply hit the output token limit, so none of its tool calls "
                f"({names}) were run: they may be cut off. Re-issue them with shorter "
                "content, one or two per reply."
            ),
        )


def validated_arguments_hash(name: str, arguments: dict[str, Any] | str) -> str:
    """Hash of a call's arguments after validation/normalization (key order ignored)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            pass
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{name}\x00{canonical}".encode()).hexdigest()[:16]


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


_NUDGES = {
    "repeated_action": (
        "You have made the same `{name}` call with the same arguments several times and "
        "got the same result. Stop repeating it: read the result, then try a different "
        "approach or explain what is blocking you."
    ),
    "repeated_error": (
        "`{name}` has failed the same way several times in a row ({fingerprint}). Do not "
        "retry it unchanged: work out why it fails first, then change the call or the code."
    ),
    "alternating": (
        "You are alternating between the same two actions without progress. Pick one "
        "concrete next step that is different from both."
    ),
    "monologue": (
        "You have sent the same message several times without using a tool. Take a "
        "concrete action with a tool, or finish."
    ),
    "empty_turns": (
        "Your last replies were empty. Either call a tool or give your final answer."
    ),
}


class StuckDetector(TurnMiddleware):
    """A5: five stuck patterns over the last 20 events; nudge once, then halt.

    `mark_resumed()` starts a fresh window (for example after the user steps in), so old
    events never re-trip the detector.
    """

    MAX_EVENTS_TO_SCAN: int = 20

    def __init__(
        self,
        *,
        repeat_threshold: int = 4,
        error_repeat_threshold: int = 3,
        alternating_length: int = 6,
        monologue_threshold: int = 3,
        empty_threshold: int = 3,
        min_events_after_nudge: int = 2,
        on_stuck: Callable[[str], None] | None = None,
    ) -> None:
        self.repeat_threshold = repeat_threshold
        self.error_repeat_threshold = error_repeat_threshold
        self.alternating_length = alternating_length
        self.monologue_threshold = monologue_threshold
        self.empty_threshold = empty_threshold
        self.min_events_after_nudge = min_events_after_nudge
        self.on_stuck = on_stuck
        self._resume_cursor = 0
        self._last_seen_event_id = 0
        self._last_nudged_error_event_id: int | None = None
        self._last_nudged_scenario: str | None = None
        self.stuck = False
        self.scenario: str | None = None

    def mark_resumed(self, state: LoopState | None = None) -> None:
        self._resume_cursor = (
            state.last_event_id if state is not None else self._last_seen_event_id
        )
        self._last_nudged_error_event_id = None
        self._last_nudged_scenario = None
        self.stuck = False
        self.scenario = None

    @staticmethod
    def failure_fingerprint(tool_name: str, error_text: str) -> str:
        """Same normalization as the fix loop's failure fingerprints."""
        return failure_fingerprint_text(tool_name, error_text)

    def _window(self, state: LoopState) -> list[LoopEvent]:
        fresh = [e for e in state.events if e.id > self._resume_cursor]
        return fresh[-self.MAX_EVENTS_TO_SCAN :]

    def detect(self, state: LoopState) -> tuple[str, LoopEvent] | None:
        if state.events:
            self._last_seen_event_id = max(self._last_seen_event_id, state.last_event_id)
        window = self._window(state)
        if not window:
            return None
        last = window[-1]

        def tail(n: int) -> list[LoopEvent] | None:
            return window[-n:] if len(window) >= n else None

        run = tail(self.repeat_threshold)
        if run and all(e.kind == "tool" for e in run):
            if len({(e.name, e.args_hash, e.result_hash) for e in run}) == 1:
                return "repeated_action", last
        run = tail(self.error_repeat_threshold)
        if run and all(e.kind == "tool" and e.is_error for e in run):
            if len({e.fingerprint for e in run}) == 1:
                return "repeated_error", last
        run = tail(self.alternating_length)
        if run and all(e.kind == "tool" for e in run):
            sigs = [(e.name, e.args_hash) for e in run]
            a, b = sigs[0], sigs[1]
            if a != b and all(sig == (a if i % 2 == 0 else b) for i, sig in enumerate(sigs)):
                return "alternating", last
        run = tail(self.monologue_threshold)
        if run and all(e.kind == "text" for e in run) and len({e.result_hash for e in run}) == 1:
            return "monologue", last
        run = tail(self.empty_threshold)
        if run and all(e.kind == "empty" for e in run):
            return "empty_turns", last
        return None

    async def after_turn(self, state: LoopState, turn: Any) -> TurnDecision:
        found = self.detect(state)
        if found is None:
            return CONTINUE
        scenario, event = found
        nudged_at = self._last_nudged_error_event_id
        if nudged_at is None:
            self._last_nudged_error_event_id = event.id
            self._last_nudged_scenario = scenario
            text = _NUDGES[scenario].format(
                name=event.name or "tool", fingerprint=event.fingerprint
            )
            return TurnDecision(action="nudge", message=text, reason=scenario, scenario=scenario)
        if event.id - nudged_at >= self.min_events_after_nudge:
            self.stuck = True
            self.scenario = scenario
            state.stuck = True
            state.stuck_scenario = scenario
            if self.on_stuck is not None:
                self.on_stuck(scenario)
            return TurnDecision(
                action="halt_stuck",
                reason=f"still stuck after a nudge ({scenario})",
                scenario=scenario,
            )
        return CONTINUE


_VERIFY_CMD_RE = re.compile(
    r"\b(pytest|py\.test|unittest|tox|nox|ruff|mypy|pyright|flake8|pylint|black --check|"
    r"npm (?:run )?(?:test|lint|build)|yarn (?:test|lint|build)|pnpm (?:test|lint|build)|"
    r"jest|vitest|eslint|tsc|go test|go vet|cargo (?:test|check|clippy)|make (?:test|check|lint)|"
    r"deno test|bun test|mvn test|gradle test)\b"
)


def is_verify_command(command: str) -> bool:
    """True for test/lint/type-check commands (the ones that count as verification)."""
    return bool(_VERIFY_CMD_RE.search(command or ""))


class VerifyOnStopMiddleware(TurnMiddleware):
    """A7: after editing files, the model may not finish until it has run a check."""

    def __init__(self, *, max_vetoes: int = 1, message: str | None = None) -> None:
        self.max_vetoes = max(0, int(max_vetoes))
        self.vetoes = 0
        self.message = message or (
            "You changed files but have not run the tests or linters since. Run the relevant "
            "check now (or say plainly why it cannot run) before you finish."
        )

    async def on_stop(self, state: LoopState, turn: Any) -> TurnDecision:
        if state.mutated_since_last_verify and self.vetoes < self.max_vetoes:
            self.vetoes += 1
            return TurnDecision(action="veto_stop", message=self.message, reason="unverified")
        return CONTINUE


# -- Act, don't hand the work back -------------------------------------------------------

# The model asks the user to run something, or to send back output it could get itself.
_ASKS_USER_TO_ACT_RE = re.compile(
    r"\b(?:please\s+)?(?:provide|paste|share|send|give)(?:\s+me)?\s+(?:the|its|your|that)?\s*"
    r"(?:output|contents?|result|results)\b"
    r"|\bpaste\s+(?:it|the|them|here)\b"
    r"|\b(?:please\s+)?run\s+(?:the\s+following|this|these)(?:\s+commands?)?\b"
    r"|\bonce\s+(?:i\s+have\s+(?:that|it|this|the\s+output)|you\s+(?:provide|share|paste|send))",
    flags=re.IGNORECASE,
)
# The model says it can't reach something, without having tried.
_NO_ACCESS_RE = re.compile(
    r"\b(?:do\s+not|don't|cannot|can't|am\s+unable\s+to|unable\s+to)\s+(?:have\s+)?"
    r"(?:the\s+)?(?:necessary\s+)?(?:permissions?|access)\b"
    r"|\b(?:cannot|can't|am\s+unable\s+to|unable\s+to)\s+(?:access|open|read|reach)\b"
    r"|\baccess\b[^.\n]{0,80}\b(?:was|is)\s+blocked\b",
    flags=re.IGNORECASE,
)
# The model says it changed, created or fetched something.
_CLAIMS_CHANGE_RE = re.compile(
    r"\bI(?:'ve|\s+have)?\s+(?:now\s+|successfully\s+|also\s+|just\s+)*"
    r"(?:created|wrote|written|saved|downloaded|installed|updated|added|copied|moved|deleted|"
    r"removed|cloned|recreated|generated|edited|fixed|renamed)\b"
    r"|\b(?:has|have)\s+been\s+(?:successfully\s+)?(?:created|saved|written|downloaded|"
    r"installed|updated|added|copied|moved|deleted|removed|cloned)\b"
    r"|\bsuccessfully\s+(?:created|recreated|saved|wrote|written|downloaded|installed|"
    r"updated|added|copied|cloned)\b"
    r"|^\s*(?:\d+\.|[-*])\s+(?:\*\*)?(?:created|wrote|saved|downloaded|installed|copied|"
    r"cloned)\b",
    flags=re.IGNORECASE | re.MULTILINE,
)
# Tool calls that change something (a command may: Atlas can't tell, so it counts).
_CHANGING_TOOLS = frozenset({"write_file", "edit_file", "run_command", "undo_edit"})


def asks_user_to_act(text: str) -> bool:
    """The reply asks the user to run a command or send back output / file contents."""
    return bool(_ASKS_USER_TO_ACT_RE.search(text or ""))


def claims_no_access(text: str) -> bool:
    """The reply says the model has no access or permission to reach something."""
    return bool(_NO_ACCESS_RE.search(text or ""))


def claims_changes(text: str) -> bool:
    """The reply says files were created, changed, downloaded or installed."""
    return bool(_CLAIMS_CHANGE_RE.search(text or ""))


class ActOnStopMiddleware(TurnMiddleware):
    """The model may not finish by handing its work back to the user, or by claiming changes
    no tool made. Once per turn it is sent back to do the work with its tools.

    - No tool call at all, and the reply asks the user to run something / paste output, or
      says it has no access: `no_tools_used`.
    - The reply claims files were created, changed or downloaded, but no tool call changed
      anything: `unbacked_claim`.
    """

    def __init__(self, *, workspace: str, shell: bool, max_vetoes: int = 1) -> None:
        self.workspace = workspace
        self.shell = shell
        self.max_vetoes = max(0, int(max_vetoes))
        self.vetoes = 0

    def _how(self) -> str:
        files = (
            f"Your workspace is {self.workspace}. Use list_files / read_file / write_file / "
            "edit_file for files in it"
        )
        if self.shell:
            return (
                f"{files}, and run_command (the user approves each command) for anything else, "
                "such as `git clone`, a download, or files outside the workspace."
            )
        return (
            f"{files}. Shell commands are off in this session, so for anything outside the "
            "workspace say exactly what you would run and why."
        )

    async def on_stop(self, state: LoopState, turn: Any) -> TurnDecision:
        if self.vetoes >= self.max_vetoes:
            return CONTINUE
        text = str(getattr(turn, "content", "") or "")
        tools_used = [e for e in state.events if e.kind == "tool"]
        changed = bool(state.files_touched) or any(
            e.name in _CHANGING_TOOLS and not e.is_error for e in tools_used
        )
        if not tools_used and (asks_user_to_act(text) or claims_no_access(text)):
            self.vetoes += 1
            return TurnDecision(
                action="veto_stop",
                reason="no_tools_used",
                message=(
                    "Atlas: you stopped without using any tool, and asked the user to do "
                    "something (or said you have no access) that your tools can do. Do it "
                    f"yourself now. {self._how()} Only ask the user for a decision no tool can "
                    "give, and if a tool is refused, say which one and what it returned."
                ),
            )
        if claims_changes(text) and not changed:
            self.vetoes += 1
            return TurnDecision(
                action="veto_stop",
                reason="unbacked_claim",
                message=(
                    "Atlas: you said you created, changed or downloaded something, but no "
                    "tool call changed anything this turn. If the user asked for a change, "
                    f"make it now with your tools. {self._how()} Otherwise, answer again "
                    "without claiming any change."
                ),
            )
        return CONTINUE


__all__ = [
    "CONTINUE",
    "ActOnStopMiddleware",
    "LoopEvent",
    "LoopState",
    "StuckDetector",
    "TruncationGuardMiddleware",
    "TurnDecision",
    "TurnLimitMiddleware",
    "TurnMiddleware",
    "VerifyOnStopMiddleware",
    "asks_user_to_act",
    "claims_changes",
    "claims_no_access",
    "content_hash",
    "is_verify_command",
    "validated_arguments_hash",
]
