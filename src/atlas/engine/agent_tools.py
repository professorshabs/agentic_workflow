"""Agent bookkeeping tools: task tracker, think, live steps and focus (ADR 0002 A11, D3).

These four tools change no files. They let the model keep a plan the user can watch:

- `update_steps`: the live checklist (3–12 steps) shown in the TUI and the workflow UI.
- `update_focus`: a 3–8 word "what I'm doing now" line.
- `task_tracker`: a durable task list (`view` / `plan`). The condenser pins it into every
  summary (`TASK_TRACKING`), so the plan survives context compaction.
- `think`: a scratchpad for models without built-in reasoning. It is never offered to a
  thinking model (`caps.is_thinking_model`), which already reasons on its own.

Status values are forgiving (`completed` -> `done`, `pending` -> `todo`, ...), because a
12B model rarely spells an enum the same way twice. Local models see at most 14 tools in
total (`MAX_LOCAL_TOOLS`), so `select_agent_tools` adds these in priority order until the
budget is used up.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any, Literal

from pydantic import ValidationError, model_validator

from atlas import events
from atlas.engine.capabilities import ModelCapabilities
from atlas.engine.tools import MAX_LOCAL_TOOLS, ToolAnnotations, ToolRegistry, ToolSpec
from atlas.schemas import StrictModel

TaskStatus = Literal["todo", "in_progress", "done", "skipped", "failed"]
StepStatus = Literal["pending", "in_progress", "done", "skipped", "failed"]

_TASK_ALIASES = {
    "pending": "todo", "to_do": "todo", "not_started": "todo", "open": "todo", "new": "todo",
    "planned": "todo", "doing": "in_progress", "active": "in_progress",
    "started": "in_progress", "working": "in_progress", "wip": "in_progress",
    "completed": "done", "complete": "done", "finished": "done", "closed": "done",
    "resolved": "done", "ok": "done", "skip": "skipped", "cancelled": "skipped",
    "canceled": "skipped", "error": "failed", "errored": "failed", "fail": "failed",
}
_STEP_ALIASES = {
    **{k: ("pending" if v == "todo" else v) for k, v in _TASK_ALIASES.items()},
    "todo": "pending",
}
_TITLE_KEYS = ("title", "description", "content", "task", "name", "step", "text")

MIN_STEPS = 3
MAX_STEPS = 12
MAX_FOCUS_WORDS = 8
AGENT_TOOL_NAMES = ("update_steps", "update_focus", "task_tracker", "think")


def _norm_status(raw: Any, aliases: dict[str, str]) -> Any:
    if not isinstance(raw, str):
        return raw
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return aliases.get(key, key)


def _forgiving_item(data: Any, aliases: dict[str, str], default_status: str) -> Any:
    """Accept a bare string, alias keys for the title, and alias status spellings."""
    if isinstance(data, str):
        return {"title": data, "status": default_status}
    if not isinstance(data, dict):
        return data
    out: dict[str, Any] = {}
    for key in _TITLE_KEYS:
        if data.get(key):
            out["title"] = str(data[key])
            break
    out["status"] = _norm_status(data.get("status") or data.get("state") or default_status,
                                 aliases)
    if "id" in data and data["id"] is not None:
        out["id"] = str(data["id"])
    if data.get("notes"):
        out["notes"] = str(data["notes"])
    return out


class TaskItem(StrictModel):
    id: str = ""
    title: str
    status: TaskStatus = "todo"
    notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def _forgive(cls, data: Any) -> Any:
        return _forgiving_item(data, _TASK_ALIASES, "todo")


class StepItem(StrictModel):
    title: str
    status: StepStatus = "pending"

    @model_validator(mode="before")
    @classmethod
    def _forgive(cls, data: Any) -> Any:
        item = _forgiving_item(data, _STEP_ALIASES, "pending")
        if isinstance(item, dict):
            item.pop("id", None)
            item.pop("notes", None)
        return item


_MARK = {"todo": "[ ]", "pending": "[ ]", "in_progress": "[~]", "done": "[x]",
         "skipped": "[-]", "failed": "[!]"}

EventFn = Callable[[str, dict[str, Any]], None]


def _items_arg(raw: Any) -> list[Any]:
    """Models send lists, JSON strings of lists, or newline-separated text."""
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                return parsed
        return [line.strip(" -*\t") for line in text.splitlines() if line.strip(" -*\t")]
    if isinstance(raw, list):
        return raw
    return [raw]


def _validation_message(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid value"
    loc = ".".join(str(p) for p in errors[0]["loc"])
    msg = str(errors[0]["msg"])
    return f"{loc}: {msg}" if loc else msg


class AgentToolState:
    """The live plan of one run or chat session, plus the four tool handlers."""

    def __init__(self, *, on_event: EventFn | None = None, stage: str = "build") -> None:
        self.on_event = on_event
        self.stage = stage
        self.tasks: list[TaskItem] = []
        self.steps: list[StepItem] = []
        self.focus = ""
        self.thoughts: list[str] = []

    # -- events ------------------------------------------------------------------------

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        events.publish(kind, self.stage, None, "", **payload)
        if self.on_event is not None:
            self.on_event(kind, payload)

    # -- tools -------------------------------------------------------------------------

    async def update_steps(self, steps: Any = None, **_extra: Any) -> str:
        raw = _items_arg(steps)
        if not (MIN_STEPS <= len(raw) <= MAX_STEPS):
            return (
                f"Error: give between {MIN_STEPS} and {MAX_STEPS} steps "
                f"(got {len(raw)}). Each step: {{title, status}}."
            )
        try:
            parsed = [StepItem.model_validate(item) for item in raw]
        except ValidationError as exc:
            return (
                f"Error: invalid step ({_validation_message(exc)}). Status must be one of "
                "pending, in_progress, done, skipped, failed."
            )
        self.steps = parsed
        self._emit("steps_updated", {"steps": [s.model_dump() for s in parsed]})
        done = sum(1 for s in parsed if s.status == "done")
        return f"Steps updated ({done}/{len(parsed)} done)."

    async def update_focus(self, focus: Any = "", **_extra: Any) -> str:
        words = str(focus or "").split()
        if not words:
            return "Error: 'focus' must be a short phrase (3-8 words)."
        self.focus = " ".join(words[:MAX_FOCUS_WORDS])
        self._emit("focus_updated", {"focus": self.focus})
        return f"Focus: {self.focus}"

    async def task_tracker(self, command: str = "view", task_list: Any = None,
                           **_extra: Any) -> str:
        cmd = str(command or "view").strip().lower()
        if cmd == "view":
            return self.tracking_block() or "No tasks yet. Use command='plan' to set them."
        if cmd != "plan":
            return "Error: command must be 'view' or 'plan'."
        raw = _items_arg(task_list if task_list is not None else _extra.get("tasks"))
        if not raw:
            return "Error: 'task_list' must hold at least one task."
        try:
            parsed = [TaskItem.model_validate(item) for item in raw]
        except ValidationError as exc:
            return (
                f"Error: invalid task ({_validation_message(exc)}). Status must be one of "
                "todo, in_progress, done, skipped, failed."
            )
        for idx, task in enumerate(parsed, 1):
            if not task.id:
                task.id = str(idx)
        self.tasks = parsed
        self._emit("tasks_updated", {"tasks": [t.model_dump() for t in parsed]})
        return self.tracking_block()

    async def think(self, thought: Any = "", **_extra: Any) -> str:
        text = str(thought or "").strip()
        if text:
            self.thoughts = [*self.thoughts[-4:], text[:2000]]
        return "Thought noted."

    # -- views -------------------------------------------------------------------------

    def tracking_block(self) -> str:
        """`TASK_TRACKING` text the condenser pins into every summary."""
        lines: list[str] = []
        if self.tasks:
            lines.append("Tasks:")
            lines.extend(
                f"{_MARK[t.status]} {t.id}. {t.title}" + (f" ({t.notes})" if t.notes else "")
                for t in self.tasks
            )
        if self.steps:
            lines.append("Steps:")
            lines.extend(f"{_MARK[s.status]} {s.title}" for s in self.steps)
        if self.focus:
            lines.append(f"Focus: {self.focus}")
        return "\n".join(lines)

    def handles(self, name: str) -> bool:
        return name in AGENT_TOOL_NAMES

    async def dispatch(self, name: str, args: dict[str, Any]) -> str:
        handler = {
            "update_steps": self.update_steps,
            "update_focus": self.update_focus,
            "task_tracker": self.task_tracker,
            "think": self.think,
        }.get(name)
        if handler is None:
            return f"Error: unknown agent tool '{name}'."
        try:
            return await handler(**args)
        except TypeError as exc:
            return f"Error: bad arguments for {name}: {exc}"


_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "status": {"type": "string",
                   "enum": ["pending", "in_progress", "done", "skipped", "failed"]},
    },
    "required": ["title", "status"],
}
_TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "title": {"type": "string"},
        "status": {"type": "string",
                   "enum": ["todo", "in_progress", "done", "skipped", "failed"]},
        "notes": {"type": "string"},
    },
    "required": ["title", "status"],
}

AGENT_TOOL_SPECS: dict[str, ToolSpec] = {
    "update_steps": ToolSpec(
        name="update_steps",
        description=(
            "Show the user your plan as a live checklist of 3-12 short steps. Call it when "
            "you start a multi-step task and again whenever a step's status changes."
        ),
        parameters={
            "type": "object",
            "properties": {"steps": {"type": "array", "items": _STEP_SCHEMA,
                                     "minItems": MIN_STEPS, "maxItems": MAX_STEPS}},
            "required": ["steps"],
        },
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
        untrusted_output=False,
    ),
    "update_focus": ToolSpec(
        name="update_focus",
        description="Tell the user in 3-8 words what you are doing right now.",
        parameters={
            "type": "object",
            "properties": {"focus": {"type": "string", "description": "3-8 words."}},
            "required": ["focus"],
        },
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
        untrusted_output=False,
    ),
    "task_tracker": ToolSpec(
        name="task_tracker",
        description=(
            "Keep a durable task list that survives context compaction. command='plan' "
            "replaces the list (send every task with its status); command='view' shows it."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "enum": ["view", "plan"]},
                "task_list": {"type": "array", "items": _TASK_SCHEMA},
            },
            "required": ["command"],
        },
        annotations=ToolAnnotations(read_only_hint=True),
        untrusted_output=False,
    ),
    "think": ToolSpec(
        name="think",
        description=(
            "Write down your reasoning before a tricky step. It changes nothing and returns "
            "nothing new; use it to plan, not to act."
        ),
        parameters={
            "type": "object",
            "properties": {"thought": {"type": "string"}},
            "required": ["thought"],
        },
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
        untrusted_output=False,
    ),
}


def select_agent_tools(
    *,
    caps: ModelCapabilities,
    base_count: int,
    include: Iterable[str] = AGENT_TOOL_NAMES,
    max_tools: int = MAX_LOCAL_TOOLS,
) -> list[str]:
    """Which agent tools to offer, in priority order, without passing the tool budget.

    `think` is never offered to a thinking model. Cloud models have no tool budget.
    """
    wanted = [n for n in AGENT_TOOL_NAMES if n in set(include)]
    if caps.is_thinking_model:
        wanted = [n for n in wanted if n != "think"]
    if not caps.is_local:
        return wanted
    room = max(0, max_tools - base_count)
    return wanted[:room]


def agent_tool_schemas(names: Iterable[str]) -> list[dict[str, Any]]:
    """OpenAI tool definitions for the chosen agent tools."""
    out: list[dict[str, Any]] = []
    for name in names:
        spec = AGENT_TOOL_SPECS[name]
        out.append({
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        })
    return out


def register_agent_tools(
    registry: ToolRegistry,
    state: AgentToolState,
    *,
    caps: ModelCapabilities,
    include: Iterable[str] = AGENT_TOOL_NAMES,
    max_tools: int = MAX_LOCAL_TOOLS,
) -> list[str]:
    """Register the selected agent tools on `registry`; returns their names."""
    chosen = select_agent_tools(
        caps=caps, base_count=len(registry), include=include, max_tools=max_tools
    )
    for name in chosen:

        async def handler(_name: str = name, **kwargs: Any) -> str:
            return await state.dispatch(_name, kwargs)

        registry.register(AGENT_TOOL_SPECS[name], handler)
    return chosen


__all__ = [
    "AGENT_TOOL_NAMES",
    "AGENT_TOOL_SPECS",
    "MAX_STEPS",
    "MIN_STEPS",
    "AgentToolState",
    "StepItem",
    "TaskItem",
    "agent_tool_schemas",
    "register_agent_tools",
    "select_agent_tools",
]
