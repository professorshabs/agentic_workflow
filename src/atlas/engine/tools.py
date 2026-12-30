"""Tool registry: schemas, argument repair, parallel reads and serialized writes (A3, A6).

Read-only tools that arrive together run concurrently. Anything that mutates the
workspace or runs a shell command takes its declared resource locks first (always in
sorted order, so two calls can never deadlock each other).

Small local models often send `"42"` for an integer, quote a path twice, or use
`file_path` where the schema says `path`. `coerce_and_normalize_args` repairs those before
the handler runs; key aliases are applied only for local models, so Claude's arguments
are never rewritten.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, Field

from atlas.engine.base import EngineModel
from atlas.engine.capabilities import ModelCapabilities
from atlas.engine.escape_filter import strip_pty_queries
from atlas.engine.truncate import (
    defang_markup,
    maybe_truncate,
    parse_command_exit_code,
    wrap_untrusted_tool_result,
)

# Local models (Gemma 12B) pick tools badly past ~15 choices: offer at most this many.
MAX_LOCAL_TOOLS = 14


class ToolAnnotations(EngineModel):
    read_only_hint: bool = False
    destructive_hint: bool = False
    idempotent_hint: bool = False


class ToolSpec(EngineModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )
    annotations: ToolAnnotations = Field(default_factory=ToolAnnotations)
    is_mutating: bool = False
    # Resource keys (`file:<abs>`, `terminal:default`) a call will touch, from its args.
    declared_resources_fn: Callable[[dict[str, Any]], list[str]] | None = None
    # Wrap this tool's output as untrusted data (on by default).
    untrusted_output: bool = True
    # Clip output at this many characters instead of the model's default.
    max_output_chars: int | None = None
    # Shell output: strip terminal query escapes (`ESC[6n`, `OSC 11;?`) before the model.
    terminal_output: bool = False


class ToolCallRequest(EngineModel):
    id: str
    name: str
    arguments: str | dict[str, Any] = "{}"


class ToolCallOutcome(EngineModel):
    id: str
    name: str
    content: str
    is_error: bool = False
    mutated: bool = False
    exit_code: int | None = None
    elapsed_ms: float = 0.0
    arguments: dict[str, Any] = Field(default_factory=dict)


ToolHandler = Callable[..., Awaitable[str]]


class ResourceLockManager:
    """Named async locks, always acquired in sorted order (no AB/BA deadlocks)."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    @contextlib.asynccontextmanager
    async def acquire(
        self, resources: Sequence[str], *, timeout: float = 60.0
    ) -> AsyncIterator[None]:
        keys = sorted(set(resources))
        held: list[asyncio.Lock] = []
        try:
            for key in keys:
                lock = self._lock(key)
                await asyncio.wait_for(lock.acquire(), timeout=timeout)
                held.append(lock)
            yield
        finally:
            for lock in reversed(held):
                lock.release()


_PATH_KEYS = ("path", "file", "directory", "dir", "cwd", "target")
_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "path": (
        "file_path", "filepath", "filePath", "AbsolutePath", "absolute_path", "target_file",
        "TargetFile", "filename", "file_name", "file",
    ),
    "content": ("contents", "file_content", "text", "CodeContent", "code"),
    "old_text": ("old_string", "old_str", "search", "find", "TargetContent"),
    "new_text": ("new_string", "new_str", "replace", "replacement", "ReplacementContent"),
    "command": ("cmd", "CommandLine", "shell_command"),
    "query": ("q", "search_query", "pattern"),
}
PATH_ARG_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(("file_path", "path", *_KEY_ALIASES["path"], *_PATH_KEYS))
)
_TRUE = {"true", "1", "yes", "y", "on"}
_FALSE = {"false", "0", "no", "n", "off", "none", "null"}


def _strip_outer_quotes(value: str) -> str:
    text = value.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"', "`"):
        text = text[1:-1].strip()
    return text


def _coerce_value(value: Any, prop: Mapping[str, Any]) -> Any:
    kind = prop.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if not isinstance(value, str) or kind in (None, "string"):
        if kind == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        return value
    text = value.strip()
    try:
        if kind == "integer":
            return int(float(text)) if re.fullmatch(r"-?\d+(?:\.0+)?", text) else value
        if kind == "number":
            return float(text)
        if kind == "boolean":
            low = text.lower()
            if low in _TRUE:
                return True
            if low in _FALSE:
                return False
            return value
        if kind in ("array", "object"):
            parsed = json.loads(text)
            expected = list if kind == "array" else dict
            return parsed if isinstance(parsed, expected) else value
    except (ValueError, json.JSONDecodeError):
        return value
    return value


def coerce_and_normalize_args(
    tool_name: str,
    args: dict[str, Any],
    schema: dict[str, Any],
    *,
    apply_aliases: bool,
) -> dict[str, Any]:
    """Repair a model's tool arguments against the tool's JSON schema."""
    del tool_name
    props: dict[str, Any] = dict(schema.get("properties") or {})
    out = dict(args)
    if apply_aliases:
        for canonical, aliases in _KEY_ALIASES.items():
            if canonical not in props or canonical in out:
                continue
            for alias in aliases:
                if alias in out and alias not in props:
                    out[canonical] = out.pop(alias)
                    break
    for key, prop in props.items():
        if key in out and isinstance(prop, Mapping):
            out[key] = _coerce_value(out[key], prop)
            if key in _PATH_KEYS and isinstance(out[key], str):
                out[key] = _strip_outer_quotes(out[key])
    if schema.get("additionalProperties") is False and props:
        out = {k: v for k, v in out.items() if k in props}
    return out


def normalize_args_with_aliases(
    tool_name: str,
    args: dict[str, Any],
    schema: Mapping[str, Any] | None = None,
    *,
    apply_aliases: bool = True,
) -> dict[str, Any]:
    """Normalize tool args against `schema`, or fold known key aliases when schema-less."""
    if schema is not None:
        return coerce_and_normalize_args(
            tool_name, args, dict(schema), apply_aliases=apply_aliases
        )
    if not apply_aliases:
        return dict(args)
    out = dict(args)
    for canonical, aliases in _KEY_ALIASES.items():
        if canonical in out:
            continue
        for alias in aliases:
            if alias in out:
                out[canonical] = out.pop(alias)
                break
    return out


_NUMERIC_KEYWORDS = (
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength",
    "minItems", "maxItems", "multipleOf",
)
_DROP_KEYS = ("$schema", "$id", "examples")


def sanitize_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Lower-case `type` values, numeric keywords as numbers, a well-formed root object."""

    def clean(node: Any) -> Any:
        if isinstance(node, list):
            return [clean(n) for n in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _DROP_KEYS:
                continue
            if key == "type":
                if isinstance(value, str):
                    value = value.lower()
                elif isinstance(value, list):
                    value = [v.lower() if isinstance(v, str) else v for v in value]
            elif key in _NUMERIC_KEYWORDS and isinstance(value, str):
                with contextlib.suppress(ValueError):
                    value = float(value) if "." in value else int(value)
            elif key == "properties" and isinstance(value, dict):
                value = {k: clean(v) for k, v in value.items()}
            else:
                value = clean(value)
            out[key] = value
        return out

    cleaned = clean(dict(schema or {}))
    cleaned.setdefault("type", "object")
    if cleaned.get("type") == "object":
        props = cleaned.get("properties")
        cleaned["properties"] = props if isinstance(props, dict) else {}
        required = cleaned.get("required")
        listed = required if isinstance(required, list) else []
        cleaned["required"] = [r for r in listed if r in cleaned["properties"]]
    return cleaned


_HERMES_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_DEEPSEEK_RE = re.compile(
    r"<｜tool▁call▁begin｜>\s*(?:function)?\s*<｜tool▁sep｜>\s*([\w.\-]+)\s*"
    r"(?:```(?:json)?\s*)?(\{.*?\})\s*(?:```)?\s*<｜tool▁call▁end｜>",
    re.DOTALL,
)
_FENCED_RE = re.compile(r"```(?:json|tool_call)?\s*(\{\s*\"name\".*?\})\s*```", re.DOTALL)


def parse_dsml_tool_calls(text: str) -> list[dict[str, Any]]:
    """Recover tool calls a model wrote as text instead of native `tool_calls`.

    Understands Hermes/Qwen `<tool_call>{...}</tool_call>`, DeepSeek's
    `<｜tool▁call▁begin｜>` markers, and fenced JSON `{"name": ..., "arguments": ...}`.
    """
    calls: list[dict[str, Any]] = []

    def add(name: Any, arguments: Any) -> None:
        if not isinstance(name, str) or not name.strip():
            return
        if isinstance(arguments, str):
            args_text = arguments
        else:
            args_text = json.dumps(arguments if arguments is not None else {})
        calls.append({"id": f"dsml_{len(calls)}", "name": name.strip(), "arguments": args_text})

    for match in _DEEPSEEK_RE.finditer(text or ""):
        try:
            add(match.group(1), json.loads(match.group(2)))
        except json.JSONDecodeError:
            continue
    if calls:
        return calls
    for pattern in (_HERMES_RE, _FENCED_RE):
        for match in pattern.finditer(text or ""):
            try:
                obj = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                add(obj.get("name"), obj.get("arguments", obj.get("parameters", {})))
        if calls:
            return calls
    return calls


class ToolRegistry:
    """Named tools with OpenAI schemas and a batch executor."""

    def __init__(self, *, locks: ResourceLockManager | None = None) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self.locks = locks or ResourceLockManager()

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Tool {spec.name!r} is already registered.")
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    @property
    def names(self) -> list[str]:
        return list(self._specs)

    def spec(self, name: str) -> ToolSpec:
        return self._specs[name]

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": sanitize_json_schema(spec.parameters),
                },
            }
            for spec in self._specs.values()
        ]

    def _parse_args(self, raw: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(raw, dict):
            return dict(raw)
        text = (raw or "").strip() or "{}"
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        return parsed

    def _resources(self, spec: ToolSpec, args: dict[str, Any]) -> list[str]:
        if spec.declared_resources_fn is not None:
            try:
                return list(spec.declared_resources_fn(args))
            except Exception:
                return [f"tool:{spec.name}"]
        return [f"tool:{spec.name}"] if spec.is_mutating else []

    async def _execute_one(
        self,
        call: ToolCallRequest,
        *,
        caps: ModelCapabilities,
        artifact_dir: Path | None,
        wrap_untrusted: bool,
        mask: Callable[[str], str] | None,
    ) -> ToolCallOutcome:
        started = time.monotonic()
        spec = self._specs.get(call.name)
        if spec is None:
            known = ", ".join(self.names) or "(none)"
            return ToolCallOutcome(
                id=call.id,
                name=call.name,
                content=f"Error: unknown tool '{call.name}'. Available tools: {known}.",
                is_error=True,
            )
        try:
            args = coerce_and_normalize_args(
                spec.name,
                self._parse_args(call.arguments),
                spec.parameters,
                apply_aliases=caps.apply_local_arg_aliases,
            )
        except (ValueError, json.JSONDecodeError) as exc:
            return ToolCallOutcome(
                id=call.id,
                name=call.name,
                content=f"Error: invalid JSON arguments for {call.name}: {exc}",
                is_error=True,
            )
        is_error = False
        raised = False
        try:
            async with self.locks.acquire(self._resources(spec, args)):
                content = await self._handlers[spec.name](**args)
        except TypeError as exc:
            content, is_error, raised = f"Error: bad arguments for {spec.name}: {exc}", True, True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            content, is_error, raised = f"Error: {exc}", True, True
        text = str(content)
        exit_code = parse_command_exit_code(text) if spec.name == "run_command" else None
        if not is_error and text.startswith("Error:"):
            is_error = True
        if spec.terminal_output:
            text = strip_pty_queries(text)
        if mask is not None:
            text = mask(text)
        text = maybe_truncate(
            text,
            max_chars=spec.max_output_chars or caps.truncate_after_chars,
            artifact_dir=artifact_dir,
            prefix=spec.name,
        )
        if wrap_untrusted and spec.untrusted_output and not raised:
            text = wrap_untrusted_tool_result(text, source=spec.name)
        elif raised and spec.untrusted_output:
            # Exception text can quote file names or payloads: keep it readable but
            # unable to open or close prompt tags.
            text = defang_markup(text)
        return ToolCallOutcome(
            id=call.id,
            name=spec.name,
            content=text,
            is_error=is_error,
            mutated=spec.is_mutating and not is_error,
            exit_code=exit_code,
            elapsed_ms=round((time.monotonic() - started) * 1000, 1),
            arguments=args,
        )

    async def execute_batch(
        self,
        calls: list[ToolCallRequest],
        *,
        caps: ModelCapabilities,
        artifact_dir: Path | None = None,
        wrap_untrusted: bool = True,
        mask: Callable[[str], str] | None = None,
    ) -> list[ToolCallOutcome]:
        """Run calls in order; consecutive read-only calls run concurrently."""
        outcomes: list[ToolCallOutcome] = []
        i = 0

        def read_only(call: ToolCallRequest) -> bool:
            spec = self._specs.get(call.name)
            return bool(spec and spec.annotations.read_only_hint and not spec.is_mutating)

        kwargs = {
            "caps": caps,
            "artifact_dir": artifact_dir,
            "wrap_untrusted": wrap_untrusted,
            "mask": mask,
        }
        while i < len(calls):
            if read_only(calls[i]):
                j = i
                while j < len(calls) and read_only(calls[j]):
                    j += 1
                group = await asyncio.gather(
                    *(self._execute_one(c, **kwargs) for c in calls[i:j])  # type: ignore[arg-type]
                )
                outcomes.extend(group)
                i = j
            else:
                outcomes.append(await self._execute_one(calls[i], **kwargs))  # type: ignore[arg-type]
                i += 1
        return outcomes


def check_local_tool_budget(count: int, caps: ModelCapabilities) -> None:
    """Raise when a local model would be offered more than `MAX_LOCAL_TOOLS` tools."""
    if caps.is_local and count > MAX_LOCAL_TOOLS:
        raise ValueError(
            f"{count} tools offered to local model {caps.model_id}; the limit is "
            f"{MAX_LOCAL_TOOLS}. Turn off an optional tool (repo_map, agent_tools, ask_oracle)."
        )


def file_resource(path: str | Path, root: Path | None = None) -> str:
    target = Path(path)
    if root is not None and not target.is_absolute():
        target = root / target
    return f"file:{target.resolve()}"


TERMINAL_RESOURCE = "terminal:default"


__all__ = [
    "MAX_LOCAL_TOOLS",
    "PATH_ARG_KEYS",
    "TERMINAL_RESOURCE",
    "ResourceLockManager",
    "ToolAnnotations",
    "ToolCallOutcome",
    "ToolCallRequest",
    "ToolHandler",
    "ToolRegistry",
    "ToolSpec",
    "check_local_tool_budget",
    "coerce_and_normalize_args",
    "file_resource",
    "normalize_args_with_aliases",
    "parse_dsml_tool_calls",
    "sanitize_json_schema",
]
