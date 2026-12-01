"""Six-event hook lifecycle with a JSON-on-stdin contract (ADR 0002 B6).

Hooks are configured like agy/Claude Code hooks:

```json
{"hooks": {"PreToolUse": [{"matcher": "run_command|write_file",
                            "hooks": [{"type": "command", "command": "./check.sh",
                                       "timeout": 10}]}]}}
```

Each hook command receives the event as JSON on stdin and may print a JSON decision
(`decision`, `reason`, `overwrite`, `injectSteps`, `terminationBehavior`). Exit code 2
means "deny" with stderr as the reason. Hooks run with the credential-free environment.

`~/.atlas/hooks.json` is always loaded. A workspace's `.agents/hooks.json` is loaded only
when the workspace is trusted (`trust_workspace=True`): a cloned repository must not be
able to run commands on the user's machine just by being opened.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from atlas.engine.base import EngineModel

logger = logging.getLogger("atlas.engine.hooks")


class HookEventType(StrEnum):
    SESSION_START = "SessionStart"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    PRE_INVOCATION = "PreInvocation"
    POST_INVOCATION = "PostInvocation"
    PRE_COMPACT = "PreCompact"
    STOP = "Stop"

    @classmethod
    def parse(cls, name: str) -> HookEventType:
        aliases = {"UserPromptSubmit": cls.PRE_INVOCATION}
        if name in aliases:
            return aliases[name]
        return cls(name)


class HookDecision(EngineModel):
    decision: Literal["allow", "deny", "ask", "force_ask"] = "allow"
    reason: str | None = None
    overwrite: dict[str, Any] | None = None
    inject_steps: list[str] = Field(default_factory=list)
    termination_behavior: Literal["default", "terminate", "force_continue"] = "default"
    continuation_active: bool = False


_DECISION_RANK = {"allow": 0, "ask": 1, "force_ask": 2, "deny": 3}
_TOOL_EVENTS = (HookEventType.PRE_TOOL_USE, HookEventType.POST_TOOL_USE)


class HookCommand(EngineModel):
    event: HookEventType
    matcher: str | None = None
    command: str
    timeout: float = 30.0
    source: str = ""


def _load_config(path: Path) -> list[HookCommand]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring hooks file %s: %s", path, exc)
        return []
    hooks = raw.get("hooks") if isinstance(raw, dict) else None
    out: list[HookCommand] = []
    if not isinstance(hooks, dict):
        return out
    for event_name, groups in hooks.items():
        try:
            event = HookEventType.parse(str(event_name))
        except ValueError:
            logger.warning("Unknown hook event %r in %s", event_name, path)
            continue
        for group in groups if isinstance(groups, list) else []:
            if not isinstance(group, dict):
                continue
            matcher = group.get("matcher")
            for entry in group.get("hooks") or []:
                if not isinstance(entry, dict) or entry.get("type", "command") != "command":
                    continue
                command = str(entry.get("command") or "").strip()
                if not command:
                    continue
                out.append(
                    HookCommand(
                        event=event,
                        matcher=str(matcher) if matcher else None,
                        command=command,
                        timeout=float(entry.get("timeout") or 30.0),
                        source=str(path),
                    )
                )
    return out


def _parse_decision(stdout: str) -> HookDecision:
    text = stdout.strip()
    if not text:
        return HookDecision()
    try:
        data = json.loads(text.splitlines()[-1] if not text.startswith("{") else text)
    except json.JSONDecodeError:
        return HookDecision()
    if not isinstance(data, dict):
        return HookDecision()
    mapped = {
        "decision": data.get("decision") or data.get("permissionDecision") or "allow",
        "reason": data.get("reason") or data.get("permissionDecisionReason"),
        "overwrite": data.get("overwrite") or data.get("updatedInput"),
        "inject_steps": data.get("inject_steps") or data.get("injectSteps") or [],
        "termination_behavior": data.get("termination_behavior")
        or data.get("terminationBehavior")
        or "default",
        "continuation_active": bool(
            data.get("continuation_active") or data.get("continuationActive")
        ),
    }
    if mapped["decision"] == "block":
        mapped["decision"] = "deny"
    try:
        return HookDecision.model_validate(mapped)
    except ValueError:
        return HookDecision()


class HookDispatcher:
    def __init__(
        self,
        *,
        workspace_root: Path | None = None,
        home: Path | None = None,
        trust_workspace: bool = False,
        commands: list[HookCommand] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.env = env
        self.commands: list[HookCommand] = list(commands or [])
        home_cfg = (home or Path.home()) / ".atlas" / "hooks.json"
        if commands is None and home_cfg.is_file():
            self.commands.extend(_load_config(home_cfg))
        if commands is None and trust_workspace and workspace_root is not None:
            ws_cfg = workspace_root / ".agents" / "hooks.json"
            if ws_cfg.is_file():
                self.commands.extend(_load_config(ws_cfg))

    def __bool__(self) -> bool:
        return bool(self.commands)

    def _matching(self, event_type: HookEventType, payload: dict[str, Any]) -> list[HookCommand]:
        out = []
        for cmd in self.commands:
            if cmd.event is not event_type:
                continue
            if cmd.matcher and event_type in _TOOL_EVENTS:
                tool = str(payload.get("tool_name") or "")
                try:
                    if not re.fullmatch(cmd.matcher, tool):
                        continue
                except re.error:
                    continue
            out.append(cmd)
        return out

    async def _run(self, cmd: HookCommand, stdin: bytes) -> HookDecision:
        env = self.env
        if env is None:
            from atlas.pipeline.verify import credential_free_env

            env = credential_free_env()
        try:
            proc = await asyncio.create_subprocess_exec(
                "/bin/sh",
                "-c",
                cmd.command,
                cwd=str(self.workspace_root) if self.workspace_root else None,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            logger.warning("Hook %r could not start: %s", cmd.command, exc)
            return HookDecision()
        try:
            out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=cmd.timeout)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            logger.warning("Hook %r timed out after %.0fs", cmd.command, cmd.timeout)
            return HookDecision()
        if proc.returncode == 2:
            reason = err.decode("utf-8", errors="replace").strip() or "denied by hook"
            return HookDecision(decision="deny", reason=reason)
        if proc.returncode != 0:
            logger.warning("Hook %r exited %s; ignored", cmd.command, proc.returncode)
            return HookDecision()
        return _parse_decision(out.decode("utf-8", errors="replace"))

    async def dispatch(self, event_type: HookEventType, payload: dict[str, Any]) -> HookDecision:
        """Run every matching hook in order and merge their decisions (deny wins)."""
        matching = self._matching(event_type, payload)
        if not matching:
            return HookDecision()
        body = json.dumps({"hook_event_name": event_type.value, **payload}, default=str)
        merged = HookDecision()
        for cmd in matching:
            got = await self._run(cmd, body.encode("utf-8"))
            if _DECISION_RANK[got.decision] > _DECISION_RANK[merged.decision]:
                merged.decision = got.decision
                merged.reason = got.reason
            if got.overwrite is not None:
                if isinstance(merged.overwrite, dict) and isinstance(got.overwrite, dict):
                    merged.overwrite = {**merged.overwrite, **got.overwrite}
                else:
                    merged.overwrite = (
                        dict(got.overwrite)
                        if isinstance(got.overwrite, dict)
                        else got.overwrite
                    )
            merged.inject_steps.extend(got.inject_steps)
            if got.termination_behavior != "default":
                merged.termination_behavior = got.termination_behavior
                if got.reason and not merged.reason:
                    merged.reason = got.reason
            if merged.decision == "deny":
                break
        # Loop guard: a Stop hook may ask to keep going once, not forever.
        if (
            event_type is HookEventType.STOP
            and merged.termination_behavior == "force_continue"
            and payload.get("continuation_active")
        ):
            merged.termination_behavior = "default"
        merged.continuation_active = merged.termination_behavior == "force_continue"
        return merged


__all__ = ["HookCommand", "HookDecision", "HookDispatcher", "HookEventType"]
