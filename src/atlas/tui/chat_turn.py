"""Uniform chat-turn driver seam (`ChatTurnRequest`, `ChatTurnDriver`, `execute_chat_turn`)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from atlas.engine.secrets import SecretRegistry
from atlas.harnesses.acp_live import ACPLiveSessionManager
from atlas.harnesses.base import HarnessError
from atlas.harnesses.claude_live import ClaudeLiveSessionManager
from atlas.router import ModelRouter

from . import drivers as _drivers
from .drivers import DriverTurnResult
from .models import is_harness_model, provider_uses_effort_flag
from .tools import WorkspaceToolkit
from .usage import QuotaWindow, parse_rate_limit_error


@dataclass
class ChatTurnRequest:
    """Everything needed to execute one chat turn through any Atlas driver."""

    driver_name: str
    turn_prompt: str
    raw_user_text: str
    review_note: str | None
    knowledge_parts: list[str]
    history: list[dict[str, Any]]
    toolkit: WorkspaceToolkit
    workspace: Path
    permission_mode: str
    active_skills: list[str]
    extra_dirs: list[Path]
    harness_session_id: str | None
    session_workspace: Path
    agy_settings: dict[str, Any] | None
    direct: bool
    effort: str | None
    claude_mcp_servers: dict[str, Any] | None
    acp_mcp_servers: list[dict[str, Any]] | None
    approver_factory: Any
    diff_approval_cb: Callable[[str, str], Awaitable[bool]] | None
    opt_in_openrouter_cb: Callable[[str], Awaitable[bool]] | None
    switch_profile_cb: Callable[[str, str], Awaitable[bool]] | None
    cancel_event: asyncio.Event
    on_text_delta: Callable[[str], None]
    on_activity: Callable[[Any], None]
    on_harness_event: Callable[[dict[str, Any]], None]
    notify: Callable[[str, str], None]
    on_working_start: Callable[[str], None]
    on_working_stop: Callable[[], None]
    on_partial_response: Callable[[str], None]
    on_rate_limit: Callable[[QuotaWindow], None]
    bootstrap_candidate: Any
    router: ModelRouter
    supervisors: list[str]
    consolidator_mode: str
    guidance_max_tokens: int
    handoff_order: list[str]
    openrouter_fallback: str
    secrets: SecretRegistry
    claude_live_manager: ClaudeLiveSessionManager | None
    acp_live_manager: ACPLiveSessionManager | None


class ChatTurnDriver(Protocol):
    async def run(self, req: ChatTurnRequest) -> DriverTurnResult: ...


ChatDriverFactory = Callable[[ChatTurnRequest], ChatTurnDriver]


class _GemmaTurnAdapter:
    async def run(self, req: ChatTurnRequest) -> DriverTurnResult:
        cancelled = False
        gemma = _drivers.LocalGemmaDriver(
            candidate=req.bootstrap_candidate,
            router=req.router,
            supervisors=req.supervisors,
            consolidator_mode=req.consolidator_mode,
            guidance_max_tokens=req.guidance_max_tokens,
            handoff_order=req.handoff_order,
            openrouter_fallback=req.openrouter_fallback,
            secrets=req.secrets,
        )
        req.on_working_start("Working...")
        try:
            return await gemma.run_turn(
                user_text=req.turn_prompt,
                history=req.history,
                toolkit=req.toolkit,
                notify=lambda msg: req.notify(msg, "cyan"),
                on_text_delta=req.on_text_delta,
                on_activity=req.on_activity,
                diff_approval_cb=req.diff_approval_cb,
                opt_in_openrouter_cb=req.opt_in_openrouter_cb,
                switch_profile_cb=req.switch_profile_cb,
                cancel_event=req.cancel_event,
                active_skills=list(req.active_skills),
                skill_text=req.raw_user_text,
            )
        except asyncio.CancelledError:
            cancelled = True
            req.on_working_stop()
            req.on_partial_response("cancelled")
            raise
        except Exception:
            req.on_working_stop()
            req.on_partial_response("incomplete")
            raise
        finally:
            if not cancelled:
                req.on_working_stop()


class _HarnessTurnAdapter:
    async def run(self, req: ChatTurnRequest) -> DriverTurnResult:
        # The harness keeps its own session: a `/supervise` answer since its last reply
        # isn't in it, so it comes with this message.
        ctx_parts: list[str] = [req.review_note] if req.review_note else []
        ctx_parts.extend(req.knowledge_parts)
        prompt = (
            "\n\n".join(ctx_parts) + "\n\nUSER REQUEST:\n" + req.raw_user_text
            if ctx_parts
            else req.turn_prompt
        )
        hdrv = _drivers.HarnessChatDriver(
            driver_name=req.driver_name,
            router=req.router,
            claude_live_manager=req.claude_live_manager,
            acp_live_manager=req.acp_live_manager,
        )
        extra_kw: dict[str, Any] = {
            "on_event": req.on_harness_event,
            "direct": req.direct,
        }
        if req.claude_mcp_servers is not None:
            extra_kw["claude_mcp_servers"] = req.claude_mcp_servers
        if req.acp_mcp_servers is not None:
            extra_kw["acp_mcp_servers"] = req.acp_mcp_servers
        if provider_uses_effort_flag(hdrv.provider) and req.effort:
            extra_kw["effort"] = req.effort
        req.on_working_start(f"Running {req.driver_name}...")
        try:
            return await hdrv.run_turn(
                user_text=prompt,
                workspace=req.workspace,
                permission_mode=req.permission_mode,
                harness_session_id=req.harness_session_id,
                session_workspace=req.session_workspace,
                diff_approval_cb=req.diff_approval_cb,
                active_skills=list(req.active_skills),
                skill_text=req.raw_user_text,
                approver_factory=req.approver_factory,
                extra_dirs=list(req.extra_dirs),
                agy_settings=req.agy_settings,
                on_text_delta=req.on_text_delta,
                recent_history=req.history,
                **extra_kw,
            )
        except HarnessError as exc:
            prov = "claude" if hdrv.provider == "claude_code" else "agy"
            win = parse_rate_limit_error(str(exc), provider=prov)
            if win is not None:
                req.on_rate_limit(win)
            raise
        finally:
            req.on_working_stop()


class _OpenRouterTurnAdapter:
    async def run(self, req: ChatTurnRequest) -> DriverTurnResult:
        cancelled = False
        odrv = _drivers.OpenRouterChatDriver(
            router=req.router, model=req.driver_name, secrets=req.secrets
        )
        req.on_working_start("Working...")
        try:
            return await odrv.run_turn(
                user_text=req.turn_prompt,
                history=req.history,
                toolkit=req.toolkit,
                notify=lambda msg: req.notify(msg, "yellow"),
                on_text_delta=req.on_text_delta,
                on_activity=req.on_activity,
                active_skills=list(req.active_skills),
                skill_text=req.raw_user_text,
            )
        except asyncio.CancelledError:
            cancelled = True
            req.on_working_stop()
            req.on_partial_response("cancelled")
            raise
        except Exception:
            req.on_working_stop()
            req.on_partial_response("incomplete")
            raise
        finally:
            if not cancelled:
                req.on_working_stop()


def default_chat_driver_factory(req: ChatTurnRequest) -> ChatTurnDriver:
    """Return the built-in adapter for `gemma`, harness models, or OpenRouter models."""
    if req.driver_name == "gemma":
        return _GemmaTurnAdapter()
    if is_harness_model(req.driver_name):
        return _HarnessTurnAdapter()
    return _OpenRouterTurnAdapter()


async def execute_chat_turn(
    req: ChatTurnRequest,
    *,
    driver_factory: ChatDriverFactory | None = None,
) -> DriverTurnResult:
    """Dispatch `req` through `driver_factory` (or `default_chat_driver_factory`)."""
    factory = driver_factory or default_chat_driver_factory
    return await factory(req).run(req)
