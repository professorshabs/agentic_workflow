"""Unified harness execution seam dispatching by resolved provider (`claude_code` / `agy`)."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalHandler, ApprovalRequest
from atlas.harnesses.base import HarnessInvocationResult
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.harnesses.process_group import write_temp_json_settings
from atlas.schemas import WorkspaceBuildResult


async def _deny_all(_request: ApprovalRequest) -> ApprovalDecision:
    return ApprovalDecision(False, "No one can approve this here.")


def _validate_provider(provider: str) -> str:
    if provider in ("claude_code", "agy", "antigravity"):
        return provider
    raise ValueError(f"Unsupported harness provider: {provider!r}")


class HarnessDispatcher:
    """Single deep seam over Claude Code and Antigravity CLI adapters.

    Hides provider-specific flags, full-access review calls (`ClaudeCodeAdapter.run_review_task`
    vs `AntigravityCLIAdapter.run_structured(mode="accept-edits", allow_changes=True)`), and
    `agy` temporary `--settings` file lifecycles from TUI callers.
    """

    def __init__(
        self,
        *,
        claude: ClaudeCodeAdapter | None = None,
        agy: AntigravityCLIAdapter | None = None,
    ) -> None:
        self.claude = claude or ClaudeCodeAdapter()
        self.agy = agy or AntigravityCLIAdapter()

    async def run_structured(
        self,
        provider: str,
        model_id: str,
        *,
        role: str,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None = None,
        cwd: Path | None = None,
        timeout_seconds: float = 180.0,
        read_only_tools: bool = True,
        max_budget_usd: float | None = 1.0,
        auth: str = "subscription",
    ) -> HarnessInvocationResult:
        """Run a read-only structured (or plain-text) call on `provider`."""
        _validate_provider(provider)
        if provider == "claude_code":
            tools = ["Read", "Grep", "Glob"] if read_only_tools else None
            return await self.claude.run_structured(
                role=role,
                model=model_id,
                system=system,
                user=user,
                json_schema=json_schema,
                timeout_seconds=timeout_seconds,
                auth=auth,
                max_budget_usd=max_budget_usd,
                tools=tools,
                cwd=cwd,
            )
        return await self.agy.run_structured(
            role=role,
            model=model_id,
            system=system,
            user=user,
            json_schema=json_schema,
            timeout_seconds=timeout_seconds,
            cwd=cwd,
            mode=None,
            allow_changes=False,
        )

    async def run_review_task(
        self,
        provider: str,
        model_id: str,
        *,
        role: str,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        cwd: Path,
        approver: ApprovalHandler | None = None,
        approver_factory: Callable[[], ApprovalHandler] | None = None,
        add_dirs: Sequence[Path] | None = None,
        agy_settings: dict[str, Any] | None = None,
        settings_dir: Path | None = None,
        timeout_seconds: float = 600.0,
        max_budget_usd: float = 2.0,
        auth: str = "subscription",
    ) -> HarnessInvocationResult:
        """Run a full-access review task inside an isolated copy on `provider`."""
        _validate_provider(provider)
        dirs_list = list(add_dirs) if add_dirs else None
        if provider == "claude_code":
            resolved_approver = (
                approver
                if approver is not None
                else (approver_factory() if approver_factory is not None else _deny_all)
            )
            return await self.claude.run_review_task(
                role=role,
                model=model_id,
                system=system,
                user=user,
                json_schema=json_schema,
                cwd=cwd,
                approver=resolved_approver,
                add_dirs=dirs_list,
                timeout_seconds=timeout_seconds,
                auth=auth,
                max_budget_usd=max_budget_usd,
            )
        with contextlib.ExitStack() as stack:
            settings_path = (
                stack.enter_context(
                    write_temp_json_settings(agy_settings, directory=settings_dir)
                )
                if agy_settings
                else None
            )
            return await self.agy.run_structured(
                role=role,
                model=model_id,
                system=system,
                user=user,
                json_schema=json_schema,
                timeout_seconds=timeout_seconds,
                cwd=cwd,
                mode="accept-edits",
                add_dirs=dirs_list,
                settings_path=settings_path,
                allow_changes=True,
            )

    async def run_workspace_task(
        self,
        provider: str,
        model_id: str,
        *,
        role: str,
        prompt_text: str,
        app_dir: Path,
        timeout_seconds: float = 420.0,
        sandbox: bool = True,
        max_budget_usd: float = 3.0,
        auth: str = "subscription",
    ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
        """Run an isolated workspace editing task (e.g. scratch hand-off) on `provider`."""
        _validate_provider(provider)
        if provider == "claude_code":
            return await self.claude.run_workspace_task(
                role=role,
                model=model_id,
                prompt_text=prompt_text,
                app_dir=app_dir,
                timeout_seconds=timeout_seconds,
                sandbox=sandbox,
                auth=auth,
                max_budget_usd=max_budget_usd,
            )
        return await self.agy.run_workspace_task(
            role=role,
            model=model_id,
            prompt_text=prompt_text,
            app_dir=app_dir,
            timeout_seconds=timeout_seconds,
            sandbox=sandbox,
        )


__all__ = ["HarnessDispatcher"]
