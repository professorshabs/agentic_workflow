"""Scratch-copy harness hand-off (`Sonnet` -> `Neon Medium`) with diff preview & approval."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import Field

from atlas.harnesses import (
    AntigravityCLIAdapter,
    ClaudeCodeAdapter,
    HarnessInvocationResult,
)
from atlas.isolated_workspace import (
    LINKED_ENV_DIRS,
    MOVABLE_GENERATED_DIRS,
    UNMOVABLE_GENERATED_DIRS,
    FolderChange,
    IsolatedWorkspace,
    added_folders_note,
    apply_workspace_changes,
    combined_diff,
    compute_workspace_diff,
    copy_workspace_tree,
    generated_dirs_note,
    move_generated_dirs,
    workspace_hashes,
)
from atlas.schemas import StrictModel

from .models import resolve_harness_model

DiffApprovalFn = Callable[[str, str], Awaitable[bool]]

# Backward-compatible aliases onto the deep `IsolatedWorkspace` module.
FolderCopies = IsolatedWorkspace
_copy_workspace_tree = copy_workspace_tree


class HandoffResult(StrictModel):
    """Result of executing a task in a scratch copy via a frontier harness."""

    applied: bool
    harness: str
    model: str
    diff_text: str
    summary: str
    created_files: list[str] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    usage: HarnessInvocationResult | None = None
    notices: list[str] = Field(default_factory=list)


def copy_folders(project: Path, extras: list[Path] | tuple[Path, ...] = ()) -> IsolatedWorkspace:
    """Copy `project` (with its `.venv` / `node_modules` linked) and `extras` to a new private
    temp folder."""
    return IsolatedWorkspace.create(project, extras=extras, link_env_dirs=True)


async def run_scratch_handoff(
    *,
    prompt_text: str,
    workspace: Path,
    handoff_order: list[str] | None = None,
    permission_mode: str = "ask",
    approval_cb: DiffApprovalFn | None = None,
    timeout_seconds: float = 420.0,
    claude_adapter: ClaudeCodeAdapter | None = None,
    agy_adapter: AntigravityCLIAdapter | None = None,
) -> HandoffResult:
    """Run Sonnet then Neon Medium in an isolated scratch copy and apply diff on approval."""
    if permission_mode == "read-only":
        raise PermissionError("Hand-off disabled in read-only permission mode.")

    resolved_ws = workspace.resolve()
    order = list(handoff_order or ["sonnet", "neon-medium"])
    claude = claude_adapter or ClaudeCodeAdapter()
    agy = agy_adapter or AntigravityCLIAdapter()
    notices: list[str] = []

    isolated = IsolatedWorkspace.create(
        resolved_ws, link_env_dirs=False, temp_prefix="atlas-handoff-"
    )
    try:
        if isolated.stale_folders():
            raise RuntimeError(
                "Workspace changed while preparing the hand-off; retry against the latest files."
            )

        invocation: HarnessInvocationResult | None = None
        summary = ""
        used_harness = ""
        used_model = ""
        last_exc: Exception | None = None

        for target in order:
            spec = resolve_harness_model(target)
            if spec is None:
                continue
            provider, model_id, _ = spec
            try:
                if provider == "claude_code":
                    build_res, inv = await claude.run_workspace_task(
                        role="builder",
                        model=model_id,
                        prompt_text=prompt_text,
                        app_dir=isolated.project_copy,
                        timeout_seconds=timeout_seconds,
                        sandbox=True,
                        auth="subscription",
                        max_budget_usd=3.00,
                    )
                else:
                    build_res, inv = await agy.run_workspace_task(
                        role="builder",
                        model=model_id,
                        prompt_text=prompt_text,
                        app_dir=isolated.project_copy,
                        timeout_seconds=timeout_seconds,
                        sandbox=True,
                    )
                invocation = inv
                summary = build_res.summary
                used_harness = inv.harness
                used_model = inv.used_model
                break
            except Exception as exc:
                last_exc = exc
                notices.append(f"Hand-off target '{target}' failed: {exc}")

        if invocation is None:
            raise RuntimeError(
                "All hand-off harnesses failed"
                + (f" ({last_exc})" if last_exc is not None else "")
            )

        if isolated.stale_folders():
            message = (
                "Workspace changed during the hand-off; no changes were applied. "
                "Retry the task."
            )
            notices.append(message)
            return HandoffResult(
                applied=False,
                harness=used_harness,
                model=used_model,
                diff_text="",
                summary=f"{summary}\n\n{message}",
                usage=invocation,
                notices=notices,
            )

        found = isolated.changes()
        if found:
            ch = found[0]
            diff_text = ch.diff_text
            created, modified, deleted = ch.created, ch.modified, ch.deleted
        else:
            diff_text, created, modified, deleted = "", [], [], []

        changed = bool(found)
        applied = False
        if changed:
            if permission_mode == "auto-edit":
                approved = True
            elif approval_cb is not None:
                approved = await approval_cb(
                    f"Apply {used_harness}/{used_model} hand-off diff?", diff_text
                )
            else:
                approved = False
            if not approved:
                notices.append("The hand-off diff was declined; the workspace was left unchanged.")
            elif isolated.stale_folders():
                notices.append(
                    "Workspace changed while awaiting approval; the hand-off diff was not applied."
                )
            else:
                extra_note = isolated.apply(found, move_generated=True)
                if extra_note:
                    summary = f"{summary}{extra_note}"
                applied = True

        if changed and not applied:
            summary = (
                f"{summary}\n\nChanges were not applied. "
                "The workspace still has its original files."
            )

        return HandoffResult(
            applied=applied,
            harness=used_harness,
            model=used_model,
            diff_text=diff_text,
            summary=summary,
            created_files=created,
            modified_files=modified,
            deleted_files=deleted,
            usage=invocation,
            notices=notices,
        )
    finally:
        isolated.cleanup()


_UNUSED_ANY = Any

__all__ = [
    "DiffApprovalFn",
    "FolderChange",
    "FolderCopies",
    "HandoffResult",
    "LINKED_ENV_DIRS",
    "MOVABLE_GENERATED_DIRS",
    "UNMOVABLE_GENERATED_DIRS",
    "added_folders_note",
    "apply_workspace_changes",
    "combined_diff",
    "compute_workspace_diff",
    "copy_folders",
    "generated_dirs_note",
    "move_generated_dirs",
    "run_scratch_handoff",
    "workspace_hashes",
]
