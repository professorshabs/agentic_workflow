"""Single owner for session workspace, checkpoint store, git worktree, and plan sandbox state."""

from __future__ import annotations

from pathlib import Path

from atlas.trust import TrustStore
from atlas.workspace_checkpoints import (
    WorkspaceCheckpointStore,
    advance_session_worktree_base,
    apply_session_worktree,
    create_session_worktree,
    diff_session_worktree,
    load_session_worktree,
    remove_session_worktree,
)

from .plan_sandbox import PlanSandbox
from .session import SessionMetadata, SessionStore


class SessionWorkspaceManager:
    """Owns the active folder, checkpoint store, git worktree, and plan sandbox for a session.

    `real_workspace` is always the original folder Atlas was started in (even while a git
    worktree or `/plan` sandbox is active). Every workspace transition rebuilds `checkpoints`
    through `rebuild_checkpoints()` so the store never drifts from `workspace` or `meta`.
    """

    def __init__(
        self,
        *,
        real_workspace: Path,
        store: SessionStore,
        meta: SessionMetadata,
    ) -> None:
        self.real_workspace: Path = real_workspace.resolve()
        self.workspace: Path = self.real_workspace
        self.store: SessionStore = store
        self.meta: SessionMetadata = meta
        self.worktree_dir: Path | None = None
        self.worktree_base_commit: str | None = None
        self.sandbox: PlanSandbox | None = None
        self.checkpoints: WorkspaceCheckpointStore = self.rebuild_checkpoints()

    def rebind_session(self, meta: SessionMetadata) -> None:
        """Point the manager at a newly created or resumed `SessionMetadata`."""
        self.meta = meta

    def rebuild_checkpoints(self) -> WorkspaceCheckpointStore:
        """Create and bind a fresh `WorkspaceCheckpointStore` for the current folder & session."""
        self.checkpoints = WorkspaceCheckpointStore(
            workspace=self.workspace,
            session_id=self.meta.session_id,
            session_dir=self.store.session_dir(self.meta.session_id),
        )
        return self.checkpoints

    def is_trusted(self, trust_store: TrustStore) -> bool:
        return trust_store.is_trusted(self.real_workspace)

    def is_empty(self) -> bool:
        """No visible files or folders (dot entries such as `.git` or `.atlas` don't count)."""
        try:
            return not any(not e.name.startswith(".") for e in self.workspace.iterdir())
        except OSError:
            return False

    # -- Opt-in chat git worktree lifecycle ----------------------------------------------

    def worktree_owner_id(self) -> str:
        """Session ID whose `<id>/worktree` directory and base ref back the active worktree."""
        return self.meta.worktree_owner_session_id or self.meta.session_id

    def worktree_target_dir(self) -> Path:
        return self.store.session_dir(self.worktree_owner_id()) / "worktree"

    def attach_worktree(
        self,
        wt_path: Path,
        base_commit: str,
        *,
        owner_session_id: str | None = None,
    ) -> Path:
        """Bind workspace state, checkpoints, and persisted metadata to an active worktree."""
        self.worktree_dir = wt_path
        self.worktree_base_commit = base_commit
        self.workspace = wt_path
        self.rebuild_checkpoints()
        effective_owner = (
            owner_session_id
            if owner_session_id and owner_session_id != self.meta.session_id
            else None
        )
        if (
            not self.meta.worktree_active
            or self.meta.worktree_base_commit != base_commit
            or self.meta.worktree_owner_session_id != effective_owner
        ):
            self.meta.worktree_active = True
            self.meta.worktree_base_commit = base_commit
            self.meta.worktree_owner_session_id = effective_owner
            self.store.save_metadata(self.meta)
        return wt_path

    def resolve_worktree_transfer_target(self) -> str | None:
        """Follow `worktree_transferred_to` hops (cycle-guarded, max 64) to the final owner."""
        target = self.meta.worktree_transferred_to
        if not target:
            return None
        visited = {self.meta.session_id}
        for _ in range(64):
            if target in visited:
                break
            visited.add(target)
            try:
                next_meta, _ = self.store.load_session(target)
            except Exception:
                break
            nxt = next_meta.worktree_transferred_to
            if not nxt or nxt in visited:
                break
            target = nxt
        return target

    def enable_worktree(self) -> Path:
        """Create (or reattach) and switch the session into an isolated git worktree."""
        if self.worktree_dir is not None and self.worktree_dir.is_dir():
            return self.worktree_dir
        wt_owner_id = self.worktree_owner_id()
        wt_target = self.worktree_target_dir()
        if self.meta.worktree_transferred_to:
            if wt_target.exists():
                target_id = (
                    self.resolve_worktree_transfer_target() or self.meta.worktree_transferred_to
                )
                raise RuntimeError(
                    f"This session's worktree was transferred to session "
                    f"{target_id} via /clear; resume that session instead."
                )
            self.meta.worktree_transferred_to = None
            self.meta.worktree_owner_session_id = None
            self.store.save_metadata(self.meta)
            wt_owner_id = self.worktree_owner_id()
            wt_target = self.worktree_target_dir()
        existing = load_session_worktree(
            self.real_workspace,
            wt_target,
            session_id=wt_owner_id,
            expected_base_commit=self.meta.worktree_base_commit,
        )
        if (
            existing.status == "attached"
            and existing.worktree_dir is not None
            and existing.base_commit is not None
        ):
            return self.attach_worktree(
                existing.worktree_dir,
                existing.base_commit,
                owner_session_id=self.meta.worktree_owner_session_id,
            )
        if existing.status in ("wrong_repo", "broken"):
            raise RuntimeError(
                existing.reason or f"Existing worktree at {wt_target} cannot be attached"
            )
        wt_path, base_commit = create_session_worktree(
            self.real_workspace,
            wt_target,
            session_id=wt_owner_id,
        )
        return self.attach_worktree(
            wt_path,
            base_commit,
            owner_session_id=self.meta.worktree_owner_session_id,
        )

    def worktree_diff(self) -> str:
        """Return unified diff of changes inside the active worktree against its base."""
        if self.worktree_dir is None or not self.worktree_base_commit:
            return ""
        return diff_session_worktree(self.worktree_dir, self.worktree_base_commit)

    def apply_worktree(self) -> tuple[bool, str]:
        """Apply uncommitted changes from the session worktree back to `real_workspace`."""
        if self.worktree_dir is None or not self.worktree_base_commit:
            return False, "No active worktree."
        ok, msg = apply_session_worktree(
            self.real_workspace,
            self.worktree_dir,
            self.worktree_base_commit,
        )
        if ok:
            new_base = advance_session_worktree_base(
                self.worktree_dir,
                self.worktree_owner_id(),
                parent_commit=self.worktree_base_commit,
            )
            if new_base:
                self.worktree_base_commit = new_base
                self.meta.worktree_base_commit = new_base
                self.store.save_metadata(self.meta)
        return ok, msg

    def disable_worktree(self, *, remove: bool = True) -> None:
        """Switch back to `real_workspace` and optionally remove the worktree."""
        wt = self.worktree_dir
        owner_id = self.worktree_owner_id()
        self.worktree_dir = None
        self.worktree_base_commit = None
        self.workspace = self.real_workspace
        self.rebuild_checkpoints()
        clear_owner = not (wt is None and self.meta.worktree_transferred_to)
        if (
            self.meta.worktree_active
            or self.meta.worktree_base_commit is not None
            or (clear_owner and self.meta.worktree_owner_session_id is not None)
        ):
            self.meta.worktree_active = False
            self.meta.worktree_base_commit = None
            if clear_owner:
                self.meta.worktree_owner_session_id = None
            self.store.save_metadata(self.meta)
        if remove and wt is not None:
            remove_session_worktree(self.real_workspace, wt, session_id=owner_id)

    # -- /plan sandbox lifecycle ---------------------------------------------------------

    def use_sandbox(self, sandbox: PlanSandbox) -> None:
        self.sandbox = sandbox
        self.workspace = sandbox.root
        self.rebuild_checkpoints()

    def enter_plan_sandbox(self, check: str | None) -> PlanSandbox:
        sandbox = PlanSandbox.create(
            self.store.session_dir(self.meta.session_id), self.real_workspace, check
        )
        self.use_sandbox(sandbox)
        return sandbox

    def leave_plan_sandbox(self, *, discard: bool) -> None:
        sandbox = self.sandbox
        self.sandbox = None
        self.workspace = self.real_workspace
        self.rebuild_checkpoints()
        if discard and sandbox is not None:
            sandbox.discard()
