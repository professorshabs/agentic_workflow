# Worktree Session Resume on `atlas -c` / `--resume` — Design Note

**Status:** Approved (2026-12-15)
**Branch:** `feat/worktree-session-resume`
**Roadmap item:** `ROADMAP.md` line 46 ("Resume a worktree session after a restart (today `atlas -c` reattaches a plan sandbox but not a worktree).")

---

## 1. Why

Today, an isolated session worktree (`atlas --worktree` or `/worktree on`) lives at `<session_dir>/worktree` with base snapshot ref `refs/atlas/sessions/<session_id>/base`. When a session exits with unapplied changes — or crashes / loses power — Atlas preserves the worktree on disk (`_cleanup_worktree_on_exit`).

However, when the user restarts with `atlas -c` or `atlas --resume <id>`:
1. Without `--worktree`, `AtlasInteractiveSession.__init__` ignores the preserved `<session_dir>/worktree` completely (unlike `PlanSandbox.load(...)`, which reattaches waiting sandboxes) and silently drops back into the real workspace.
2. With `--worktree`, `enable_worktree()` tries to run `git worktree add` against the already-existing `<session_dir>/worktree` directory and fails (`Worktree skipped (git worktree add failed...)`).
3. `self._worktree_base_commit` exists only in memory, so resuming after `/worktree apply` (which advances the base ref) or after a crash has no persisted base pointer or validation helper.

---

## 2. Goals & Non-Goals

**Goals:**
- Automatically reattach a valid preserved `<session_dir>/worktree` on `atlas -c` / `atlas --resume <id>` (both interactive `run_tui` and headless `run_headless_prompt`, with or without `--worktree`) when it belongs to the current repository.
- Preserve exact diff/apply continuity across restarts, including after prior `/worktree apply` base advances and after crashes or legacy sessions (created before metadata fields existed).
- Keep the reattached worktree excluded from `prune_old_worktrees`, trusted by `_harness_works_in_folder()`, visible in the toolbar (`worktree` badge), and backed by worktree-scoped `WorkspaceCheckpointStore`.
- Fail safely (never attach another repo's worktree, never silently delete unrecognized directories, and clearly warn on repo mismatch or missing/corrupt worktree).

**Non-Goals:**
- Changing where checkpoints live (`refs/atlas/` vs shadow repo under `~/.atlas` — separate `ROADMAP.md` L45 item).
- Supporting worktrees started from a non-root subdirectory of a git repo (out of scope for this change; existing `create_session_worktree` requires repo root).
- Re-creating a worktree after the user explicitly exited clean or ran `/worktree off`.
- In-session `/resume` switching (today worktree reattachment runs on CLI start-up via `atlas -c` / `atlas --resume`; in-session `/resume` reattachment is a separate follow-up).

---

## 3. Approach & Decisions

### 3.1 Validation & reattachment helper in `src/atlas/workspace_checkpoints.py`
Add a structured helper `load_session_worktree(...)`:

```python
@dataclass(frozen=True)
class WorktreeLoadResult:
    status: Literal["missing", "attached", "wrong_repo", "broken"]
    worktree_dir: Path | None = None
    base_commit: str | None = None
    owner_repo: Path | None = None
    reason: str = ""
```

`load_session_worktree(workspace: Path, worktree_dir: Path, *, session_id: str, expected_base_commit: str | None = None) -> WorktreeLoadResult`:
1. If `not worktree_dir.exists()`: return `status="missing"`.
2. Verify `worktree_dir.is_dir()`, `(worktree_dir / ".git").exists()`, `shutil.which("git") is not None`, and `_rev_parse(worktree_dir, "HEAD")` succeeds; otherwise return `status="broken"`.
3. Resolve `owner = _worktree_owner_repo(worktree_dir)`. If `owner is None`, return `status="broken"`. If `owner.resolve() != workspace.resolve()`, return `status="wrong_repo", owner_repo=owner`.
4. Resolve `base_commit` in strict precedence order (verifying each candidate via `_rev_parse(worktree_dir, ...)` so an unreachable/garbage SHA is never used):
   1. `refs/atlas/sessions/<session_id>/base` (authoritative ref updated by `create_session_worktree` and `advance_session_worktree_base`)
   2. `expected_base_commit` (persisted `SessionMetadata.worktree_base_commit`, if valid in git)
   3. `"HEAD"` of `worktree_dir`
   If none resolve, return `status="broken"`.
5. Return `status="attached", worktree_dir=worktree_dir.resolve(), base_commit=base_commit, owner_repo=owner`.

### 3.2 Persisted state in `src/atlas/tui/session.py`
Add four optional fields to `SessionMetadata` (backward-compatible defaults so old `session.json` files load untouched):
- `worktree_active: bool = False`
- `worktree_base_commit: str | None = None`
- `worktree_owner_session_id: str | None = None` (set when `/clear` carries an active worktree over to a new session so `apply_worktree()`, `disable_worktree()`, and `atlas -c` all target the owning `<owner_id>/worktree` directory and `refs/atlas/sessions/<owner_id>/base` ref)
- `worktree_transferred_to: str | None = None` (recorded on the pre-`/clear` session so explicitly resuming `<old_id>` refuses to reattach or delete the worktree now owned by the newer session; cleared automatically once that worktree is removed)

Update & save (`self.store.save_metadata(self.meta)`) on every lifecycle transition in `AtlasInteractiveSession`:
- `enable_worktree()` / `_attach_worktree(...)` → `worktree_active = True`, `worktree_base_commit = base_commit`, `worktree_owner_session_id = effective_owner`
- `/clear` → creates the new session anchored to `self._real_workspace` (not the worktree path), transfers worktree ownership (`worktree_owner_session_id`) to the new session, and clears `worktree_active` on the previous session
- `apply_worktree()` (when `advance_session_worktree_base` returns `new_base`) → updates `refs/atlas/sessions/<owner_id>/base` and `worktree_base_commit = new_base`
- `disable_worktree()` → `worktree_active = False`, `worktree_base_commit = None`, `worktree_owner_session_id = None`

When `load_session_worktree(...)` cannot resolve either the base ref or `expected_base_commit` and falls back to worktree `HEAD`, it sets `used_head_fallback=True` so startup renders a yellow warning notice explaining that commits made inside the worktree won't appear in `/worktree diff`.

### 3.3 Startup & reattach flow in `src/atlas/tui/app.py`
Extract `_attach_worktree(wt_path: Path, base_commit: str)` to share state wiring (`_worktree_dir`, `_worktree_base_commit`, `workspace`, `checkpoints`, metadata persistence) between `enable_worktree()` and resume reattachment.

In `AtlasInteractiveSession.__init__` (right before `PlanSandbox.load(...)` and `prune_old_worktrees(...)`):
1. Probe `wt_target = self.store.session_dir(self.meta.session_id) / "worktree"` via `load_session_worktree(self._real_workspace, wt_target, session_id=self.meta.session_id, expected_base_commit=self.meta.worktree_base_commit)`.
2. Handle the 4 outcomes:
   - **`attached`**: call `self._attach_worktree(res.worktree_dir, res.base_commit)`. Render a yellow/cyan notice matching `/sandbox` resume:
     `"Reattached session worktree (<path>, <with uncommitted changes|clean>). `/worktree diff` shows changes, `/worktree apply` applies them, `/worktree off` discards it."`
     (Works identically whether the user passed `--worktree` or not, and works for legacy preserved worktrees where `meta.worktree_active` was never saved.)
   - **`missing`**:
     - If `self.meta.worktree_active` was `True` (deleted externally) and `not use_worktree`: clear `worktree_active`/`worktree_base_commit` in metadata and render a yellow notice that the previous worktree is no longer on disk.
     - If `use_worktree` is `True`: call `self.enable_worktree()` as before.
   - **`wrong_repo`**: do **not** touch the worktree on disk; stay in `_real_workspace` and render a yellow notice that this session's worktree belongs to `<owner_repo>`.
   - **`broken`**: do **not** delete unknown files on disk; clear stale `meta.worktree_active` if set, stay in `_real_workspace`, and render a yellow notice explaining the preserved worktree is unreadable (`res.reason`).
3. Also update `enable_worktree()` so if `/worktree on` is run when a valid `<session_dir>/worktree` already exists for `_real_workspace`, it reattaches instead of failing with `git worktree add failed`.
4. Update `_cleanup_worktree_on_exit()` notice to remind the user they can resume it with `atlas -c` or `atlas --resume <session_id>`.

### 3.4 Precedence & Invariants
- **Worktree vs PlanSandbox:** Worktree reattachment runs first; `PlanSandbox.load(...)` keeps its existing `if self._worktree_dir is None:` guard.
- **Pruning protection:** `prune_old_worktrees(..., exclude=[self._worktree_dir] if self._worktree_dir else [])` runs *after* reattachment, so a resumed worktree (even if clean after a crash) is never pruned during startup.
- **Clean exit / `/worktree off`:** Removes `<session_dir>/worktree` and clears `worktree_active=False`, so subsequent `atlas -c` stays in `_real_workspace`.

---

## 4. Planned Files & Tests

**Files to modify:**
- `src/atlas/workspace_checkpoints.py` — `WorktreeLoadResult`, `load_session_worktree` (exported in `__all__`)
- `src/atlas/tui/session.py` — `worktree_active`, `worktree_base_commit` on `SessionMetadata`
- `src/atlas/tui/app.py` — `_attach_worktree`, resume reattach in `__init__`, idempotent `enable_worktree`, metadata persistence in `apply_worktree`/`disable_worktree`, clearer exit notice
- `ROADMAP.md`, `ARCHITECTURE.md` — check off line 46 and document worktree resume
- `docs/WORKTREE_RESUME_DESIGN.md` — committed design note

**Tests (`tests/test_worktree_resume.py`, TDD):**
1. Preserved dirty worktree reattaches automatically on resumed session (`atlas -c` / `--resume` without `--worktree`), preserving exact `worktree_diff()`, `apply_worktree()`, and worktree-scoped checkpoints.
2. Preserved worktree after `/worktree apply` (base advanced) + further edits resumes with the advanced base commit (so previously applied changes are NOT re-diffed).
3. Resuming with `use_worktree=True` (`atlas -c --worktree`) reattaches the existing worktree instead of failing `git worktree add`.
4. Legacy session (preserved worktree on disk, `meta.worktree_active=False` from older Atlas) still reattaches cleanly.
5. Clean exit or `/worktree off` removes the worktree and clears metadata; subsequent resume stays in `_real_workspace`.
6. Crash recovery: worktree left clean on disk (without `_cleanup_worktree_on_exit`) reattaches on resume and is NOT deleted by `prune_old_worktrees`.
7. Repo mismatch (`wrong_repo`): resuming a session from a different git repo does NOT attach or delete the worktree and shows a warning notice.
8. Missing or corrupted worktree when `meta.worktree_active=True`: clears stale metadata, stays in `_real_workspace`, and shows a warning notice.
9. Headless `run_headless_prompt(..., continue_last=True)` reattaches the preserved worktree and preserves unapplied changes on exit.
