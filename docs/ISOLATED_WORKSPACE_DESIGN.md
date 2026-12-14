# Isolated Workspace Module Design (`src/atlas/isolated_workspace.py`)

Status: approved (Phase 2 of 2026-12-14 architecture deepening plan).

## Why
Four active chat workflows copy a project (and optional `/add-dir` folders), snapshot base hashes, compute diffs, check for concurrent edits, apply files atomically, and relocate generated directories (`node_modules/`, `dist/`, `build/`):
1. `HarnessChatDriver.run_turn` (`src/atlas/tui/drivers.py`) — inline tuple list + 6 closures + manual cleanup.
2. `PlanSandbox` (`src/atlas/tui/plan_sandbox.py`) — imports private `_copy_workspace_tree` / `_is_sensitive_snapshot_path`, re-implements 3-way conflict diffing with a 60k cap.
3. `run_scratch_handoff` (`src/atlas/tui/handoff.py`) — bypasses `FolderCopies`, skips `move_generated_dirs`.
4. `/supervise` full-access (`src/atlas/tui/supervisors.py`) — uses `FolderCopies` with 2-way conflict checks.

Splitting one lifecycle across four shallow modules caused drift in diff caps, conflict semantics, and generated-directory handling, and leaked private helpers across seams.

## Goals
- Single deep `IsolatedWorkspace` module (`local-substitutable`: tested against real temp directories, zero mocks).
- Unified path-isolation validation, `clone_file_fast` tree copy, optional `link_env_dirs`, sensitive-path and `.atlas/` prefix filtering, 3-way per-file conflict detection, pre-apply TOCTOU conflict re-checks, atomic apply, `move_generated_dirs`, and idempotent cleanup.
- Route all four callers through `IsolatedWorkspace`, deleting ~200 lines of inline closures from `HarnessChatDriver.run_turn`.

## Non-goals
- Changing `/plan` check execution (`run_check` stays in `plan_sandbox.py`).
- Changing harness CLI flags or permission policies (Phases 3 and 5).
- Breaking existing public `handoff.py` test imports (`copy_folders`, `apply_workspace_changes`, `FolderCopies` alias).

## Decision
Introduce `src/atlas/isolated_workspace.py` exporting `IsolatedWorkspace`, `FolderChange`, and the core workspace-change helpers. Migrate `plan_sandbox.py`, `drivers.py`, `handoff.py`, and `supervisors.py` onto it, and test the full lifecycle through `IsolatedWorkspace`'s interface in `tests/test_isolated_workspace.py`.
