# Isolated Workspace Module Design (`src/atlas/isolated_workspace.py`)

Status: implemented as a behaviour-preserving consolidation on `fix/code-review-remediation` (follow-up deepening—one conflict rule inside `apply()` and removing `.venv`/`node_modules` symlinks—remains open in `ROADMAP.md` and needs a separate owner-approved design note).

## Why
Four active chat workflows copy a project (and optional `/add-dir` folders), snapshot base hashes, compute diffs, check for concurrent edits, apply files atomically, and relocate generated directories (`node_modules/`, `dist/`, `build/`):
1. `HarnessChatDriver.run_turn` (`src/atlas/tui/drivers.py`) — inline tuple list + 6 closures + manual cleanup.
2. `PlanSandbox` (`src/atlas/tui/plan_sandbox.py`) — imports private `_copy_workspace_tree` / `_is_sensitive_snapshot_path`, re-implements 3-way conflict diffing with a 60k cap.
3. `run_scratch_handoff` (`src/atlas/tui/handoff.py`) — bypasses `FolderCopies`, skips `move_generated_dirs`.
4. `/supervise` full-access (`src/atlas/tui/supervisors.py`) — uses `FolderCopies` with 2-way conflict checks.

Splitting one lifecycle across four shallow modules caused drift in diff caps, conflict semantics, and generated-directory handling, and leaked private helpers across seams.

## Goals
- Consolidate the shared copy, diff, atomic apply, generated-directory move, and cleanup mechanics into `src/atlas/isolated_workspace.py` (`IsolatedWorkspace`, `FolderChange`) without changing caller behaviour.
- Route `plan_sandbox.py`, `drivers.py`, `handoff.py`, and `supervisors.py` through `IsolatedWorkspace`, removing inline copy/cleanup duplication and private-helper imports across seams.

## Non-goals (deferred to follow-up deepening)
- Unifying the three existing per-caller conflict modes (`stale_folders()`, 2-way `conflicts()`, 3-way `against_base=True` diffing) into one rule enforced inside `apply()`.
- Moving post-approval TOCTOU conflict re-checks out of callers into `apply()`.
- Stopping `link_env_dirs` from symlinking `.venv` / `node_modules` into per-turn harness copies.
- Changing `/plan` check execution (`run_check` stays in `plan_sandbox.py`) or breaking existing `handoff.py` test imports (`copy_folders`, `apply_workspace_changes`, `FolderCopies` alias).

## Decision
Introduce `src/atlas/isolated_workspace.py` exporting `IsolatedWorkspace`, `FolderChange`, and the core workspace-change helpers. Migrate `plan_sandbox.py`, `drivers.py`, `handoff.py`, and `supervisors.py` onto it, and test the full lifecycle through `IsolatedWorkspace`'s interface in `tests/test_isolated_workspace.py`.
