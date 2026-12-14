# Isolated Workspace Module Design (`src/atlas/isolated_workspace.py`)

**Status:** Approved by owner (2026-12-14) — Approach A (omit `.venv`/`venv`/`node_modules` from copies) + Approach 1 (refuse conflicting files in `HarnessChatDriver`/`handoff`/`supervise`; keep overwrite confirmation in `PlanSandbox`; enforce fail-closed TOCTOU guard inside `apply()` for all callers).

## Why

Four active chat workflows copy a project (and optional `/add-dir` folders), diff edits against a base snapshot, detect concurrent user edits, apply files atomically, and relocate generated directories (`node_modules/`, `dist/`, `build/`):
1. `HarnessChatDriver.run_turn` (`src/atlas/tui/drivers.py`)
2. `PlanSandbox` (`src/atlas/tui/plan_sandbox.py` + `app.py:apply_plan_sandbox`)
3. `run_scratch_handoff` (`src/atlas/tui/handoff.py`)
4. `/supervise` full-access (`src/atlas/tui/supervisors.py`)

Consolidating them into `isolated_workspace.py` removed code duplication, but three structural weaknesses remained:
- **Three conflict rules:** `HarnessChatDriver` and `run_scratch_handoff` used whole-folder `stale_folders()` (dropping the entire diff when any unrelated file changed), `/supervise` used per-file `conflicts()`, and `PlanSandbox` used 3-way `against_base=True` with manual post-approval re-checks.
- **TOCTOU checks lived in callers, not in `apply()`:** `apply()` blindly wrote files without verifying that the real folder still matched the snapshot shown at approval time.
- **Env-dir symlinking broke isolation:** `link_env_dirs=True` symlinked `<copy>/.venv` and `<copy>/node_modules` back into `<real>`, so installs inside a copy mutated the user's real environment and symlinked `.venv` `.pth` files/shebangs imported unmodified code from `<real>`.

## Goals

1. **One per-file 3-way conflict rule everywhere:** `changes()` always diffs `copy` against `base` (dropping `against_base=False` and whole-folder `stale_folders()`):
   - `real == base`: clean, safe to write.
   - `real == copy`: already matches the agent's version — no-op (not a conflict).
   - `real != base and real != copy`: conflict on that file.
   - Disjoint edits by the user in `real` never discard the agent's non-conflicting work.
2. **Fail-closed TOCTOU guard inside `apply()`:**
   - `apply(changes, *, overwrite_conflicts: bool = False, move_generated: bool = True) -> ApplyResult` re-hashes every target file in `real` and `copy` right before writing any file.
   - If any target file's `real` (or `copy`) hash changed after `changes()` was computed (`stale_files`), `apply()` writes **nothing** and returns `ApplyResult(applied=False, stale_files=[...])` — even when `overwrite_conflicts=True`.
   - If conflicts exist and `overwrite_conflicts=False`, `apply()` writes **nothing** and returns `ApplyResult(applied=False, conflicts=[...])`.
   - Callers remove all duplicated `stale_folders()`, `conflicts()`, and manual pre-apply `fresh = sandbox.changes()` checks and act on `ApplyResult`.
3. **Clean copies with zero env-dir symlinks (Approach A):**
   - Omit `.venv`, `venv`, and `node_modules` from isolated copies entirely (never symlink them back to `<real>`). Newly created `node_modules/`, `dist/`, and `build/` inside a copy still relocate via `move_generated_dirs`; newly created `.venv` is reported.

## Non-goals (future PRs)

- Moving per-turn checkpoints out of `refs/atlas/` into a shadow git repository under `~/.atlas`.
- Replacing hash snapshots with a persistent scratch git index or 3-way `git merge-file` auto-merge.
- Wrapping harness processes in nested Seatbelt `sandbox-exec`.
- Touching unrelated modules (`SessionPolicy`, `PlanWorkflow`, etc.).

## Decision & Tasks

1. Deepen `src/atlas/isolated_workspace.py`: add `ApplyResult`, unify `changes()` on 3-way `base` diffing, drop `stale_folders()` and `link_env_dirs` symlinking, enforce conflict + TOCTOU pre-flight inside `apply()`.
2. Migrate `plan_sandbox.py` + `app.py`, `drivers.py`, `handoff.py`, and `supervisors.py` onto `ApplyResult`, updating caller tests for per-file conflict semantics and zero env symlinks.
3. Update `ARCHITECTURE.md` and `ROADMAP.md`, verify `ruff` + `mypy` + full `pytest --cov=atlas --cov-fail-under=84`, and complete a fresh diff review before merging.
