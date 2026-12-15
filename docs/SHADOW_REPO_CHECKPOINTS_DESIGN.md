# Shadow-Repo Checkpoints Under `~/.atlas` — Design Note

**Status:** Approved (2026-12-15)
**Branch:** `feat/shadow-repo-checkpoints`
**Roadmap item:** `ROADMAP.md` line 45 ("Decide where checkpoints live: today they are refs under `refs/atlas/` in your own repository (capped at 20 per session); a shadow repository under `~/.atlas` would keep user repositories clean.")

---

## 1. Why

Today, `WorkspaceCheckpointStore._git_dir()` (`src/atlas/workspace_checkpoints.py`) stores per-turn checkpoint commits (`refs/atlas/sessions/<session_id>/turn-<n>`) and their blob/tree objects **directly inside the user's own `.git/` directory** whenever `workspace/.git` exists, and only uses a bare shadow repository (`<session_dir>/shadow-git`) for non-git folders.

Writing checkpoints into the user's own `.git/` has three downsides:
1. **Repository pollution:** Every Atlas chat session adds up to 20 refs under `refs/atlas/sessions/<id>/turn-*` and loose objects into `.git/objects/` — visible in `git for-each-ref`, `git log --all`, `gitk --all`, and IDE git-graph tools.
2. **Orphaned refs & objects:** Deleting or pruning a session under `~/.atlas/sessions/<id>` leaves its `refs/atlas/sessions/<id>/turn-*` refs and objects inside the user's repository forever.
3. **Inconsistent behavior:** Git repos and non-git folders take two different storage paths even though `GIT_DIR` + `GIT_WORK_TREE` + temp `GIT_INDEX_FILE` works identically against a bare shadow repo for both.

---

## 2. Goals & Non-Goals

**Goals:**
- Keep user git repositories completely clean during normal chat sessions: zero `refs/atlas/sessions/<id>/turn-*` refs and zero checkpoint objects written to `workspace/.git/`.
- Store all new per-turn checkpoints (`WorkspaceCheckpointStore.capture`) in a bare shadow repository under the session directory (`<session_dir>/shadow-git`, `0o700` permissions) for both git and non-git workspaces.
- Preserve backward compatibility so resuming an older session whose `checkpoints.json` still references commits in `workspace/.git/` can still `/rewind <n> --files` and prune those legacy refs cleanly.
- Keep `WorkspaceCheckpointStore` naturally isolated in tests via `session_dir` (never touching `~/.atlas` or the user's real repos).

**Non-Goals:**
- Moving **git worktree** base refs (`refs/atlas/sessions/<id>/base`) out of the user's repo: `git worktree add` requires the worktree and its base ref to live in the owning repository, and `remove_session_worktree` already deletes that ref on cleanup.
- Moving `.atlas/` (plan artifacts/approvals) or `usage/ledger.jsonl` under `~/.atlas` (separate `ROADMAP.md` L47 decision).
- Cross-session deduplication across different sessions (see Approaches below).

---

## 3. Approaches Considered

| Criterion | **Option A: Per-session `<session_dir>/shadow-git` (Recommended)** | Option B: Shared `~/.atlas/checkpoints/<ws-hash>.git` |
| :--- | :--- | :--- |
| User `.git/` touched? | **Never** | Never |
| Parallel Atlas sessions in same repo | **Zero lock contention** (each session owns its bare repo) | Concurrent `update-ref` / `gc` contention on shared repo |
| Disk cleanup when session is deleted | **Automatic** (removing `<session_dir>` removes `shadow-git`) | Requires separate GC/orphan reaper |
| Test isolation (`AGENTS.md`) | **Already isolated** via `SessionStore(root=tmp_path)` | Needs new `ATLAS_CHECKPOINTS_DIR` env var + autouse fixture |
| Implementation complexity | **Tiny** — `<session_dir>/shadow-git` already exists for non-git dirs | New path hashing, locking, and pruning subsystem |
| Disk tradeoff | One compressed initial snapshot per session (turns within a session deduplicate via git SHA) | Deduplicates across sessions |

**Decision: Option A (`<session_dir>/shadow-git`).**
Within a session, git deduplicates unchanged files across every turn automatically; keeping one bare repo per session eliminates locking bugs, orphan leaks, and extra env configuration while reusing the exact mechanism Atlas already ships for non-git workspaces.

---

## 4. Detailed Design

### 4.1 Always capture into `<session_dir>/shadow-git` (`src/atlas/workspace_checkpoints.py`)
1. Add `storage: Literal["shadow", "legacy_repo"] = "shadow"` to `CheckpointRecord` (when loading older `checkpoints.json` files without a `"storage"` key, default to `"legacy_repo"` if the commit isn't present in `shadow-git`, or simply store `"storage": r.storage` on write and treat missing `"storage"` on read as `"legacy_repo"`).
2. Split `_git_dir` into two explicit, narrow helpers (both scrubbing ambient `GIT_*` env overrides so external git hooks cannot hijack `GIT_DIR` / `GIT_OBJECT_DIRECTORY`):
   - `_shadow_git_dir(*, init: bool = False) -> Path | None`: returns `self.session_dir / "shadow-git"`, refusing symlinks/non-directories, verifying both `HEAD` and `objects/` exist, tightening `session_dir` and `shadow-git` to `0o700`, and initializing with `git init --bare` only when `init=True`.
   - `_legacy_repo_git_dir() -> Path | None`: resolves `self.workspace / ".git"` (directory or linked worktree `.git` file) — **read/cleanup only**, never called by `capture()`.
3. **`capture(turn_index, *, label="")`:**
   - Always calls `_shadow_git_dir(init=True)`. Never touches `self.workspace / ".git"`.
   - Uses the latest verified shadow checkpoint (`shadow_existing[-1].commit`, excluding `turn_index` and checked via `_commit_exists`) as `parent_commit`; if none exist (e.g. first new turn after upgrading a resumed legacy session), starts a clean root commit in `shadow-git` (`parent_commit=None`).
   - Saves `CheckpointRecord(..., storage="shadow")` atomically to `checkpoints.json` (`0o600` via temp file + `os.replace`), deletes any replaced legacy ref at the same `turn_index` from `workspace/.git`, and runs `prune_old_refs(keep_last=20)`.
4. **`restore(turn_index)`:**
   - Resolves `git_dir = self._git_dir_for_record(target)`:
     - If `target.storage == "shadow"`: uses `_shadow_git_dir(init=False)`.
     - If `target.storage == "legacy_repo"`: checks `_shadow_git_dir(init=False)` first (via `_commit_exists`, in case an old non-git session used `shadow-git` without the `"storage"` field), then falls back to `_legacy_repo_git_dir()`.
   - Restores files with the existing temp-index `read-tree` + `checkout-index -a -f` logic (never touching `workspace/.git/index`).
5. **`prune_old_refs(keep_last=20)`:**
   - Normalizes `keep = max(0, keep_last)` (handling `keep_last <= 0` safely), resolves each stale record's owning git dir via `_git_dir_for_record(rec)`, verifies ref existence before `update-ref -d` so the returned count is accurate, and atomically updates `checkpoints.json`.
6. **`/history off` (ephemeral sessions):**
   - `AtlasInteractiveSession._capture_checkpoint()` returns early when `not self.store.history_enabled`, so `/history off` writes neither `<session_dir>/shadow-git` nor `checkpoints.json`.

### 4.2 Docs & Test Plan
**Files to modify:**
- `src/atlas/workspace_checkpoints.py` — `CheckpointRecord.storage`, `_clean_git_env`, `_ensure_dir_0700`, `_atomic_write_json_0600`, `_shadow_git_dir`, `_legacy_repo_git_dir`, `_git_dir_for_record`, `capture`/`restore`/`prune_old_refs`
- `src/atlas/tui/app.py` — `_capture_checkpoint()` respects `self.store.history_enabled`
- `docs/SHADOW_REPO_CHECKPOINTS_DESIGN.md` — committed design note
- `ROADMAP.md` (line 45) & `ARCHITECTURE.md` — check off L45 and document shadow-repo checkpoints
- `tests/test_phase3_review_fixes.py` — update `test_checkpoint_refs_are_pruned_per_session` to verify user `.git/` has **zero** `refs/atlas` refs while `<session_dir>/shadow-git` holds the 20 pruned refs
- `tests/test_shadow_repo_checkpoints.py` — TDD tests covering:
  1. Git repository workspace: capturing and restoring checkpoints leaves `git for-each-ref refs/atlas` empty and adds zero objects to `repo/.git/objects`.
  2. `<session_dir>/shadow-git` is created with `0o700` permissions and prunes refs to `keep_last=20`.
  3. Backward compatibility: a legacy `checkpoints.json` (no `"storage"` field) pointing to a commit in `repo/.git` still restores via `restore(turn_index)` and prunes cleanly via `prune_old_refs()`, and capturing a new turn on that resumed session writes cleanly to `shadow-git` without failing on the legacy parent commit.
  4. Legacy non-git `checkpoints.json` (no `"storage"` field, commit in `shadow-git`) still restores cleanly.
  5. Session worktree (`create_session_worktree` + `WorkspaceCheckpointStore` inside the worktree): checkpoints taken inside a worktree also write to `<session_dir>/shadow-git`, keeping the repo's `refs/atlas` limited strictly to the worktree's own `base` ref.
