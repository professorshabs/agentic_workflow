# Design Note: Move Runtime State (`usage/ledger.jsonl` & `.atlas/`) Under `~/.atlas/`

> **Status:** Approved & implemented (`feat/atlas-state-home`, 2026-12-16)
> **Roadmap item:** [ROADMAP.md L47](../ROADMAP.md#L47)

---

## 1. Why

Atlas already keeps sessions (`~/.atlas/sessions/<id>/`), shadow-repo checkpoints (`shadow-git/`), worktrees (`worktree/`), and folder trust (`~/.atlas/trusted-folders.json`) under `~/.atlas/`. Five remaining runtime files were still written directly into user working folders:

| Runtime artifact | Previous path inside working folder | New path under `ATLAS_HOME` (`~/.atlas`) |
|---|---|---|
| Token ledger | `<workspace>/usage/ledger.jsonl` | `~/.atlas/usage/ledger.jsonl` (`ATLAS_LEDGER_FILE` overrides) |
| Artifacts & plan approvals | `<workspace>/.atlas/artifacts/` | `~/.atlas/projects/<slug>-<sha256_12>/artifacts/` |
| `/learn` lessons | `<workspace>/.atlas/lessons.json` | `~/.atlas/projects/<slug>-<sha256_12>/lessons.json` |
| Default `/export` (no path arg) | `<workspace>/.atlas/exports/<sid>.md` | `~/.atlas/projects/<slug>-<sha256_12>/exports/<sid>.md` |
| `/copy` backup | `<workspace>/.atlas/last-copy.txt` | `~/.atlas/projects/<slug>-<sha256_12>/last-copy.txt` |

Writing those inside user repos dirtied `git status` and risked leaking personal usage records into git commits. In addition, `ergonomics.py`, `plan_workflow.py`, and `slash_handlers.py` previously anchored against `sess.workspace` rather than `sess.real_workspace`, which caused worktree and sandbox sessions to write state into disposable folders.

---

## 2. Goals & Non-Goals

### Goals
1. **Zero unsolicited Atlas files in working folders:** Running Atlas, `/plan`, `/grill-me`, `/artifact`, `/learn`, `/copy`, default `/export`, or `/generate-skill` creates nothing under `<workspace>/.atlas/` or `<workspace>/usage/`. Only user-requested files (`PLAN.md`, edited source files, or `/export <explicit-path>`) land in the workspace.
2. **One canonical stdlib-only path module (`src/atlas/state_paths.py`):** Preserves fast `atlas --help` startup and owns `atlas_home()`, `project_state_key()`, `project_state_dir()`, `default_ledger_path()`, `project_artifacts_dir()`, `project_lessons_path()`, `project_exports_dir()`, and `project_copy_backup_path()`.
3. **Anchor to `real_workspace`:** Worktree and sandbox sessions always attach project state and ledger `workspace` tags to the real repository path.
4. **Backward-compatible read fallbacks:** Existing `<workspace>/.atlas/lessons.json`, `<workspace>/.atlas/artifacts/`, and `<workspace>/usage/ledger.jsonl` remain readable read-only without deleting or mutating files in user repositories.
5. **Symlink & permission hardening + test isolation:** `project_state_dir(..., create=True)` creates `0o700` directories, refuses symlinks at `<atlas_home>`, `<atlas_home>/projects`, or `<key>`, and lazily records `project.json` (`0o600`). `tests/conftest.py` isolates `ATLAS_HOME` per test.

### Non-Goals
- Do not move `PLAN.md` or explicit `/export <path>` / `/copy <n> <path>` targets.
- Do not auto-delete legacy `<workspace>/.atlas/` or `<workspace>/usage/ledger.jsonl` directories from user repos.

---

## 3. Decision

- **Ledger scope (Approach A):** Single user-level `~/.atlas/usage/ledger.jsonl` (overridable via `ATLAS_LEDGER_FILE` or `--ledger <path>`), with an additive `workspace` field on each `ledger_entry()` and `atlas tokens --all --project <dir>` (`filter_ledger_by_workspace`) to slice spend per repository. When `--ledger` is omitted and `~/.atlas/usage/ledger.jsonl` is empty/absent, `atlas tokens --all` falls back read-only to `./usage/ledger.jsonl` if present.
- **Per-project state key:** `<slug>-<sha256_12>` where `<slug>` is the sanitized basename of `workspace.resolve()` (up to 32 chars) and `<sha256_12>` is the first 12 hex digits of `SHA-256(str(workspace.resolve()))`, avoiding collisions between same-named folders while staying human-readable.
