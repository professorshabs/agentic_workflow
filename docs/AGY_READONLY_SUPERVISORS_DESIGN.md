# True Read-Only `agy` Supervisors — Design Note

**Status:** Approved (2026-12-15)
**Branches:** `fix/agy-readonly-supervisors` (initial), `fix/agy-readonly-scanner-hardening` (scanner hardening), `fix/agy-scanner-regressions` (medium-repo, cache, key-priority & vendor-scope fixes), `fix/agy-overflow-parent-collapse` (common-parent collapse for >200 priority-0 secrets)
**Roadmap item:** `ROADMAP.md` line 35 (`docs/HARNESS_FULL_POWER_PLAN.md` §6.3)

---

## 1. Why

Previously, every read-only `agy` supervisor call (`consult_supervisors_parallel`, `review_plan_parallel`, `verify_plan_revision`, read-only `/supervise`) passed **both** `--mode plan` (`HarnessDispatcher.run_structured`) **and** `--disable-slash-commands` (`AntigravityCLIAdapter.run_structured`).

Per official Antigravity CLI docs (`antigravity.google`) and installed `agy 1.5.15`:
- `--mode plan` works by prepending a `/plan` prefix to the prompt, which `--disable-slash-commands` cancels — emitting `warning: --mode plan has no effect while --disable-slash-commands is set` on stderr on every read-only supervisor call.
- `agy --settings <file>` enforces `permissions.deny` (`Deny > Ask > Allow`), where universal `*` works (`command(*)`, `write_file(*)`, `read_url(*)`, `execute_url(*)`, `download_url(*)`, `mcp(*)`) and concrete file/directory paths work recursively (`read_file(/abs/path/to/.env)`, `read_file(/abs/path/to/secrets)`), whereas shell globs (`**/.env`, `*.pem`) are not supported.

Three concrete gaps existed:
1. `--mode plan` was still passed alongside `--disable-slash-commands`.
2. Sensitive files/dirs in `cwd` (`.env`, `*.pem`, `secrets/`, etc.) were not denied in read-only `agy` supervisors or trusted-folder `agy` chat turns.
3. `SessionPolicy.agy_settings()` did not deny `write_file(*)` when `permission_mode == "read-only"`.

---

## 2. Decisions

1. **Single-source `agy` settings in `src/atlas/engine/policy.py`:**
   - Add `agy_sensitive_read_deny_rules(workspace: Path | None, *, max_rules: int = 200, deny_vendor_dirs: bool = False, on_warning: Callable[[str], None] | None = None) -> list[str]` using a streaming breadth-first scan + `is_sensitive_relative_path`:
     - Emits exact `read_file(<abs_path>)` deny rules for sensitive files and directories.
     - Always skips bytecode/linter caches (`__pycache__`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, case-insensitively) without emitting deny rules so they can never crowd out real secrets or private keys.
     - Handles real vendor/internal directories (`.git`, `.venv`, `venv`, `node_modules`, `.tox`, `.nox`, case-insensitively) without walking them: read-only supervisors (`agy_readonly_settings`, `deny_vendor_dirs=True`) deny them with one directory rule each at priority 1 (including vendor-named symlinks unless their target is higher-priority), whereas trusted-folder `agy` chat (`agy_permission_settings`, `deny_vendor_dirs=False`) skips walking real vendor dirs and symlinks pointing into them without blocking reads so `agy` can still inspect dependency source code while debugging (symlinks named after vendor dirs pointing to non-vendor workspace dirs are still inspected).
     - Scans `build/`, `dist/`, `target/`, and `.next/` (case-insensitively) via streaming `os.scandir` under a per-subtree cap (250 entries) so small build outputs stay readable while `build/.env` / `dist/secrets.json` are denied, collapsing oversized build trees fail-closed to one directory deny rule.
     - Bounds any single non-root directory at 4,000 entries (fail-closed collapse) with **no** global entry cap, so medium/large repositories (25,000+ files) scan completely without leaving deeper `.env` files readable.
     - Uses `Path.resolve(strict=True)` so symlink loops (`OSError(ELOOP)`) and broken symlinks fail closed across Python 3.11–3.14+; blocks escaping directory symlinks (e.g. `link -> /`, `link -> /usr`), symmetric ancestor/cycle-closing directories, excess in-workspace symlink DAG expansions, and symlinks into sensitive targets with a single `read_file(<path>)` rule instead of traversing them; checks escaping file symlinks against protected system paths and sensitive patterns.
     - Collapses dense sensitive-file subdirectories into one directory rule, keeps `.env*`, credentials, and private-key formats (`.pem`, `.p12`, `.pfx`, `.jks`, `.keystore`, `.key`) at top priority (`0`) strictly ahead of vendor dirs (`1`) and public cert extensions (`.crt`, `.cer`, `.der`, priority `2`), folds any >`max_rules` priority-0 overflow deepest-first into its tightest common parent folders stopping as soon as `<= max_rules` (failing closed to `root` if >`max_rules` disjoint top-level secrets exist so no priority-0 secret is ever dropped), and reports any collapse or lower-priority truncation via `on_warning` (routed cleanly as TUI notices for both chat turns and read-only supervisors via `agy_sensitive_scan_cache`, which also reuses one filesystem scan across parallel `agy` supervisors).
   - Add `agy_readonly_settings(*, workspace: Path | None = None, on_warning: Callable[[str], None] | None = None) -> dict[str, Any]` (`toolPermission: request-review`, because `strict` auto-denies `ReadFile` in headless `agy 1.5.15`; `allowNonWorkspaceAccess: False`; `disableSlashCommands: True`; `permissions.allow: ["read_file(<resolved_workspace>)"]`; and `permissions.deny` covering `command(*)`, `write_file(*)`, URLs, `mcp(*)`, and concrete workspace sensitive paths — which win via `Deny > Ask > Allow`).
   - Resolve `run_cwd` in `AntigravityCLIAdapter.run_structured` so the working directory `agy` sees matches the resolved paths in `permissions.allow` / `permissions.deny`.
   - Add one-shot read-only continuation recovery in `AntigravityCLIAdapter.run_structured` when headless `agy -p` returns `response: ""` alongside `denied_actions` and a `conversation_id`, issuing one follow-up call on the same conversation (which uses an extra turn and tokens, merged without double-counting cumulative usage) and surfacing denied actions in any remaining empty-output error.
   - Extend `agy_permission_settings(..., read_only: bool = False, workspace: Path | None = None, on_warning: Callable[[str], None] | None = None)` and `SessionPolicy.agy_settings(..., on_warning=...)` so `read-only` mode denies `write_file(*)`, disables `command(*)` auto-run, and drops session-approved commands (leaving only `AGY_READ_ONLY_COMMANDS`), while appending concrete sensitive-path denies whenever `workspace` is provided.
2. **Drop `--mode plan` whenever `--disable-slash-commands` is active:**
   - `HarnessDispatcher.run_structured` passes `mode=None` (with `allow_changes=False`) to `agy`.
   - `AntigravityCLIAdapter.run_structured` omits `--mode plan` (always using `--disable-slash-commands`) and applies `agy_readonly_settings(workspace=cwd)` whenever `cwd is not None and not allow_changes` (while `tools == []` keeps `_NO_TOOLS_SETTINGS`, and bare `cwd=None` calls preserve the zero-`--help`-probe default argv contract tested in `tests/test_antigravity_cli_upgrades.py`).
   - `HarnessChatDriver` adds concrete sensitive-read deny rules to `agy --settings` whenever `agy` runs directly in a trusted folder (`in_folder=True`, covering both the workspace and `/add-dir` folders), and keeps `--mode plan` for read-only chat turns (where `--disable-slash-commands` is not set) alongside `write_file(*)` deny rules.
3. **Defense-in-depth & live probe:**
   - Keep `provider_needs_readonly_hash_guard` before/after workspace SHA-256 checks in `supervisors.py`.
   - Add an opt-in live `agy` contract test (`ATLAS_LIVE_HARNESS_TESTS=1`) verifying zero `--mode plan` warning, normal file read works, file write is blocked, and `.env` read is blocked.
4. **`max_rules` limit note:**
   - `agy_sensitive_read_deny_rules` originally kept `max_rules=200` as a conservative default to avoid undocumented `agy --settings` limits. On 2026-12-31, a live `agy 1.5.15` probe confirmed both `1,000` (`26.5s`, `leaked=False`) and `2,000` (`24.8s`, `leaked=False`) deny rules are enforced with `.env` as the final rule, so the default is now `DEFAULT_AGY_MAX_RULES = 1000`.
   - `_collapse_high_priority_overflow` sweeps bottom-up one depth at a time in bulk (recounting once per depth rather than once per collapsed directory) so extreme repos (e.g., 2,000 subdirs × 2 `.env` files) collapse well under 1 second instead of ~176 seconds.
