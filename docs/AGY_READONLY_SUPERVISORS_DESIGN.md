# True Read-Only `agy` Supervisors — Design Note

**Status:** Approved (2026-12-15)
**Branch:** `fix/agy-readonly-supervisors`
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
   - Add `agy_sensitive_read_deny_rules(workspace: Path | None, *, max_rules: int = 200) -> list[str]` using pruned `os.walk` + `is_sensitive_relative_path` (plus symlink target check) to emit exact `read_file(<abs_path>)` deny rules.
   - Add `agy_readonly_settings(*, workspace: Path | None = None) -> dict[str, Any]` (`toolPermission: request-review`, `allowNonWorkspaceAccess: False`, `disableSlashCommands: True`, `permissions.allow: ["read_file(<workspace>)"]` so headless `agy` reads normal workspace files without `strict` auto-denying `ReadFile`, and `permissions.deny` covering `command(*)`, `write_file(*)`, URLs, `mcp(*)`, and concrete workspace sensitive paths — which win via `Deny > Ask > Allow`).
   - Add one-shot read-only continuation recovery in `AntigravityCLIAdapter.run_structured` when headless `agy -p` returns `response: ""` alongside `denied_actions` and a `conversation_id`, summing token usage across both turns and surfacing denied actions in any remaining empty-output error.
   - Extend `agy_permission_settings(..., read_only: bool = False, workspace: Path | None = None)` and `SessionPolicy.agy_settings()` to deny `write_file(*)` (and disable `command(*)` auto-run) in `read-only` mode, and append concrete sensitive-path denies when `workspace` is provided.
2. **Drop `--mode plan` whenever `--disable-slash-commands` is active:**
   - `HarnessDispatcher.run_structured` passes `mode=None` (with `allow_changes=False`) to `agy`.
   - `AntigravityCLIAdapter.run_structured` omits `--mode plan` (always using `--disable-slash-commands`) and applies `agy_readonly_settings(workspace=cwd)` whenever `cwd is not None and not allow_changes` (while `tools == []` keeps `_NO_TOOLS_SETTINGS`, and bare `cwd=None` calls preserve the zero-`--help`-probe default argv contract tested in `tests/test_antigravity_cli_upgrades.py`).
   - `HarnessChatDriver` adds concrete sensitive-read deny rules to `agy --settings` whenever `agy` runs directly in a trusted folder (`in_folder=True`), and keeps `--mode plan` for read-only chat turns (where `--disable-slash-commands` is not set) alongside `write_file(*)` deny rules.
3. **Defense-in-depth & live probe:**
   - Keep `provider_needs_readonly_hash_guard` before/after workspace SHA-256 checks in `supervisors.py`.
   - Add an opt-in live `agy` contract test (`ATLAS_LIVE_HARNESS_TESTS=1`) verifying zero `--mode plan` warning, normal file read works, file write is blocked, and `.env` read is blocked.
