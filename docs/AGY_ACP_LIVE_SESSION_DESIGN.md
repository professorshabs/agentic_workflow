# Long-Lived `agy acp` Live Session & Usage Limits — Design Note

**Status:** Built 2026-12-30 on `feat/agy-acp-live-session`
**Roadmap item:** [ROADMAP.md](../ROADMAP.md) "The rest of the full-power plan" (long-lived `agy acp` chat driver + usage limits) · [HARNESS_FULL_POWER_PLAN.md §3a, §4, §6.3, §6.7 Phase 5](HARNESS_FULL_POWER_PLAN.md)
**Code:** `src/atlas/harnesses/acp_live.py`, `src/atlas/harnesses/acp_contracts.py`, `src/atlas/harnesses/acp.py`, `src/atlas/engine/policy.py`, `src/atlas/tui/usage.py`, `src/atlas/tui/drivers.py`, `src/atlas/tui/app.py`, `src/atlas/tui/ui_helpers.py`, `src/atlas/config_loader.py`, `src/atlas/harnesses/__init__.py`, `src/atlas/cli.py`
**Tests:** `tests/test_acp_live_session.py` (offline fakes), `tests/test_session_policy.py`, `tests/conftest.py` (`_no_real_acp_live_process`); opt-in `ATLAS_ACP_CONTRACT=1 pytest tests/test_acp_adapter.py -k test_live_acp_agy_multi_turn_session`

> **Observed local CLI (2026-12-30, zero tokens):** `agy 1.5.15` meets the ACP floor and supports `--sandbox`, repeatable `--add-dir`, `--process-per-session`, and `--stdio`. It does **not** yet expose `agy usage`, so `fetch_agy_usage()` stays tolerant of it being absent.

---

## 1. Why

Previously `HarnessChatDriver` spawned a fresh `ACPAdapter` process per turn in copy mode, never reusing one warm ACP process across turns, never working directly in a trusted folder, lacking activity-based timeouts excluding open approval-card wait, lacking mid-turn steering and ACP token-usage extraction, and passing ACP tool kinds to `make_harness_approver` which only knew Claude Code tool names.

## 2. Design as built

- **`src/atlas/harnesses/acp_contracts.py`**:
  - `parse_semver()` and `ACPCapabilities` fields (`supports_resume`, `supports_steering` gated on `agy >= 1.5.0`, `supports_system_prompt_append`).
  - `permission_request_for_approval()` maps ACP `toolCall.kind` / `title` (`edit`, `delete`, `move`, `execute`, `fetch`, `read`, `search`, `think`, and `agy` tool names) and `locations` / `rawInput` fields onto Atlas's approval tool names while leaving `permission_request_summary()` unchanged and keeping unknown tools fail-closed.
  - `update_usage()`, `prompt_result_usage()`, and `update_rate_limit()` normalize per-turn token usage and quota events.
- **`src/atlas/harnesses/acp.py`**:
  - `ACPClient` adds `paused_seconds()` (including open approval-card waits), `request_with_activity()` (enforcing total + idle limits while paused during approvals), `add_dirs` Seatbelt read/write allowances, sensitive-file refusal on `fs/read_text_file` when `in_folder=True`, and `spawn_fn` / `terminate_fn` hooks (preserving `ACP_PRESETS_WITHOUT_CLIENT_WRITES = {"agy"}`).
- **`src/atlas/harnesses/acp_live.py`**:
  - Frozen `ACPLiveConfig` (`owner` isolates sessions across `/clear`, `/resume`, `/fork`; `mcp_servers_json` marked `repr=False`; `cli_command()` appends `--sandbox`, `--process-per-session` for HTTP MCP on `agy`, and repeatable `--add-dir`).
  - `ACPLiveSession` & `ACPLiveSessionManager`: one warm subprocess per chat session, in-place `session/set_model`, process recycle + `session/resume` on config change, `-32002` fresh-session fallback with `resumed_fresh=True` and `fallback_context`, deny-all approval handler between turns, version-gated concurrent `session/prompt` mid-turn steering (never sending `session/cancel` for steers), and process retirement on cancel, timeout, or error.
- **`src/atlas/engine/policy.py`**:
  - `SessionPolicy.turn_works_in_folder("acp", ...)` mirrors `claude_code`.
  - `make_harness_approver` handles `Read` (allowing normal/empty paths, denying protected/sensitive paths).
- **`src/atlas/tui/usage.py` & `run_doctor`**:
  - `parse_rate_limit_error()` extracts reset hints from 429/rate-limit errors into `QuotaWindow` entries recorded on `self._rate_limits`.
  - `high_usage_warning()` emits a compact `quota NN%` badge in the composer toolbar when any window reaches ≥ 80%.
  - `run_doctor()` performs a best-effort `fetch_agy_usage(timeout=2.0)` and includes `usage_windows` when non-empty.
- **Config defaults (`config/harness.yaml`, `src/atlas/defaults/harness.yaml`)**:
  - `chat.acp_live_session: true` (`false` reverts to one-shot `ACPAdapter` per turn).
  - `chat.agy_chat_transport: cli` (`cli` keeps `neon-*`/`carbon-*` on `agy -p` until verified live on the Mac; `acp` routes them through `ACPLiveSessionManager` with `select_model=True`).
- **Test safety (`tests/conftest.py`)**:
  - Autouse `_no_real_acp_live_process` blocks accidental default spawns of `agy acp` (only opted-in tests with `_allow_live_acp_spawn = True` and `ATLAS_ACP_CONTRACT=1` bypass it).
- **Live Mac finding (2026-12-31, `agy 1.5.15`, updated after PR #25 review):**
  - Outer macOS Seatbelt (`sandbox-exec -f profile.sb` with `restrict_reads=True`) blocked `~/.gemini/antigravity-cli/installation_id` and macOS Keychain OAuth lookup (`/usr/bin/security` → `login.keychain-db`, causing `Authentication required`), and macOS Seatbelt cannot nest with `agy acp --sandbox`.
  - `agy acp` 1.5.15 does **not** accept `--settings`, and its native `--sandbox` covers terminal commands only — **not** `agy`'s built-in file tools or network isolation (unlike `agy -p`, which receives Atlas's `--settings` deny rules, and unlike non-`agy` ACP presets, which keep outer macOS Seatbelt `restrict_reads=True`).
  - Therefore:
    - `ACPClient.__aenter__` uses `agy`'s native `--sandbox` flag for `preset_name == "agy"`, and **fails closed** (`HarnessUnavailableError`) when `sandbox=True` and either `allow_network=False` or (`in_folder=True` and `allow_writes=False`).
    - `ACPAdapter.run_structured` treats `preset == "agy"` as having no outer Seatbelt (requiring a complete rollback snapshot including ignored files before running).
    - `HarnessChatDriver` refuses `acp:agy` in `read-only` chat mode (`HarnessError`), and falls back to `agy -p` (with read-only `--settings`) when `chat.agy_chat_transport: acp` in `read-only` mode. `SessionPolicy.turn_works_in_folder("acp", ..., preset="agy")` returns `False` in `read-only` mode.
    - Non-`agy` ACP presets (`claude`, `codex`, `opencode`, custom commands) keep outer Seatbelt unchanged, and `chat.agy_chat_transport: cli` stays the default.
  - Verified live on `agy 1.5.15` with `ATLAS_ACP_CONTRACT=1`.
