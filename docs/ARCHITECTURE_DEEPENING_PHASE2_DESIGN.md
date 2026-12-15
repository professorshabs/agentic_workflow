# Architecture Deepening Phase 2 — Design Note

**Status:** Approved (2026-12-15)
**Branch:** `refactor/architecture-deepening-phase2`
**Scope:** Finish the remaining deepening items flagged in the 2026-12-14 architecture review (`docs/HARNESS_FULL_POWER_PLAN.md` §9 and Claude's remediation review) without changing user-facing CLI/harness behavior.

---

## 1. Why

After merging `IsolatedWorkspace` deepening (`7d7e02f`–`93babb7`) and sensitive-path/`TerminalUI` unification (`2789f0d`–`295b193`), four concrete structural gaps remained between our target seams and the actual code:

1. **`CLIRunner` split test and production paths.** `SubprocessCLIRunner` was unused in production: `ClaudeCodeAdapter._exec` and `AntigravityCLIAdapter._exec` branched `if self._runner is not None:` (`run_streaming_or_raise`) vs `else:` (`_run_cli` / `_run_agy`, duplicating ~110 lines of `spawn_in_group`, `stop_group`, `forget_pid`, `TimeoutError`, `CancelledError`, and `_communicate_with_pauses`). `AntigravityCLIAdapter._exec` also bypassed `agy_concurrency_slot()` whenever `runner` was injected.
2. **`PlanWorkflow` depended on the full `AtlasInteractiveSession` and re-entered `/model`.** `PlanWorkflow` held an untyped session reference and switched/restored models via `await self.s.handle_slash("model", [wanted], wanted)` in 4 places instead of calling a direct `switch_model()` API.
3. **Scattered provider string checks.** While `HarnessDispatcher` already handled supervisor structured/review/handoff execution, callers still repeated raw `provider == "claude_code"` / `provider == "agy"` checks for shared capability/policy rules (`in_folder`, `--effort` flag support, read-only hash mutation guard).
4. **Residual legacy test UI patches and stale docs.** 14 `sess._ask` / `sess._confirm_yes_no` monkeypatches remained across 10 test files despite `TerminalUI` / `ScriptedUI` being wired in production. `README.md`, `docs/TESTING_AND_DEPLOYING.md`, and `docs/HARNESS_FULL_POWER_PLAN.md` §9 had not been synced to the deepened module layout.

---

## 2. Goals

- **Single `CLIRunner` path in production and tests:** route `_run_cli` and `_run_agy` through `run_streaming_or_raise(..., runner=runner or SubprocessCLIRunner(), timeout_unit="s")`, deleting duplicated subprocess/timeout/pause boilerplate while preserving exact CLI error messages, `agy_concurrency_slot()`, quota cooldowns, and all existing `_run_cli`/`_run_agy` test stubs.
- **Narrow `PlanWorkflow` contract:** define a mypy-checked `PlanHost(Protocol)` in `src/atlas/tui/plan_workflow.py`, extract `AtlasInteractiveSession.switch_model(...)`, and eliminate all `handle_slash("model", ...)` re-entry from `PlanWorkflow`.
- **Centralize provider policy/capability predicates:** move `in_folder` selection into `SessionPolicy.turn_works_in_folder(...)`, add `provider_uses_effort_flag` and `provider_needs_readonly_hash_guard`, while keeping genuine protocol-specific branches explicit.
- **Retire the last 14 legacy UI patches in tests:** migrate all 14 `sess._ask` / `sess._confirm_yes_no` patches across the 10 test files onto `ScriptedUI`.
- **Accurate docs:** sync `ARCHITECTURE.md`, `README.md`, `docs/TESTING_AND_DEPLOYING.md`, and `docs/HARNESS_FULL_POWER_PLAN.md` §9 with verified current module boundaries.

---

## 3. Non-Goals

- **No changes to prompts, CLI flags, argv, or harness commands** sent to `claude` or `agy`.
- **No speculative rewrite** of `handle_chat_turn` or `LocalGemmaDriver`/`OpenRouterChatDriver`.
- **No deletion of `_run_cli`/`_run_agy` symbols** (keeping them as thin wrappers preserves 55 existing unit tests).
- **No changes to `SENSITIVE_DIR_NAMES`** (`private/`, `credentials/`, `certs/` kept as-is).

---

## 4. Decisions

1. **`CLIRunner` unification (`process_group.py`, `claude_code.py`, `antigravity.py`):**
   - Add `stream_fn` to `SubprocessCLIRunner` and `timeout_unit: Literal["s", "min"] = "min"` to `run_streaming_or_raise`, always dispatching through `runner or SubprocessCLIRunner(stream_fn=stream_fn)`.
   - Make `_run_cli` and `_run_agy` thin wrappers (~15 lines each) delegating to `run_streaming_or_raise(..., timeout_unit="s")`, keeping quota cooldown checks and `agy_concurrency_slot()`.
   - Delete `_communicate_with_pauses` and duplicated process-group boilerplate.
   - Have `ClaudeCodeAdapter._exec` and `AntigravityCLIAdapter._exec` always call `_run_cli` / `_run_agy` (forwarding `runner=self._runner` only when non-None so legacy test stubs without `runner` remain compatible).
2. **`PlanWorkflow` narrowing & `switch_model()` (`tui/plan_workflow.py`, `tui/app.py`):**
   - Extract `async def switch_model(self, choice: str, *, effort: str | None = None, restore_exact_effort: bool = False, announce: bool = True, validate: bool = True) -> bool` on `AtlasInteractiveSession`, used by both `/model` and `PlanWorkflow`.
   - Define `PlanHost(Protocol)` in `plan_workflow.py` covering the exact typed surface `PlanWorkflow` requires; remove all `handle_slash("model", ...)` calls from `PlanWorkflow`.
3. **Provider capability helpers (`engine/policy.py`, `tui/models.py`, `tui/drivers.py`, `tui/supervisors.py`, `tui/app.py`):**
   - Add `SessionPolicy.turn_works_in_folder(provider, *, direct, has_approver=False)`.
   - Add `provider_uses_effort_flag(provider)` and `provider_needs_readonly_hash_guard(provider)` in `tui/models.py`.
   - Keep genuine protocol-specific branches (Claude MCP server attachment, Claude-only MCP supervisor guard, chat-turn adapter calls) explicit.
4. **Test migration & docs sync:**
   - Migrate all 14 `sess._ask` / `sess._confirm_yes_no` monkeypatches to `ScriptedUI`.
   - Update `ARCHITECTURE.md`, `README.md`, `docs/TESTING_AND_DEPLOYING.md`, and `docs/HARNESS_FULL_POWER_PLAN.md` §9.
