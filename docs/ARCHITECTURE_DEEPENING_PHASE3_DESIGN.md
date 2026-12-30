# Architecture Deepening Phase 3 — Design Note

**Status:** Implemented across PR #15 (`ModelIdentity` + `ChatSettings`), PR #20 (`SessionWorkspaceManager` + `ChatSettings` follow-ups), and `feat/chat-turn-driver-seam` (`ChatTurnDriver`) (2026-12-30)
**Roadmap reference:** [HARNESS_FULL_POWER_PLAN.md §9](HARNESS_FULL_POWER_PLAN.md) remaining deepening candidates **#2, #3, #5, and #7**
**Scope:** Refactor only — zero intended behavior change, zero prompt/YAML behavior drift

---

## 1. Why & current state

From the 2026-12-14 second-pass architecture review in `HARNESS_FULL_POWER_PLAN.md` §9, candidates **#1** (`IsolatedWorkspace`), **#4** (`PlanWorkflow` / `PlanHost`), and **#6** (`HarnessDispatcher` / `CLIRunner`) were complete. Four candidates remained:

- **#5 Chat model identity and selection** — positional `(provider, model, canonical)` 3-tuples were unpacked across the TUI, with repeated provider-string checks.
- **#7 Typed chat settings** — `router.chat_config().get(...)` calls restated defaults across `tui/app.py`, `tui/plan_workflow.py`, and `tui/drivers.py`.
- **#3 Session workspace & checkpoint owner** — `_real_workspace` was read in ~25 places and `WorkspaceCheckpointStore(...)` was rebuilt in 6 places in `tui/app.py`. *(Note: ADR 0002 B8 `PresetPolicy` was already removed; `ConfirmationPolicy` / `NeverConfirm` remains as `GuardedToolExecutor`'s narrow seam in `engine/loop.py`.)*
- **#2 Chat turn driver seam** — `AtlasInteractiveSession.handle_chat_turn` dispatched directly across `LocalGemmaDriver`, `HarnessChatDriver`, and `OpenRouterChatDriver` with three distinct keyword sets.

## 2. Implemented modules

### PR A — `ModelIdentity` (#5) and `ChatSettings` (#7)
- **`src/atlas/tui/models.py`**: Added `ModelIdentity(NamedTuple)` `(provider, model, canonical)` with `is_claude`, `is_agy`, `is_acp`, `is_gemma`, `is_openrouter`, and `is_harness` properties. `resolve_harness_model()` returns `ModelIdentity | None`; added `resolve_model_identity()` covering all chat drivers.
- **`src/atlas/config_loader.py` + `src/atlas/router.py`**: Added frozen `ChatSettings` dataclass + `from_dict()` (pure stdlib + PyYAML; preserves explicit `reasoning_effort: None` vs omitted `"none"`; `_float`/`_int` helpers avoid falsy-zero bugs) and `ModelRouter.chat_settings()` (fresh per call so live `router.cfg["chat"]` test mutations reflect immediately).
- Migrated `tui/app.py`, `tui/drivers.py`, `tui/plan_workflow.py`, and `tui/supervisors.py` onto `ChatSettings` and `ModelIdentity`.
- Tests: `tests/test_model_identity_and_settings.py`.

### PR B — `SessionWorkspaceManager` (#3) and `ChatTurnDriver` (#2)
- **`src/atlas/tui/workspace_state.py`**: Added `SessionWorkspaceManager` owning `real_workspace`, `workspace`, `checkpoints`, `worktree_dir`, `worktree_base_commit`, and `sandbox`, with `rebind_session()`, single `rebuild_checkpoints()` (replacing all 6 `WorkspaceCheckpointStore(...)` rebuild sites in `tui/app.py`), `is_trusted()`, `is_empty()`, worktree lifecycle methods, and plan sandbox lifecycle methods. Wired into `AtlasInteractiveSession` via delegating properties (`self.ws`).
- **`src/atlas/tui/chat_turn.py`**: Added `ChatTurnRequest`, `ChatTurnDriver` protocol, `ChatDriverFactory`, `default_chat_driver_factory()`, and `execute_chat_turn()` wrapping `LocalGemmaDriver`, `HarnessChatDriver`, and `OpenRouterChatDriver` (resolved via `atlas.tui.drivers` so existing monkeypatch tests stay green). Added optional `driver_factory` on `AtlasInteractiveSession.__init__`.
- Tests: `tests/test_workspace_state.py`, `tests/test_chat_turn_seam.py`.
