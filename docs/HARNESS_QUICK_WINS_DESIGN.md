# Design note: harness quick wins 18 and 16 (2026-12-04)

Status: **proposed, needs owner approval** (AGENTS.md "Design before build").
Source: `docs/HARNESS_FULL_POWER_PLAN.md` §3a and items 16, 18, 19. Item 19 (don't offer
`fs.writeTextFile` to `agy acp`) was a small fix and is already implemented
(`acp_contracts.py` `ACP_PRESETS_WITHOUT_CLIENT_WRITES`, test
`test_initialize_never_offers_agy_client_writes`).

## Item 18: no orphaned harness processes

### Why
- ACP agents already start with `start_new_session=True` and are stopped with `os.killpg`
  (`harnesses/acp.py:861`, `:914`).
- `claude -p` (`harnesses/claude_code.py:168-194`, `_run_cli`) and `agy -p`
  (`harnesses/antigravity.py:158-183`, `_run_agy`) are started without a new session and
  stopped with `proc.kill()`. That kills only the CLI. MCP servers, shells and subagents it
  started keep running after Esc, a timeout or an Atlas crash.
- t3code solves this with process groups, a crash-proof watchdog and a pid registry
  (`ClaudeAdapterV2.ts:427-548`).

### Goals
1. Esc, a timeout or cancellation stops the CLI **and everything it started**.
2. If Atlas crashes, harness processes started by Atlas are stopped soon after, or reaped at the next start.
3. One shared helper for `claude`, `agy` and ACP, so the behaviour can't drift.

### Non-goals
- Live sessions (SDK / ACP chat driver): later items. The helper will be reused there.
- Windows support: Atlas is macOS/Linux-only today.

### Approaches
- **A. Process group only:** `start_new_session=True`, then `killpg(SIGTERM)`, 5 s grace,
  `killpg(SIGKILL)`. Small, covers goal 1. Doesn't cover crashes.
- **B. A + pid registry:** write `pid pgid start_time argv0` to
  `~/.atlas/sessions/<id>/harness-pids` on spawn and remove the entry on exit. On Atlas start
  (or `atlas doctor --reap`), kill groups whose recorded start time still matches, so a
  recycled pid is never touched. Covers goal 2 with a delay.
- **C. B + watchdog (t3code style):** a `/bin/sh` wrapper holding a pipe only Atlas owns.
  On EOF it runs `kill -TERM 0`, then KILL after 5 s. Covers crashes immediately, but it adds
  a shell layer to every call and is harder to test.

### Recommendation
**B.** A fixes the everyday problem. The registry covers crashes with little complexity.
C can be added later if orphans after crashes still turn up.

### Plan (test first, each step)
1. `harnesses/process_group.py`: `spawn_in_group(...)`, `stop_group(proc, grace=5.0)`,
   registry `record`/`forget`/`reap_stale`. Tests (fake child that starts a grandchild
   `sleep`): Esc/timeout kills the grandchild; a registry entry is removed on exit; `reap_stale`
   skips a pid whose start time differs.
2. Use it in `_run_cli` (claude) and `_run_agy` (agy). Existing timeout/cancel tests keep
   passing, and new tests check that the grandchild is gone.
3. Move `acp.py`'s spawn and kill onto the helper (no behaviour change; existing ACP tests stay green).
4. Call `reap_stale` at chat startup and in `atlas doctor`.

Proof: `ruff check .`, `mypy src/ --ignore-missing-imports`,
`PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests/test_acp_adapter.py tests/test_process_group.py`, then the full suite.

## Item 16: Claude resume fallback

### Why
`ClaudeCodeAdapter.run_chat_turn` passes `--resume <session_id>` (`claude_code.py:725`).
If Claude's session store is gone (it was cleared, a different `CLAUDE_CONFIG_DIR` is in use,
or the session was made on another machine), the CLI fails with
"No conversation found with session ID: …". The turn errors and the user has to start a new chat.

### Goals
- If that exact error appears, retry **once** without `--resume`, return the new
  `session_id`, and tell the user that Claude started a fresh conversation because the old one
  wasn't found.
- Any other failure behaves exactly as today.

### Non-goals
- Replaying Atlas's history into the new Claude session. The user is told; earlier context
  comes from Atlas's own transcript, as for any harness switch.
- The same fallback for `agy --conversation`: its error text is unknown. Add it once it has
  been seen in a real run.

### Decision
1. Constant `CLAUDE_CONVERSATION_NOT_FOUND = "No conversation found with session ID:"`.
2. In `run_chat_turn`, if `rc != 0` (or `is_error`) and the constant appears in stderr or the
   envelope `result`, and `session_id` was set: rebuild the args without `--resume`, run once
   more, and set `resumed_fresh=True` on the result (a new optional field on
   `HarnessInvocationResult`, default `False`).
3. `HarnessChatDriver` shows a single notice line when `resumed_fresh` is true.

### Tests (fake `claude` binary, as in the existing tests)
- The first call fails with the not-found text and the second succeeds: the text is returned, the
  new sid is used, `resumed_fresh` is true, and exactly 2 calls are made with `--resume` only in the first.
- Another error with a sid: no retry, and it raises as today.
- The not-found text without a sid: no retry.

## Open questions for the owner
1. Item 18: approach B, or go straight to C?
2. Item 18: is reaping at chat startup acceptable, or should it only happen in `atlas doctor --reap`?
3. Item 16: is the notice wording fine: "Claude couldn't find the previous conversation; started a fresh one."?
