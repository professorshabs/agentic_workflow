# Long-Lived Claude Code Live Session — Design Note

**Status:** Approved (2026-12-16); built 2026-12-17 on `feat/claude-live-session`
**Roadmap item:** [ROADMAP.md](../ROADMAP.md) "The rest of the full-power plan" (Claude live session) · [HARNESS_FULL_POWER_PLAN.md §12 Decision 1](HARNESS_FULL_POWER_PLAN.md#12-owner-decisions-2026-12-07) (stay SDK-free)
**Code:** `src/atlas/harnesses/claude_live.py`; wiring in `tui/drivers.py` (`HarnessChatDriver`), `tui/app.py`, `tui/ui_helpers.py`, `config_loader.py`
**Tests:** `tests/test_claude_live_session.py` (offline fakes); opt-in `ATLAS_CLAUDE_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_claude_live` (the real `claude` against a mock API in a throwaway `HOME`)

---

## 1. Why

Every Claude Code chat turn used to start a fresh `claude -p --resume <sid>` process, plus a fresh `ApprovalBridge` and `approval_mcp.py`:

- **Cold start on every turn:** the CLI boots, starts its MCP servers and reloads the session before it does anything, in a trusted folder, a worktree and every `/plan` sandbox build turn.
- **No mid-turn steering:** a follow-up instruction could only be sent by stopping the turn (`Esc`).
- **No warm approval bridge:** the socket server and the MCP config were rebuilt for every turn.

Per Decision 1, Atlas stays **SDK-free** (no `claude-agent-sdk`) and drives the CLI's own multi-turn stdio protocol: `claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages`, with the existing `ApprovalBridge` (`--permission-prompt-tool mcp__atlas__approve`).

## 2. Goals and non-goals

**Goals**

1. One warm `claude` process and approval bridge across consecutive chat turns wherever Claude works in the folder itself (`in_folder`: a trusted folder, a worktree, a `/plan` sandbox).
2. Recycle on any change of setup: the process is keyed by a frozen `ClaudeLiveConfig` (model, effort, folder, permission mode, tools, allowed and denied tools, `--add-dir` folders, extra MCP servers, sandbox, auth, approval bridge, owner). When it changes (`/model`, `/effort`, `/permissions`, `/add-dir`, a new skill folder, trust, worktree), the old process is closed and a new one resumes the conversation with `--resume <id>`.
3. The same safety, limits and accounting as one-shot turns: the same stream parsers and usage extraction, the quota guard, `chat.turn_idle_minutes` / `chat.turn_timeout_minutes` per turn (time spent on an approval card doesn't count), PID-registered process groups, and the "conversation not found" fallback (`resumed_fresh=True`).
4. Mid-turn steering: `steer(text)` writes another user frame into a running turn; the number Claude hasn't taken yet shows as `[queued]` in the toolbar.
5. An escape hatch: `chat.claude_live_session` (default `true`); `false` goes back to one `claude -p --resume` per turn.
6. Clean teardown on exit (interactive and `-p`), `/clear`, `/trust on|off`, and switching to a model that isn't Claude Code.

**Non-goals**

- Copy mode (an untrusted folder): its copy is deleted and rebuilt every turn, so a process can't outlive it. It stays on one-shot `run_chat_turn`.
- Role calls (`run_structured`, `run_review_task`, `run_workspace_task`) stay one-shot `-p`.
- A long-lived `agy acp` driver (separate roadmap item).

## 3. The protocol, as measured

Measured on 2026-12-17 with `claude 2.1.332` (`npm i @anthropic-ai/claude-code@2.1.332`) against a local mock Messages API in a throwaway `HOME`, with no login and no tokens. The approved draft assumed the first two points and was wrong about the third.

| What | Observed |
|---|---|
| Turns | One NDJSON frame `{"type":"user","message":{"role":"user","content":"…"}}` per turn. Each turn re-emits `system/init`, streams, and ends with a `result`; the process then waits on stdin. Three turns ran in one process as one conversation. |
| Usage | `modelUsage` and `total_cost_usd` in `result` are running totals for the conversation (also across `--resume` into a new process); top-level `usage` is per turn. `_claude_usage` prefers `modelUsage`, so `delta_harness_turn_usage` (keyed `claude_code:<sid>`) turns them into per-turn numbers, as for one-shot `--resume` turns. |
| A frame written during a turn | **Not always merged.** During a turn with a tool call, it joins that turn after the next tool result (one `result`, `num_turns: 2`; Claude wraps it as "…address the message above as you continue this turn"). During a text-only turn, the turn ends first and the frame is **answered as a turn of its own, with a second `result`**. |
| `--replay-user-messages` | Echoes every user frame (`type: user`, `isReplay: true`) when Claude takes it. Two frames queued together came back as **one** echo, joined with a newline (`"steer X\nsteer Y"`). |
| Unknown `--resume` id | An error `result` (`error_during_execution`) before stdin is read, `No conversation found with session ID: …` on stderr, exit 1. |
| SIGINT | During a turn: `[Request interrupted by user]`, then exit 0. At idle: exit within ~10 ms; `--resume` afterwards keeps the whole conversation. |
| stdin closed at idle | Exit 0 at once. |

## 4. Design as built

### 4.1 `ClaudeLiveConfig`

A frozen dataclass; lists become tuples and paths are resolved in `__post_init__`, so equal settings compare equal. `cli_args()` builds the command line (`--replay-user-messages` included); `validate()` applies the same tool rules as `run_chat_turn` (effort levels, `Bash` / `WebFetch` / `WebSearch` only with the approval bridge, never pre-allowed). Extra MCP servers are kept as canonical JSON (`mcp_json()`).

`owner` (added during the build) is not a CLI flag. The driver sets it to the session's harness folder for the model, `<session>/harness-workspaces/<model>`. Without it, a turn with no session id (after `/clear`, `/resume` or `/fork`) would have continued whatever conversation the live process held, while a one-shot turn starts afresh. With it, a turn of another owner never continues the process's conversation, whether or not a teardown hook ran.

### 4.2 `ClaudeLiveSession` (one process)

- `start(resume=)`: validates the config, starts the `ApprovalBridge` (its handler denies everything between turns) or writes a private `--mcp-config` file, spawns through `spawn_in_group` (own process group, PID-registered), and drains stderr into a 64 KB tail that also counts as activity.
- `run_turn()`: one turn at a time (a lock). It sets the bridge's handler to this turn's approver, writes the frame, then reads stdout:
  - text deltas go to `on_text_delta`, init/tool/rate-limit events to `on_event` (the same parsers as one-shot turns); `system/init` and `result` update the session id;
  - echoes (`isReplay`) mark frames as taken, **in order**: one echo may stand for several frames joined with newlines, and an echo that wraps the oldest frame's text in Claude's own words still takes it; an echo holding no frame's text takes nothing, so a stray message can't end a turn early. Matching in order means a steer that happens to be a substring of the prompt can't be taken by the prompt's echo;
  - a turn ends at a `result` **only when every steer written during it has been taken**. Otherwise it reads on, through the steer's own turn, and returns all the answers joined with a blank line (usage from the last `result`, which holds the running totals). If no new turn starts within `steer_settle_seconds` (10 s), Claude may still answer the steer later, so the process is retired and the next turn resumes the conversation in a new one;
  - idle and total limits exclude time spent on an approval card (`ApprovalBridge.paused_seconds()`, below);
  - an error is explained with the stderr written since the previous turn ended, never with older stderr (an old "429" must not start a quota pause or read as a login problem);
  - on cancellation (`Esc`), a timeout, an error `result`, a crash or anything else, the process is retired before the error propagates: a process is never reused in the middle of a turn, so the next turn can't read frames that belong to the last one. Afterwards the bridge's handler is back to deny.
- `steer(text)`: only during a turn; writes the frame and adds it to the turn's list. `queued_steer_count` counts the steers not taken yet.
- `close()`: closes stdin, stops the process group (SIGINT, then TERM, then KILL) while still draining stdout, stops the stderr task, closes the bridge and the temporary MCP config. The clean-up runs in its own task: a later call waits for it, and cancelling a caller (a second `Esc`, the time limit at exit) doesn't stop it, so the bridge's folder and its tokens are always removed. The manager keeps a session whose close was interrupted until a later `close()` sees it finish.

### 4.3 `ClaudeLiveSessionManager` (one per Atlas chat session)

Holds at most one `ClaudeLiveSession`. `run_turn(config, prompt, session_id=…)` reuses it when it is alive, its config is equal, and `session_id` is `None` or its conversation; otherwise it closes it and starts one with `--resume session_id`. A "conversation not found" (error `result` or stderr) is retried once without `--resume`, with `fallback_context` before the prompt, and reported with `resumed_fresh=True`. Idle and total timeouts become the same `HarnessError` messages as one-shot turns. It returns `(text, session_id, HarnessInvocationResult)`, like `run_chat_turn`.

### 4.4 Wiring

- `config_loader.py`: `chat.claude_live_session` must be `true` or `false`; `true` in both `harness.yaml` files.
- `HarnessChatDriver(claude_live_manager=…)`: a Claude Code turn goes to the manager when Claude works in the folder (`in_folder`), a manager is wired, and `chat.claude_live_session` is on; otherwise to one-shot `run_chat_turn`, unchanged. Standalone driver tests that pass no manager are unaffected.
- `AtlasInteractiveSession` owns `self._claude_live`, passes it to every `HarnessChatDriver`, shows `queued_steer_count` in the toolbar, and closes it on exit (interactive and `-p`), `/clear`, `/trust on|off`, and a switch to a non-Claude Code model. `/resume`, `/fork`, worktree and permission changes are covered by the owner and config keys: the next turn starts the right process.
- `ApprovalBridge.paused_seconds()` (added): waiting time **including a prompt still open**. `waiting_seconds` only grows once an answer comes, so an approval card left open longer than `chat.turn_idle_minutes` counted as silence and stopped the turn. The live session and both one-shot bridge paths now use it.
- Tests: `tests/conftest.py` makes the default live spawn raise, so no test can start the owner's real `claude`; tests pass a fake `spawn_fn` or stub `ClaudeLiveSessionManager.run_turn`.

### 4.5 What is not built yet

- **Typing a steer in the TUI.** While a turn runs the prompt isn't reading (the key watcher only catches `Esc` / `Ctrl+C`), so nothing calls `steer()` yet and the `[queued]` badge can't appear. The manager API, the badge and the protocol handling are done and tested against the real CLI; reading text during a turn needs its own small design (key watcher → line editor → `steer()`).
- **A live check on the Mac** with the owner's login: a trusted-folder chat (approval cards for `Bash` and edits across several turns), `/model` and `/effort` recycling, `Esc` mid-turn, and the ledger in `atlas tokens`.

## 5. Risks and safeguards

| Risk | Safeguard |
|---|---|
| Frames of one turn read as the next's (cancel, timeout, error, an answered steer) | Retire the process on any failure; read on until every steer is taken; retire if a steer is never taken. |
| A stray approval between turns | The bridge's handler is a deny-all outside turns. |
| An open approval card stops the turn | `paused_seconds()` counts the open card. |
| A new Atlas session continuing an old conversation | `owner` in the config key. |
| Token double counting | Claude reports running totals; `delta_harness_turn_usage` records per-turn deltas by `claude_code:<sid>`, as for one-shot `--resume`. |
| Orphaned `claude` processes | `spawn_in_group` + PID registry; `reap_stale_pids()` at start-up and `atlas doctor --reap`; closed on exit. |
| Tests reaching the real CLI | `conftest.py` refuses the default live spawn. |
| A regression in the live path | `chat.claude_live_session: false` brings back one process per turn. |

## 6. Verification

- `tests/test_claude_live_session.py` (21 tests, offline): several turns on one process and bridge; recycle with `--resume` on a config change; idle timeout and recovery; conversation-not-found fallback; cancellation; a steer merged into a turn; steers answered as their own turn with one merged echo (and no leak into the next turn); a steer never taken (the process is retired); an error result and a crash; the bridge asking the turn's approver, denying between turns, and an open card not counting as silence; `paused_seconds()`; the owner key; config validation and CLI args; driver routing (in the folder / a copy / turned off); teardown on `/clear`, `/trust off`, a switch away from Claude Code and the end of a `-p` run; the total time limit; `close()` finishing its clean-up when stopping fails or a caller is cancelled; errors using only the turn's stderr; echo matching for steers Claude rewords and for strangers. Each protocol test was checked by breaking the behaviour it covers (or, for the review fixes, written first) and watching it fail.
- A fresh reviewer read the whole diff on 2026-12-17: no Critical or Important findings; its Minor findings (interrupted `close()`, stderr across turns, the echo fallback, test gaps, the token in `repr`) are fixed.
- `ATLAS_CLAUDE_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_claude_live` (the real `claude 2.1.332`, mock API, throwaway `HOME`): two turns in one process as one conversation with rising running totals; a steer during a slow text-only turn answered as its own turn and read through, with the next turn on the same process; an effort change starting a new process that resumes the conversation; a `Bash` call approved through the live process's bridge and run; an unknown conversation id started afresh once with the fallback summary (`resumed_fresh`). The real error envelope carries "No conversation found …" in its `errors` list, so it is recognised from stdout without waiting for stderr.
- Full gate: `ruff check .`, `mypy src/`, `pytest --cov=atlas --cov-fail-under=84`.
