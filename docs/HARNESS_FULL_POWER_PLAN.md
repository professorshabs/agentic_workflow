# Atlas: give each harness its full power (what to borrow from t3code) (2026-12-04)

Sources: Atlas on the Mac (`src/atlas/harnesses/*`, `tui/drivers.py`, `tui/handoff.py`, `config/harness.yaml`); t3code `pingdotgg/t3code` at `5c9b36d` (`apps/server/src/orchestration-v2/Adapters/ClaudeAdapterV2.ts`, `AntigravityAdapterV2.ts`, `provider/acp/AntigravityAcpSupport.ts`, `provider/claudeUsageLimits.ts`, `docs/user/*`); official docs: Claude Code CLI reference + "Run Claude Code programmatically" (headless), Antigravity CLI "Headless mode" and "ACP".

## 1. What `claude -p` and `agy -p` actually do

### `claude -p` (Claude Code print mode)
- Runs the **whole Claude Code agent loop** non-interactively (reads, edits, commands, subagents, skills) until the task is done, prints, exits. Anthropic calls it "the Agent SDK via the CLI": same tools and loop.
- Output: `text`; `json` (one envelope at the end: `result`, `structured_output`, `session_id`, `usage`, `modelUsage`, `total_cost_usd`); `stream-json` (one event per line: `system/init` with tools/MCP servers/plugins/capabilities, `assistant`/`user` messages, `stream_event` token deltas with `--include-partial-messages`, `system/api_retry`, `permission_denied`, `result`).
- Input: `--input-format stream-json` keeps **one process open for many user turns** (needs `--output-format stream-json`).
- Approvals: nobody to ask. Since v2.1.302 it starts in Manual mode; anything needing approval is **denied** unless allowed by `--allowedTools`/settings rules, a `PermissionRequest` hook, `--permission-prompt-tool mcp__<server>__<tool>` (an MCP tool answers each prompt), or an Agent SDK `canUseTool` host. Modes: `default`, `acceptEdits`, `plan`, `auto`, `dontAsk`, `bypassPermissions`.
- Your setup: by default loads hooks, skills, CLAUDE.md, plugins and MCP servers from `~/.claude` and the project. `--bare` skips them (and skips OAuth: needs an API key). `--safe-mode` turns customizations off but keeps login/tools. `--restricted` (v2.1.248+) removes WebFetch and every command-running tool, confines file tools, loads only managed settings + `--settings`.
- Sessions: `--resume <id|path>`, `--continue`, `--session-id <uuid>`, `--fork-session`. Skills can be invoked in `-p` with `/skill-name` in the prompt.

### `agy -p` (Antigravity headless)
- One prompt, non-interactive, prints, exits. `json` envelope: `conversation_id`, `status` (`SUCCESS|ERROR|CANCELED|INTERRUPTED|INVALID|WAITING|RUNNING`), `response`, `error`, `num_turns`, `usage`, `structured_output`. `stream-json`: `init`, `step_update` (step type, `tool_name`, `text_delta`, `tool_info`, `subagent_info`), `result`.
- `--input-format stream-json` = many turns in one process, but `control_request`/`control_response` and CLI slash commands end the session with an error: **no live approvals over headless**.
- Approvals by policy only: `default` mode → shell commands "Ask" → **soft-denied** (run continues, exit 0, stderr notice); `auto` (default since 1.5.7 when available) runs edits and safe commands, denies risky ones. Pre-approve with `permissions.allow` rules in `~/.gemini/antigravity-cli/settings.json`; `--dangerously-skip-permissions` approves everything.
- Docs name modes `auto` and `default` only; no default timeout (`--print-timeout`).
- `agy acp` (v1.5.0+, Nov 2026) is the **live** interface: an ACP server over stdio with the CLI's own tools, sign-in, settings, skills and MCP servers.

## 2. What Atlas passes today, and what each harness loses

| Atlas call | Flags | Verdict |
|---|---|---|
| Supervisors, `/supervise`, plan review, consolidator, skill-gen (`run_structured`) | claude: `-p --safe-mode --tools Read,Grep,Glob\|"" --json-schema --max-budget-usd`; agy: `-p --mode plan --sandbox --disable-slash-commands --json-schema <file> --print-timeout` | **Right tool.** One-shot, isolated, typed JSON. Keep. |
| Chat model = Claude (`HarnessChatDriver`) | `-p --resume <id> --permission-mode acceptEdits\|plan --restricted --tools Read,Grep,Glob,Edit,Write`, cwd = a **copy** of the folder (`~/.atlas/sessions/<id>/harness-workspaces/<model>`, re-copied and emptied every turn) | **Crippled.** No shell (can't run tests), no web, no subagents; `--restricted` ignores your user/project settings, so your skills, plugins, MCP servers and CLAUDE.md are off. No streaming (spinner until the final JSON). No live approvals (only a diff afterwards). Esc kills the process. Full copy each turn is slow on big repos. |
| Chat model = agy | `-p --conversation <id> --mode accept-edits\|plan --sandbox`, same copy | Same, plus commands are soft-denied. **Check:** `accept-edits` isn't in the headless docs (only `auto`/`default`), and t3code notes the agy CLI rejects `auto_edit`/`yolo`; Atlas's tests use a fake `agy`, so verify with `agy --help`. |
| Hand-off (`run_workspace_task`) | claude: `-p --safe-mode --permission-mode acceptEdits --restricted --tools …Edit,Write --no-session-persistence`; agy: `-p --mode auto --sandbox` in a temp copy | Fine as a sandboxed fixer; same no-shell limits. |
| Knowledge, supervisors for harness models | Only pasted as text before the message | Claude/agy can't **call** `search_qdrant`, `search_brain`, `consult_supervisors` the way Gemma can. |

## 3. What t3code does instead

- **Claude**: `@anthropic-ai/claude-agent-sdk` `query()` with streaming input, one long-lived `claude` process per thread. `includePartialMessages: true`; `canUseTool` on every call → approval card on desktop/phone (also answers `AskUserQuestion`); permission modes Supervised/Auto-accept edits/Auto/Full access → `default`/`acceptEdits`/`auto`/`bypassPermissions`; your skills, plugins, MCP, CLAUDE.md (*correction, see §3a: `query()` sets no `settingSources`; `["user","project","local"]` is only passed to `resolveClaudeSettings`*); separate accounts via `CLAUDE_CONFIG_DIR`; `systemPrompt: {preset: "claude_code", append: <T3 rules>}`; its own MCP server (`delegate_task`, `orchestrator_capabilities`, send-to-user, device tools); hooks (`Stop`, `SubagentStart`); `interrupt()`, steering, `setModel`, `setPermissionMode`; T3 picks the `sessionId`, can `resumeSessionAt` a message and `forkSession`; usage-limit windows (5-hour, weekly) from the SDK's `get_usage` and rate-limit events; process groups + descendant tracking.
- **Antigravity**: `agy acp` (not `-p`). `session/request_permission` answered from the live permission policy; T3 keeps agy in `default` and answers itself because agy rejects `yolo`/`auto_edit`; `session/set_model`, `session/cancel`, steering by sending a prompt mid-turn (newer agy), subagent tracking, elicitation forms, agy's own skills (`~/.gemini/config/skills`) and MCP (`~/.gemini/config/mcp_config.json`); limits from `agy usage` (verified: t3code `apps/server/src/provider/antigravityUsageLimits.ts:171` runs `agy usage --json`).
- **Other harnesses**: Codex via `codex app-server`; everything else via ACP (registry agents or any local ACP command, ACP v2 with v1 fallback).
- **Local models**: not supported (FAQ: "No"); only an OpenAI-compatible endpoint for small text jobs such as titles.
- **Cross-cutting**: git worktree per thread, turn diffs from git, checkpoints that can also revert files (worktree threads), machine-wide managed policy.

### 3a. Verified against t3code source (2026-12-04)

Read from `.t3code_ref/` (copies of `ClaudeAdapterV2.ts`, `AntigravityAdapterV2.ts`, `AntigravityAcpSupport.ts`, `claudeUsageLimits.ts`, `CodexAdapterV2.ts`) at t3code commit `5c9b36d` (sha256 of all five match that commit; recorded in `.t3code_ref/COMMIT`). Line refs are into those copies.

**Confirmed:** Agent SDK `query()` with `includePartialMessages: true`, `canUseTool`, `systemPrompt: {type:"preset", preset:"claude_code", append}`, `Stop`/`SubagentStart` hooks, `setModel`, `setPermissionMode`, `interrupt()`, `resumeSessionAt`, `forkSession`, T3-chosen `sessionId` (Claude `:2734-2817`, `:2103-2138`, `:2265`, `:2316`); usage windows from `get_usage` + streamed `rate_limit_event` (`claudeUsageLimits.ts`); process groups + descendant kill (Claude `:429-548`); agy via `agy acp`, kept in `default` because the CLI rejects `yolo`/`auto_edit` (Support `:159-187`); mid-turn prompt = steer (Adapter `:312`); elicitation forms and user-input questions (Adapter `:341-349`); subagent tracking (Adapter `:125-149`); Codex via `codex app-server` (Codex `:102`).

**Corrections to this plan:**
- `settingSources`: the `query()` options (Claude `:2734-2817`) set none. `["user","project","local"]` (or `["project","local"]` with a custom `CLAUDE_CONFIG_DIR`) is only used to resolve bypass/managed settings (`:4171`). Atlas should **set `setting_sources` explicitly** in the Python SDK and not rely on any default.
- ACP resume is `resumeMethod: "resume"` (`session/resume`), not `session/load`: "Loading history replays tool calls; resume avoids replay" (Adapter `:293`, Support `:127`).
- `agy usage` limits: not in these five files, but confirmed in t3code's `provider/antigravityUsageLimits.ts:171` (`agy usage --json`; Google sign-in, agy 1.5.22+ per t3code's docs); per-turn token usage comes from ACP usage updates (`reportsPerTurnPromptUsage`, Adapter `:358`).

**New details worth borrowing (feed §4 items 13–24):**
- *Claude permission mapping* (`:3912-4027`): read-only sandbox → `dontAsk` + a read-only `allowedTools` list (not `plan`); `plan` always installs `canUseTool` because Claude routes plan-mode writes to it; `canUseTool` is installed in **every** mode so `AskUserQuestion` and ask-rules still reach the UI; `bypassPermissions` is downgraded to `auto` (or `default`) when managed settings disable it; Claude Code refuses bypass as root (`:421`).
- *Claude dialogs*: `onUserDialog`, `onElicitation`, `supportedDialogKinds` options (`:2773-2777`).
- *Claude extras*: local `plugins` dirs (`:2813`), `effort`, summarized adaptive thinking (`:2759`), `title` to skip Claude's naming call (`:2736`), `promptSuggestions`.
- *Steering caveats* (Claude `:5863-5881`, `:407-409`): Claude silently holds a steer behind a running foreground tool and Stop drops it unread; T3 tracks pending steers and moves foreground subagents to the background (5 s cap) before steering.
- *Stop*: wait 10 s for the CLI to exit, then offer "Force stop" (`:410`).
- *Process watchdog* (`:427-507`): `/bin/sh` wrapper with `detached: true`; a pipe only the server holds — on EOF (including server crash) it `kill -TERM 0`, then `-KILL` after 5 s; pid registered before launch so a restarted server can reap orphans; `ps` descendant poll every 1 s.
- *Resume failure*: detect "No conversation found with session ID:" and start fresh (`:425`).
- *Model drift*: Claude may run a different model than requested (org policy); T3 records `executedModel` (`:5882`).
- *Usage*: windows `five_hour` (Session), `seven_day` (Weekly), model-scoped weekly, monthly spend; stream utilization is 0–1, `get_usage` is 0–100; **API-key sessions get no `rate_limit_info`**, so 429 reset times are parsed from error text (`:5447-5571`).
- *agy ACP client caps* (Support `:134-142`): `fs.readTextFile` on, **`writeTextFile: false`**, because "advertising writes swaps the agent's diff edits for whole-file `client_edit_file`"; `terminal: false`.
- *agy session*: `oauth-personal` auth, authenticate eagerly; `cancelBehavior: "wait-for-prompt"`; `session/cancel` also kills agy's running commands, so T3 only sends it on Stop, not when a new message arrives (Adapter `:308-310`).
- *agy version gates*: steering needs `agy acp` ≥ 1.5.0 (1.4 queues the prompt), read from `initialize.agentInfo.version` (Support `:79-87`); open (non-allowlisted) client access from 1.5.1.
- *agy system prompt*: append via `session/new` `_meta.antigravity.systemPrompt.append`, only when `initialize` advertises it (Support `:95-113`).
- *agy MCP*: agy loads `config/mcp_config.json` **after** the session starts, so T3 waits for it before the first prompt (Support `:583-592`); HTTP MCP accepted even though agy 1.5.22 doesn't advertise it (`:129`); agy freezes its toolbox per turn, so optional tools go through a proxy `tool_call` (Adapter `:279`).
- *agy liveness*: 15-minute prompt inactivity timeout; background commands can wake the agent after a turn settles; 30-minute hold for commands whose terminal update agy loses (Adapter `:295-307`, `:357`).
- *agy auto mode*: even in `auto`, T3 still asks the user for whatever agy's own review sends (Support `:242-243`).
- *agy subagents/transcripts*: read from the agy profile dir (`GEMINI_HOME`) session logs (Adapter `:360-397`).

### At a glance: who runs the loop (2026-12-04)

*13 rows added later by Gemma were removed in review on 2026-12-04: they were inaccurate (e.g. a PostgreSQL knowledge graph and a Mission.md rules file that Atlas doesn't have; "Stop kills subagents", which reverses t3code's code). See the project note "atlas-harness-plan-review".*

| Area | Atlas today | t3code |
|---|---|---|
| Claude Code chat | `claude -p --resume` per turn, `--restricted`, copied workspace, no streaming (`tui/drivers.py`) | Agent SDK `query()` with streaming input, one process per thread |
| AGY chat | `agy -p --conversation <id> --mode accept-edits\|plan --sandbox` per turn (`tui/drivers.py:888`) | `agy acp`, a single long-lived session |
| Approvals | Gemma: live, per tool. Claude/agy: none (diff afterwards). ACP: auto-answered (`acp.py:1002`) | Every tool call goes through the UI (`canUseTool` / `session/request_permission`) |
| Who owns the tool loop | Gemma: Atlas. Claude/agy: the CLI, but crippled | Always the harness, at full power, with T3 adding tools via MCP |
| Atlas/T3 tools inside the harness | Pasted as text only | T3's own MCP server |
| Local models | Full agent loop (Atlas ahead) | Not supported |
| `acp:<preset>` | Registered only for doctor/conformance (`harnesses/__init__.py:165`); `resolve_harness_model` (`tui/models.py:113`) rejects them | Any ACP agent selectable |

## 4. Recommendations, per harness

Principle: **two lanes.** Keep `-p` for role calls (one-shot JSON, isolated: it is exactly what they need). Give chat and hand-off a **live session** so the harness runs with its own tools, settings, skills and approvals, and Atlas only adds what it uniquely has (supervisors, knowledge, ledger, approvals UI).

### Claude Code (chat)
1. **Live session via the Python `claude-agent-sdk` (`ClaudeSDKClient`)**, the same route t3code takes (TS there). One client per Atlas session.
   - `permission_mode`: `ask`→`default` + `can_use_tool` → Atlas's existing approval prompt (show the Edit diff / exact command, like Gemma's); `auto-edit`→`acceptEdits`; `read-only`→`plan`; add `auto`→Claude's auto mode.
   - `setting_sources=["user","project","local"]`, **set explicitly** (t3code's `query()` doesn't pass it; don't rely on an SDK default) → your `~/.claude/skills`, plugins, MCP servers, CLAUDE.md all work (answers "will it know my skill").
   - `include_partial_messages` → stream text and tool calls into the renderer; Esc → `interrupt()` instead of kill; follow-ups mid-turn.
   - Atlas tools as **in-process SDK MCP tools** (`@tool` + `create_sdk_mcp_server`): `search_qdrant`, `search_brain`, `read_brain_note`, `consult_supervisors`, `handoff`. Claude can then ask Atlas's supervisors itself.
   - `hooks`: `PreToolUse` for Atlas's policy rail / secret masking; `Stop` for an ActOnStop-style check.
   - Keep the billing guard: pass Atlas's scoped env (no `ANTHROPIC_API_KEY` unless `auth: api`).
   - Works in the real folder or a worktree: no per-turn copy.
2. No-dependency alternative: drive `claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages --permission-prompt-tool mcp__atlas__approve` yourself (all documented flags). More parsing; interrupt via SIGINT.
3. Third option: Zed's `claude-agent-acp` through the ACP driver below (one code path, third-party adapter).

### Antigravity (chat)
- **`ACPChatDriver` on Atlas's existing `ACPClient`** (`harnesses/acp.py` already speaks `initialize`, `session/new`, `session/prompt`, `session/update`, `session/set_model`, `session/cancel`, `fs/*`), with:
  - one session per Atlas session (`session/resume` for `-c`, which t3code uses because `session/load` replays tool calls) instead of `session/new` per prompt;
  - `session/update` streamed to the renderer;
  - `session/request_permission` → Atlas approval UI (today it is answered automatically: allow for workspace tasks, reject for read-only roles), mapped from Atlas's permission mode; keep agy in `default` and answer from Atlas policy, as t3code does;
  - `session/set_model` for `/model` without restart; `session/cancel` on Esc;
  - Atlas's MCP server in `session/new` `mcpServers` (today `[]`).
- agy then uses its own skills, MCP servers and plan/goal features natively.
- `--input-format stream-json` is the fallback (multi-turn + streaming) but cannot do live approvals.

### Local LLM (Gemma)
- t3code has nothing here; Atlas is ahead (own tool loop, live per-tool approvals, streaming, repetition/idle guards, 12B tool budget).
- Borrow the shared pieces: worktree + checkpoint `/rewind` that restores files; optional MCP **client** so Gemma can use the same MCP servers as Claude/agy (watch `check_local_tool_budget`).
- Experiment only: OpenCode (`opencode acp`, already an Atlas preset) pointed at LM Studio/Ollama through the same `ACPChatDriver`. A 12B model may struggle with a big agent prompt; keep Atlas's loop as default.

### Other harnesses
- Same `ACPChatDriver` covers every `ACP_PRESETS` entry (`codex-acp`, `opencode acp`, `claude-agent-acp`) plus a "local ACP command" like t3code. Add `acp:<preset>` names to `resolve_harness_model`. (Codex's richer `app-server` protocol: later, if wanted.)

### Cross-cutting (all harnesses)
1. **`atlas mcp-serve`** (stdio MCP server): knowledge search, supervisors, hand-off, and an `approve` tool. Biggest lever: every harness gets Atlas's powers while keeping its own. Works even with today's `-p` (`--mcp-config`; MCP servers passed by flag still run under `--restricted`).
2. **Workspace**: git worktree per session (opt-in "isolated") in git repos; otherwise the real folder with live approvals; keep copy+diff only as the sandbox fallback (non-git, or harnesses without live approvals).
3. **Checkpoints**: snapshot before each turn → `/rewind` restores files too (today it doesn't).
4. **Usage limits**: Claude's 5-hour/weekly windows from the SDK; `agy usage` → `/usage` and `atlas doctor`.
5. **Accounts**: `CLAUDE_CONFIG_DIR` per profile (work/personal) next to the existing env stripping.
6. **Capability probe**: read `system/init` (tools, MCP servers, plugins, `capabilities`) and ACP `initialize` for `atlas doctor` and the session header.

### Added 2026-12-04: gaps from §3 with no recommendation yet
7. **Questions and elicitation**: render Claude's `AskUserQuestion` (through `can_use_tool`) and ACP elicitation forms as Atlas prompts, instead of denying them or letting them time out.
8. **Subagent visibility**: show subagent start and finish (Claude `SubagentStart` hook / agy `subagent_info` / ACP subagent updates) as nested rows in the renderer, and count their tokens in `tokens.json`.
9. **Conversation rewind and fork**: map `/rewind` to SDK `resume_session_at` + `fork_session` (Claude) and `session/resume` (ACP; `session/load` replays tool calls), so the conversation and the files (item 3) roll back together.
10. **System prompt append, not replace**: use `{preset: "claude_code", append: <Atlas rules>}` so Claude keeps its own system prompt and Atlas only adds its rails.
11. **Process hygiene**: run each harness in its own process group and kill descendants on Esc or exit, so a cancelled turn leaves no `agy`/`claude`/MCP child processes running.
12. **Mid-session model and mode switch**: `/model` and `/permissions` call `set_model`/`set_permission_mode` (SDK) or `session/set_model` (ACP) on the live session, with no restart.

Items 7–12 were checked against the source on 2026-12-04 (§3a). For 7, use the SDK's `onUserDialog`/`onElicitation` and ACP `extractElicitationForm`/user-input questions. For 9, use `session/resume`, not `session/load`. For 11, see item 18.

### Added 2026-12-04: from reading the t3code source (§3a)
**Claude live session**
13. **Permission mapping, t3code-style**: `read-only` → `dontAsk` + a read-only `allowed_tools` list (not `plan`, which routes writes to the callback); install `can_use_tool` in **every** mode so `AskUserQuestion` and ask-rules still reach Atlas; downgrade `bypassPermissions` → `auto` → `default` when managed settings disable it; show Claude's root refusal as a clear error.
14. **Steering done safely**: track pending steers (Claude silently holds them behind a running foreground tool, and Stop drops them unread); show "queued" in the UI until Claude echoes the steer.
15. **Two-step Stop**: `interrupt()`, wait 10 s, then offer "Force stop" (kill the process group).
16. **Resume fallback**: on "No conversation found with session ID", start a fresh session and say so, instead of failing the turn.
17. **Executed-model check**: record the model Claude actually ran (it can differ under org policy) in `tokens.json` and warn on mismatch.

**Process safety (all harnesses)**
18. **Orphan-proof launcher**: start each harness in a new process group behind a watchdog that holds a pipe only Atlas owns. On EOF (Atlas exit *or crash*) it sends TERM to the group, then KILL after 5 s. Record pids in `~/.atlas/sessions/<id>/pids` so the next Atlas start can reap leftovers. Python: `start_new_session=True` + `os.killpg`.

**Antigravity ACP driver**
19. **Don't advertise `fs.writeTextFile` to agy**: t3code found it swaps agy's diff edits for whole-file `client_edit_file` writes. **Done 2026-12-04:** `ACP_PRESETS_WITHOUT_CLIENT_WRITES = {"agy"}` in `acp_contracts.py` (`initialize_params(preset=…)`), test `test_initialize_never_offers_agy_client_writes`. Other presets keep it. agy's native writes are confined by the Seatbelt sandbox (Atlas refuses to start without it when `sandbox=True`, `acp.py:841-850`); with `sandbox=False` nothing path-checks them, only the git escape check after the turn.
20. **Version-gated features**: read `initialize.agentInfo.version`; enable mid-turn steering only on `agy acp` ≥ 1.5.0 (older versions queue the prompt); show the version in `atlas doctor`.
21. **Cancel semantics**: `session/cancel` also kills agy's running commands, so send it only on Esc/Stop. A follow-up message during a running command is a steer (≥ 1.5.0), not cancel-and-restart (that kills its subagents).
22. **Wait for agy's MCP servers** before the first prompt (it loads `config/mcp_config.json` after `session/new`), with a cancellable wait. Pass Atlas's `mcp-serve` over HTTP if stdio isn't advertised. agy freezes its toolbox per turn, so new tools appear from the next turn.
23. **System prompt append over ACP**: send Atlas rules in `session/new` `_meta.antigravity.systemPrompt.append` only when `initialize` advertises `systemPrompt.append`; otherwise prepend them to the first prompt, as today.
24. **Liveness and background work**: a 15-minute inactivity timeout (paused during approvals and long tools) instead of one fixed `--print-timeout`; accept post-turn wake-ups from finished background commands; a 30-minute cap on commands whose final update never arrives.

**Usage (refines cross-cutting item 4)**
25. **Usage windows**: `get_usage` → Session (5 h), Weekly, per-model weekly, monthly spend (values 0–100); live `rate_limit_event` utilization is 0–1 (multiply by 100). With `auth: api` there is no `rate_limit_info`: parse the reset time from 429 error text. Show this in `/usage`, the status bar and `atlas doctor`.

## 5. Suggested order (each needs a `docs/` design note per AGENTS.md)
1. `atlas mcp-serve` + pass it to today's Claude/agy chat turns. Quick win, no driver rewrite.
2. Claude live session (SDK) behind a flag, real folder + live approvals; keep `HarnessChatDriver` as fallback.
3. `ACPChatDriver` for agy (then codex/opencode presets).
4. Worktrees + file checkpoints for all drivers.
5. Usage limits, accounts, capability probe.
- Quick wins that need no new driver: item 19 (stop advertising `writeTextFile` to agy), item 18 (process groups for today's `-p` and ACP calls), item 16 (resume fallback).
  - Item 19 implemented 2026-12-04 (`acp_contracts.py` `ACP_PRESETS_WITHOUT_CLIENT_WRITES`). Items 18 and 16: design note `docs/HARNESS_QUICK_WINS_DESIGN.md`, awaiting approval. ACP already uses process groups; only `claude -p`/`agy -p` lack them.
- Leave role calls on `-p`. Fix the open agy item: `--mode plan` is ignored with `--disable-slash-commands`; use a read-only deny-list settings file instead.

## Risks / open
- Policy: Anthropic's Claude Code legal page tells developers of products built on the Agent SDK to use API keys; it also says it doesn't stop an end user signing in to the unmodified Claude Code binary with their own subscription. Atlas is personal and local (same position as t3code), but the SDK route edges closer to "product built on the SDK". Google's forum/ToS updates describe calling the unmodified `agy` (headless, ACP) from a local orchestrator as allowed.
- New dependency (`claude-agent-sdk`, Python 3.10+); tests must stub it (AGENTS.md: tests never call real harnesses).
- Live approvals mean more prompts in `ask`; offer `auto` mode per harness.
- Not verified on the Mac: `agy --mode accept-edits`; which agy ACP methods (`session/load`, `set_mode`) the installed version supports.
- Verification status (2026-12-04): the Atlas rows in §2 and the table in §3 were checked against `src/atlas`. The t3code claims were checked against the five adapter files in `.t3code_ref/` (§3a). Corrections were made for `settingSources`, `session/resume` and `agy usage`. Not checked: t3code files outside those five (`AntigravityProtocol.ts`, `AntigravityChildWork.ts`, the ACP runtime, the MCP server, `docs/user/*`), Later checked against a full clone at the same commit (`5c9b36d`): `agy usage` (`provider/antigravityUsageLimits.ts:171`), `delegate_task`/`orchestrator_capabilities` (`packages/provider-core/src/server/orchestrationInstructions.ts`; full tool list not checked), worktrees and checkpoint file revert (`docs/user/composer.md`, `docs/user/diffs.md`).
- agy version drift: t3code's notes cite agy 1.4–1.5.22 behaviour. Gate on `agentInfo.version` rather than assuming.
- Python vs TS SDK: t3code uses the TS Agent SDK. Option names such as `onUserDialog`/`onElicitation`, `resumeSessionAt` and `get_usage` must be confirmed in the Python `claude-agent-sdk` before design.
- Item 19 trade-off: without `fs/write_text_file`, Atlas no longer sees agy's writes as they happen. Hash or git diff after each turn, and check approvals still cover edits (agy asks through `request_permission` in `default`).
