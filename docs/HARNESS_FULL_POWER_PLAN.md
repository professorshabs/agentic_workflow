# Atlas: give each harness its full power (what to borrow from t3code) (2026-12-04)

> **Updated 2026-12-05:** research checked this plan against current vendor docs and other orchestrators. The plan holds with five amendments; §6 has all the findings, corrects §1–§2 (agy modes, read-only supervisors), refines §4, and replaces the order in §5 (Phase 0 measure, Phase 1 ten quick fixes, then Phases 2–6).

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

## 6. Research update (2026-12-05): what the evidence says about this plan

Full report with sources: "Driving claude and agy from Atlas" (2026-12-05), in the "building atlas" Claude project (`claude/atlas-driving-claude-and-agy.md`) and in the brain at `machine/projects/atlas/claude-research/driving-claude-and-agy-from-atlas.md`. It checked this plan against current Anthropic and Google docs, the t3code, Conductor, vibe-kanban, claude-agent-acp and Omnigent sources, and published measurements. Not legal advice; nothing below was run on the Mac yet.

### 6.1 Verdict
- **The plan still holds.** Keep one-off `-p` for role calls (supervisors, `/supervise`, plan review, consolidator, skill-gen). Move chat to a long-running session: Python `claude-agent-sdk` `ClaudeSDKClient` for Claude, `agy acp` for Antigravity. Replace per-turn copies with a per-session workspace.
- **Why today's design is wasteful.** Each harness chat turn launches the CLI twice (`--version`, then the run); byte-copies the whole project (`shutil.copy2` does not use APFS clones on macOS, CPython gh-140489); hashes the real folder twice; and diffs the copy. It gets no streaming, live approvals, clean interrupt or steering in return.
- **Both vendors now say so.** Anthropic's SDK docs map "multi-turn chat in one process" to `ClaudeSDKClient` and keep single-shot calls for single tasks. Google's headless docs say repeated `--continue` calls start a new process each time and are slower; use stdin streaming, and `agy acp` for clients that need approvals. t3code, Conductor, Zed and JetBrains already run live sessions.
- **Launch cost, from bug reports (no official numbers).** `claude -p`: 3–5 s for a trivial prompt on macOS, about 2 s of it the model (v2.1.267); 6–8 s with hooks, plugins and MCP (v2.1.92); up to 143 s under launchd. One unreproduced Linux test measured 10.1 s per fresh turn vs 2.2 s in a long-lived process. `agy -p`: 5–10 s round trip and about 4 s to first streamed line (v1.0.x, mid-2026). With `--restricted`, Atlas's chat turns are probably near the low end.

### 6.2 Tokens, cache and the ledger
- **A long-running session will not cut tokens.** Claude's prompt cache is on the server and already works across separate `-p --resume` runs. `-p`, SDK and interactive turns share a one-hour cache on a subscription within plan limits. Permission-mode switches don't break the cache. `-p` and the SDK draw on plan limits the same way; cached re-reads still count.
- **Check the ledger first.** Anthropic's headless docs: a run that continues a conversation with `--resume` "reports the conversation's whole total, earlier runs' spend included". If Atlas adds each turn's `modelUsage`, a 20-turn session is counted about ten times over; the 11.3M figure (session `c35d3b8e`) may be inflated. agy's stdin-streaming `usage` is also cumulative per process. Fix: store per-turn deltas (this envelope minus the last one for the same session).
- **If the figure is real, look for cache rebuilds.** About 2.6M uncached tokens means the prefix was rebuilt several times. The cause specific to this design: per-turn launches let a Claude Code auto-update land between turns, and an upgrade changes the system prompt. Others: idle gaps over an hour, model aliases resolving differently, role calls from different folders building their own prefixes. Log `cache_creation_input_tokens`, `cache_read_input_tokens`, `ephemeral_1h_input_tokens`, CLI version and resolved model per request.
- **agy:** no documented caching; quota is per model group with five-hour and weekly windows and "correlates with the amount of work done by the agent". ACP saves wall-clock time, not quota. Since 1.5.2 `-p` no longer fires a background title request. Each supervisor call is a full agent run.
- A high cache-hit rate is also Atlas's best evidence that it behaves like ordinary Claude Code (Anthropic's April 2026 harness restrictions were about poor cache efficiency).

### 6.3 Corrections to §1, §2 and §4
- **agy modes (§1, §2):** `default` (also called `request-review`), `auto`, `accept-edits` and `plan` are all valid `--mode` values; `--permission-mode` is not. Plan mode works by adding a `/plan` prefix to prompts, so `--disable-slash-commands` plausibly switches it off: **agy supervisors may not be read-only today.** Use permission deny rules (a read-only settings file) or drop `--disable-slash-commands`.
- **agy `--conversation`:** before 1.5.20 an unknown ID silently started a new conversation and exited 0. Floor 1.5.20 for `-p`.
- **`agy acp` (since 1.5.0):** loads, resumes, lists and closes sessions; `session/resume` reopens without replaying history (prefer it over `session/load`); live Allow/Deny pauses the turn; a prompt sent mid-turn steers it; `session/cancel` closes open tool calls; model and thinking pickers; switch to auto mode (1.5.4); MCP servers in `session/new`, but HTTP MCP needs `agy acp --process-per-session`. 1.5.15 fixed turn ends, cancel cleanup and returns -32002 for unknown sessions: **floor 1.5.15 for ACP.** Mode IDs are undocumented: read them from `session/new`. Latest release found: 1.5.20 (29 Nov 2026); t3code recommends 1.5.22+, so check the installed version.
- **Which models a custom ACP client gets is contested:** the ACP doc limits third-party models to named IDEs; the 1.5.1 changelog says every model on the account goes to every ACP client. The `session/new` model list on the Mac settles it.
- **agy stdin streaming** (`--input-format stream-json`) can't approve or switch modes: closed, use ACP.
- **`google-antigravity` Python SDK** (0.1.24, alpha): sessions, streaming, approvals, MCP, skills, but sign-in is a Gemini API key or Vertex only: not the subscription. Not an option for chat.
- **Claude SDK options (§4 Claude item 1):**
  - `setting_sources` defaults to all sources. `["user","project","local"]` runs project hooks and `.mcp.json` servers without a trust prompt; fine for the owner's repos, otherwise `["user"]` or `[]`. To keep today's `--restricted` isolation, pass `[]` (whether the SDK can reproduce `--restricted`/`--safe-mode` exactly is unverified).
  - `can_use_tool` fires only when the permission flow falls through to a prompt. In "ask" mode use `default` and leave Edit/Write out of `allowed_tools`, or edits never reach Atlas's approval prompt.
  - Set `max_buffer_size=64*1024*1024` (default 1 MB breaks on large reads/edits), `cli_path` to the binary Atlas resolved (the SDK otherwise uses its own bundled CLI; wheels are 79–166 MB), pin the SDK version (8 releases in 12 days in November), add an idle release and reconnect with `resume` after `ProcessError` or a hang. Don't break out of message iteration early.
  - Useful extras: `set_model`, `set_permission_mode`, `get_context_usage()`, `RateLimitEvent` (`utilization`, `resets_at`), `create_sdk_mcp_server` (in-process tools).
- **Tuned `-p` is a legitimate stopping point** if the SDK dependency is unwanted: `--output-format stream-json --verbose --include-partial-messages` for streaming, SIGINT for a clean interrupt, `--permission-prompt-tool` for approvals. It still pays a launch per turn (plus up to `MCP_TIMEOUT`, 30 s, when an MCP server is attached) and can't steer.
- **claude-agent-acp** (`@agentclientprotocol/claude-agent-acp` 0.75.1) adds Node and a second protocol over the same SDK; its ACP v2 mode can't steer. No gain over `ClaudeSDKClient`.

### 6.4 Process and binary handling
- **Esc today loses the turn.** A `claude -p` stopped with SIGTERM records no result for the turn in progress; SIGINT ends it cleanly. Killing only the child leaves MCP servers running. Spawn with `start_new_session=True`, send SIGINT, then SIGTERM to the group, then SIGKILL; forward Ctrl+C (the child no longer receives it). t3code also polls the process tree because `setsid` children leave the group.
- **agy traps:** pass `stdin=DEVNULL` when the prompt is a flag (stdin hang, issue #76); judge success by JSON `status == "SUCCESS"` (soft-denied runs exit 0).
- **Find each binary once per run, not per call.** Ladder: explicit override, `shutil.which`, `~/.local/bin`, `/opt/homebrew/bin`, `/usr/local/bin`, npm/nvm folders (Omnigent's `resolve_cli_binary` is a Python model). Cache the realpath and version; `stat` the realpath before each spawn and re-probe only if it changed (t3code detects updates under a live session this way). Read `system/init` `capabilities` instead of comparing version strings.
- **Pin per session.** `~/.local/bin/claude` is a symlink into `~/.local/share/claude/versions/`; updates apply on the next start. Spawn the cached realpath, set `DISABLE_AUTOUPDATER=1` in the child, consider `autoUpdatesChannel: "stable"`, resolve model aliases once. Whether the realpath survives a terminal `claude update` mid-session needs a test.
- **Biggest outside risk:** Anthropic says `--bare` "will become the default for `-p` in a future release", and bare mode never reads OAuth or `CLAUDE_CODE_OAUTH_TOKEN`. Every Atlas `-p` call (role calls included) could stop authenticating on that upgrade; whether SDK sessions follow is not stated. Never pass `--bare`; smoke-test subscription auth after each deliberate upgrade.

### 6.5 Workspace (refines cross-cutting item 2)
- Today's copy is correct (the agent never touches the real folder; the fixed copy path keeps `--resume` working) but costly, loses build state and `.git` each turn, and **cannot host a live session**, which needs a working directory that outlives the turn.
- **Worktree from HEAD edits stale code.** `git stash create` drops untracked files. Build the base from a temp-index snapshot: with a temporary `GIT_INDEX_FILE`, `git read-tree HEAD`, `git add -A`, `git write-tree`, `git commit-tree`; store under `refs/atlas/sessions/<id>/base`; `git worktree add --detach --lock` at a stable path. Standard plumbing, not a documented recipe: needs tests. The same snapshot gives per-turn checkpoints in every mode.
- **Per turn:** sync the user's real-folder edits into the worktree, snapshot before and after, show that diff, check the touched real paths still match the base, apply with `git apply --3way`. This replaces the two full hash passes.
- **Bites:** dependencies (cloning `node_modules` with `cp -c` cut one repo from about 50 s / 3.9 GB to about 4 s / 170 MB); `.venv` is not relocatable and editable installs point back at the real folder (use a per-worktree venv, e.g. `uv sync`); `.env` needs an opt-in, `.worktreeinclude`-style list; cap and sweep worktrees (one Cursor user hit about 140 GB in a week; Codex keeps 15); the agent shares the real `.git` (use detached HEAD and approval rules for git commands).
- **Don't use `claude --worktree`:** it branches from the remote default branch, checks out only tracked files, and `-p` runs leave worktrees behind. agy has no worktree feature.
- **Real-folder mode needs Atlas-owned checkpoints first:** Claude's `/rewind` misses shell-command and most subagent edits; agy's `/rewind` always reverts files.
- **Non-git folders:** a persistent APFS clone (`cp -c -R`, same volume only) with a modification-time and size manifest instead of full hashing; optionally a shadow `GIT_DIR` under `~/.atlas` for snapshots.
- Session scoping: Claude keys transcripts by working directory but `--resume <id>` searches other projects; agy scopes conversations to the working directory (resume by ID from another folder is undocumented).

### 6.6 Five amendments to §4 and §5
1. **Tokens:** don't sell the move as a token saving. The ledger fix (6.2) and the cache-miss hunt are their own workstream and pay off whatever the driver.
2. **Worktrees:** build from the temp-index snapshot (6.5), not HEAD; handle deps, `.venv`, include list, user-edit sync, caps; never `claude --worktree`. Atlas checkpoints come before real-folder live mode.
3. **MCP server:** host it inside the Atlas process, not as a stdio child (which can't reach Atlas's approval prompt or session state): streamable HTTP on `127.0.0.1` with a per-session bearer token for `-p` and agy (agy needs `--process-per-session`), and `create_sdk_mcp_server` tools for the Claude live session. Keep agy's tools to search and approved commands; a supervisors or hand-off tool that loops agy back into other models drifts toward Google's "raw model proxy for an external agent loop" wording.
4. **SDK settings:** set every option deliberately (6.3): explicit `setting_sources`; Edit/Write out of `allowed_tools` in ask mode; 64 MB buffer; `cli_path`; pinned SDK; idle release and reconnect.
5. **Order:** process safety and version policy move to the front (they fix real bugs today and protect every later phase from the `--bare` flip).

### 6.7 Revised order (replaces §5)
**Phase 0: measure (on the Mac).**
- Ledger: three `claude -p --resume` turns with a one-line prompt; compare `modelUsage` and `total_cost_usd` across envelopes. Repeat with two `agy -p --conversation` turns.
- Time split: `which`, `--version`, spawn to first byte, model time, copy, each hash pass, diff; `hyperfine 'claude --version'` and `'agy --version'`.
- Cache: log the per-request cache fields above.
- Conformance probe in `atlas doctor --conformance`: CLI versions; `agy acp` `initialize` (`agentCapabilities`, `agentInfo`) and `session/new` (modes, config options, models); SDK option parity.

**Phase 1: ten fixes, no redesign.**
- P1.1 Resolve each binary once per run (ladder in 6.4); cache realpath and version; floors Claude ≥ 2.1.248 (for `--restricted`), agy ≥ 1.5.20.
- P1.2 Pin per session: spawn the cached realpath, `DISABLE_AUTOUPDATER=1`, resolve model aliases once.
- P1.3 `start_new_session=True`; Esc = SIGINT, about 5 s, SIGTERM to the group, then SIGKILL; forward Ctrl+C; always drain stderr. (Overlaps item 18 / `HARNESS_QUICK_WINS_DESIGN.md`.)
- P1.4 `stdin=DEVNULL` for agy when the prompt is a flag; for `claude`, write the prompt and close stdin.
- P1.5 Judge agy by JSON `status`; surface soft-deny notices; `--print-timeout` on agy role calls; handle exit code 3.
- P1.6 Role calls: `--no-session-persistence` for Claude; never `--resume` the chat session (two writers lose messages); fix agy plan mode vs `--disable-slash-commands`; handle missing `structured_output`.
- P1.7 Run read-only role calls from one stable folder with identical flags (shared cached prefix).
- P1.8 Chat output to `stream-json` now (Claude `--verbose --include-partial-messages`); render deltas; read `system/init` and `api_retry`.
- P1.9 Byte-identical flags every turn; never change `--tools` mid-session (not restored on resume).
- P1.10 Quota and auth discipline: on a Claude limit or agy "Individual quota reached", stop calls to that vendor until the reset, no retries, no second account; cap parallel agy calls (a user was suspended on 1 Dec after a burst of local ACP sessions; reinstatement is one-time); never `--bare`; auth smoke test after upgrades.

**Phase 2: workspace foundation.** Atlas checkpoints (temp-index snapshots under `refs/atlas/...`, or a shadow `GIT_DIR` for non-git folders) so `/rewind` restores files; make the per-session workspace persistent at its current stable path; create it with `cp -c -R`; replace the hash passes with a modification-time and size manifest; exclude reference folders such as `.t3code_ref/`. Risks: sync bugs; pruning snapshot refs.

**Phase 3: in-process Atlas MCP** (amendment 3), wired into today's `-p` turns with `--mcp-config` and optionally `--permission-prompt-tool` for ask mode. Gives harness chat commands and tests before the SDK. Risks: MCP wait per spawn while on `-p`; open localhost port without the token.

**Phase 4: Claude live session.** `ClaudeSDKClient` with amendment 4's options, `include_partial_messages`, `interrupt()` plus drain on Esc, `RateLimitEvent` in the status line, the Phase 3 handlers as SDK MCP tools, idle release, reconnect with `resume`. Risks: `--restricted` parity, SDK churn, buffer and hang failures, the `--bare` flip.

**Phase 5: agy ACP chat driver.** Reuse `harnesses/acp.py`; `agy acp --sandbox` (+ `--process-per-session` for HTTP MCP); one session per Atlas session with `session/resume`; `session/request_permission` to Atlas's approval rail; `session/cancel` on Esc; mode and model IDs from `session/new`; floor 1.5.15. Lowest terms risk. Phases 4 and 5 can swap if piloting on the smaller change is preferred.

**Phase 6: opt-in snapshot worktrees and usage.** Worktree mode from 6.5; usage display from `RateLimitEvent` and quota errors; `CLAUDE_CONFIG_DIR` per account.

### 6.8 Open questions that need the Mac
| Question | Test | Gates |
| :--- | :--- | :--- |
| Is `modelUsage` (and agy `usage`) cumulative on resume? | Phase 0 three-turn test | Ledger fix |
| Does spawning the cached realpath survive a terminal `claude update`? | Update mid-session, take another turn | P1.2 |
| Does SIGINT to `claude -p` record a clean interrupt that `--resume` continues? What does `agy -p` do on SIGINT? | Interrupt a long turn, then resume | P1.3 |
| Can `ClaudeSDKClient` reproduce `--restricted`/`--safe-mode`? Does it authenticate on the subscription with keys stripped, with `cli_path` and with the bundled CLI? | Probe `system/init` auth source and tool list | Phase 4 |
| Does `rate_limit_event` appear in raw `stream-json` or only through the SDK? | Watch a stream near a limit | P1.8, Phase 4 |
| Which mode IDs, models and config options does `agy acp` return? Can it resume a conversation made by `agy -p`? Does a stdio MCP server work without `--process-per-session`? How do expired logins and quota surface? | Conformance probe | Phase 5 |
| Does `agy -r <id>` find a conversation from another folder? Does agy detect the main checkout from a worktree? | Two-folder test | Phases 2, 6 |
| Do tests in a worktree import the worktree's code with `pip install -e .`? | Run the Atlas suite in a worktree | Phase 6 |
| Which agy version is installed (1.5.20 latest found; t3code recommends 1.5.22+)? | `agy --version` | All agy floors |

### 6.9 Fit with vendor rules (from the 2026-12-05 terms research)
- Today's `-p` per turn: documented scripted use (Anthropic); headless mode permitted by name (Google).
- Live sessions: same unmodified binary; plan sign-ins documented for the SDK, product builders told to use API keys (Atlas has no users, so neutral; `cli_path` to the owner's install keeps "unmodified Claude Code binary" literally true). `agy acp` is permitted by name ("wrapping it with a third-party user interface (e.g., via agent client protocol)") and is the lowest-risk agy mode.
- Parallel supervisor JSON calls: not prohibited by Anthropic (shared limits); closest of all Atlas's calls to Google's undefined "raw model proxy" clause.
- Never read OAuth tokens or call quota endpoints directly (both vendors prohibit it).
