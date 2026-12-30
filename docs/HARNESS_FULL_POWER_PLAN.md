# Atlas: give each harness its full power (what to borrow from t3code) (2026-12-04)

> **Consolidated Active Roadmap (Updated 2026-12-07, `HEAD` `fcc07c3`):** As of `2026-12-07`, this document is Atlas's **single canonical active harness & architecture roadmap**. It:
> - consolidates [docs/HARNESS_QUICK_WINS_DESIGN.md](HARNESS_QUICK_WINS_DESIGN.md) (Items 16 & 18 folded into §6.7 / §8; Item 19 already shipped),
> - extracts the remaining live backlog from [docs/HARNESS_UPGRADE_BUILD_PLAN.md](HARNESS_UPGRADE_BUILD_PLAN.md) (paused C4 skills metadata, unclosed ADR 0002 A6 parallel read batching in chat, selective Wave 5 MCP client / `atlas acp` server),
> - supersedes the historical [docs/HARNESS_PLAN.md](HARNESS_PLAN.md) (whose spec-to-app pipeline was removed 2026-12-03),
> - incorporates code-verified patterns from `pingdotgg/t3code` and `xai-org/grok-build` (§7),
> - adds measured **Fast / More Reliable / Look Better** upgrades (§8), the `improve-codebase-architecture` deepening candidates (§9), and links the standalone `curl -fsSL` installer design in [docs/BINARY_DISTRIBUTION_DESIGN.md](BINARY_DISTRIBUTION_DESIGN.md) (§10).
>
> **Update (2026-12-12):** the `/plan` review upgrade is built (not committed yet): plan-shaped reviews with role and platform lenses, a `## Requirements` table in every plan, a coverage check after the revision and `## Review status` in `PLAN.md`. Design: [PLAN_REVIEW_UPGRADE_DESIGN.md](PLAN_REVIEW_UPGRADE_DESIGN.md).
>
> **Update (2026-12-17):** the Claude live session is built ([CLAUDE_LIVE_SESSION_DESIGN.md](CLAUDE_LIVE_SESSION_DESIGN.md)); a steer sent during a text-only turn turned out to be answered as a turn of its own, which the design handles with `--replay-user-messages`. Still open: the long-lived `agy acp` driver, Phase 0 and usage limits.
>
> **Update (2026-12-18):** typing a steer while a Claude turn runs is built (item 14; [STEER_INPUT_DESIGN.md](STEER_INPUT_DESIGN.md)): the draft shows on the working line and `[queued]` until Claude echoes it.
>
> **Status (2026-12-09):** Phases 1–4 of §11 are built, plus Phase 5 below (work in the user's folder: trusted folders, sandbox `/plan` builds, effort levels, activity-based turn limits; commit `27a5ee2`). Still open: the Claude live session and a long-lived `agy acp` driver (§6.7 Phases 4–5), the Phase 0 Mac measurements, and the Mac checks listed in [ROADMAP.md](../ROADMAP.md).
>
> **Previous update (2026-12-05):** research checked this plan against current vendor docs and other orchestrators. The plan holds with five amendments; §6 has all the findings, corrects §1–§2 (agy modes, read-only supervisors), refines §4, and replaces the order in §5 (Phase 0 measure, Phase 1 ten quick fixes, then Phases 2–6).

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
| Supervisors, `/supervise` (read-only), plan review, consolidator, skill-gen (`run_structured`) | claude: `-p --safe-mode --tools Read,Grep,Glob\|"" --json-schema --max-budget-usd`; agy: `-p --mode plan --sandbox --disable-slash-commands --json-schema <file> --print-timeout` | **Right tool, two bugs.** One-shot, isolated, typed JSON. Keep, but (1) `run_structured` omits `--no-session-persistence`, and (2) `--disable-slash-commands` likely disables `agy --mode plan` (needs read-only `--settings` deny-list). |
| Chat model = Claude (`HarnessChatDriver`) | `-p --resume <id> --permission-mode acceptEdits\|plan --restricted --tools Read,Grep,Glob,Edit,Write[,Bash,WebFetch] --permission-prompt-tool mcp__atlas__approve` (`fcc07c3`), cwd = a **copy** of the folder (`~/.atlas/sessions/<id>/harness-workspaces/<model>`, re-copied and emptied every turn) | **Partially unlocked (`fcc07c3`), still boxed in.** Live command/web approvals (`approval_bridge.py` + `approval_mcp.py`) and `/add-dir` shipped on 2026-12-05, but `--restricted` still skips user/project skills, plugins, MCP servers, and `CLAUDE.md`; no streaming (spinner until final JSON); Esc kills the child without process-group SIGINT teardown; per-turn `shutil.copy2` + unpruned `rglob` hashing burn ~4s/turn on big repos. |
| Chat model = agy | `-p --conversation <id> --mode accept-edits\|plan --sandbox [--settings <session-rules>]`, same copy | **Partially unlocked (`fcc07c3`), still boxed in.** Session command approvals via `--settings`, `/add-dir`, and JSON `status` / soft-deny notices shipped, plus `ACP_PRESETS_WITHOUT_CLIENT_WRITES` (`item 19`), but still no streaming (`stream_json=True` is never passed and `proc.communicate()` buffers), no live per-call approvals, and slow per-turn copy/hash. |
| Hand-off (`run_workspace_task`) & full-access `/supervise` | claude: `-p --safe-mode --permission-mode acceptEdits --restricted --tools …Edit,Write --no-session-persistence` (plus `Bash,WebFetch` + approval bridge in full-access `/supervise`); agy: `-p --mode auto --sandbox` in a temp copy | Fine as a sandboxed fixer / parallel supervisor copy. |
| Knowledge, supervisors for harness models | Only pasted as text before the message | Claude/agy still cannot **call** `search_qdrant`, `search_brain`, or `consult_supervisors` as MCP tools the way Gemma calls local tools. |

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
> **Design fork to resolve (§12 Decision #1):** Below originally proposed `ClaudeSDKClient` (`claude-agent-sdk`). On `2026-12-05`, [SUPERVISE_SESSION_DESIGN.md](SUPERVISE_SESSION_DESIGN.md#L83) recorded the owner's choice for Claude approvals as *"B, the prompt-tool bridge, no Agent SDK"*, and `approval_bridge.py` + `approval_mcp.py` shipped in `fcc07c3`. Before Phase 4 starts, confirm whether to stay SDK-free via long-lived `claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages --permission-prompt-tool` or revisit `ClaudeSDKClient`.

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
2. **Worktrees:** build from the temp-index snapshot (6.5), not HEAD; handle deps, `.venv`, include list, user-edit sync, caps; never `claude --worktree`. Atlas checkpoints come before real-folder live mode. *(Both done: checkpoints 2026-12-07; real-folder live mode is the trusted folder, 2026-12-07, [FOLDER_TRUST_DESIGN.md](FOLDER_TRUST_DESIGN.md).)*
3. **MCP server:** host it inside the Atlas process, not as a stdio child (which can't reach Atlas's approval prompt or session state): streamable HTTP on `127.0.0.1` with a per-session bearer token for `-p` and agy (agy needs `--process-per-session`), and `create_sdk_mcp_server` tools for the Claude live session. Keep agy's tools to search and approved commands; a supervisors or hand-off tool that loops agy back into other models drifts toward Google's "raw model proxy for an external agent loop" wording.
4. **SDK settings:** set every option deliberately (6.3): explicit `setting_sources`; Edit/Write out of `allowed_tools` in ask mode; 64 MB buffer; `cli_path`; pinned SDK; idle release and reconnect.
5. **Order:** process safety and version policy move to the front (they fix real bugs today and protect every later phase from the `--bare` flip).

### 6.7 Revised order (replaces §5; status audited against `HEAD` `fcc07c3` on 2026-12-07)
**Phase 0: measure (on the Mac).**
- Ledger: three `claude -p --resume` turns with a one-line prompt; compare `modelUsage` and `total_cost_usd` across envelopes. Repeat with two `agy -p --conversation` turns.
- Time split: `which`, `--version`, spawn to first byte, model time, copy, each hash pass, diff; `hyperfine 'claude --version'` and `'agy --version'`. *(Baseline CLI/fs measurements already reproduced on `.venv` in §8.1.)*
- Cache: log the per-request cache fields above.
- Conformance probe in `atlas doctor --conformance`: CLI versions; `agy acp` `initialize` (`agentCapabilities`, `agentInfo`) and `session/new` (modes, config options, models); SDK option parity.

**Phase 1: ten fixes, no redesign (plus folded Quick Wins 16 & 18).**
- P1.1 **Done (`2026-12-07`):** Binary `--version` cached per `(realpath, mtime_ns, size)` (`harnesses/process_group.py:cached_binary_version`), non-PATH fallback ladder (`~/.local/bin`, `/opt/homebrew/bin`, `/usr/local/bin`) shipped in `resolve_cli_binary`, and non-fatal version floor warnings (`HARNESS_MIN_VERSIONS` / `check_version_floor`) surfaced by `atlas doctor` (Claude ≥ 2.1.248, agy ≥ 1.5.20, acp:agy ≥ 1.5.15).
- P1.2 **Done (`2026-12-07`):** `DISABLE_AUTOUPDATER=1` set in `_claude_env()`; remaining: spawn cached realpath + resolve model aliases once.
- P1.3 **Done (`2026-12-07`, folded Quick Win 18):** Extracted shared `harnesses/process_group.py` (`spawn_in_group` with `start_new_session=True`, `stop_group` sending `SIGINT → SIGTERM(pgid) → SIGKILL`, plus PID/pgid/start-time registry at `~/.atlas/harness-pids.jsonl` reaped at TUI startup & `atlas doctor --reap`); wired into `claude_code.py`, `antigravity.py`, and `acp.py`.
- P1.4 **Done (`fcc07c3`):** `stdin=DEVNULL` for `agy` when the prompt is a flag (`antigravity.py:162`); for `claude`, write the prompt and close stdin (`claude_code.py:204,215`).
- P1.5 **Done (`2026-12-07`):** JSON `status` checks, soft-deny notices, `--print-timeout` (`fcc07c3`), plus explicit exit-code-3 handling in `_agy_failure`.
- P1.6 **Done (`2026-12-07`):** Added `--no-session-persistence` to `ClaudeCodeAdapter.run_structured` and `_READ_ONLY_SETTINGS` deny-list to read-only `AntigravityCLIAdapter.run_structured` (`allow_changes=False, cwd!=None`); never `--resume` the chat session; handle missing `structured_output`.
- P1.7 Run read-only role calls from one stable folder with identical flags (shared cached prefix).
- P1.8 **Done (`2026-12-07`):** Incremental line streaming + meta events shipped (`run_streaming_lines`, Claude `--output-format stream-json --verbose --include-partial-messages` + `_parse_claude_stream_event` + `_parse_claude_stream_meta_event`, `agy` `--output-format stream-json` + `_extract_agy_stream_delta` + `_extract_agy_stream_event`, `LiteLLMTransport(stream=True)`, and `on_text_delta`/`on_event` wired in `HarnessChatDriver`/`app.py` with live tool/subagent rows and retry notices).
- P1.9 Byte-identical flags every turn; never change `--tools` mid-session (not restored on resume).
- P1.10 **Partial-done (`2026-12-07`):** `VendorQuotaGuard` cooldown circuit-breaker and per-loop `agy_concurrency_slot(max_parallel=2)` cap shipped in `harnesses/quota_guard.py` and wired into `claude_code.py`/`antigravity.py`; never pass `--bare`; remaining: auth smoke test after upgrades.
- **Quick Win 16 — Done (`2026-12-07`):** Claude `--resume` not-found fallback — `CLAUDE_CONVERSATION_NOT_FOUND = "No conversation found with session ID:"` in `claude_code.py`, one-shot retry without `--resume` returning `resumed_fresh=True` on `HarnessInvocationResult`, and notice in `HarnessChatDriver.run_turn`.

**Phase 2: workspace foundation.** Atlas checkpoints (temp-index snapshots under `refs/atlas/...`, or a shadow `GIT_DIR` for non-git folders) so `/rewind` restores files; make the per-session workspace persistent at its current stable path; create it with `cp -c -R`; replace both unpruned `root.rglob("*")` walks (`harnesses/base.py:293`, `verify.py:113`) with shared `os.walk` pruning + a `(size, mtime_ns)` manifest; exclude reference folders such as `.t3code_ref/`. Risks: sync bugs; pruning snapshot refs.

**Phase 3: in-process Atlas MCP (partial overlap with `fcc07c3`).** Live Claude approvals (`approval_bridge.py` + `approval_mcp.py`, `--permission-prompt-tool mcp__atlas__approve`) shipped in `fcc07c3`. Remaining: host an in-process Streamable HTTP MCP server on `127.0.0.1` with a per-session bearer token exposing `search_qdrant`, `search_brain`, `read_brain_note`, and (for Claude) `consult_supervisors`, wired into `-p` turns via `--mcp-config`. Risks: MCP wait per spawn while on `-p`; open localhost port without token.

**Phase 4: Claude live session.** Either `ClaudeSDKClient` (with amendment 4's options) OR SDK-free long-lived `claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages --permission-prompt-tool` (per §12 Decision #1): `include_partial_messages`, `interrupt()` plus drain on Esc, `RateLimitEvent` in the status line / `/usage`, Phase 3 handlers as MCP tools, idle release, reconnect with `resume`. Risks: `--restricted` parity, SDK churn (if SDK chosen), buffer and hang failures, the `--bare` flip.

**Phase 5: agy ACP chat driver.** Reuse `harnesses/acp.py` (currently `resolve_harness_model` at `tui/models.py:113-156` rejects `acp:<preset>`, and `acp.py:1002-1004` auto-answers `session/request_permission`); `agy acp --sandbox` (+ `--process-per-session` for HTTP MCP); one session per Atlas session with `session/resume`; `session/request_permission` to Atlas's approval rail; `session/cancel` on Esc; mode and model IDs from `session/new`; floor 1.5.15. Lowest terms risk. Phases 4 and 5 can swap if piloting on the smaller change is preferred.

**Phase 6: opt-in snapshot worktrees, usage & account profiles.** Worktree mode from 6.5; usage display from `RateLimitEvent`, `agy usage --json`, and quota errors (`/usage`); `CLAUDE_CONFIG_DIR` per account.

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

---

## 7. Borrowed Engineering Patterns: `pingdotgg/t3code` & `xai-org/grok-build` (Code-Verified 2026-12-07)

Both repositories were inspected directly on 2026-12-07 alongside Atlas's `HEAD` (`fcc07c3`). We borrow concrete reliability, speed, TUI polish, and packaging mechanisms while keeping Lungisi/Atlas's core design intact.

| Dimension | `pingdotgg/t3code` | `xai-org/grok-build` | Borrow for Atlas |
| :--- | :--- | :--- | :--- |
| **Harness & State** | Pure decision + transactional outbox (`Orchestrator.ts` → `EventSink.ts` → `EffectWorker.ts`); `ProviderRuntimeRecoveryService.ts`; `ProviderCommitBatch.ts` snapshot coalescing; `LiveStreamBudget.ts` | Actor `SessionActor` (`xai-grok-shell`); preflight + two-pass + error-recovery compaction (`compaction.rs`); per-attempt `DoomLoopSignalCollector` (`doom_loop.rs`, `doom_loop_recovery.rs`) | Separate pure state/event decisions from post-commit side effects; coalesce rapid deltas before persisting/rendering; cap stream buffers; add per-attempt doom-loop clean turn replay (drop partial tool-calling turns whole). |
| **Speed & Latency** | `NodeModule.enableCompileCache`; `clonefile(2)` + 3-checkout cache (`worktreeCheckoutCache.ts`, `CheckoutCloner.ts`); `checkpointCaptureIndex.ts` scratch Git indexes + `restatIndex`; `IdleCompaction.ts` (2 min before cache TTL) | `OnceLock` HTTP clients + credential-free TLS prewarm (`prewarm.rs`); zstd JSON body compression `>=64 KiB` offloaded `>=1 MiB` (`request_compression.rs`); `git worktree add --no-checkout` + CoW/pre-warmed pools (`xai-fast-worktree`) | Prewarm API/Qdrant HTTP/TLS clients at startup; trigger auto-compaction `2 min` before prompt-cache TTL expires; use APFS `cp -c -R` / `clonefile` + scratch Git checkpoint index (`restat` instead of full re-hash); compress large JSON payloads if calling HTTP endpoints directly. |
| **Reliability & Safety** | `processRunner.ts` (uninterruptible `onSpawn`, `SIGTERM → 1s → SIGKILL`, `8 MiB` stream cap); `os-jank.ts` (`PATH` hydration preserving `__MISE_DIFF` / `FNM_MULTISHELL_*`) | `xai-crash-handler` (`sigaction` termios restore + `0600` reports pruned to 5); `terminal_restore.rs` (Kitty keyboard pop + DA1 teardown fence); `reader_thread.rs` (`250ms` bounded join); `xai-sqlite-journal` (no WAL on NFS + single `BUSY_RETRY_BUDGET`); `xai-grok-sandbox` profiles | Escalate subprocess teardown (`SIGINT → 5s → SIGTERM(pgid) → SIGKILL`) + pid registry; hydrate login-shell `PATH` without breaking `mise`/`fnm`; run signal/panic-safe terminal restore with DA1 fence & bounded `/quit` joins; check FS type before SQLite WAL if introduced; keep Seatbelt + `PolicyRail` + optional Linux `bwrap`/`landlock`. |
| **TUI & Visual Polish** | WASM Markdown islands (`wordsHast.ts`); Ghostty VT headers | `sticky.rs` pinned prompt headers; `anchor_on_fold`; `terminal` transparent theme (zero bg fills, ANSI bright-black idle borders, reverse-video selection); `Truecolor → 256 → 16` quantization; 5s OS light/dark + `COLORFGBG`/OSC 11; OSC 12/112 cursor tint; debounced resize; background highlight/Mermaid workers; `event_loop_stall.rs` | Reuse `record_expandable()` (`Ctrl+O`) for compact `+N/-M` edit/diff blocks; add `terminal` transparent theme + capability quantization + optional OS light/dark sync; debounce resize redraws; move heavy syntax highlighting off the render tick; add `/usage` bars & turn footer cache-hit %. |
| **Binary & Install UX** | `scripts/install.sh` (TTY `stderr` progress, `1s/2s/4s` bounded retry avoiding `curl --retry` unbounded `Retry-After`, exit `44` on `404`, SHA-256); Node SEA + `npm-launcher/t3.mjs` sharing `~/.t3/runtime/versions/<ver>` (`5s` grace inside `launchd` `ExitTimeOut`) | `curl -fsSL https://x.ai/cli/install.sh \| bash` + `install.ps1`; `xai-grok-update` (blocking/background updates, version-cache freshness, download GC) | Ship `scripts/install.sh` + shared versioned runtime `~/.atlas/runtime/versions/<ver>` + SHA-256 verification + TTY-only `stderr` progress + bounded retry + `atlas update` / `atlas uninstall` ([BINARY_DISTRIBUTION_DESIGN.md](BINARY_DISTRIBUTION_DESIGN.md)). |

### Explicitly Skipped (Preserving Lungisi / Atlas Core Design)
- **Skip from `t3code`:** Electron desktop app, iOS/Android mobile apps, Cloudflare/T3 Connect remote relay server, Node/TypeScript Effect monorepo.
- **Skip from `grok-build`:** Rust rewrite, Tokio actor engine, mandatory fullscreen alt-screen default (keep Atlas's scrollback-native TUI default; any fullscreen modal remains strictly opt-in), E2B cloud containers, Rhai scripting, voice/video generation.
- **Keep Atlas invariants intact:** terminal-first, local-first hybrid (`<=14B` Gemma 4 on LM Studio → Ollama, `<15` tools) + Claude Code + `agy` + opt-in OpenRouter (`fallback: router`), plain async Python + strict Pydantic v2 (ADR 0001, zero agent frameworks, zero code-RAG), parallel `/supervise` + blind merge, `PLAN.md → review → revise → build`, Qdrant/Obsidian brain, and honest cost telemetry.

---

## 8. Expanded Improvements: Fast, More Reliable, Look Better (Verified on `HEAD` `fcc07c3`)

### 8.1 Fast (Reproduced Local Benchmarks on `.venv`)
Measured directly on 2026-12-07 (before → after Phase 1):
- `atlas --help` (subprocess): **1,847.8 ms → 36.0 ms** (**51× faster**)
- `import atlas.cli`: **1,042.9 ms → 34.5 ms** (**30× faster**; `litellm` no longer imported eagerly)
- `harnesses/base.py` `snapshot_file_hashes(Path("."))` (485 files): **890.2 ms → 70.9 ms** (**12.5× faster**)
- `verify.py` `_iter_source_files(Path("."))` (487 files): **677.6 ms → 3.2 ms** (**211× faster**)

**Actionable Speed Track:**
1. **Done (`2026-12-07`):** Lazy-import `litellm` via PEP 562 `__getattr__` (`router.py`, `telemetry.py`, `tui/drivers.py`) and lazy subcommand imports in `cli.py` + `~/.atlas/.env` and `~/.atlas/config.yaml` resolution.
2. **Done (`2026-12-07`):** Replaced unpruned `root.rglob("*")` walks with pruned `os.walk` AND added `WorkspaceHashManifest` (`(size, mtime_ns, sha256)`) in `workspace_checkpoints.py`.
3. **Partial-done (`2026-12-07`):** Shipped macOS APFS `clonefile(2)` CoW cloning (`clone_file_fast`), temp-index Git checkpoints (`WorkspaceCheckpointStore`), and detached snapshot worktrees (`create_session_worktree`) in `workspace_checkpoints.py` + `handoff.py`; opt-in chat worktree wiring remains.
4. **Partial-done (`2026-12-07`):** Cached `--version` + `DISABLE_AUTOUPDATER=1` + non-PATH `resolve_cli_binary` fallback shipped.
5. **Done (`2026-12-07`):** Real incremental streaming (`stream-json` for Claude & `agy`, `stream=True` in `LiteLLMTransport`, live tool/subagent rows).
6. **Done (`2026-12-07`):** Parallel read-tool batching in chat (`PARALLEL_SAFE_CHAT_TOOLS` in `DispatchToolExecutor` + `drivers.py`, closing ADR 0002 A6).
7. **Done (`2026-12-07`):** Auto-knowledge latency guard: `embed_query_gemini` LRU/TTL cache, `3.0s` auto-context timeout cap, and 60s Qdrant-down circuit-breaker cooldown (`knowledge.py`).
8. **Startup HTTP client reuse & TLS prewarm + cache-aware idle compaction:** Reuse `httpx.AsyncClient` and prewarm configured API/Qdrant origins credential-free (`grok-build` `prewarm.rs`); trigger auto-compaction `2 min` before Claude's prompt-cache TTL expires (`t3code` `IdleCompaction.ts`).

### 8.2 More Reliable
1. **Orphan-proof process groups & pid reaper** (folded Quick Win 18 / P1.3: `harnesses/process_group.py`).
2. **True read-only `agy` supervisors:** Replace `--mode plan` + `--disable-slash-commands` (`supervisors.py:305-314`, `antigravity.py:734`) with a read-only `--settings` deny-list file.
3. **Role call `--no-session-persistence`:** Add to `ClaudeCodeAdapter.run_structured` (`claude_code.py:574-585`, P1.6).
4. **Claude `--resume` not-found fallback** (folded Quick Win 16).
5. **Fix cumulative `modelUsage` ledger double-counting** once Phase 0 3-turn Mac test confirms envelope semantics (§6.2).
6. **File-restoring `/rewind --files` (`Done 2026-12-07`):** `WorkspaceCheckpointStore` captures temp-index Git checkpoints (`refs/atlas/sessions/<id>/turn-<n>` or shadow `GIT_DIR` for non-git folders) pre-turn, and `/rewind <n> --files` restores workspace files cleanly (default `/rewind [n]` keeps conversation-only behavior).
7. **Vendor quota circuit-breaker + parallel `agy` cap (`Done 2026-12-07`):** `VendorQuotaGuard` + `agy_concurrency_slot(max_parallel=2)` in `harnesses/quota_guard.py`.
8. **Signal/panic-safe terminal restore & bounded `/quit`:** Shared teardown restoring `termios`, popping Kitty keyboard flags once, fencing with DA1, and bounding stdin/stdout reader joins to `~250ms` (`grok-build`).
9. **Shell env hydration + doom-loop clean replay:** Preserve `__MISE_DIFF` / `FNM_MULTISHELL_*` when hydrating login-shell `PATH` (`t3code` `os-jank.ts`); drop incomplete/looping tool turns whole on doom-loop retry (`grok-build` `doom_loop_recovery.rs`).
10. **Wire `acp:<preset>` chat routing & live permissions (`Done 2026-12-07`):** `acp:<preset>` resolution in `tui/models.py`, `HarnessChatDriver` routing via `ACPAdapter.from_config` (per-turn process with `session/resume` fallback to `session/new`, rather than one long-lived process across turns), `on_event` tool/subagent forwarding, and `session/request_permission` routed to Atlas's `ApprovalHandler` UI in `acp.py`.
11. **Prune uncalled post-pipeline dead code (Candidate 6 — `Done 2026-12-07`):** Deleted `engine/orchestrator.py`, `AntigravitySDKAdapter` + `_local_openai_proxy`, `net_guard.py`, `Claude outputs/mini_harness.py`, and the `harnesses` extra in `pyproject.toml` (keeping `LocalOpenAIAdapter` and its `check_auth()` for `atlas doctor`).
12. **Extracted live backlog from [HARNESS_UPGRADE_BUILD_PLAN.md](HARNESS_UPGRADE_BUILD_PLAN.md):**
    - *Paused C4 skills metadata:* `SkillMetadata.paths` / `requires`, `.agents/{skills,plugins}.json` and `plugin.json` discovery, `PathTriggerMatcher`, and `scripts/` / `references/` listing (aligned with `ROADMAP.md:38` portable skills repo).
    - *Selective Wave 5 (P2):* `mcp_config.json` MCP client for Gemma/local models (subject to `check_local_tool_budget`), bidirectional `atlas acp` server mode so editors (Zed, JetBrains) can host Atlas, and optional persistent shell/tmux execution.

### 8.3 Look Better (Visual & UX Polish)
1. **Compact `+N/-M` diffstat + expandable edit blocks:** Replace blunt 12k Rich diff panels (`renderer.py:644-663`) with a per-file `+N/-M` summary, per-file accept/skip on multi-file approvals, and collapsed inline edit blocks wired into existing `renderer.record_expandable()` / `Ctrl+O` (`renderer.py:665-680`).
2. **Live streamed tool & subagent rows:** Render `● Read …`, `● Edit … (+N -M)`, and nested subagent progress during Claude / `agy` turns instead of a static spinner until exit.
3. **Interactive elicitation (`AskUserQuestion` / ACP forms):** Route structured questions into `select_option()` / `select_multiple_options()`.
4. **Theme-consistent pickers:** Replace hardcoded `"bold ansigreen"` / `"ansibrightblack"` in `tui/pickers.py:120-127` with `TUITheme` tokens so `lungisi-light` and custom themes match.
5. **Interactive arrow-key picker for `atlas -r`:** Replace raw `input("Select session number...")` in `tui/app.py:3254-3265` with the fuzzy arrow-key picker used by `/resume`.
6. **`terminal` transparent theme & color quantization (`grok-build`):** Add a `terminal` theme (zero background fills so terminal transparency/images show through, ANSI bright-black borders, reverse-video selection), `Truecolor → 256 → 16` quantization, and optional OS light/dark polling (`auto`).
7. **Debounced resize, background highlight, footer & `/usage` bars:** Debounce terminal resize redraws; offload heavy syntax highlighting; show elapsed time + cache-hit % + honest cost in turn footers; add `/usage` 5-hour/weekly progress bars and `[queued]` steer toolbar badge.
8. **Headless `-p` machine output:** Add `atlas -p --output-format text|json|stream-json` for scripting/CI.

---

## 9. Codebase Architecture Deepening Candidates (`improve-codebase-architecture`)

> **Second pass (2026-12-14, Claude, `improve-codebase-architecture`).** Checked against the
> working tree at `7d6f1eb` plus the then-uncommitted `/plan` upgrade; an HTML report with
> before/after diagrams was given to the owner. What the code showed:
> - **#3 regressed.** `tui/app.py` grew from 3,143 lines right after the 12-07 split to 3,551
>   (94 methods), and `tui/ergonomics.py` from 1,299 to 2,009. Trust, sandbox, effort,
>   `/supervise` and approvals landed back in `AtlasInteractiveSession`.
> - **#1 half held.** Checkpoints and worktrees held; copy → diff → apply was copied again
>   into `plan_sandbox.py` and `drivers.py`.
> - **#2 reshaped.** The process half is in `process_group.py`; what remains is each caller
>   turning "read-only" or "full access in a copy" into vendor flags (new #6 below).
> - **#4 unchanged; #5 and #6 held.** New dead code since #6: `HarnessChatDriver.MODEL_MAP`,
>   test-only `PresetPolicy`, and unreachable `copy` / `export` entries in
>   `SessionErgonomics.handle`.
>
> New candidates, strongest first. Interfaces wait until the owner picks one.
> 1. **Working-copy module** (Strong, local-substitutable). Four flows copy, diff and apply
>    with three conflict rules. The sandbox apply checked your edits before the approval card
>    and wrote after it; that gap was fixed on 2026-12-14 in `apply_plan_sandbox`, but the
>    shape that allowed it remains. **Top recommendation.** Research on how other coding
>    agents isolate and apply edits (2026-12-14) is in the owner's brain vault:
>    `machine/projects/atlas/claude-research/coding-agent-edit-isolation.md` (summary:
>    `machine/wiki/syntheses/atlas-edit-isolation.md`).
> 2. **Chat turn module behind one driver seam** (Strong). `handle_chat_turn` (~340 lines)
>    calls three drivers with three keyword sets; `/plan` and `/goal` read the answer back
>    from history; tests patch driver classes 34 times in 14 files.
> 3. **Session workspace and permission policy** (Strong). `_real_workspace` is read in 25
>    places and the checkpoint store is rebuilt in 6. Approval answers are interpreted twice.
>    ADR 0002 B8's `ConfirmationPolicy` / `PresetPolicy` exist but chat passes
>    `NeverConfirm()`: adopt B8 as this seam or delete it.
> 4. **`/plan` flow module behind a narrow session interface** (Strong). It makes 245 `self.s.`
>    references, touching 17 private session members, and switches model through
>    `handle_slash("model")`.
> 5. **Chat model identity and selection** (Worth exploring). A positional tuple is read at 23
>    call sites, `"gemma"` is compared in 17 places, and effort levels are defined in 4 places
>    (see [MODEL_NAMES_DESIGN.md](MODEL_NAMES_DESIGN.md)).
> 6. **Harness role calls by access level** (Worth exploring). `supervisors.py` alone has
>    7 provider switches, and the agy settings file is written in 2 places.
> 7. **Typed chat settings** (Speculative). About 50 raw `chat_config().get()` reads restate
>    the YAML defaults (`[sonnet, neon-medium]` 4 times in `app.py`).
>
> **Completed from the 2026-12-14 second pass (2026-12-14 / 2026-12-15):**
> - **#1 Working-copy module (`Done`):** `src/atlas/isolated_workspace.py` ([design](ISOLATED_WORKSPACE_DESIGN.md)) unifies all four copy/diff/apply flows on one 3-way conflict rule with fail-closed TOCTOU checks inside `apply()`, cross-folder pre-validation, `.github/` preserved, and no `.venv`/`node_modules` symlinks.
> - **#4 `/plan` flow behind a narrow interface (`Done`):** `src/atlas/tui/plan_workflow.py` (`PlanWorkflow`, `PlanRunState`, `PlanHost` protocol) + `AtlasInteractiveSession.switch_model()`, `src/atlas/tui/plan_check_lint.py`, and `TerminalUI` / `ScriptedUI` (`src/atlas/tui/ui_port.py`) with zero private `sess._*` leaks, zero `handle_slash("model")` re-entry, and zero legacy `_ask`/`_confirm_yes_no` test patches.
> - **#6 Harness role calls & CLI runner (`Done`):** `HarnessDispatcher` (`harnesses/dispatcher.py`) handles structured/review/workspace dispatch, `CLIRunner` (`SubprocessCLIRunner` / `MockCLIRunner` in `process_group.py`) is the single execution path for `_run_cli`, `_run_agy`, and streaming turns, and provider capability predicates live in `engine/policy.py` and `tui/models.py`.
> - **Sensitive-path policy & dead code (`Done`):** `engine/policy.py` owns unified sensitive-path rules (`CLAUDE_SENSITIVE_READ_RULES` auto-generated, `PolicyRailSecurityAnalyzer`, `is_protected_system_path`); dead `HarnessChatDriver.MODEL_MAP`, `_ergonomics_hook`, and unreachable `copy`/`export` entries deleted.
> - **#2 Chat-turn driver seam (`Done 2026-12-30`):** `src/atlas/tui/chat_turn.py` (`ChatTurnRequest`, `ChatTurnDriver`, `ChatDriverFactory`, `execute_chat_turn`) extracts the 3-way dispatch (`LocalGemmaDriver`, `HarnessChatDriver`, `OpenRouterChatDriver`) from `AtlasInteractiveSession.handle_chat_turn`, with optional `driver_factory` injection on `AtlasInteractiveSession` ([design](ARCHITECTURE_DEEPENING_PHASE3_DESIGN.md)).
> - **#3 Session workspace & checkpoint owner (`Done 2026-12-30`):** `src/atlas/tui/workspace_state.py` (`SessionWorkspaceManager`) owns `real_workspace`, `workspace`, `checkpoints` (single `rebuild_checkpoints()` replacing all 6 rebuild sites in `tui/app.py`), git worktree lifecycle, and plan sandbox lifecycle, delegated from `AtlasInteractiveSession` properties.
> - **#5 Chat model identity (`Done 2026-12-30`):** `ModelIdentity(NamedTuple)` and `resolve_model_identity()` in `src/atlas/tui/models.py` provide typed provider predicates (`is_claude`, `is_agy`, `is_acp`, `is_gemma`, `is_openrouter`, `is_harness`) with full 3-tuple compatibility.
> - **#7 Typed chat settings (`Done 2026-12-30`):** Frozen `ChatSettings` dataclass in `src/atlas/config_loader.py` + `ModelRouter.chat_settings()` centralize every `chat:` key and default across `app.py`, `drivers.py`, and `plan_workflow.py`.

Largest files in `src/atlas/` today (snapshot before Phase 3 PR B): `tui/app.py` (3,414 L at 2026-12-15; `AtlasInteractiveSession` = 2,757 L, 68 methods), `harnesses/antigravity.py` (1,512 L), `harnesses/acp.py` (1,383 L), `tui/ergonomics.py` (1,282 L), `tui/drivers.py` (1,198 L), `tui/tools.py` (1,140 L), `harnesses/local_openai.py` (1,078 L), `knowledge.py` (1,034 L), `router.py` (1,020 L), `tui/supervisors.py` (1,016 L), `local_bootstrap.py` (949 L), `harnesses/claude_code.py` (920 L).

| # | Deepening Candidate | Strength | Dependency Category | Modules & Files Involved | ADR Notes |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Workspace Sandbox & Checkpoint Module (`Done 2026-12-07`)** | `Strong` | `local-substitutable` | `workspace_checkpoints.py`, `tui/handoff.py`, `tui/ergonomics.py`, `tui/app.py`, `harnesses/base.py`, `verify.py` | APFS `clonefile(2)`, `WorkspaceHashManifest`, temp-index Git checkpoints (`/rewind --files`), and detached snapshot worktrees. |
| 2 | **Harness Process & Session Runtime Module** | `Strong` | `local-substitutable` | `harnesses/claude_code.py`, `harnesses/antigravity.py`, `harnesses/acp.py`, `harnesses/approval_bridge.py`, `tui/drivers.py` | Unifies binary caching, process-group teardown, pid reaping, and NDJSON streaming. |
| 3 | **Decompose `AtlasInteractiveSession` & Extract UI/Slash Helpers (`Done 2026-12-07`)** | `Strong` | `in-process` | `tui/app.py`, `tui/ui_helpers.py`, `tui/slash_handlers.py`, `tui/terminal_restore.py` | Extracted composer toolbar/prompt/status helpers (`ui_helpers.py`), utility/skill-gen/worktree slash handlers (`slash_handlers.py`), and `TerminalGuard` (`terminal_restore.py`), keeping full re-exports on `tui/app.py`. |
| 4 | **Parallel Chat Read Batching / `ToolRegistry` (`Partial-done 2026-12-07`)** | `Worth exploring` | `local-substitutable` | `tui/tools.py`, `tui/drivers.py`, `harnesses/local_openai.py`, `engine/tools.py`, `engine/loop.py` | Closed unclosed **ADR 0002 A6** via `PARALLEL_SAFE_CHAT_TOOLS` in `DispatchToolExecutor`; full `WorkspaceToolkit` schema merge still optional. |
| 5 | **Split Pure Config Module from Cloud `ModelRouter` (`Done 2026-12-07`)** | `Strong` | `in-process` + `mock` | `config_loader.py`, `router.py`, `cli.py` | Extracted pure stdlib+YAML `config_loader.py` (zero `litellm`/`httpx` imports), deep-merge for `~/.atlas/config.yaml`, and re-exports on `router.py`. |
| 6 | **Prune Post-Pipeline Dead Modules (`Done 2026-12-07`)** | `Strong` | `in-process` | `engine/orchestrator.py` (deleted), `AntigravitySDKAdapter` (removed), `net_guard.py` (deleted), `Claude outputs/mini_harness.py` (deleted) | Intersects **ADR 0002 C5 & D1** (superseded by 2026-12-03 pipeline removal; `LocalOpenAIAdapter` retained). |

**Top recommendation:** Grill **Candidate 5 + Candidate 1** first (highest measured speed/reliability leverage, zero speculative abstractions, unblocks both `curl -fsSL` packaged config resolution and file-restoring `/rewind`). Per `improve-codebase-architecture`, concrete interfaces wait until the owner picks a candidate from the HTML architecture report.

---

## 10. Standalone Binary Distribution (`curl -fsSL https://... | sh`)

Detailed design, 8 verified packaging blockers in `src/atlas/`, installer spec, `atlas update`/`uninstall`, and GitHub Releases workflow live in [docs/BINARY_DISTRIBUTION_DESIGN.md](BINARY_DISTRIBUTION_DESIGN.md). Summary:
- **8 verified blockers to fix first:** (1) package `defaults/{harness,models}.yaml` via `importlib.resources` (`pyproject.toml:40-41`, `router.py:26`); (2) include `~/.atlas/config.yaml` in `resolve_chat_config()` (`router.py:304-320`); (3) keep personal Mac paths/symlinks out of packaged defaults (`config/harness.yaml`, `skill_gen/resolve.py:52`); (4) add `atlas _approval-mcp` for frozen `sys.executable` (`approval_bridge.py:90-91`); (5) discover project Python instead of Atlas's `sys.executable` in `verify.py:85,306,314,320`; (6) fix `parents[3]` repo-root guard in `skill_gen/{preview,install}.py`; (7) load `~/.atlas/.env` before cwd `.env` (`cli.py:102`); (8) optional `lungisi` CLI entrypoint (`pyproject.toml:35`).
- **Rollout:** Phase 1 `scripts/install.sh` + `uv`-managed isolated Python 3.12 runtime under `~/.atlas/runtime/versions/<version>/venv` (`~80–120 ms` warm startup after lazy `litellm`, zero macOS Gatekeeper signing friction); optional Phase 2 `PyApp` native single-file binary wrapper.

---

## 11. Unified Phased Execution Roadmap

- **Phase 0 — Doc Consolidation, HTML Architecture Report & Opt-in Mac Probes:** Consolidate `docs/HARNESS_*.md` + `docs/BINARY_DISTRIBUTION_DESIGN.md` (done 2026-12-07), grill chosen deepening candidate(s) from the HTML architecture report, and run opt-in Mac probes (3-turn Claude `--resume` ledger test, `agy --version` / `agy acp` conformance, `agy` read-only `--settings` test).
- **Phase 1 — Instant Speed & Reliability Wins (`Done 2026-12-07`, except P1.7/P1.8/P1.9/P1.10):** Lazy-import `litellm` + CLI subcommands + `~/.atlas/config.yaml` & `~/.atlas/.env`; pruned `os.walk` in `snapshot_file_hashes` & `_iter_source_files`; version cache + `DISABLE_AUTOUPDATER=1`; shared `process_group.py` (`SIGINT → SIGTERM(pg) → SIGKILL` + pid reaper at TUI startup & `atlas doctor --reap`); Claude `--resume` fallback + `--no-session-persistence` on `run_structured`; read-only `agy` `_READ_ONLY_SETTINGS` deny-list + exit-code-3 error. (Ledger delta fix remains gated on Phase 0 Mac probe.)
- **Phase 2 — Live Streaming, ACP Chat, In-Process MCP & Visual Polish (`Done 2026-12-07`):** Shipped incremental streaming + live tool/subagent/`init`/`api_retry`/`rate_limit` event rows across Claude (`stream-json --verbose --include-partial-messages`), `agy` (`stream-json`), and `LiteLLMTransport(stream=True)`; localhost bearer-token HTTP MCP server (`mcp_http.py`) exposing `search_qdrant`, `search_brain`, `read_brain_note`, and (for Claude, with per-call approval and telemetry) `consult_supervisors`; `acp:<preset>` chat routing (per-turn ACP spawn + `session/resume` fallback) + live `session/request_permission` UI; `+N/-M` diffstat (`summarize_unified_diff`) + `Ctrl+O` expandable long diffs (`max_inline_lines=80`); theme-aware `pickers.py`; fuzzy arrow-key `atlas -r` picker; `/usage` quota progress bars (`tui/usage.py`) + cache-hit % in `/tokens`; and `atlas -p --output-format text|json|stream-json`. *(Follow-on UX polish: persistent single-process ACP chat loop, persistent multi-turn Claude stdin loop with `[queued]` steer, AskUserQuestion elicitation picker, and terminal theme quantization can layer onto Phase 3.)*
- **Phase 3 — Workspace Checkpoints & Codebase Deepening (`Done 2026-12-07`):** Shipped Candidate 6 dead-code pruning, Candidate 1 (`workspace_checkpoints.py` APFS `clonefile(2)`, `WorkspaceHashManifest`, temp-index Git checkpoints for git & non-git repos, `/rewind <n> --files`, detached snapshot worktrees + `diff_session_worktree` / `apply_session_worktree` / `prune_old_worktrees`, opt-in `--worktree` + `/worktree`), Candidate 5 (`config_loader.py` pure YAML config split), Candidate 3 (`tui/ui_helpers.py`, `tui/slash_handlers.py`, `tui/terminal_restore.py`), Candidate 4 parallel chat read batching (`PARALLEL_SAFE_CHAT_TOOLS` / ADR 0002 A6), `knowledge.py` embedding cache + 3s timeout cap + 60s Qdrant circuit-breaker, `quota_guard.py` (`VendorQuotaGuard` + `agy_concurrency_slot`), `resolve_cli_binary` fallback ladder, and `HARNESS_MIN_VERSIONS` floor warnings in `atlas doctor`. *(Opt-in live Mac probes remain interactive-only per `AGENTS.md`.)*
  - *Review fixes (round 4, 2026-12-07):* `atlas --worktree` alone now starts chat (was help + exit 2); `.env` from the checkout and `~/.atlas/.env` only, never the folder Atlas runs in; checkpoints keyed by assistant replies (`_checkpoint_index`) so `/rewind --files` after an earlier rewind restores the current branch, and capped at 20 refs per session; `/worktree apply` uses plain `git apply` (works on unstaged and untracked files, leaves the staging area alone) and moves the base forward; `prune_old_worktrees` skips the running session and unapplied work and unregisters from the owning repo; quota cooldowns follow `api_error_status` and no longer match `429` inside IDs; one approval prompt at a time.
- **Phase 4 — Standalone `curl -fsSL` Binary Distribution (`Done 2026-12-07`, Approach A):** Fixed all 8 packaging blockers (`atlas.defaults/*.yaml`, `lungisi` entrypoint, `atlas _approval-mcp`, `_discover_target_python`, `detect_atlas_install_root`, `~/.atlas/config.yaml`, `~/.atlas/.env`); shipped `scripts/install.sh`, `src/atlas/installer.py` (`atlas update` / `atlas uninstall`), and `.github/workflows/release.yml` defaulting to `professorshabs/agentic_workflow`.
- **Phase 5 — Work in the user's folder (`Done 2026-12-07/08`, commit `27a5ee2`):**
  - *Trusted folders* ([FOLDER_TRUST_DESIGN.md](FOLDER_TRUST_DESIGN.md)): `trust.py` (`~/.atlas/trusted-folders.json`, `/trust`, asked once per terminal session). Claude Code works in a trusted folder directly in every mode (in `ask`, `Edit` / `MultiEdit` / `Write` go to the approval card with a diff; credential reads denied with `--disallowedTools`); `agy` only in `auto-edit`. Worktree sessions and plan sandboxes count as trusted. The toolbar starts with the folder name.
  - *Copy mode cleanup:* the per-turn copy is deleted after every turn and crash leftovers at start-up (`prune_harness_workspaces`, `.turn-<pid>` markers); `node_modules/`, `dist/`, `build/` move into the folder with the diff (`move_generated_dirs`); a failed or stopped turn salvages its work; the prompt names the real folder.
  - *Turn limits:* `chat.turn_idle_minutes` (15) without output and `chat.turn_timeout_minutes` (120) in all, through `run_streaming_lines(idle_timeout_seconds=)` and `IdleTimeoutError`; a timeout is no longer reported as a start failure.
  - */plan grounding* ([PLAN_GROUNDING_DESIGN.md](PLAN_GROUNDING_DESIGN.md)): EE playbook excerpts (`knowledge.playbook_collections`), skills ranked by `rank_skills_for_text` (`chat.plan_skills`, `chat.plan_skill_min_score`), `## Practices` and `## Check` in the plan, `_looks_like_plan`, `PLAN.md` in the start folder, the `b / r / c` card.
  - *Sandbox builds* ([PLAN_SANDBOX_DESIGN.md](PLAN_SANDBOX_DESIGN.md)): `tui/plan_sandbox.py`; build → check → fix loop (`chat.plan_build_attempts`, `chat.plan_check_minutes`), applied to the folder with conflict detection and a re-check, `/sandbox`, reattached on resume.
  - *Effort:* `tui/effort.py`, `chat.effort: medium`, `/effort`, `/model <name> <level>`; Claude `--effort`, agy model variants; `sonnet · medium` in the toolbar and `took …` in each reply's status line.
  - *Policy rail:* a workspace inside a protected folder (`~/.atlas/...`) no longer blocks its own commands such as `npm install`.
  - Not yet run against the real `claude` / `agy`: the Read deny rules, edit cards, sandbox builds with real models, the `plan_skill_min_score` calibration.
- **Later: the `/plan` review upgrade (`Built 2026-12-11/12`, not committed yet)** ([PLAN_REVIEW_UPGRADE_DESIGN.md](PLAN_REVIEW_UPGRADE_DESIGN.md)): `tui/plan_review.py` (plan review schema, merge without a model, coverage check `verify_plan_revision`, check lint, `missing_check_tests`, the check parser); 14 role and platform review lenses in `src/atlas/review_lenses/`; `chat.plan_verify`, `chat.plan_review_lenses`, `chat.plan_model`. Not yet run against the real `claude` / `agy`.

---

## 12. Owner Decisions (2026-12-07)

Locked in on 2026-12-07:
1. **Claude live-session path:** **Stay SDK-free** (`claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages --permission-prompt-tool` + existing `approval_bridge.py` / `approval_mcp.py`).
2. **Dead pipeline modules (Candidate 6):** **Delete uncalled pipeline code** (`engine/orchestrator.py`, `AntigravitySDKAdapter` + `_local_openai_proxy`, `net_guard.py`, `LocalOpenAIAdapter.run_workspace_task`, `Claude outputs/mini_harness.py`), keeping `LocalOpenAIAdapter.check_auth()` for `atlas doctor`.
3. **Binary distribution & branding:** **Ship `scripts/install.sh` + `uv`-managed isolated runtime**, exposing both `atlas` and `lungisi` commands, with default release repository confirmed as `professorshabs/agentic_workflow`.
4. **Execution start:** **Phase 1 speed & reliability wins done (`2026-12-07`)** (with Candidate 5 partial: lazy `litellm` imports + partial `~/.atlas/config.yaml` deep-merge over defaults, full router config split deferred; Candidate 1 workspace checkpoint module not started beyond pruned `os.walk` scans).

Still open before Phases 2–4:
5. **Quick Win 18 optional pipe watchdog:** Whether to keep Approach B (`process_group` + pid registry, shipped in Phase 1) or add Approach C (`/bin/sh` pipe watchdog).
6. **Opt-in live Mac probes:** Permission to run `ATLAS_AGY_CONTRACT=1`, `ATLAS_ACP_CONTRACT=1`, and the 3-turn Claude `--resume` ledger probe.
