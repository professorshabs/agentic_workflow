# Atlas Architecture

Atlas is a terminal coding agent: a chat session that works in the folder you open it in. It uses whichever model you choose:
- local Gemma 4 through Atlas's own tool loop;
- Claude Code (`claude`) or Antigravity (`agy`) through their CLIs;
- an OpenRouter model through LiteLLM.

Other models act as supervisors: read-only when they give guidance or review a plan, and under `/supervise` each in its own copy of the folder (edits, approved commands and web pages, diffs you approve). Claude Code and `agy` chat models work in your folder directly once you trust it (`/trust`), and in a per-turn copy otherwise. A plan flow takes requirements, grounded in your EE playbooks and the chat skills that fit, to a reviewed `PLAN.md`, then builds it in a sandbox and applies it to your folder once the plan's check passes.

The spec-to-app pipeline (`runner.py`, `pipeline/`, `atlas run/build/plan`, the workflow UI) was removed on 2026-12-03.

## 1. Orchestration model

Plain `asyncio`, strict Pydantic v2 models and LiteLLM, with no LangChain or LangGraph ([ADR 0001](docs/decisions/0001-phase1-plain-python.md)). The harness CLIs are subprocesses with explicit flags. Every model call is logged with its tokens and cost source.

```mermaid
flowchart TD
    User["You, in a terminal"] --> Session["Chat session (tui/app.py)"]
    Session --> Driver{"Chat model"}
    Driver -->|"gemma"| Gemma["Local tool loop (local_openai) + WorkspaceToolkit approvals"]
    Driver -->|"Claude Code / agy model"| Harness["HarnessChatDriver: claude -p / agy -p, in the folder when trusted, else in a per-turn copy"]
    Driver -->|"OpenRouter id"| OR["LiteLLM tool loop + WorkspaceToolkit approvals"]
    Gemma -. "stuck" .-> Sup["Supervisors (parallel, read-only) -> consolidated guidance"]
    Sup -. "still stuck" .-> Handoff["Hand-off: Claude Code / agy in a scratch copy -> diff approval"]
    Handoff -. "both fail, you say yes" .-> OR
    Harness -. "copy mode" .-> Diff["Diff back to the folder (ask / auto-edit / read-only)"]
    Session --> Plan["/plan or empty folder: playbooks + skills -> PLAN.md -> supervisor review (lenses) -> revision -> coverage check -> build in a sandbox -> check -> apply to the folder"]
    Session --> Ledger[("usage/ledger.jsonl")]
```

## 2. The chat session (`src/atlas/tui/app.py`)

- **Config** (`config_loader.py`). `resolve_chat_config()` uses, in order: `--config` or `ATLAS_CONFIG`; `./config/harness.yaml`; `./config/models.yaml`; `~/.atlas/config.yaml` (a partial file is deep-merged over the packaged `harness.yaml`); the packaged `harness.yaml`. The `chat:` block is validated by `_validate_chat_config`.
- **Sessions.** These live in `~/.atlas/sessions/<uuid>/` and hold the transcript, the trajectory DAG (`engine/trajectory.py`) and the harness session IDs, so `-c` and `--resume` work. `/history off` writes nothing.
- **Local start-up** (`local_bootstrap.py`). LM Studio first, Ollama only if LM Studio fails, never both. Atlas only stops what it started (`~/.atlas/runtime.json`), and it asks before unloading a model it didn't load.
- **Workspace context.** This is made up of:
  - `AGENTS.md` / `GEMINI.md` rules found up the folder tree (`rules.py`);
  - lessons you approved (`lessons.py`, `/learn`);
  - optional repo map (`repo_map.py`);
  - knowledge context (`knowledge.py`): Qdrant and Obsidian excerpts Atlas fetches before each turn (search first), plus `/qdrant` / `/brain` results;
  - up to two active chat skills (`skills.py`).
- **Trusted folders** (`trust.py`, [design](docs/FOLDER_TRUST_DESIGN.md)). `TrustStore` keeps the list in `~/.atlas/trusted-folders.json` (`ATLAS_TRUST_FILE` overrides it); a folder is trusted when it or a parent is listed, and `/` and the home folder can't be. `/trust [on|off]` changes it; otherwise the first Claude Code or `agy` turn in an untrusted folder asks once per terminal session (`_harness_works_in_folder`; headless runs never ask). Worktree sessions and plan sandboxes count as trusted, since they are already isolated.
- **Effort and turn time** (`tui/effort.py`). `SessionMetadata.effort` holds the level (`low`, `medium`, `high`, `xhigh`, `max`), `chat.effort: medium` by default. `/effort <level>`, `/model <name> <level>`, or the effort card that follows the `/model` picker set it. Claude Code gets `--effort`; for `agy` the level picks the model variant (`agy_model_for_effort`: Neon Medium → Neon High), so its label is the model's own. Gemma and OpenRouter models have no levels. Each reply's status line ends with the turn's time (`took 1m 23s`, `format_duration`).
- **Interrupts.** `Esc` or `Ctrl+C` cancel the running turn (`keys.py` reads the keyboard while Atlas works). Approvals and pickers use prompt_toolkit.
- **Input line.** `❯ ` between two borders: the divider printed before the prompt, and the first line of the bottom toolbar. `CompactPromptSession` (`ui_helpers.py`) keeps the toolbar right under the input: prompt_toolkit would otherwise stretch the input to the bottom of the terminal and reserve completion-menu rows even with no menu open. A border is printed under each sent message. The toolbar is laid out like agy's footer (`format_bottom_toolbar` in `ui_helpers.py`): on the left the folder's name (`(trusted)` when it is), `worktree` or `sandbox` when one is active, context use and the other badges; on its own at the right, mode · model · effort (`ask · sonnet · medium`, `auto-edit · Gemini 4 Neon · high`). Narrow terminals drop the left badges first.

### Chat models (`drivers.py`, `models.py`)

| Model | Driver | How edits happen |
| :--- | :--- | :--- |
| `gemma` | `LocalGemmaDriver`: the shared OpenAI tool loop in `harnesses/local_openai.py` against LM Studio or Ollama. | Through `WorkspaceToolkit` (`tools.py`, backed by `engine/workspace_tools.py`): reads and searches, `write_file` / `edit_file` with a diff, `run_command` with the exact command shown, and `web_fetch` (`webfetch.py`: public http(s) pages only, 2 MB cap, marked untrusted). Each follows `SessionPolicy` (`engine/policy.py`); commands can also be allowed for the session per program or all at once (high-risk ones still ask), and web pages with `allow_web`. Folders added with `/add-dir` (`extra_roots`) are reached by absolute path with the same approvals. Credential files (`is_sensitive_relative_path`) are blocked. |
| Claude Code (`sonnet`, `opus`, `haiku`, `fable`, any other `claude-*`) or `agy` (anything `agy models` lists, or the built-in list: Neon, Carbon, Hydrogen at each effort level, the orchestrators, Claude 5.5 via agy) | `HarnessChatDriver`: one `claude -p --resume <id>` or `agy -p --conversation <id>` per turn (`run_turn(direct=, effort=)`). In a trusted folder, a worktree or a plan sandbox the harness works in the folder itself; otherwise in an `IsolatedWorkspace` copy (`<session>/harness-workspaces/<model>`) that is deleted after the turn. | **In the folder:** Claude's edits land as it makes them (`auto-edit`), or each `Edit` / `MultiEdit` / `Write` is an approval card with a diff preview (`ask`; `_approve_harness_edit` in `tools.py`); `read-only` gets read tools only. Reading credential files is denied with `--disallowedTools` rules (`CLAUDE_SENSITIVE_READ_RULES` in `engine/policy.py`). `agy` works in the folder only in `auto-edit`, since it can't ask before an edit. A turn is undone with `/rewind <n> --files`. **In a copy:** the harness edits the copy (plus copies of `/add-dir` folders, passed with `--add-dir`; `.venv` / `node_modules` linked in), and the prompt names the real folder. Atlas computes one diff and applies it after approval (`ask`) or directly (`auto-edit`); in `read-only` it is discarded. New `node_modules/`, `dist/` and `build/` move into the folder (`IsolatedWorkspace.move_generated_dirs`); a `.venv` is reported instead. A turn that fails or is stopped still applies (or offers) its work so far. Copies left by a crash are pruned at the next start. **Either way:** Claude also gets `Bash`, `WebFetch` and `WebSearch`: with `--permission-mode default --permission-prompt-tool mcp__atlas__approve`, each command and page is answered live by `make_harness_approver` (`engine/policy.py`) through `harnesses/approval_bridge.py` (unix socket + token) and `approval_mcp.py` (stdio MCP server Claude starts). `agy` gets `--settings` permission rules (`agy_permission_settings` in `engine/policy.py`): the read-only commands in `AGY_READ_ONLY_COMMANDS` always, the session approvals, and deny rules for high-risk commands; skipped actions are reported. A turn stops after `chat.turn_idle_minutes` (15) with no output or `chat.turn_timeout_minutes` (120) in all. |
| OpenRouter id | `OpenRouterChatDriver`: LiteLLM with the same tools as Gemma. | Same as Gemma. Marked as billed. |

**Acting, not handing work back (Gemma and OpenRouter).** The system prompt names the model and the workspace folder and sets the rules: do the work with the tools instead of asking the user to run commands or paste output; file tools reach only the workspace, so anything else (`git clone`, downloads, other folders) goes through `run_command`, which the user approves; claim a change only after a tool made it; check pasted claims ("access blocked") with a tool. `ActOnStopMiddleware` (`engine/middleware.py`) enforces it once per turn. If the model stops having used no tool while asking the user to act or saying it has no access, or claims a change no tool made, its stop is refused and it is told to do the work. If an unbacked claim still comes through, the chat shows a warning.

`models.resolve_harness_model()` maps any name to `(provider, model)`. This covers aliases such as `neon` → `gemini-4-neon-medium`, `claude:` / `agy:` prefixes, `gemini-*` and `claude-*`. A plain `claude-*` name goes to Claude Code, except the level ids agy lists for its Claude models (`claude-opus-5-5-high` is agy's); `agy:claude-…` is always agy. `/model`, `/supervisors`, `/handoff` and the build-model picker all use it. Separately, `models.harness_qualified_name()` turns a reply's bare model name back into an id that resolves to the harness that answered; only the `/plan` coverage check uses it.

### Escalation, supervisors, hand-off

- **Failure signals** (`chat.escalation`):
  - tool errors in a row (your declines don't count);
  - the same failing command;
  - idle time with no new tokens;
  - the request time limit;
  - an empty answer;
  - repetition.
- **Supervisors** (`supervisors.py`): `consult_supervisors_parallel` asks any mix of Claude Code and `agy` models at once, read-only, using `HarnessDispatcher` (`harnesses/dispatcher.py`) and shared spec resolution (`resolve_supervisor_specs`), workspace mutation checking (`diff_workspace_hashes`), and blind arbitration (`blind_arbitrate`).
  - Claude Code runs with `--tools Read,Grep,Glob`. `agy` runs with `--mode plan --sandbox`, plus a hash check of the folder before and after.
  - Open item: `agy` warns that `--mode plan` has no effect while `--disable-slash-commands` is set (Atlas sets both), so for `agy` the read-only guard is the prompt, `--sandbox` and the hash check, which reports any change.
  - Answers are labelled A, B, … in random order and merged by Neon Medium (`consolidator: always_neon`), or only on disagreement (`on_conflict`). If Neon fails, Sonnet merges.
  - The consolidated guidance is capped at `guidance_max_tokens`.
  - This is coding guidance (root cause, steps, files, checks) for Gemma's `consult_supervisors` tool and escalation. The `/plan` review has its own schema (`plan_review.py`); both use `run_supervisors_structured` for the parallel read-only calls.
- **`/supervise`** (`review_answer_parallel` in `supervisors.py`): with `chat.supervise_access: full` (default) each supervisor works in its own copy of the folder and added folders (`handoff.copy_folders`): Claude through `ClaudeCodeAdapter.run_review_task` (`--restricted --strict-mcp-config`, live approvals; not `--safe-mode`, which turns the approval server off), agy through `run_structured(mode="accept-edits", allow_changes=True)`. Their changes come back as `SupervisorEdit`s, offered one by one after the answer by `apply_supervisor_edits`, which skips a diff whose files changed since its copy. With `read-only` (or a read-only session) the supervisors (same read-only flags as above) read the real folder. Either way they review the last question and the chat model's answer, with the Qdrant / Obsidian excerpts that turn had, and each returns `problems` plus a `better_answer`. Several reviews are merged blind into one by `chat.review_merger` (default Sonnet; `--merge-by` per call); if it fails, the other of Sonnet / Neon Medium merges, then the most confident review is shown. The better answer is recorded as the latest turn, so follow-ups and `/undo` work on it; a Claude Code / `agy` chat model gets it with the next message, since its own session lacks it. With no answer yet, the focus text goes to the chat model first (`handle_chat_turn`), then to the review. `--whole-session` saves the models, focus and merger in `SessionMetadata.auto_supervise*`; `handle_chat_turn` then calls `_review_each_answer` after every turn that produced an answer, until `/supervise off` ([design](docs/SUPERVISE_SESSION_DESIGN.md)).
- **Hand-off** (`handoff.py`): the task goes to the `chat.handoff` models in order. Each runs in a temporary copy of the folder (ignored folders, credential files and links are left out). The diff is applied only after approval and only if the folder didn't change in the meantime. Links to data outside the folder are skipped, not fatal.
- **OpenRouter** is used only when both harnesses fail and you say yes (`openrouter_fallback: ask`; `never` turns it off).

### Plan → review → build (`plan_workflow.py`, `plan_check_lint.py`, `plan_review.py`, `plan_sandbox.py`)

`/plan <requirements>` runs this flow. In an empty folder, typing requirements offers it once per session (interactive terminals only). Design notes: [grounding](docs/PLAN_GROUNDING_DESIGN.md), [review upgrade](docs/PLAN_REVIEW_UPGRADE_DESIGN.md), [sandbox builds](docs/PLAN_SANDBOX_DESIGN.md).

1. **Ground** (`_ground_plan`). Atlas searches the playbook collections (`knowledge.playbook_collections`, default `ee_playbooks__active`; `playbook_context_block` in `knowledge.py`) with the requirements, next to the usual Qdrant / Obsidian search. `rank_skills_for_text` (`skills.py`) ranks the chat skills against the requirements (Gemini embeddings when a key is set, word overlap otherwise) and keeps up to `chat.plan_skills` (2) that score at least `chat.plan_skill_min_score` (0.6); a skill named in the request is always used. It also picks the review lenses for this plan (`review_lenses.select_lenses`, at most `chat.plan_review_lenses`, 7): the lenses whose triggers the requirements match, platform lenses first and conflicting lenses left out, plus analyst, system-architect and test-engineer when the requirements run to 150 words or more. A platform lens needs more than an ordinary word: triggers such as `workflows`, `shortcuts`, `composer` or `snapshot` (`review_lenses.COMMON_WORD_TRIGGERS`) count only next to another of its triggers or in a qualified form ("Vertex AI", `QUALIFIED_FORMS`), so "fix our GitHub workflows" picks no Databricks lens while "Deploy to Cloud Run" still picks GCP. When the cap is too small for everything, roles are dropped before platform lenses. Nothing domain-specific is hard-coded: the lenses come from what the request asks for. Atlas prints the playbooks and skills it found; the lenses are listed when the review starts.
2. **Plan.** A read-only turn of the chat model (or `chat.plan_model`, switched back before the build model is picked) writes `## Goal / Requirements / Approach / Practices / Files / Steps / Check / Risks and open questions`, plus `## Design` when the requirements run to 150 words or more. Requirements is a table mapping every requirement to its step(s) and test. Practices names the playbook guidance and skills the plan follows; Check is one shell command that installs, tests and builds the result from a clean folder. An answer that isn't a plan (an apology, a question) is not saved (`_looks_like_plan`). The plan is saved to `PLAN.md` under `# Plan: <request>`; a request of several lines is quoted under a title from its first line (`plan_file_header`), so a pasted spec's own `## Requirements` or `## Check` is never read as the plan's. It goes to the folder Atlas was started in (`_real_workspace`; in a worktree session it is mirrored into the worktree), with a hashed copy in `.atlas/artifacts/plan.md` (`artifacts.py`). A `PLAN.md` that Atlas didn't write (or that you edited) is only overwritten after you say yes; otherwise the plan goes to the artifact only.
3. **Review.** The active supervisors read `PLAN.md` read-only (`review_plan_parallel`), with the requirements (up to 12,000 characters), the playbook excerpts and the checklists of the review lenses that fit (`review_lenses.select_lenses`, `chat.plan_review_lenses`). Each returns a `PlanReviewAdvice`: verdict, findings by severity with fixes, missing requirements, open decisions, check issues. The reports are merged without a model call (`merge_plan_reviews`). Two checks without a model add to the review: `lint_check_command` reviews the plan's `## Check` (looking through `VAR=value` prefixes), and `missing_check_tests` lists the test files named in `## Requirements` or `## Files` that the check never runs. A test counts as run only when a runner of its language is given it (or a folder holding it), when it is run directly (`python tests/test_a.py`, `./tests/test_a.py`, `node --test`), or when a whole-suite command covers it: `pytest -q` covers Python tests only, `go test ./...` Go tests, vitest/jest/mocha/playwright/cypress JS/TS tests, while `npm test`, `npm run test:unit`, `make test` and test scripts may run anything. Wrappers are looked through (`uv run`, `uvx`, `pipx run`, `conda run`, `npx`, `pnpm exec` / `dlx` / `pnpm vitest`, `xvfb-run`, `timeout`, `bash -c '…'`). Naming a file is not running it (`test -f`, `ls`, `pytest --ignore=`). ```` ``` ```` and `~~~` fences both work. The planner's first draft also had the selected lenses' design heuristics in its prompt (`lenses_heuristics_block`); revisions don't repeat them. The review is saved to `.atlas/artifacts/review.md`, naming only the reviewers that answered, and its calls are recorded. Turn it off with `chat.plan_review: false`.
4. **Revise and check.** The planner gets the whole review (`format_plan_review`, never clipped) and rewrites `PLAN.md`; a review with nothing in it skips this. Then the first reviewer that answered checks the revision against the critical/high findings, missing requirements, check issues and every requirement (`verify_plan_revision`). Requirement tests that the check doesn't run count as a high item. While a critical or high item is open, the plan gets a targeted revision that lists every open item, at most two (`MAX_PLAN_GATE_REVISIONS`), each checked again; medium and low items alone never cause another round. The outcome is written into the plan under `## Review status`: covered, the open items by severity, or not checked. It is also shown and added to review.md. `chat.plan_verify: false` turns the check off. The review runs only once per `/plan`.
5. **Decide** (`_plan_next_step`). A card: `b  Build it`, `r  Revise` (with feedback), `c  Not now`; arrow keys and Enter, or the letter.
6. **Pick the model.** A picker offers the current model, Gemma, and every Claude Code and `agy` model. The choice goes through `/model`, so a local model is started if needed, and the picked model stays the chat model.
   - The approval is bound to the SHA-256 of `PLAN.md` at that moment, so edits you made in your editor are what gets built. `.atlas/artifacts/plan.approval.json` records the hash, the plan file (`file`) and the artifact copy (`copy`).
   - The build turn is told the file and its hash.
7. **Where to build** (`_pick_build_place`): `s  In a sandbox` (the default; the card shows the check command) or `f  In this folder`. A check the policy rail hard-denies is refused (`_safe_check_command`), and without a check Atlas uses `verify_app` (`atlas verify`).
8. **Sandbox build** (`_build_in_sandbox`, `PlanSandbox`).
   - The start folder is copied to `<session>/plan-sandbox/` (credential files, `.git`, `node_modules`, `.venv`, `dist` and `build` left out), with `plan-sandbox.json` holding the check command and the folder's file hashes. While it is active the session works in it, Claude Code and `agy` work in it directly, edits there don't ask (`effective_permissions()` is `auto-edit`; commands still follow the session approvals), and the toolbar says `sandbox`.
   - Build turn, then `run_check` in the sandbox (own process group, `chat.plan_check_minutes`, 20, `PYTHONDONTWRITEBYTECODE=1`). On failure the output goes back to the model for a fix turn, up to `chat.plan_build_attempts` (3) turns in all.
   - On a pass, `changes()` diffs the sandbox against the saved hashes. Files that also changed in the folder since are listed as conflicts and need a yes. The diff is applied (`auto-edit`) or approved (`ask`); right before writing, `apply_plan_sandbox` looks at the folder again, and if a file changed while Atlas was asking (a new conflict, or a different set of files) nothing is applied and the sandbox stays. Then new `node_modules/` / `dist/` / `build/` move over, the sandbox is deleted, and the check runs once more in the folder.
   - A build that never passes leaves the folder untouched. `/sandbox status | diff | apply | discard` manage it, further messages keep working in it, and `atlas -c` / `--resume` reattach it.

## 3. Harness adapters (`src/atlas/harnesses/`)

- **`claude_code.py`**: Claude Code.
  - **Structured calls** (supervisors, consolidation, skill-gen synth) are read-only and run with `--safe-mode` when available, so your own `CLAUDE.md`, plugins and hooks stay out.
  - **Workspace tasks** (hand-off) get file tools only.
  - **Chat turns** use `--resume` and `--effort <level>`. With the chat's approver they run `--permission-mode default` with `Read`, `Grep`, `Glob`, `Edit`, `Write`, `Bash`, `WebFetch` and `WebSearch` offered, and `--permission-prompt-tool mcp__atlas__approve` (from `--mcp-config`): each command and page waits for your answer, and the wait doesn't count against the turn's time limits. `--allowedTools` pre-approves `Read,Grep,Glob`, plus `Edit,Write` except in a trusted folder in `ask` mode, where every edit goes to the approval card too. In a trusted folder `--disallowedTools` denies reading credential files. In `read-only` there is no `Bash`, `Edit` or `Write`.
  - **Turn limits:** `run_streaming_lines` (`process_group.py`) stops a turn after `idle_timeout_seconds` with no output (`IdleTimeoutError`) or after the total limit; a timeout is reported as a timeout, not as a failure to start (`TimeoutError` is an `OSError`, so it is caught first).
  - **Review tasks** (`run_review_task`, `/supervise` with full access) run in a copy with `--restricted --strict-mcp-config --no-session-persistence` and live approvals, without `--safe-mode` (it turns `--mcp-config` servers off).
  - A cancelled call kills its process.
- **`antigravity.py`**: `agy`.
  - Structured calls (`--json-schema`, `--sandbox`, `--mode plan` for read-only), workspace tasks, chat turns (`--conversation`, with the same idle and total limits as Claude), and `list_models()` (parses `agy models`).
  - `agy` has no effort flag: the level is part of the model id (`gemini-4-neon-high`), so `/effort` switches the model variant.
  - Chat turns and full-access supervisors get your session approvals as `--settings` permission rules (`agy_permission_settings` in `engine/policy.py`), because headless `agy` can't ask; actions it skipped are reported after the reply. Full-access supervisors use `run_structured(mode="accept-edits", allow_changes=True)`.
- **`dispatcher.py`**: `HarnessDispatcher` — dispatch helper for `claude_code` and `agy` structured calls, workspace tasks, and review tasks (provider selection for chat turns and supervisor orchestration still lives in `tui/drivers.py`, `tui/supervisors.py`, and `tui/app.py`).
- **`process_group.py`**: `CLIRunner` optional injection port (`SubprocessCLIRunner`, `MockCLIRunner`) used by tests, `run_streaming_or_raise`, `write_temp_json_settings`, process groups, PID registry, version cache and floors (default production calls still run `_run_cli` / `_run_agy` / `run_streaming_lines` directly).
- **`approval_bridge.py`** and **`approval_mcp.py`**: live approvals for `claude -p`. The bridge opens a unix socket in a private temp folder with a per-run token and writes the `--mcp-config`; Claude starts `approval_mcp.py` (standard library only, `python -I`), whose `approve` tool forwards each request to the chat's approval card. Requests are answered one at a time; if Atlas can't be reached, the request is denied.
- **`local_openai.py`**: `run_openai_tool_loop`, the streaming tool loop shared by Gemma chat. It has guards for repetition, broken tool JSON and idle time.
- **`acp.py`**: Agent Client Protocol client, with Seatbelt sandboxing on macOS.
- **`__init__.py`**: `run_doctor`. `conformance.py` holds the five live probes behind `atlas doctor --conformance`.

## 4. Inner engine (`src/atlas/engine/`)

Shared building blocks ([ADR 0002](docs/decisions/0002-harness-engineering-upgrades.md)):
- unique-match edits, workspace file/search/command primitives, and file history (`edit.py`, `workspace_tools.py`);
- `SessionPolicy`, sensitive-path checks (`is_sensitive_relative_path`, `CLAUDE_SENSITIVE_READ_RULES`, and `PolicyRailSecurityAnalyzer._is_sensitive`), harness permission projections, policy rail, macOS Seatbelt sandbox, and hooks (`policy.py`, `sandbox.py`);
- secret masking (`secrets.py`);
- stuck detection and auto-condensing (`condenser.py`, `view.py`);
- truncation (`truncate.py`);
- the trajectory DAG;
- the goal controller and critics (`goal.py`, `critics.py`), used by `/goal`;
- agent tools (`update_steps`, `update_focus`);
- the loop engine and transports, plus `TestLLM` (`testing/`) for offline scripted tests.

## 5. Routing, limits and telemetry

- **`router.py`**: `ModelRouter`. It runs LiteLLM calls (the OpenRouter chat model, skill-generator roles) and harness backends for the `skill_*` roles (with `fallback: router`). It enforces concurrency, output and time limits, budgets (`max_cost_usd`) and key fallback, and logs every call.
- **`telemetry.py`**: token and cost extraction with honest `cost_source` / `auth_mode`, the API-equivalent estimate (`api_equivalent_cost`, the config's `pricing` table), and the JSONL ledger. Chat sessions write one ledger line with `mode: chat` (turns, supervisors, consolidation, hand-offs, plan reviews and coverage checks).

## 6. Skills, skill generator, knowledge

- **`skills.py`**: allowlisted `SKILL.md` discovery from `skills.sources`, chat skills by role (`skills.by_role.chat`), at most two active per session. Read-only copies are made for harness chat models. `rank_skills_for_text` scores skills against a request (embeddings, or word overlap without a key) and `skill_named_in_text` finds a skill named in it; `/plan` uses both.
- **`skill_gen/`**: `atlas generate-skill` and `/generate-skill`. It resolves, extracts (PDF or Markdown), chunks, then runs outline → distill → reduce → synth with typed outputs. It renders and validates the skill, installs it atomically, and can resume with `--from-run`. See the [plan](docs/SKILL_GENERATOR_PLAN.md).
- **`knowledge.py`**: Qdrant search (Gemini embeddings or lexical fallback) and the read-only Obsidian brain, used as chat tools or as attached context. `auto_knowledge_block` is the search-first step: before each chat turn Atlas searches both (`knowledge.auto_context: always | keywords | off`, with `grounding_query` dropping filler words) and puts a `<RETRIEVED_KNOWLEDGE>` block before the message for every chat model. `playbook_context_block` searches only `knowledge.playbook_collections` (the EE playbooks) and grounds `/plan`.

## 7. Verification (`src/atlas/verify.py`)

`atlas verify` and `/verify` detect the stack and run checks with credentials stripped from the environment, with no model calls:
- **Python:** `compileall`, `pytest`, `ruff`; a temporary venv if dependencies are declared.
- **Node:** install if needed, `npm test` or `node --test`, and the `typecheck` / `build` / `lint` scripts.
- **Optional:** `--test-hygiene` and `--product-contract`.

## 8. Module reference

| Path | Responsibility |
| :--- | :--- |
| `src/atlas/cli.py` | `atlas` / `atlas chat` (`-c`, `-r`, `--conversation`, `--model`, `-p`, `--output-format`, `--worktree`, `--no-local-start`), `verify`, `tokens`, `validate-config`, `doctor`, `detect-local`, `stop-local`, `qdrant`, `brain`, `generate-skill`, `update`, `uninstall`; loads the checkout's `.env` then `~/.atlas/.env` (never the working folder's) |
| `src/atlas/tui/` | Chat session and UI: `app.py`, `ui_port.py` (`TerminalUI` port, `SessionTerminalUI`, `ScriptedUI`, used by `plan_workflow.py`, `ergonomics.py`, and `slash_handlers.py`), `drivers.py`, `models.py`, `tools.py`, `supervisors.py` (`resolve_supervisor_specs`, `diff_workspace_hashes`, `blind_arbitrate`), `handoff.py`, `plan_workflow.py` (`PlanWorkflow`, `PlanRunState`; reads session state and keeps `ergonomics.py` test-hook lookups), `ergonomics.py` (`/goal`, `/grill-me`, `/rewind`, `/fork`, `/learn`, `/btw`, `/diff`, `/artifact`, `/context`, plus `/plan` delegation), `session.py`, `keys.py`, `pickers.py`, `renderer.py`, `streaming.py`, `diagrams.py` (```` ```mermaid ```` blocks drawn as text with termaid, `chat.render_diagrams`), `tool_blocks.py`, `background.py`, `clipboard.py`, `completers.py`, `slash.py`, `slash_handlers.py` (`/generate-skill`, `/worktree`, `/stream`, `/trust`, `/sandbox`, utility commands), `ui_helpers.py` (toolbar, prompt and status helpers), `terminal_restore.py` (`TerminalGuard`), `usage.py` (`/usage`), `branding.py` |
| `src/atlas/harnesses/` | `claude_code`, `antigravity` (CLI), `dispatcher` (`HarnessDispatcher`), `local_openai`, `acp`, `approval_bridge` + `approval_mcp` (live approvals for `claude -p`), `mcp_http` (localhost MCP server: knowledge tools, `consult_supervisors`), `process_group` (`CLIRunner` test-injection port, process groups, PID registry, version cache and floors), `quota_guard` (quota cooldowns, `agy` concurrency cap), `conformance`, doctor |
| `src/atlas/engine/` | Inner engine (see §4, including `policy.py` `SessionPolicy` and `workspace_tools.py`) |
| `src/atlas/router.py`, `config_loader.py`, `telemetry.py`, `llm_utils.py`, `schemas.py` | Routing and limits, config discovery and `~/.atlas/config.yaml` merge, usage and ledger, prompt loading and JSON extraction, shared models |
| `src/atlas/trust.py` | Trusted folders: `TrustStore` (`~/.atlas/trusted-folders.json`, written 0600 and atomically) |
| `src/atlas/tui/plan_review.py`, `src/atlas/tui/plan_check_lint.py`, `src/atlas/review_lenses/` | The `/plan` review schema, merge, formatting, coverage check (`plan_review.py`), deterministic Markdown/shell check lint and table-driven test-runner analyzer (`plan_check_lint.py`); the 14 role/platform review lenses vendored from Lungisi (MIT) and their selection |
| `src/atlas/tui/effort.py`, `src/atlas/tui/plan_sandbox.py` | Effort levels, agy model variants, labels and `format_duration`; the `/plan` sandbox (`PlanSandbox`, `SandboxChanges`, `run_check`) |
| `src/atlas/isolated_workspace.py` | Shared isolated folder copy, diffing, atomic apply, generated-dir moves, and cleanup (`IsolatedWorkspace`, `FolderChange`) called by `HarnessChatDriver`, `PlanSandbox`, `run_scratch_handoff`, and `/supervise` (keeps existing per-caller conflict modes, caller-side post-approval re-checks, and optional `link_env_dirs`; deeper unification tracked in `ROADMAP.md`) |
| `src/atlas/workspace_checkpoints.py` | Per-turn checkpoints for `/rewind --files` (temporary-index git snapshots; a shadow repo for non-git folders), session worktrees (`--worktree`, `/worktree`), APFS `clonefile` copies, cached file hashes |
| `src/atlas/installer.py` | `atlas update` and `atlas uninstall` for the `scripts/install.sh` install |
| `src/atlas/local_bootstrap.py`, `local_models.py` | Local model start-up and discovery |
| `src/atlas/skills.py`, `skill_gen/`, `knowledge.py`, `webfetch.py`, `lessons.py`, `rules.py`, `repo_map.py`, `artifacts.py`, `verify.py`, `fingerprints.py` | Skills, skill generator, knowledge, web pages for `web_fetch` (public http(s) only, 2 MB cap), lessons, rules, repo map, artifacts, verification, failure fingerprints |
| `config/harness.yaml`, `config/models.yaml` | Everyday harness profile; pure-OpenRouter profile |
