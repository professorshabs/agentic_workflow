# Atlas Architecture

Atlas is a terminal coding agent: a chat session that works in the folder you open it in. It uses whichever model you choose:
- local Gemma 4 through Atlas's own tool loop;
- Claude Code (`claude`) or Antigravity (`agy`) through their CLIs;
- an OpenRouter model through LiteLLM.

Other models act as supervisors: read-only when they give guidance or review a plan, and under `/supervise` each in its own copy of the folder (edits, approved commands and web pages, diffs you approve). A plan flow takes an empty folder from requirements to a reviewed `PLAN.md` to a build.

The spec-to-app pipeline (`runner.py`, `pipeline/`, `atlas run/build/plan`, the workflow UI) was removed on 2026-12-03.

## 1. Orchestration model

Plain `asyncio`, strict Pydantic v2 models and LiteLLM, with no LangChain or LangGraph ([ADR 0001](docs/decisions/0001-phase1-plain-python.md)). The harness CLIs are subprocesses with explicit flags. Every model call is logged with its tokens and cost source.

```mermaid
flowchart TD
    User["You, in a terminal"] --> Session["Chat session (tui/app.py)"]
    Session --> Driver{"Chat model"}
    Driver -->|"gemma"| Gemma["Local tool loop (local_openai) + WorkspaceToolkit approvals"]
    Driver -->|"Claude Code / agy model"| Harness["HarnessChatDriver: claude -p / agy -p in a folder copy"]
    Driver -->|"OpenRouter id"| OR["LiteLLM tool loop + WorkspaceToolkit approvals"]
    Gemma -. "stuck" .-> Sup["Supervisors (parallel, read-only) -> consolidated guidance"]
    Sup -. "still stuck" .-> Handoff["Hand-off: Claude Code / agy in a scratch copy -> diff approval"]
    Handoff -. "both fail, you say yes" .-> OR
    Harness --> Diff["Diff back to the folder (ask / auto-edit / read-only)"]
    Session --> Plan["/plan or empty folder: PLAN.md -> supervisor review -> one revision -> build with a picked model"]
    Session --> Ledger[("usage/ledger.jsonl")]
```

## 2. The chat session (`src/atlas/tui/app.py`)

- **Config.** `resolve_chat_config()` uses, in order: `--config` or `ATLAS_CONFIG`; `./config/harness.yaml`; `./config/models.yaml`; the packaged `harness.yaml`. The `chat:` block is validated by `router._validate_chat_config`.
- **Sessions.** These live in `~/.atlas/sessions/<uuid>/` and hold the transcript, the trajectory DAG (`engine/trajectory.py`) and the harness session IDs, so `-c` and `--resume` work. `/history off` writes nothing.
- **Local start-up** (`local_bootstrap.py`). LM Studio first, Ollama only if LM Studio fails, never both. Atlas only stops what it started (`~/.atlas/runtime.json`), and it asks before unloading a model it didn't load.
- **Workspace context.** This is made up of:
  - `AGENTS.md` / `GEMINI.md` rules found up the folder tree (`rules.py`);
  - lessons you approved (`lessons.py`, `/learn`);
  - optional repo map (`repo_map.py`);
  - knowledge context (`knowledge.py`): Qdrant and Obsidian excerpts Atlas fetches before each turn (search first), plus `/qdrant` / `/brain` results;
  - up to two active chat skills (`skills.py`).
- **Interrupts.** `Esc` or `Ctrl+C` cancel the running turn (`keys.py` reads the keyboard while Atlas works). Approvals and pickers use prompt_toolkit.
- **Input line.** `❯ ` between two borders: the divider printed before the prompt, and the first line of the bottom toolbar. `CompactPromptSession` (`app.py`) keeps the toolbar right under the input: prompt_toolkit would otherwise stretch the input to the bottom of the terminal and reserve completion-menu rows even with no menu open. A border is printed under each sent message.

### Chat models (`drivers.py`, `models.py`)

| Model | Driver | How edits happen |
| :--- | :--- | :--- |
| `gemma` | `LocalGemmaDriver`: the shared OpenAI tool loop in `harnesses/local_openai.py` against LM Studio or Ollama. | Through `WorkspaceToolkit` (`tools.py`): reads and searches, `write_file` / `edit_file` with a diff, `run_command` with the exact command shown, and `web_fetch` (`webfetch.py`: public http(s) pages only, 2 MB cap, marked untrusted). Each follows the permission mode; commands can also be allowed for the session per program or all at once (`session_allows_command` in `engine/policy.py`; high-risk ones still ask), and web pages with `allow_web`. Folders added with `/add-dir` (`extra_roots`) are reached by absolute path with the same approvals. Credential files are blocked. |
| Claude Code (`sonnet`, `opus`, `haiku`, `fable`, any `claude-*`) or `agy` (anything `agy models` lists, or the built-in list: Neon, Carbon, Hydrogen at each effort level, the orchestrators, Claude 5.5 via agy) | `HarnessChatDriver`: one `claude -p --resume <id>` or `agy -p --conversation <id>` per turn, in a copy of the folder (`<session>/harness-workspaces/<model>`). | The harness edits the copy (plus copies of `/add-dir` folders, passed with `--add-dir`; `.venv` / `node_modules` linked in). Atlas computes one diff and applies it after approval (`ask`) or directly (`auto-edit`); in `read-only` it is discarded. Claude also gets `Bash`, `WebFetch` and `WebSearch`: with `--permission-mode default --allowedTools Read,Grep,Glob,Edit,Write --permission-prompt-tool mcp__atlas__approve`, each command and page is answered live by `make_harness_approver` (`tools.py`) through `harnesses/approval_bridge.py` (unix socket + token) and `approval_mcp.py` (stdio MCP server Claude starts). `agy` gets the session approvals as `--settings` permission rules (`agy_permission_settings`); skipped actions are reported. |
| OpenRouter id | `OpenRouterChatDriver`: LiteLLM with the same tools as Gemma. | Same as Gemma. Marked as billed. |

**Acting, not handing work back (Gemma and OpenRouter).** The system prompt names the model and the workspace folder and sets the rules: do the work with the tools instead of asking the user to run commands or paste output; file tools reach only the workspace, so anything else (`git clone`, downloads, other folders) goes through `run_command`, which the user approves; claim a change only after a tool made it; check pasted claims ("access blocked") with a tool. `ActOnStopMiddleware` (`engine/middleware.py`) enforces it once per turn. If the model stops having used no tool while asking the user to act or saying it has no access, or claims a change no tool made, its stop is refused and it is told to do the work. If an unbacked claim still comes through, the chat shows a warning.

`models.resolve_harness_model()` maps any name to `(provider, model)`. This covers aliases such as `neon` → `gemini-4-neon-medium`, `claude:` / `agy:` prefixes, `gemini-*` and `claude-*`. `/model`, `/supervisors`, `/handoff` and the build-model picker all use it.

### Escalation, supervisors, hand-off

- **Failure signals** (`chat.escalation`):
  - tool errors in a row (your declines don't count);
  - the same failing command;
  - idle time with no new tokens;
  - the request time limit;
  - an empty answer;
  - repetition.
- **Supervisors** (`supervisors.py`): `consult_supervisors_parallel` asks any mix of Claude Code and `agy` models at once, read-only.
  - Claude Code runs with `--tools Read,Grep,Glob`. `agy` runs with `--mode plan --sandbox`, plus a hash check of the folder before and after.
  - Open item: `agy` warns that `--mode plan` has no effect while `--disable-slash-commands` is set (Atlas sets both), so for `agy` the read-only guard is the prompt, `--sandbox` and the hash check, which reports any change.
  - Answers are labelled A, B, … in random order and merged by Neon Medium (`consolidator: always_neon`), or only on disagreement (`on_conflict`). If Neon fails, Sonnet merges.
  - The consolidated guidance is capped at `guidance_max_tokens`.
  - This is coding guidance (root cause, steps, files, checks) for Gemma's `consult_supervisors` tool, escalation and the `/plan` review.
- **`/supervise`** (`review_answer_parallel` in `supervisors.py`): with `chat.supervise_access: full` (default) each supervisor works in its own copy of the folder and added folders (`handoff.copy_folders`): Claude through `ClaudeCodeAdapter.run_review_task` (`--restricted --strict-mcp-config`, live approvals; not `--safe-mode`, which turns the approval server off), agy through `run_structured(mode="accept-edits", allow_changes=True)`. Their changes come back as `SupervisorEdit`s, offered one by one after the answer by `apply_supervisor_edits`, which skips a diff whose files changed since its copy. With `read-only` (or a read-only session) the supervisors (same read-only flags as above) read the real folder. Either way they review the last question and the chat model's answer, with the Qdrant / Obsidian excerpts that turn had, and each returns `problems` plus a `better_answer`. Several reviews are merged blind into one by `chat.review_merger` (default Sonnet; `--merge-by` per call); if it fails, the other of Sonnet / Neon Medium merges, then the most confident review is shown. The better answer is recorded as the latest turn, so follow-ups and `/undo` work on it; a Claude Code / `agy` chat model gets it with the next message, since its own session lacks it. With no answer yet, the focus text goes to the chat model first (`handle_chat_turn`), then to the review. `--whole-session` saves the models, focus and merger in `SessionMetadata.auto_supervise*`; `handle_chat_turn` then calls `_review_each_answer` after every turn that produced an answer, until `/supervise off` ([design](docs/SUPERVISE_SESSION_DESIGN.md)).
- **Hand-off** (`handoff.py`): the task goes to the `chat.handoff` models in order. Each runs in a temporary copy of the folder (ignored folders, credential files and links are left out). The diff is applied only after approval and only if the folder didn't change in the meantime. Links to data outside the folder are skipped, not fatal.
- **OpenRouter** is used only when both harnesses fail and you say yes (`openrouter_fallback: ask`; `never` turns it off).

### Plan → review → build (`ergonomics.py`)

`/plan <requirements>` runs this flow. In an empty folder, typing requirements offers it once per session (interactive terminals only).

1. **Plan.** A read-only turn of the chat model writes `## Goal / Approach / Files / Steps / Risks`. It is saved to `PLAN.md` at the folder root, with a hashed copy in `.atlas/artifacts/plan.md` (`artifacts.py`). A `PLAN.md` that Atlas didn't write (or that you edited) is only overwritten after you say yes; otherwise the plan goes to the artifact only.
2. **Review.** The active supervisors read `PLAN.md` read-only, with the requirements as context. The review is saved to `.atlas/artifacts/review.md` and its calls are recorded. Turn it off with `chat.plan_review: false`.
3. **Revise once.** The planner gets the consolidated review and rewrites `PLAN.md`. The review runs only once per `/plan`.
4. **Decide.** You choose build / revise (with feedback) / cancel.
5. **Build.** A picker offers the current model, Gemma, and every Claude Code and `agy` model. The choice goes through `/model`, so a local model is started if needed.
   - The approval is bound to the SHA-256 of `PLAN.md` at that moment, so edits you made in your editor are what gets built.
   - The build turn is told the file and its hash. The picked model stays the chat model.

## 3. Harness adapters (`src/atlas/harnesses/`)

- **`claude_code.py`**: Claude Code.
  - **Structured calls** (supervisors, consolidation, skill-gen synth) are read-only and run with `--safe-mode` when available, so your own `CLAUDE.md`, plugins and hooks stay out.
  - **Workspace tasks** (hand-off) get file tools only.
  - **Chat turns** use `--resume`. With the chat's approver they run `--permission-mode default --allowedTools Read,Grep,Glob,Edit,Write` with `Bash`, `WebFetch` and `WebSearch` also offered, and `--permission-prompt-tool mcp__atlas__approve` (from `--mcp-config`): each command and page waits for your answer, and the wait doesn't count against the turn's time limit. In `read-only` there is no `Bash`, `Edit` or `Write`.
  - **Review tasks** (`run_review_task`, `/supervise` with full access) run in a copy with `--restricted --strict-mcp-config --no-session-persistence` and live approvals, without `--safe-mode` (it turns `--mcp-config` servers off).
  - A cancelled call kills its process.
- **`antigravity.py`**: `agy`.
  - Structured calls (`--json-schema`, `--sandbox`, `--mode plan` for read-only), workspace tasks, chat turns (`--conversation`), and `list_models()` (parses `agy models`).
  - Chat turns and full-access supervisors get your session approvals as `--settings` permission rules (`agy_permission_settings` in `tui/tools.py`), because headless `agy` can't ask; actions it skipped are reported after the reply. Full-access supervisors use `run_structured(mode="accept-edits", allow_changes=True)`.
  - It also has the optional SDK adapter.
- **`approval_bridge.py`** and **`approval_mcp.py`**: live approvals for `claude -p`. The bridge opens a unix socket in a private temp folder with a per-run token and writes the `--mcp-config`; Claude starts `approval_mcp.py` (standard library only, `python -I`), whose `approve` tool forwards each request to the chat's approval card. Requests are answered one at a time; if Atlas can't be reached, the request is denied.
- **`local_openai.py`**: `run_openai_tool_loop`, the streaming tool loop shared by Gemma chat. It has guards for repetition, broken tool JSON and idle time.
- **`acp.py`**: Agent Client Protocol client, with Seatbelt sandboxing on macOS.
- **`__init__.py`**: `run_doctor`. `conformance.py` holds the five live probes behind `atlas doctor --conformance`.

## 4. Inner engine (`src/atlas/engine/`)

Shared building blocks ([ADR 0002](docs/decisions/0002-harness-engineering-upgrades.md)):
- unique-match edits and file history (`edit.py`);
- the policy rail and macOS Seatbelt sandbox (`policy.py`, `sandbox.py`) and hooks;
- secret masking (`secrets.py`);
- stuck detection and auto-condensing (`condenser.py`, `view.py`);
- truncation (`truncate.py`);
- the trajectory DAG;
- the goal controller and critics (`goal.py`, `critics.py`), used by `/goal`;
- agent tools (`update_steps`, `update_focus`);
- the loop engine and transports, plus `TestLLM` (`testing/`) for offline scripted tests.

## 5. Routing, limits and telemetry

- **`router.py`**: `ModelRouter`. It runs LiteLLM calls (the OpenRouter chat model, skill-generator roles) and harness backends for the `skill_*` roles (with `fallback: router`). It enforces concurrency, output and time limits, budgets (`max_cost_usd`) and key fallback, and logs every call.
- **`telemetry.py`**: token and cost extraction with honest `cost_source` / `auth_mode`, the API-equivalent estimate (`api_equivalent_cost`, the config's `pricing` table), and the JSONL ledger. Chat sessions write one ledger line with `mode: chat` (turns, supervisors, consolidation, hand-offs, plan reviews).

## 6. Skills, skill generator, knowledge

- **`skills.py`**: allowlisted `SKILL.md` discovery from `skills.sources`, chat skills by role (`skills.by_role.chat`), at most two active per session. Read-only copies are made for harness chat models.
- **`skill_gen/`**: `atlas generate-skill` and `/generate-skill`. It resolves, extracts (PDF or Markdown), chunks, then runs outline → distill → reduce → synth with typed outputs. It renders and validates the skill, installs it atomically, and can resume with `--from-run`. See the [plan](docs/SKILL_GENERATOR_PLAN.md).
- **`knowledge.py`**: Qdrant search (Gemini embeddings or lexical fallback) and the read-only Obsidian brain, used as chat tools or as attached context. `auto_knowledge_block` is the search-first step: before each chat turn Atlas searches both (`knowledge.auto_context: always | keywords | off`, with `grounding_query` dropping filler words) and puts a `<RETRIEVED_KNOWLEDGE>` block before the message for every chat model.

## 7. Verification (`src/atlas/verify.py`)

`atlas verify` and `/verify` detect the stack and run checks with credentials stripped from the environment, with no model calls:
- **Python:** `compileall`, `pytest`, `ruff`; a temporary venv if dependencies are declared.
- **Node:** install if needed, `npm test` or `node --test`, and the `typecheck` / `build` / `lint` scripts.
- **Optional:** `--test-hygiene` and `--product-contract`.

## 8. Module reference

| Path | Responsibility |
| :--- | :--- |
| `src/atlas/cli.py` | `atlas` / `atlas chat` (`-c`, `-r`, `--conversation`, `--model`, `-p`, `--output-format`, `--worktree`, `--no-local-start`), `verify`, `tokens`, `validate-config`, `doctor`, `detect-local`, `stop-local`, `qdrant`, `brain`, `generate-skill`, `update`, `uninstall`; loads the checkout's `.env` then `~/.atlas/.env` (never the working folder's) |
| `src/atlas/tui/` | Chat session and UI: `app.py`, `drivers.py`, `models.py`, `tools.py`, `supervisors.py`, `handoff.py`, `ergonomics.py` (`/plan`, `/goal`, `/grill-me`, `/rewind`, `/fork`, `/learn`, `/btw`, `/diff`, `/artifact`, `/context`), `session.py`, `keys.py`, `pickers.py`, `renderer.py`, `streaming.py`, `tool_blocks.py`, `background.py`, `clipboard.py`, `completers.py`, `slash.py`, `slash_handlers.py` (`/generate-skill`, `/worktree`, `/stream`, utility commands), `ui_helpers.py` (toolbar, prompt and status helpers), `terminal_restore.py` (`TerminalGuard`), `usage.py` (`/usage`), `branding.py` |
| `src/atlas/harnesses/` | `claude_code`, `antigravity` (CLI + SDK), `local_openai`, `acp`, `approval_bridge` + `approval_mcp` (live approvals for `claude -p`), `mcp_http` (localhost MCP server: knowledge tools, `consult_supervisors`), `process_group` (process groups, PID registry, version cache and floors), `quota_guard` (quota cooldowns, `agy` concurrency cap), `conformance`, doctor |
| `src/atlas/engine/` | Inner engine (see §4) |
| `src/atlas/router.py`, `config_loader.py`, `telemetry.py`, `llm_utils.py`, `schemas.py` | Routing and limits, config discovery and `~/.atlas/config.yaml` merge, usage and ledger, prompt loading and JSON extraction, shared models |
| `src/atlas/workspace_checkpoints.py` | Per-turn checkpoints for `/rewind --files` (temporary-index git snapshots; a shadow repo for non-git folders), session worktrees (`--worktree`, `/worktree`), APFS `clonefile` copies, cached file hashes |
| `src/atlas/installer.py` | `atlas update` and `atlas uninstall` for the `scripts/install.sh` install |
| `src/atlas/local_bootstrap.py`, `local_models.py` | Local model start-up and discovery |
| `src/atlas/skills.py`, `skill_gen/`, `knowledge.py`, `webfetch.py`, `lessons.py`, `rules.py`, `repo_map.py`, `artifacts.py`, `verify.py`, `fingerprints.py` | Skills, skill generator, knowledge, web pages for `web_fetch` (public http(s) only, 2 MB cap), lessons, rules, repo map, artifacts, verification, failure fingerprints |
| `config/harness.yaml`, `config/models.yaml` | Everyday harness profile; pure-OpenRouter profile |
