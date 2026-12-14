# Atlas Interactive CLI Plan

> **Update (2026-12-03, later).** `/supervise` changed: the supervisors now review your last question and the chat model's answer (with the Qdrant / Obsidian excerpts it had) and write a better answer, which becomes the latest reply. `/supervise opus` picks models for one call; several reviews are merged by `chat.review_merger` (default Sonnet), not by `chat.consolidator`, which still merges Gemma's escalation guidance (it also merged plan reviews until 2026-12-11; they are now merged without a model). Atlas also searches Qdrant and Obsidian before every chat answer (`knowledge.auto_context: always`). Current behaviour: [TESTING_AND_DEPLOYING.md](TESTING_AND_DEPLOYING.md#command-reference).

> **Partly history (2026-12-03).** Chat `/build` and `/spec` were removed with the spec-to-app pipeline. Their place is taken by `/plan`: requirements -> `PLAN.md` -> supervisor review -> one revision -> build with a picked model (also offered when you type requirements into an empty folder). Supervisors and hand-off now accept any Claude Code or `agy` model. See [README](../README.md). Since 2026-12-11/12 the review uses role and platform lenses and is followed by a coverage check with up to two targeted revisions: [PLAN_REVIEW_UPGRADE_DESIGN.md](PLAN_REVIEW_UPGRADE_DESIGN.md).

> **Status:** Implemented (Phases 1–6: `local_bootstrap.py`, `src/atlas/tui/`, CLI `--resume`/`-c`/`chat`/`stop-local`; Wave 4 ergonomics; [ATLAS_TUI_PRESENTATION_DESIGN.md](ATLAS_TUI_PRESENTATION_DESIGN.md); [TUI_TIER1_DESIGN.md](TUI_TIER1_DESIGN.md); `/generate-skill`) · 2026-12-02. User decisions are recorded under [Decisions](#decisions).
>
> **Scope:** Plan only; no CLI implementation is included here.
>
> **Related:** [Architecture](../ARCHITECTURE.md) · [Harness plan](HARNESS_PLAN.md) · [Workflow UI plan](VISUAL_WORKFLOW_UI_PLAN.md)

## Goal

Add an interactive terminal experience to Atlas, in the style of Claude Code and the Antigravity CLI (`agy` 1.5.15), while keeping the existing spec-to-app workflow unchanged. Atlas gets two ways to work:

1. **Build:** Give Atlas a Markdown spec (a file under `specs/`, or a description that Sonnet turns into one) and run the existing build, verification and reporting pipeline.
2. **Chat / DIY:** Talk to Atlas in the terminal and have it work in the current folder. On launch, Atlas automatically checks and starts **either LM Studio first or Ollama second (never both)** so local Gemma 4 12B is warm and ready. On hard problems, Sonnet and Neon Medium advise in parallel (consolidated cleanly for Gemma). When Gemma still can't finish, the task moves to the Sonnet and Neon Medium harnesses, as the build's offload does today.

Atlas uses the official **Lungisi** logo (`docs/assets/lungisi-logo.png`, with the `atlas` CLI command kept for compatibility). Brand constants and the terminal emblem live in one `branding.py` module so they can be adjusted in one place without touching CLI logic.

![Official Lungisi logo](assets/lungisi-logo.png)

## Decisions

Confirmed by the user on 2026-11-27:

1. **Supervisors advise; they don't edit.** For a hard problem, Sonnet (Claude Code) and Neon Medium (`agy` `gemini-4-neon-medium`) are asked in parallel, read-only. Neon Medium, which has the larger context window, then consolidates both answers (labelled A/B in random order) into one guidance message, and that is what Gemma receives (`consolidator: always_neon`). `consolidator: on_conflict` is an opt-in that skips the merge call when the two answers look alike.
2. **Automatic move to the harnesses, with a notice.** When Gemma can't finish a task, even with guidance, Atlas hands it to Sonnet, then Neon Medium, and says so in the transcript. OpenRouter is used only when the user opts in.
3. **Sonnet writes specs from chat.**
4. **Default config in TUI (`Option 1` confirmed):** Chat automatically selects `config/harness.yaml` when it exists in the workspace, and `/build` from chat uses that same config. The banner shows which config is active.
5. **Exclusive local-brain auto-start on launch (`LM Studio` $\rightarrow$ `Ollama`, never both):** Starting `atlas` (when the driver uses local inference) probes and starts **LM Studio first** (`http://localhost:1234`, loading `google/gemma-4-12b-qat` at `>= 49,152` context); **only if LM Studio cannot start or lacks the model** does Atlas check and start **Ollama** (`http://localhost:11434`, `gemma4:12b-mlx` with `OLLAMA_CONTEXT_LENGTH=64000`). It never starts both servers or holds two local models in your 24 GB unified memory.

Applied as defaults (change them here if needed):

6. `atlas` with no command starts chat in a terminal; `atlas chat` is the explicit form.
7. A spec is shown and confirmed before any build starts.
8. In the default permission mode, every file change and shell command is approved first. That includes work handed to a harness: it runs in a scratch copy and its diff is applied on approval.
9. Sessions are stored in `~/.atlas/sessions/`; `/history off` makes a session leave no transcript.

## Review synthesis (Codex + Claude + Antigravity verification)

| Area | Kept from Codex & Claude review | Refined after checking this Mac (`M5 24 GB`) & codebase |
| --- | --- | --- |
| **Tool loop** | Extract one shared tool loop from [`LocalOpenAIAdapter`](../src/atlas/harnesses/local_openai.py) parameterized by `workspace_root` and `approval_hook` (no duplicate loop; drop `build`'s file-write stall timer in chat). | Keep as designed. |
| **Supervision consolidation** | Blind A/B labelling, `<= 2,000`-token guidance cap for Gemma, graceful single-supervisor `429` handling, and `/supervise --raw`. | Neon Medium always consolidates (the user's decision, restored 2026-11-28, updated from Hydrogen to Neon Medium). `consolidator: on_conflict` remains as an opt-in to save one `agy` call (~10–15 s and some quota) when a word-overlap check finds the answers alike; on "agreement" it lists both answers' steps without merging them. |
| **`agy` flags & read-only guard** | Before/after SHA-256 workspace file hash check around Neon Medium consultations, since prompt rules alone aren't hard enforcement. | Verified on installed `agy` 1.5.15 (`agy --help --mode`): `agy` natively supports `--mode plan`, `--mode accept-edits`, `--mode auto`, `--conversation <id>`, and `--output-format stream-json`. Pass `--mode plan --sandbox` *plus* keep the SHA-256 hash check as defense-in-depth. |
| **Install packaging** | Keep CI lightweight. | Put `rich` and `prompt_toolkit` in core `pyproject.toml` `dependencies` (both are small, pure-Python wheels) rather than hiding them behind an optional `atlas[chat]` extra that would make bare `atlas` fail with `ImportError` on a standard `pip install -e .`. |
| **LM Studio discovery** | Warn if a 26B model is loaded before starting a local build. | Verified on this Mac: `lms` lives at `~/.lmstudio/bin/lms` (often missing from default non-interactive `PATH`) and `google/gemma-4-12b-qat` (7.15 GB) is already installed alongside the unloaded 26B. The new startup bootstrapper checks both `PATH` and `~/.lmstudio/bin/lms`, asks before unloading any model it did not load (a `> 14B` model must go for Gemma to fit; a smaller one can stay loaded), and enforces exclusive LM Studio $\rightarrow$ Ollama startup. |

## Review fixes (2026-11-28)

Claude tested Neon's implementation and fixed these before the first live run (regression tests in `tests/test_tui_review_fixes.py`):

1. **Ctrl+C / Esc during a chat `/build`** now asks "Cancel the running build?", cancels the pipeline (child `claude` / `agy` / test processes are killed, the run's `manifest.json` says `cancelled`) and returns to the chat. Before, the build could not be stopped and the chat crashed when it finished.
2. **Esc or Ctrl+C during a reply** cancels it (a key watcher reads the keyboard while Atlas works; text typed meanwhile pre-fills the next prompt).
3. **Esc pressed while typing** no longer cancels the next message.
4. **Natural-language builds** only trigger for clear requests: `build @specs/foo.md` (previewed as usual), `build this` / `build it` and `build (me) a/an … app/website/api/tool …`, the last two only after a yes. Messages like "build fails on CI …" stay chat.
5. **Declined edits and commands** are not counted as Gemma failures, so saying no never escalates to supervisors or a hand-off.
6. **Symlinks to data outside the folder** no longer break supervisors, hand-offs or harness drivers (they are skipped; the build pipeline still rejects them in app folders).
7. **More failure signals:** an empty answer (e.g. all tool turns used), getting stuck repeating itself twice, and 10 minutes of Gemma's own time per request (time spent waiting for your approval or for supervisors doesn't count) now escalate. In read-only mode Atlas reports instead of handing off (and never offers OpenRouter for it).
8. **Local start-up asks before unloading** any LM Studio model it did not load (chat, `atlas build` in a terminal, `detect-local --ensure`); without a terminal it never unloads.
9. **Ledger:** `/supervise`, `/handoff`, the automatic hand-off when Gemma is unavailable, and Sonnet's spec writing are recorded in the session and in `usage/ledger.jsonl` (`mode: chat`).

Also: `consolidator: always_neon` (Neon Medium) is the default (updated from Hydrogen to Neon Medium), Gemma replies stream live via `on_text_delta`, `/compact` summarizes older turns, `chat.supervisors` configures active supervisors, and hand-off prompts include supervisor advice plus what Gemma already tried.

## Command and conversation surface

| Invocation | Behavior |
| --- | --- |
| `atlas` | Run preflight local-brain check (LM Studio $\rightarrow$ Ollama) and start a new chat session in a TTY. In a non-interactive shell, print help and exit. |
| `atlas chat [--model <driver>] [--config <path>] [--no-local-start]` | Explicit chat entry point (`--no-local-start` skips daemon auto-launch). |
| `atlas -c` / `atlas --continue` | Resume the most recent session for this folder. |
| `atlas --resume [<session-id>]` / `-r [<id>]` | Resume a session by ID, or pick from a list when no ID is given (`claude --resume` style). |
| `atlas --conversation=<session-id>` | Alias for `--resume <id>` (`agy` 1.5.15 flag parity). |
| `atlas stop-local` | Unload any model / stop any background LM Studio server or `ollama serve` daemon that Atlas started (tracked in `~/.atlas/runtime.json`). |
| `atlas build <spec.md>` / `atlas run <spec.md>` | Existing build pipeline, unchanged (auto-starts local brain when configured with `local_harness`). |
| `atlas doctor [--conformance] [--live] [--json]` | Now prefers `config/harness.yaml` automatically (matching `atlas chat`), prints `Terminal:` diagnostics, and runs 5 live probes per harness with `--conformance`. |
| `atlas plan`, `verify`, `ui`, `detect-local`, `tokens`, `generate-skill`, etc. | `atlas tokens --session <id>` adds per-session usage; `atlas generate-skill` turns PDFs/Markdown into a standalone Agent Skill. |

Chat commands:

- `/build <@specs/file.md | slug | description>`: use an existing spec under `specs/`, or have Sonnet write one from the description; show it; ask before building.
- `/build`: have Sonnet write a spec from the conversation so far; show it; ask before building.
- `/spec <description>`: same as `/build <description>`, but stop after saving `specs/<slug>.md`.
- `/model [driver]`: show or change the chat driver (`gemma`, `sonnet`, `opus`, `neon-medium`, `neon-high`, or an OpenRouter model). Affects chat only, never the build pipeline's model roles.
- `/supervise [question]`: ask Sonnet and Neon Medium now. `/supervise --raw` also shows both answers before consolidation.
- `/handoff [sonnet|neon-medium]`: move the current task to a harness now.
- `/permissions [ask|auto-edit|read-only]`: show or change the approval mode.
- `/local [status|restart|stop]`: inspect or cycle the active local inference backend (LM Studio or Ollama).
- `/tokens`: session tokens and estimated cost at API prices.
- `/compact`, `/clear`: summarise or drop earlier conversation to free context.
- `/resume [<session-id>]`, `/history off`.
- `/exit` or `Ctrl+D`: save and exit, printing the resume command when history is on.

Added by the harness upgrade (Wave 4, `docs/HARNESS_UPGRADE_BUILD_PLAN.md`):

- `/plan [topic]`: one read-only turn writes a plan to `.atlas/artifacts/plan.md`. You then choose proceed (the approval is bound to the plan's SHA-256), revise, or cancel.
- `/context`: estimated tokens per part of the prompt (system, tool schemas, summary, conversation) against the context window.
- `/rewind [n|event_id]` (alias `/undo`): step the conversation back. Nothing is deleted: the next turn starts a new branch. Files are not reverted; Atlas lists the ones those turns changed.
- `/fork [name]`: copy the current branch into a new session and switch to it.
- `/grill-me [topic]`: a design interview, one question at a time with a recommended answer. Saved as `design.md`; Atlas can then have the spec writer draft a spec from it.
- `/goal [--check CMD] [--max N] [--scope GLOB] [--no-changes] <objective>`: keep working until the critics (including `ScopeCritic` when `--scope` is set) pass. With `--check`, Atlas runs `CMD` itself after each step and stops when it exits 0.
- `/learn [@file] [note]`: save a lesson about a file to `.atlas/lessons.json`, only after you say yes. It is shown with that file (in `lookup_repo_map`) until the file changes.
- `/btw <question>`: a side question on a copy of the context. Nothing is added to the conversation or the transcript.
- `/diff [--stat]`: uncommitted changes (git), or the files this session touched.
- `/artifact [name]`: list saved plans and designs, or show one.

Added by TUI Presentation, Tier 1 upgrades (`docs/TUI_TIER1_DESIGN.md`), and Skill Gen:

- `!<command>`, `Ctrl+B`, `/jobs [list|show <id>|kill <id>]`: run shell commands directly in its own process group (`PolicyRail`-gated, optional Seatbelt via `chat.shell_sandbox: true`), background running `!cmd` via `Ctrl+B`, and inspect/kill detached jobs.
- `?`, `Shift+Tab`, `Ctrl+P`, `Ctrl+S` / `Alt+S`, `Esc Esc`, `Ctrl+G` / `/edit-prompt`, `/ml` (`/multiline`): shortcuts reference, live mode cycling (`ask → plan (next) → auto-edit → read-only`), Command Palette, draft stash/pop, quick clear/rewind (with 1s post-turn guard), `$EDITOR` drafting, and multiline input toggle.
- Arrow-key / fuzzy pickers (`/model`, `/resume`, bare `/rewind`, `/theme`, `/expand`) and Deny-default approval cards (`y`/`n`/`a`/`e`, stopping active spinner/stream before prompting).
- Structured tool blocks (`● Read/Edit/Write/Search/Bash ...` + preview tree) and `/expand [n]` (`Ctrl+O` for latest).
- `/copy [n] [path]` and `/export [path]`: secret-masked Markdown clipboard (`pbcopy`/`wl-copy`/`xclip` + size-capped OSC 52 + `0600` `.atlas/last-copy.txt` backup) or workspace-contained export with symlink and overwrite guards.
- `/theme [lungisi-dark|lungisi-light|terminal|auto]` and `/stream [on|off|status]`: theme switcher (`COLORFGBG` + macOS `AppleInterfaceStyle` for `auto`) and opt-in progressive block-streaming Markdown (`chat.stream_markdown: false` by default).
- `/generate-skill <source>`: turn a PDF, Markdown docs folder, or `skill_gen.library_dirs` entry into a standalone Agent Skill.

With `chat.agent_tools: true` (the default), the model can keep a live checklist (`update_steps`) and a focus line (`update_focus`), printed as they change.

Keys: `Esc` or `Ctrl+C` stops the current reply, tool loop or command. During a build, either one asks whether to cancel the build. The session stays open in both cases.

Natural-language build intent is recognised only for clear requests (`build @specs/foo.md`; `build this`; `build me a … app/website/api/tool …`, the last two after a yes) and then follows the same spec preview and confirmation as `/build`. Everything else, including "build fails on CI …", is answered as chat. `/build` stays the unambiguous command.

### Launch sketch

```text
[Local Brain] Checking LM Studio (primary)...
  ✓ LM Studio server ready on http://localhost:1234
  ✓ Model 'google/gemma-4-12b-qat' loaded (ctx=49,152 · 7.15 GB · Ollama skipped)

  ▄▄████▄▄    Atlas · Gemma 4 12B (LM Studio) · config/harness.yaml
 ██▀▀██▀▀██   ~/Documents/atlas · permissions: ask before writes
 ██▄▄██▄▄██   supervisors: Sonnet || Neon Medium (read-only)
 ▀▀      ▀▀

Resume with -c (or command below):
atlas --resume 6d157980-9ba9-4192-bd8d-e6273178231a

> why does the refresh-token test fail?

○ Thought for 1.6s
● Explored 3 files (auth.py, test_tokens.py, config.py) (ctrl+o to expand)
● Supervised: Sonnet || Neon Medium, merged by Neon Medium (ctrl+o to expand)

The token is written before the expiry check in `auth.py:84`, so expired tokens overwrite valid ones...

> /build @specs/example-app.md
Spec: specs/example-app.md → app/example-app/ · config/harness.yaml
Start the Atlas build? [Y/n]
```

The logo is drawn from a 5-row Rich half-block text constant in `src/atlas/tui/branding.py` (acacia tree in a golden globe crest), with an ASCII tree + `LUNGISI` fallback for `NO_COLOR` or dumb terminals. `docs/assets/lungisi-logo.png` stays as the high-resolution brand asset; nothing decodes the PNG at runtime.

## Local brain preflight & auto-start (`LM Studio` $\rightarrow$ `Ollama`, never both)

When `atlas` starts with the default `gemma` driver (or runs `atlas build` with `backends.builder.type == "local_harness"`), a dedicated preflight module (`src/atlas/local_bootstrap.py`) ensures **exactly one** local server is running and holding a `<= 14B` Gemma 4 model with `>= 49,152` context. When the user explicitly starts with a non-local driver (`atlas --model sonnet`) or passes `--no-local-start`, this step is skipped so 8 GB of RAM isn't allocated unnecessarily.

```mermaid
flowchart TD
    Start["atlas launch (driver=gemma)"] --> ProbeLM["1. Probe LM Studio<br/>GET http://localhost:1234/v1/models & /api/v0/models"]
    ProbeLM -->|"Reachable"| CheckLMModel{"google/gemma-4-12b-qat<br/>loaded with ctx >= 49152?"}
    ProbeLM -->|"Unreachable"| FindLMS{"lms binary found?<br/>(PATH or ~/.lmstudio/bin/lms)"}

    FindLMS -->|"Yes"| StartLMS["Start LM Studio server:<br/>lms server start (or background app daemon)<br/>Log -> ~/.atlas/logs/lm_studio.log<br/>Poll /v1/models up to 20s"]
    StartLMS -->|"Healthy"| CheckLMModel
    StartLMS -->|"Timed out / errored"| FallbackNotice
    FindLMS -->|"No"| FallbackNotice

    CheckLMModel -->|"Yes (and no >14B loaded)"| SmokeLM["Tool smoke check (ping)"]
    CheckLMModel -->|"Not loaded / ctx < 49152 / 26B loaded"| LoadLM["If >14B loaded: ask, then lms unload &lt;model&gt;<br/>lms load google/gemma-4-12b-qat -c 49152 --ttl 1800 -y"]
    CheckLMModel -->|"Model not installed"| FallbackNotice
    LoadLM -->|"Loaded"| SmokeLM
    LoadLM -->|"Failed"| FallbackNotice

    SmokeLM -->|"Pass"| ReadyLM["✓ Use LM Studio ONLY<br/>(Never start Ollama; warn if Ollama /api/ps has a loaded model)"]
    SmokeLM -->|"Fail"| FallbackNotice

    FallbackNotice["⚠️ LM Studio unavailable -> Check Ollama fallback"] --> ProbeOL["2. Probe Ollama<br/>GET http://localhost:11434/api/tags"]
    ProbeOL -->|"Reachable"| CheckOLCtx{"Check /api/ps:<br/>loaded below 49152 ctx?"}
    ProbeOL -->|"Unreachable"| FindOL{"ollama binary on PATH?"}

    FindOL -->|"Yes"| StartOL["Spawn detached:<br/>OLLAMA_CONTEXT_LENGTH=64000 OLLAMA_KEEP_ALIVE=15m ollama serve<br/>Log -> ~/.atlas/logs/ollama.log · Save PID in ~/.atlas/runtime.json<br/>Poll /api/tags up to 15s"]
    StartOL -->|"Healthy"| CheckOLTags
    StartOL -->|"Timed out"| NoLocal
    FindOL -->|"No"| NoLocal

    CheckOLCtx -->|"Low ctx (<49152)"| ReloadOL["Warn & reload / restart if Atlas-owned,<br/>else pass num_ctx=49152 & verify /api/ps"]
    CheckOLCtx -->|"OK or unloaded"| CheckOLTags["Verify gemma4:12b-mlx or gemma4:12b in /api/tags"]
    ReloadOL --> CheckOLTags

    CheckOLTags -->|"Installed"| SmokeOL["Tool smoke check (ping) -> loads model at >=49K ctx"]
    CheckOLTags -->|"Missing"| PullHint["Print: ollama pull gemma4:12b-mlx"] --> NoLocal
    SmokeOL -->|"Pass"| ReadyOL["✓ Use Ollama ONLY"]
    SmokeOL -->|"Fail"| NoLocal["No local brain ready -> notify user & hand off to Sonnet harness"]
```

### Operational details (aligned with `start_services.sh` pattern)

1. **Binary resolution on macOS:** Checks `shutil.which("lms")` *and* `~/.lmstudio/bin/lms` (plus `/Applications/LM Studio.app` if the core daemon needs waking before `lms server start`), and `shutil.which("ollama")` / `/opt/homebrew/bin/ollama`.
2. **Context-window protection on auto-start:**
   - **LM Studio:** Runs `lms load google/gemma-4-12b-qat --context-length 49152 --ttl 1800 -y` if the model isn't loaded or was loaded with a smaller default context. If `google/gemma-4-26b-a4b-qat` (or any `> 14B` model) is loaded, Atlas asks before unloading it; if you say no (or no one can be asked, e.g. a script), it leaves the model alone and the local brain is reported unavailable, so chat hands work to Sonnet/Neon Medium. Other models (`<= 14B`) are also only unloaded after a yes; otherwise they stay loaded alongside Gemma with a memory warning.
   - **Ollama:** Spawns `ollama serve` with `OLLAMA_CONTEXT_LENGTH=64000` and `OLLAMA_KEEP_ALIVE=15m` in its environment. Without `OLLAMA_CONTEXT_LENGTH`, a background `ollama serve` defaults to 4,096 tokens and fails Atlas's `min_context_tokens: 49152` check.
3. **Mutual exclusion & memory hygiene:**
   - If LM Studio succeeds, Atlas **never** starts `ollama serve`. If an already-running Ollama daemon happens to hold a model in `/api/ps` at the same time, Atlas prints a one-line warning (`Ollama also has <model> in RAM; run 'ollama stop <model>' to free ~8 GB`).
   - Idle TTLs (`--ttl 1800` on LM Studio, `OLLAMA_KEEP_ALIVE=15m` on Ollama) automatically release the ~7.5 GB model weights after idle time even if you close the terminal window.
4. **PID & ownership tracking (`~/.atlas/runtime.json` & `~/.atlas/logs/`):**
   - Records `{provider, pid, started_by_atlas, model_loaded_by_atlas, log_path, started_at}`.
   - Daemon stdout/stderr goes to `~/.atlas/logs/lm_studio.log` or `~/.atlas/logs/ollama.log` (never polluting the TUI; last 20 lines shown automatically if health polling times out).
   - `atlas stop-local` (or `/local stop` in chat) cleanly stops/unloads **only** processes or models started by Atlas; pre-existing user servers (`started_by_atlas: false`) are left untouched.

## Architecture

```mermaid
flowchart TD
    CLI["atlas command"] --> Dispatch{"TTY and command?"}
    Dispatch -->|"bare / chat"| Boot["Local Brain Bootstrapper<br/>(LM Studio first -> Ollama fallback)"]
    Boot --> Chat["Interactive session"]
    Dispatch -->|"build spec.md"| BuildCLI["Existing CLI build path"]
    Chat <--> Sessions[("~/.atlas/sessions")]
    Chat --> Driver{"Chat driver"}
    Driver -->|"default"| Gemma["Local Gemma 4 12B<br/>shared tool loop from local_openai"]
    Driver -->|"/model"| HarnessDrv["Claude Code or agy as driver"]
    Driver -->|"/model, opt-in"| Cloud["OpenRouter model"]
    Gemma --> Gate["Workspace tools + approval gate"]
    Cloud --> Gate
    Gemma -. "hard problem" .-> Consult["Sonnet || Neon Medium<br/>read-only (--tools Read,Grep,Glob / --mode plan --sandbox)"]
    Consult --> Merge["Neon Medium consolidates<br/>(or deterministic merge with on_conflict)"]
    Merge -. "one guidance message" .-> Gemma
    Gemma -. "still failing" .-> Handoff["Hand-off: Sonnet, then Neon Medium<br/>in a scratch copy"]
    Handoff -. "both fail" .-> AskOR{"Use OpenRouter? (billed)"}
    HarnessDrv --> Diff["Diff review: keep or revert"]
    Handoff --> Diff
    Chat --> SpecRef["@specs/file.md or slug"]
    Chat --> SpecW["Sonnet writes specs/slug.md"]
    SpecRef --> Confirm{"Build?"}
    SpecW --> Confirm
    Confirm -->|"yes"| Run["runner.run_build(...) in a worker thread"]
    BuildCLI --> Run
    Run --> Events["RunEventBus progress"]
    Events --> Chat
    Chat --> Ledger[("usage/ledger.jsonl")]
```

### Chat driver

- **Gemma 4 (default):** local, backed by whichever single local server (`lm_studio` or `ollama`) passed the preflight bootstrapper above. It runs on the shared tool loop extracted from [`LocalOpenAIAdapter`](../src/atlas/harnesses/local_openai.py), carrying the 12B safeguards (SSE streaming, repetition guard, recovery from broken tool-argument JSON, usage capture). Chat passes the workspace root and an approval hook instead of `app_dir`; the build keeps using the same core.
- **Sonnet, Opus, Neon Medium, or Neon High as driver (`/model`):** each turn runs `claude -p --resume <id>` or `agy -p --conversation=<id>` (with `--output-format stream-json` where supported). Atlas sets session permissions (read-only, or edit tools without shell) and shows the workspace diff after each turn with keep or revert.
- **OpenRouter model (`/model`, opt-in):** goes through LiteLLM with the same tool loop and approval gate as Gemma. The banner and status line mark it as billed.
- **One local model at a time:** chat and a chat-started local build share the exact same already-warmed LM Studio or Ollama instance (`google/gemma-4-12b-qat` / `gemma4:12b-mlx`), so builds launched from chat skip cold model loading.

### Supervision: Sonnet || Neon Medium (read-only)

1. **Ask both in parallel, read-only (`asyncio.gather`).** Both get the same brief: what the user asked, what Gemma tried, the last errors, and the relevant file paths:
   - **Sonnet** runs through `ClaudeCodeAdapter.run_structured` in the workspace with `--tools Read,Grep,Glob` (enforced by Claude Code).
   - **Neon Medium** runs through `AntigravityCLIAdapter.run_structured` in the workspace with `gemini-4-neon-medium` and `--mode plan --sandbox` *plus* a before/after SHA-256 workspace file hash check (offering to revert if any file changed).
   - Both return structured JSON (`SupervisorAdvice`: `root_cause`, `recommended_steps`, `target_files`, `commands_to_verify`, `risks`, `confidence`).
2. **Neon Medium consolidates (`consolidator: always_neon`, the default).**
   - A short Neon Medium call in an empty temp folder receives both answers labelled A and B in random order (so it can't favour its own) and returns one guidance object: diagnosis, ordered steps without repeats, files, commands, risks, and the points where the answers disagreed with the side it chose and why.
   - Opt-in `consolidator: on_conflict` skips that call when a word-overlap check finds the answers alike and lists both answers' steps instead.
3. **Gemma receives the guidance** as compact Markdown capped at ~2,000 tokens. The user sees a collapsible one-line summary (`ctrl+o`); `/supervise --raw` shows both original answers.

Partial failure: if one supervisor fails (for example `agy` `429 Individual quota reached`), the other's answer goes directly to Gemma with a notice. If Neon Medium fails at the consolidation step, Sonnet consolidates instead (or both structured summaries are shown side-by-side). If both fail, Atlas notifies the user and continues with Gemma; nothing goes to OpenRouter without opt-in.

### Escalation ladder

| Step | Starts when | What happens | Transcript notice |
| --- | --- | --- | --- |
| 1. Gemma | Default | Works with workspace tools under the active approval mode. | Driver + local server shown in banner and status line |
| 2. Guidance | Gemma calls `consult_supervisors`, user runs `/supervise`, or first failure signal appears | Sonnet \|\| Neon Medium in parallel, consolidated into `<= 2,000` tokens for Gemma. | `Asking Sonnet \|\| Neon Medium (read-only) …` |
| 3. Hand-off | Failure signal repeats after guidance, no local model ready, or `/handoff` | Sonnet (Claude Code, edit tools) takes the task (including supervisor guidance and what Gemma already tried) in a scratch copy; if it fails, Neon Medium (`agy`). Diff is shown for approval. Next turn returns to Gemma with a summary of changes. | `Gemma couldn't finish → handing off to sonnet -> neon-medium` |
| 4. OpenRouter | Both harnesses fail | Only with opt-in (`chat.openrouter_fallback: ask` prompts before spending; `never` stops and reports). | `Billed: OpenRouter …` |

Failure signals (starting values, tunable in `config/harness.yaml`):

- 3 tool errors in a row.
- The same command or test failing twice.
- The repetition guard tripping.
- No new tokens or tool calls for 120 s, or one request running longer than 10 minutes.
- Reaching the per-request tool-turn limit.

Scratch copy for a hand-off: in a git repository, a temporary `git worktree` with untracked (non-ignored) files copied in; elsewhere, Atlas snapshots workspace files and offers a revert. Two harnesses never write to the same folder at once.

### Workspace tools and approvals

| Action | Default (`ask` mode) |
| --- | --- |
| List, search (`glob` / `grep`) and read ordinary workspace files | Allowed; output capped; ignored and generated folders excluded. |
| Read credential files (`.env`, private keys, cloud credentials) | Denied; exceptional read requires explicit user confirmation. Supervisors and harness drivers get matching deny rules. |
| Write or edit a workspace file | Unified diff shown; ask before applying; writes stay inside the workspace. |
| Run a shell command | Exact command and working folder shown; ask before each run; `credential_free_env()` strips secret env vars. |
| Supervisor consultation | Read-only (`--tools Read,Grep,Glob` and `--mode plan --sandbox` + workspace hash check). |
| Harness hand-off or harness driver | Runs in scratch copy (hand-off) or session mode (driver); diff shown for keep/revert approval. |

`credential_free_env()` removes credentials from child process environment variables; it does not block disk reads inside shell commands and is never described as an OS sandbox.

## Build from a spec or chat

The chat build bridge calls `runner.run_build(...)` directly; there is only one spec-to-app pipeline.

### Existing spec

Accept `/build specs/example-app.md`, `/build example-app` (when `specs/example-app.md` exists), or `@specs/example-app.md`. Resolve symlinks and verify the target stays inside `specs/`. Show the spec path, target `app/<slug>/`, and active config (`config/harness.yaml`) before asking to start.

### Spec written by Sonnet

For `/build <description>`, `/spec <description>`, or bare `/build` after brainstorming in chat, Sonnet writes the spec via `ClaudeCodeAdapter.run_structured` (read-only in the workspace so it can read [`specs/TEMPLATE.md`](../specs/TEMPLATE.md) and repo conventions) and returns `{slug, title, markdown}` against a JSON schema.

Atlas verifies required template sections (`Users and use cases`, numbered `Functional requirements`, `Constraints`, `Acceptance criteria`, `Out of scope`), saves `specs/<slug>.md` without ever overwriting an existing file silently (prompting for a new slug or confirmation if present), previews the file, and asks before launching `run_build` (`/spec` stops right after saving). If Claude Code is unavailable, Neon Medium writes the spec with a notice; OpenRouter only with opt-in.

### Running the build from chat

- **Config:** chat's active config (`config/harness.yaml` when present), shown before confirmation. Standalone `atlas build` keeps its existing resolution order.
- **Threading & `clarify` Q&A:** `run_build` runs in a worker thread with its own asyncio event loop; its synchronous `ask_fn` passes clarifying questions over a thread-safe queue to the main TUI `prompt_toolkit` session, with a dedicated `BuildCancelledError` signal so `Ctrl+C` cancels cleanly instead of being treated by `clarify.py` as an empty answer `""`.
- **Progress:** attaches to [`RunEventBus`](../src/atlas/events.py) (`attach`, `events_after`, `detach`) to render live stage, `k/N` requirement, check, and supervisor updates inline in the terminal (browser `--ui` opens only if requested).
- **Afterwards:** prints the `runs/<run-id>/` and `app/<slug>/` links and records `run_id` in `session.json` so follow-up chat turns can inspect or refine `app/<slug>/` immediately.

## Usage and cost

Every chat-side model call is recorded in `usage/ledger.jsonl` with `mode: chat` and `session_id`: Gemma turns (`local_free`, `$0.00`), parallel supervisor & conflict-consolidation calls, harness hand-offs, Sonnet spec writing, and opt-in OpenRouter calls, including `telemetry.api_equivalent_cost`.

The bottom status line shows active driver + local provider (`LM Studio` / `Ollama`), session tokens, and `≈ $X at API prices` (with any billed OpenRouter spend separated, and unknown costs never shown as `$0`).

## Configuration and session storage

### Configuration (`config/harness.yaml`)

Optional `chat:` and `local_bootstrap:` settings (sensible defaults apply when omitted):

```yaml
chat:
  driver: gemma                    # gemma | sonnet | opus | neon-medium | neon-high | <openrouter-id>
  permissions: ask                 # ask | auto-edit | read-only
  local_bootstrap:
    enabled: true                  # check & start 1 local server on launch (never both)
    order: [lm_studio, ollama]     # try LM Studio first, Ollama only if LM Studio fails
    lm_studio_context: 49152
    lm_studio_ttl_seconds: 1800    # auto-unload after 30m idle
    ollama_context: 64000
    ollama_keep_alive: 15m         # auto-unload after 15m idle
  supervisors: [sonnet, neon-medium] # asked in parallel, read-only
  consolidator: always_neon        # Neon Medium merges both answers (or on_conflict: only when they differ)
  guidance_max_tokens: 2000
  handoff: [sonnet, neon-medium]
  openrouter_fallback: ask         # ask | never
  spec_writer: sonnet              # fallback: neon-medium; OpenRouter only with opt-in
  agent_tools: true                # live step checklist + focus line (update_steps/update_focus)
  stream_markdown: false           # opt-in progressive Markdown streaming (or /stream on)
  theme: lungisi-dark              # lungisi-dark | lungisi-light | terminal | auto
  shell_sandbox: false             # true: run !commands under Seatbelt (workspace-only writes)
  escalation:
    tool_error_streak: 3
    repeat_failure: 2
    idle_seconds: 120
    request_timeout_seconds: 600
```

### Runtime & session files (`~/.atlas/`)

```text
~/.atlas/
├── state.json                     # Last-used driver & preferences
├── runtime.json                   # Active local server ownership: {provider, pid, started_by_atlas, log_path}
├── logs/
│   ├── lm_studio.log              # Captured startup output when started by Atlas
│   └── ollama.log                 # Captured `ollama serve` output when started by Atlas
└── sessions/
    └── <session-uuid>/
        ├── session.json           # Workspace, driver, linked run_ids, harness conversation IDs, tokens
        └── transcript.jsonl       # Append-only redacted turn & tool log
```

Sessions are discovered by scanning `~/.atlas/sessions/*/` (no shared index file for concurrent terminals to race on), written with `0600`/`0700` permissions, and skipped completely when `/history off` is active.

## Implementation phases

1. **Local Brain Bootstrapper (`local_bootstrap.py`) & `atlas stop-local`:** LM Studio-first (`~/.lmstudio/bin/lms` + `PATH`, ask-before-unload guard, `-c 49152 --ttl 1800`) $\rightarrow$ Ollama fallback (`OLLAMA_CONTEXT_LENGTH=64000 OLLAMA_KEEP_ALIVE=15m ollama serve`), exclusive one-server guard, `~/.atlas/runtime.json` PID/log tracking, and `local_openai` smoke test on this Mac.
2. **TUI Shell, Branding & Sessions:** `rich` + `prompt_toolkit` in `pyproject.toml`, `src/atlas/tui/branding.py` (5-row ANSI Lungisi crest logo + easy rebrand constants), bare `atlas` / `atlas chat` / `-c` / `--resume` / `--conversation` dispatch, `~/.atlas/sessions/<uuid>/`, `/history off`, `/compact`, `/clear`, `/tokens`, and `Esc`/`Ctrl+C` handling.
3. **Spec Writer & `/build` Bridge:** `@specs/` and slug resolution, Sonnet structured spec writer with `specs/TEMPLATE.md` validation and no-overwrite check, `/spec` and `/build`, `config/harness.yaml` default in chat, worker-thread `run_build` with queue-backed `ask_fn` + clean cancel, inline `RunEventBus` progress, and ledger recording.
4. **Shared Gemma 4 DIY Driver & Approvals:** Extract shared workspace tool loop from `local_openai.py` with `workspace_root`, diff/command approval prompts, `glob`/`grep` search tools, and credential-file deny rules.
5. **Parallel Supervision, Harness Hand-off & `/model` Switcher:** Read-only parallel `Sonnet || Neon Medium` (`--tools Read,Grep,Glob` and `--mode plan --sandbox` + hash check), Neon Medium consolidation (always), failure-signal escalation ladder, scratch-worktree hand-off (`Sonnet` $\rightarrow$ `Neon Medium` with diff approval), opt-in OpenRouter gate, and `/model` driver switching.
6. **Live Verification & Docs:** Mocked unit/contract tests across every phase + live end-to-end verification on your M5 Mac (cold LM Studio start, Ollama fallback test, Gemma DIY edit, parallel supervision, `--resume`, and chat-to-spec `/build`) + `README.md` / `ARCHITECTURE.md` updates.

## Acceptance criteria

- Launching `atlas` checks LM Studio first (`http://localhost:1234`) and starts/loads `google/gemma-4-12b-qat` (`ctx >= 49,152`; a model Atlas didn't load is only unloaded after the user says yes); **only if LM Studio fails** does it check/start Ollama (`http://localhost:11434` with `OLLAMA_CONTEXT_LENGTH=64000`). Both are never started together, and `atlas stop-local` stops only what Atlas itself started.
- Bare `atlas` starts chat in a TTY (`config/harness.yaml` auto-selected when present); all existing subcommands and flags remain unchanged.
- Sessions resume via `--resume [<id>]`, `-r`, `-c`, or `--conversation=<id>`, live outside the project repo (`~/.atlas/sessions/`), and write nothing when `/history off` is set.
- Consultations query Sonnet and Neon Medium in parallel, read-only (with `--mode plan --sandbox` + workspace hash verification on Neon Medium), are consolidated by Neon Medium within `2,000` tokens (blind A/B order), support `--raw`, and handle single-harness quota errors gracefully.
- Failure signals escalate through Guidance $\rightarrow$ Scratch-copy Hand-off (`Sonnet`, then `Neon Medium`, diff approved in `ask` mode) $\rightarrow$ opt-in OpenRouter (never silent).
- `/build` and `/spec` resolve `@specs/foo.md` safely inside `specs/` or generate a template-validated spec via Sonnet without silent overwrites, preview before building, route `clarify` Q&As through chat, cancel cleanly on `Ctrl+C` without exiting chat, and record all `mode: chat` and `mode: build` usage honestly in `usage/ledger.jsonl`.
