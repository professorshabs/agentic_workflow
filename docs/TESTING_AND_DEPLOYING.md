# Testing Atlas locally

How to check Atlas itself on your Mac, try it on a real folder, and read what it spent. Atlas no longer builds products through a pipeline: projects you build with it live in their own folders, with their own tests and deployment.

Every `atlas` command and every chat command is listed, with examples, in the [Command reference](#command-reference) near the end.

---

## Step 1: offline checks (no tokens)

From the repository root:

```bash
python3 -m venv .venv            # first time only
source .venv/bin/activate
pip install -e ".[dev,pdf]"      # add ",harnesses" for the optional Antigravity SDK adapter

ruff check .
mypy src/ --ignore-missing-imports
pytest
atlas validate-config --config config/harness.yaml
atlas validate-config --config config/models.yaml
```

All of them should pass. The tests never call `claude`, `agy`, LM Studio or OpenRouter: chat models, supervisors and the model list are stand-ins.

Optional, still no tokens:

```bash
pytest --cov=atlas --cov-report=term-missing:skip-covered   # CI requires 84 %
# Claude Code adapter against your installed `claude`, using a local mock API and a
# throwaway HOME (your login is not used):
ATLAS_CLAUDE_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_claude
```

Install the hooks once per clone:

```bash
pre-commit install --hook-type pre-commit --hook-type pre-push
```

### Run `atlas` from any folder

`pip install -e` puts `atlas` in `.venv/bin`, which is on your PATH only while that venv is active. Step 3 runs Atlas in other folders, so link it into a folder that is always on your PATH. Once per machine, from the repository root:

```bash
mkdir -p "$HOME/.local/bin"
ln -sfn "$PWD/.venv/bin/atlas" "$HOME/.local/bin/atlas"

grep -Fqx 'export PATH="$HOME/.local/bin:$PATH"' "$HOME/.zshrc" ||
  printf '\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$HOME/.zshrc"

export PATH="$HOME/.local/bin:$PATH"
atlas --version
```

It is safe to run again: the PATH line is added to `~/.zshrc` only if it isn't there yet, and the last `export` makes `atlas` work in this terminal without opening a new one. `which atlas` should print `/Users/<you>/.local/bin/atlas`.

The link starts the venv's own Python, so the venv doesn't need to be active, and because the install is editable, changes to the repo take effect straight away. Run from another folder, Atlas still reads this repo's `.env` and `config/harness.yaml`, unless that folder has its own `config/harness.yaml` or `config/models.yaml` (it would use that instead) or `ATLAS_CONFIG` is set. To undo: `rm ~/.local/bin/atlas`. If you'd rather not change PATH, an alias in `~/.zshrc` works for interactive use: `alias atlas="$HOME/Documents/atlas/.venv/bin/atlas"`.

## Step 2: harness set-up

```bash
atlas doctor                # claude / agy sign-in, OPENROUTER_API_KEY, LM Studio / Ollama, skills, terminal
atlas detect-local          # which local model Atlas would use
atlas detect-local --ensure # start LM Studio (or Ollama) and load Gemma 4 12B
```

What `atlas doctor` shows:
- **Claude Code:** whether its role calls run with `--safe-mode`, so your own `CLAUDE.md`, plugins and hooks stay out of supervisor calls.
- **Terminal:** diagnostics.

Live checks (these use your subscriptions):

```bash
atlas doctor --conformance                                    # five probes per harness
ATLAS_AGY_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_agy
ATLAS_SEATBELT_CONTRACT=1 pytest -p no:cacheprovider -q       # macOS sandbox contract
agy models                                                    # the models /supervisors will offer
```

## Step 3: try it

These run Atlas outside the repository, so `atlas` must be on your PATH first (see [Run `atlas` from any folder](#run-atlas-from-any-folder)). Atlas keeps its files for each folder in that folder: `.atlas/` (plans, reviews, exports, lessons) and `usage/ledger.jsonl`.

### An existing folder

```bash
cd ~/code/some-project
atlas                    # Gemma by default; `atlas --model sonnet` or `--model neon-high` to start elsewhere
```

Things to try:
- Ask a question about the code.
- Ask about something in your notes, e.g. "What is JLP?". Before the answer you should see `Searched Qdrant and Obsidian first: …`, and the answer should use your notes.
- Ask for a small change and approve or decline the diff.
- Ask for something that needs a command, e.g. "clone https://github.com/… and copy its skill folder here". Expect a `run_command` approval, not a request to run it yourself.
- After an answer, `/supervise`: Sonnet and Neon Medium review your question and the answer in parallel, then Sonnet merges their reviews. Expect `Asking Sonnet || Neon Medium to review the last answer`, a short list of problems, and the better answer labelled `reviewed by … · merged by Sonnet`. If Neon is out of quota, Sonnet's review is shown on its own.
- `/supervise opus` asks only Opus (no merge step).
- `/handoff sonnet <task>`.
- `Esc` partway through a reply should cancel it.

### An empty folder (plan → review → build)

```bash
mkdir /tmp/atlas-try && cd /tmp/atlas-try
atlas
```

Type your requirements, for example "a small Flask todo app with SQLite and tests", then answer **y** to "Turn your requirements into a plan?". Expect:

1. `Saved PLAN.md`.
2. "Asking … to review PLAN.md (read-only)", then the consolidated review.
3. "Revised the plan using the supervisors' review".
4. `PLAN.md: [b]uild / [r]evise / [c]ancel`. Choose **b**, then pick the build model.
5. `Plan approved (sha256 …); building with <model>`.

`.atlas/artifacts/` keeps `plan.md`, `review.md` and `plan.approval.json`. You can edit `PLAN.md` before choosing build: the approval is bound to the edited file.

### Verify a project (no tokens)

```bash
atlas verify                       # current folder
atlas verify --app-dir ../other --test-hygiene
```

## Step 4: tokens and cost

```bash
cd ~/code/some-project
atlas tokens --all                 # sessions and skill runs recorded in this folder's usage/ledger.jsonl
atlas tokens --session <uuid>      # one chat session; works from any folder (sessions live in ~/.atlas/sessions)
```

Each folder has its own ledger: a chat session appends to `usage/ledger.jsonl` in the folder it ran in, and `generate-skill` to the folder you ran it from. Run `--all` in that folder, or point at it from anywhere with `atlas tokens --all --ledger ~/code/some-project/usage/ledger.jsonl`.

Inside chat, `/tokens` shows the session so far. `cost_usd` is billed cost. `api_cost_usd` estimates what your Claude Code and `agy` calls would cost on pay-per-token APIs; it is not a charge.

## Command reference

Every command Atlas has today. `atlas <command> --help` prints the same options; `/help` inside chat lists the chat commands.

### Model names

Wherever a command takes a model (`--model`, `/model`, `/supervisors`, `/supervise --models`, `/handoff`):

| Kind | Names |
| :--- | :--- |
| Local | `gemma` (Gemma 4 through LM Studio or Ollama; the default chat model) |
| Claude Code (`claude` CLI) | `sonnet`, `opus`, `haiku`, `fable`, other `claude-…` ids, or `claude:<id>` |
| Antigravity (`agy` CLI) | `neon`, `neon-low`/`-medium`/`-high`/`-xhigh`; `carbon`, `carbon-low`/`-medium`/`-high`; `hydrogen`, `hydrogen-low`/`-medium`/`-high`/`-xhigh`; `orchestrator`, `orchestrator-neon`, `orchestrator-argon`; any `gemini-…` id; Claude through agy (`claude-opus-5-5-high`/`-medium`/`-low`, `claude-sonnet-5-5-high`/`-medium`/`-low`); anything `agy models` lists; or `agy:<id>` |
| OpenRouter | an id starting `openrouter/` (only `--model` and `/model`; needs `OPENROUTER_API_KEY`) |

The bare names `neon`, `carbon` and `hydrogen` mean the Medium level.

### Which config file is used

`--config PATH` always wins. Without it:
- `atlas`/`chat`, `doctor`, `qdrant`, `brain` and `generate-skill` use `$ATLAS_CONFIG`, then `config/harness.yaml` in the current folder, then `config/models.yaml`, then the packaged `harness.yaml`.
- `validate-config` and `detect-local` use `$ATLAS_CONFIG`, then `config/models.yaml` in the current folder, then the packaged default.

### Exit codes

`0` success; `1` a check failed (`verify`, `doctor`, `detect-local`, `generate-skill` validation) or a runtime error; `2` bad input (missing file, bad value) or `atlas` run without a terminal and without chat options; `130` Ctrl+C during chat start-up.

### `atlas` / `atlas chat`: interactive chat

Opens chat in the current folder. `atlas` with no command and `atlas chat` are the same.

| Option | What it does |
| :--- | :--- |
| `--model NAME` | Model to start with (see [Model names](#model-names)). Default `gemma`. |
| `-c`, `--continue` | Resume the most recent session for this folder. |
| `-r`, `--resume [ID]` | Resume a session by its UUID; with no ID, pick from a list. |
| `--conversation ID` | Same as `--resume ID`. |
| `-p`, `--prompt TEXT` | Answer one prompt without the chat screen, then exit. Combines with `--model`, `-c` and `-r`. |
| `--config PATH` | Config file to use. |
| `--no-local-start` | Don't start LM Studio / Ollama on launch (useful when you start on a Claude Code or `agy` model). |
| `--version` | Print the Atlas version and exit. |

```bash
atlas                                         # chat with local Gemma
atlas --model opus                            # start on Claude Opus through Claude Code
atlas --model neon-high --no-local-start      # start on agy, don't touch LM Studio
atlas -c                                      # carry on with the last session in this folder
atlas -r                                      # choose a saved session from a list
atlas -r 3f2a9c1e-…                           # resume one session by UUID
atlas -p "Explain what src/atlas/cli.py does" --model sonnet   # one answer, then exit
```

### `atlas verify`: run a project's checks (no tokens)

Detects the stack (Python, Node, …) and runs its test, lint and build commands. Exits `1` if any check fails.

| Option | What it does |
| :--- | :--- |
| `--app-dir PATH` | Folder to check. Default: current folder. |
| `--timeout SECONDS` | Time limit per check. Default `180`. |
| `--product-contract` | Also check the project stands alone: it has a README and its own test suite. |
| `--test-hygiene` | Also fail on skipped, empty or constant-only tests (`assert True`). |
| `--json` | Print the stack, overall result and each check as JSON. |

```bash
atlas verify
atlas verify --app-dir ~/code/todo-app --test-hygiene --product-contract
atlas verify --json --timeout 600 > verify.json
```

### `atlas tokens`: tokens and cost

| Form | What it shows |
| :--- | :--- |
| `atlas tokens` | The last run folder under `runs/` in the current folder, by name (for example a `generate-skill` run). |
| `atlas tokens RUN_DIR` | One run folder (reads `tokens.json`, or `manifest.json` for older runs). |
| `atlas tokens --all` | Totals for everything in the current folder's ledger (`usage/ledger.jsonl`; another one with `--ledger PATH`). |
| `atlas tokens --session UUID` | One chat session: tokens, billed cost and API-equivalent estimate. |

`--runs-root PATH` changes where the newest run is looked for (default `runs`). `--json` prints JSON instead of the table.

```bash
atlas tokens --all
atlas tokens --session 3f2a9c1e-…
atlas tokens runs/skill-20261201-214738-llm-evals --json
```

### `atlas validate-config`: check a config file

Loads the file and prints `Config valid: <path>`, plus warnings for deprecated model names and `skill_gen` settings. Without `--config` it checks `config/models.yaml`, so pass `harness.yaml` explicitly.

```bash
atlas validate-config --config config/harness.yaml
atlas validate-config --config config/models.yaml
```

### `atlas doctor`: check the set-up

Checks the `claude` and `agy` CLIs and their sign-in, API keys, LM Studio / Ollama, skills and your terminal. Exits `1` if something needed is unhealthy.

| Option | What it does |
| :--- | :--- |
| `--live` | Also run a live smoke check of the local model. |
| `--conformance` | Run five live probes against each configured harness. Uses your subscriptions. |
| `--json` | Print the full report as JSON. |
| `--config PATH` | Config file to check against. |

```bash
atlas doctor
atlas doctor --live
atlas doctor --conformance
atlas doctor --json | jq '.checks[] | {provider, available, authenticated}'
```

### `atlas detect-local`: find or start the local model

Lists the models LM Studio and Ollama offer, marks the one Atlas would use (`SELECTED`), and says why others were rejected. Exits `1` if none is usable.

| Option | What it does |
| :--- | :--- |
| `--ensure` | Start LM Studio (or Ollama) and load Gemma 4 12B if needed. It asks before unloading a model it didn't load. |
| `--local-model NAME` | Check this model instead of the one in the config. |
| `--no-smoke-check` | Skip the quick tool-call test (faster, less certain). |
| `--json` | Print the result as JSON. |
| `--config PATH` | Config file to read `backends.builder` from. |

```bash
atlas detect-local
atlas detect-local --ensure
atlas detect-local --local-model google/gemma-4-12b-qat --no-smoke-check
```

### `atlas stop-local`: stop the local model

Stops or unloads any LM Studio / Ollama server or model that Atlas started. Models you loaded yourself are left alone.

```bash
atlas stop-local
```

### `atlas qdrant`: search the local Qdrant vector store

With no query (or with `--collections`) it lists the collections; with a query it searches them. Connection details come from the config's `knowledge` section.

| Option | What it does |
| :--- | :--- |
| `--collections` | List the live collections. |
| `--collection NAME` | Search only this collection. |
| `--doc-type TYPE` | Only results with this document type. |
| `--client NAME` | Only results for this client. |
| `--limit N` | Number of results. |
| `--config PATH` | Config file to use. |

```bash
atlas qdrant --collections
atlas qdrant "dbt incremental models"
atlas qdrant --collection notes --limit 5 "airflow retries"
```

### `atlas brain`: search or read the Obsidian brain (`open_brain`)

The brain folder comes from `$ATLAS_BRAIN_PATH` or the config's `knowledge.brain_path`.

| Option | What it does |
| :--- | :--- |
| `--scope all\|wiki\|machine\|human` | Part of the brain to search. Default `all`. |
| `--limit N` | Number of results. |
| `--read PATH` | Read one note (path relative to the brain) instead of searching. |
| `--start-line N`, `--end-line N` | Lines to show with `--read`. Default `1` to `200`. |
| `--config PATH` | Config file to use. |

```bash
atlas brain "kimball dimensional modelling"
atlas brain --scope wiki --limit 5 "data contracts"
atlas brain --read wiki/data-engineering/index.md --start-line 1 --end-line 80
```

### `atlas generate-skill`: turn a book or docs into an Agent Skill

Also spelled `atlas generate_skill`. `SOURCE` is a PDF, a Markdown/TXT file or folder, or a short name found in `skill_gen.library_dirs`. Atlas first prints a preview (structure, chunks, estimated cost), asks before calling any model, then writes `<slug>/SKILL.md` with its `references/`, validates it and prints the YAML to add to `config/harness.yaml`. Atlas never edits the config itself.

| Option | What it does |
| :--- | :--- |
| `--dry-run` | Show the preview only; no model calls. |
| `-y`, `--yes` | Don't ask before the model stages. |
| `--name SLUG` | Skill name to use instead of the suggested one. |
| `--out DIR` | Output folder instead of `skill_gen.output_dir`. |
| `--pages RANGES` | PDF pages only, e.g. `120-340` or `10-20,35`. |
| `--sections LIST` | Units by number from the preview, e.g. `2,4-6`. Can't be combined with `--pages`. |
| `--from-run DIR` | Resume from an earlier `runs/<run-id>` folder (finished chunks are reused; the spend cap carries over). |
| `--ledger PATH` / `--no-ledger` | Where to record the run's tokens (default `usage/ledger.jsonl` in the current folder; the run itself goes to `runs/` there), or don't record them. |
| `--config PATH` | Config file to use. |

```bash
atlas generate-skill "fundamentals of data engineering" --dry-run
atlas generate-skill ~/Documents/books/llm-evals.pdf --name llm-evals --pages 1-220
atlas generate-skill ./docs --sections 2,4-6 --yes
atlas generate-skill llm-evals --from-run runs/skill-20261201-214738-llm-evals
```

### Inside chat

#### Typing

| Input | What it does |
| :--- | :--- |
| Plain text | A message to the current model. Atlas first searches Qdrant and your Obsidian brain for it and sends what it finds along with your message (see [Search first](#search-first-qdrant-and-obsidian)). In an empty folder, the first message offers to turn it into a plan (see `/plan`). |
| `/command …` | A chat command (below). `/` on its own is `/help`. |
| `!<command>` | Run a shell command in the folder yourself, without the model (`!ls`, `!pytest -q`). Blocked commands are refused; risky ones ask first. |
| `?` | Show the keyboard shortcuts. |
| `@` + Tab | Complete a file path in the folder, to name files exactly in a message. |
| `generate skill <source>` | Same as `/generate-skill <source>` (asks to confirm first). |

#### Models and supervisors

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/model [NAME]` | Switch the chat model. No name opens a picker. Switching to `gemma` starts the local model if needed. | `/model opus` |
| `/supervisors [MODELS \| --select \| reset]` | Set the supervisor panel (any Claude Code and `agy` models, comma-separated). No argument or `--select` opens a picker; `reset` returns to `chat.supervisors` in the config. | `/supervisors opus,neon-high` |
| `/supervise [MODELS] [--select] [--models A,B] [--merge-by M] [--raw] [FOCUS]` | The supervisors (read-only, in parallel) review your last question and the chat model's answer, with the same Qdrant / Obsidian excerpts the chat model had. You get a short list of what the answer got wrong or missed, then a better answer, which becomes the latest reply (follow-ups build on it; `/undo` removes it). Model names first pick the supervisors for this call only (`opus`, `opus,neon-high`); otherwise your `/supervisors` panel is used (default Sonnet \|\| Neon Medium). With more than one review, `chat.review_merger` (default `sonnet`) merges them into one answer; `--merge-by` picks another model for one call. If the merger fails, the other of Sonnet / Neon Medium merges, then the most confident review is shown. Text after the models says what to focus on. `--raw` also shows each review. With no answer yet, the text is a question for them. | `/supervise` · `/supervise opus` · `/supervise opus,neon-high --merge-by opus check the SQL` |
| `/handoff [--select \| MODEL] [TASK]` | Give a task to a Claude Code or `agy` model in a scratch copy of the folder; its changes come back as a diff you approve (applied straight away in `auto-edit`; refused in `read-only`). Without a model it tries `chat.handoff` in order until one works (default `sonnet`, then `neon-medium`). No task uses your last message. | `/handoff sonnet add type hints to src/utils.py` |

#### Planning and goals

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/plan [WHAT]` | Draft a plan read-only into `PLAN.md`, have the supervisors review it, revise it once, then ask `[b]uild / [r]evise / [c]ancel`. Build asks which model to use. No topic uses your last message. Turn the review off with `chat.plan_review: false`. | `/plan a Flask todo app with SQLite and tests` |
| `/grill-me [TOPIC]` | Design interview: up to 8 questions, one at a time, each with a recommended answer (Enter accepts it, `done` stops). Saved as `.atlas/artifacts/design.md`. | `/grill-me a CLI for syncing my notes` |
| `/goal [--check CMD] [--max N] [--scope GLOBS] [--no-changes] GOAL` | Keep working on a goal until the checks pass. `--check` is a command Atlas runs itself after each step; `--max` is the step limit (default 4, up to 10); `--scope` limits which files may change (comma-separated globs); `--no-changes` is for goals that need no edits. With a Claude Code or `agy` model, add `--check`, because Atlas can't see their own test runs. | `/goal --check 'pytest -q' --scope 'src/**,tests/**' make the failing tests pass` |
| `/artifact [NAME]` | List saved plans, reviews and designs in `.atlas/artifacts/`, or show one. | `/artifact review.md` |

#### Conversation and session

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/clear` | Start a new session (new UUID). The old one stays saved. | `/clear` |
| `/resume [ID]` | Switch to another saved session for this folder. No ID opens a picker. | `/resume 3f2a9c1e` |
| `/fork [NAME]` | Copy this conversation into a new session and switch to it. | `/fork try-sqlite` |
| `/rewind [N \| EVENT_ID]` | Step the conversation back N turns (or to an event). No argument opens a picker. Files are not reverted; check them with `/diff`. | `/rewind 2` |
| `/undo` | Same as `/rewind 1`. | `/undo` |
| `/compact` | Summarise older messages (keeps the last 4) to free context. | `/compact` |
| `/context` | Estimated tokens for each part of the prompt against the context window. | `/context` |
| `/tokens` | Tokens, billed cost and API-equivalent estimate for this session. | `/tokens` |
| `/history [on \| off]` | `off` stops saving this session's transcript; no argument shows the setting. | `/history off` |
| `/btw QUESTION` | A quick side question, answered without tools and not added to the conversation. | `/btw what does --safe-mode do?` |
| `/copy [N] [PATH]` | Copy the latest (or Nth-latest) reply to the clipboard, or write it to a file in the folder. Secrets are masked. | `/copy 2 notes/answer.md` |
| `/export [PATH]` | Save the conversation as Markdown. Default `.atlas/exports/<session>.md`; the path must be inside the folder. | `/export docs/session.md` |

#### Workspace

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/permissions [ask \| auto-edit \| read-only]` | `ask` approves each edit and command; `auto-edit` applies edits but asks before shell commands; `read-only` allows neither. No argument shows the current mode. | `/permissions auto-edit` |
| `/diff [--stat]` | Uncommitted changes (`git diff HEAD` plus untracked files). Outside git, the files this session touched. | `/diff --stat` |
| `/verify [FOLDER]` | Run `atlas verify` on the folder (or another one) and show how many checks passed. | `/verify` |
| `/learn [@FILE] [NOTE]` | Save a lesson about a file to `.atlas/lessons.json` after you confirm; it is shown with that file until the file changes. With no note, the model proposes one. | `/learn @src/router.py config is read once at start-up` |
| `/jobs [list \| show N \| kill N]` | Background `!` commands (Ctrl+B sends a running one to the background). | `/jobs kill 1` |

#### Local model, knowledge and skills

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/local [status \| restart \| stop]` | Show, restart or stop the local model. Default `status`. | `/local restart` |
| `/doctor` | Quick `atlas doctor` (no live checks) plus terminal details. | `/doctor` |
| `/qdrant [--collections \| [--collection NAME] [--doc-type T] [--client C] [--limit N] QUERY]` | Search Qdrant; results are added to the context of your next message. | `/qdrant --limit 5 airflow retries` |
| `/brain [--all \| --wiki \| --machine \| --human] [--limit N] QUERY` | Search the brain; results go into the next message's context. | `/brain --wiki data contracts` |
| `/brain --read PATH [--start N] [--end N]` | Read one note. Note the flags differ from the command line (`--wiki`, `--start`/`--end`). | `/brain --read wiki/index.md --end 60` |
| `/generate-skill SOURCE [options]` | Same as `atlas generate-skill`, with the same options. Also `/generate_skill`. | `/generate-skill llm-evals --dry-run` |

#### Search first (Qdrant and Obsidian)

Before a chat model answers, Atlas searches Qdrant and your Obsidian brain itself and sends the best matches with your message, for every chat model (Gemma, Claude Code, `agy`, OpenRouter). You see one line such as `Searched Qdrant and Obsidian first: Qdrant: 3 hit(s) (semantic) · Obsidian: 2 note(s)`. Gemma and OpenRouter models can still call `search_qdrant`, `search_brain` and `read_brain_note` for more.

- Filler words are dropped before searching ("What is JLP?" searches for `jlp`). A message with nothing to look up ("thanks") isn't searched.
- A message that names the sources but nothing else ("it's in my qdrant and obsidian") searches for your previous question again.
- A failure (Qdrant not running, no `GEMINI_API_KEY`) is shown once per session; the other source is still used.
- The setting is `knowledge.auto_context` in `config/harness.yaml`: `always` (the default in the shipped configs), `keywords` (only when the message mentions Qdrant, Obsidian, the brain or the wiki; `true` means this) or `off` (`false`).

#### Screen and input

The input line is `❯ ` between two thin borders, with the status line underneath (mode, model, context use, `? shortcuts`). No `YOU` label. The completion menu opens under the input and pushes the status line down while it's open. Once you press Enter, the sent line keeps its borders in the scrollback. In plain terminals (`NO_COLOR`, `TERM=dumb`) there is no status line: the prompt is `> `, with the mode in front, e.g. `(plan, ml) > `. Terminals without Unicode draw the borders with `-`.

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/theme [NAME]` | `lungisi-dark` (default), `lungisi-light`, `terminal` or `auto`. No name opens a picker. Also `/t`. | `/theme auto` |
| `/stream [on \| off \| status]` | Show replies as they arrive. Only Gemma and OpenRouter replies stream; Claude Code and `agy` replies arrive whole. | `/stream on` |
| `/expand [N]` | Open a stored detail panel (supervisor or tool output). No number opens a picker. | `/expand 2` |
| `/edit-prompt [DRAFT]` | Write the next message in `$VISUAL` / `$EDITOR` / `vi`; it is sent when you save and close. | `/edit-prompt` |
| `/multiline [on \| off]` | Multiline input: Enter adds a line, Alt+Enter sends. No argument toggles. Also `/ml`. | `/ml` |
| `/help` | List the chat commands. | `/help` |
| `/exit` | Save and leave. Also `/quit`. | `/exit` |

#### Keyboard shortcuts

| Keys | What they do |
| :--- | :--- |
| Esc or Ctrl+C | Cancel the current turn. |
| Esc Esc | With a draft: clear it (it's stashed). With an empty line: open the `/rewind` picker. |
| Shift+Tab | Cycle mode: ask → plan (next message becomes `/plan`) → auto-edit → read-only. |
| Ctrl+P | Command palette. |
| Ctrl+S / Alt+S | Stash the draft / bring the stashed draft back. |
| Ctrl+G | Same as `/edit-prompt`. |
| Ctrl+O | Expand the latest detail panel (same as `/expand`). |
| Ctrl+B | Send the running `!` command to the background (see `/jobs`). |
| Alt+Enter | New line (or send, in multiline mode). |

## Troubleshooting

| Symptom | Likely cause and fix |
| :--- | :--- |
| The model asks you to run a command or paste output, or says it has no access | Atlas sends it back once to use its tools (you see it call `list_files`, `read_file` or `run_command`). If it still asks, its file tools may be outside their reach: they work only in the folder you started `atlas` in. Start `atlas` in the target folder, or let it use `run_command` (you approve each command). |
| `Note: … says it changed files, but no file was changed and no command ran` | The model claimed a change no tool made, even after being sent back. Nothing was changed: ask again, or check with `/diff`. |
| `Qdrant auto-search skipped: …` | Qdrant isn't running at `knowledge.qdrant_url` (default `http://localhost:6333`). Obsidian is still searched. Start Qdrant, or set `knowledge.auto_context: keywords` to search only when you ask. |
| "No supervisor could review the plan" | `claude` / `agy` not signed in, or `agy` out of quota. Check `atlas doctor`; the plan is still saved and you can build. |
| "No supervisor could review the answer" (`/supervise`) | Same causes. Name a model that works: `/supervise opus`. |
| A model name is refused by `/supervisors` or `/model` | Not a known Claude Code or `agy` model. Run `agy models`, or use `claude:<id>` / `agy:<id>`. |
| Local model rejected for a small context | Load Gemma with at least 49152 tokens of context (`lms load google/gemma-4-12b-qat --context-length 49152`), or let `atlas detect-local --ensure` do it. |
| Atlas asks to unload a model on start-up | LM Studio has another model loaded. Answer **n** to keep it; Gemma then loads alongside it, or isn't used if the other model is over 14B. |
| OpenRouter 401 / 402 | Check `OPENROUTER_API_KEY` in `.env` (only needed for OpenRouter models or fallback). |

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs `ruff`, `mypy`, `pytest` with an 84 % coverage floor, and `pip-audit` on pushes and pull requests to `main`. It installs `.[dev,pdf]`, because the skill-generator tests need `pypdf`.
