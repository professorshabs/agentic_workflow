# Testing Atlas locally

How to check Atlas itself on your Mac, try it on a real folder, read what it spent, and set it up on another computer. Atlas no longer builds products through a pipeline: projects you build with it live in their own folders, with their own tests and deployment.

Every `atlas` command and every chat command is listed, with examples, in the [Command reference](#command-reference) near the end.

---

## Step 1: offline checks (no tokens)

From the repository root:

```bash
python3 -m venv .venv            # first time only
source .venv/bin/activate
pip install -e ".[dev,pdf]"

ruff check .
mypy src/ --ignore-missing-imports
pytest
atlas validate-config --config config/harness.yaml
atlas validate-config --config config/models.yaml
```

All of them should pass. The tests never call `claude`, `agy`, LM Studio or OpenRouter: chat models, supervisors and the model list are stand-ins. For new offline tests, prefer the built-in injection ports over monkeypatching private methods: `ScriptedUI` (`atlas.tui.ui_port`) for interactive prompts/pickers, `MockCLIRunner` (`atlas.harnesses.process_group`) for CLI adapter calls, `PlanHost` (`atlas.tui.plan_workflow`) for `/plan` unit tests, and `TestLLM` (`atlas.testing`) for loop tests.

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
ATLAS_SEATBELT_CONTRACT=1 pytest -p no:cacheprovider -q       # macOS sandbox contract (no tokens)
ATLAS_ACP_CONTRACT=1 pytest tests/test_acp_adapter.py -q      # live ACP adapters (agy / claude login)
ATLAS_LIVE_HARNESS_TESTS=1 pytest tests/test_skill_gen_m2.py -q   # agy tool lock-down for the skill generator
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
- Ask about something in your notes, e.g. "What is JLP?". Before the answer you should see `Searched Qdrant and Obsidian first: …`, and the answer should use your notes. Stop Qdrant and ask again: the line becomes `Searched Obsidian first (Qdrant not reachable): …`, on this message and the next.
- Ask for a small change and approve or decline the diff.
- Ask for something that needs a command, e.g. "clone https://github.com/… and copy its skill folder here". Expect a `run_command` approval, not a request to run it yourself.
- Session approvals: ask for something that runs `ls`, and at the approval choose **Allow `ls` this session** (`s`). A later `ls` of another folder should run without asking. `/permissions` should list it (``Commands allowed this session: `ls` ``), and `/permissions ask` clears it. **Allow all commands (session)** (`a`) stops command prompts, except for high-risk commands (see [Approving edits and commands](#approving-edits-and-commands)).
- Chat skills: name one in a message, e.g. "use understanding-codebases to explain how this folder is laid out". The chat model gets that skill's instructions for the rest of the session (see [Chat skills](#chat-skills)).
- Claude Code with commands and the web, in a folder you haven't trusted: `/model sonnet`, then "run the tests and fix what fails". Expect a card titled `Sonnet wants to run a command in its copy of the folder` with `$ pytest -q` (or similar), then one diff of its changes. Ask it to check something online: expect `Sonnet wants to read a web page` (or `… search the web`); `w` allows pages for the rest of the session. (See [Commands and web pages from every model](#commands-and-web-pages-from-every-model).)
- A trusted folder: in a folder you haven't trusted, `/model sonnet`, then ask for a small change. Expect `Trust <folder>? Claude Code and agy then work directly in it…`; answer **y**. The bar under the prompt now starts with `<folder> (trusted)`. In `ask` mode each edit is a card with its diff (`Sonnet wants to edit <file>`); after `/permissions auto-edit` the edits land as Claude makes them. `/rewind 1 --files` puts the files back as they were before that turn. Ask it to show `.env`: the read should be refused. `/trust off` and ask for another change: Claude works in a copy, and its changes come back as one diff when the turn ends.
- Effort and turn time: `/model`, pick Sonnet, and a second card offers the effort with `medium` selected. The bar shows `sonnet · medium`, and the status line after each reply ends with `took …`. `/effort high` changes it; `/model neon high` picks the Neon High variant (the bar shows the agy model's own level). `/effort` on Gemma says it has no effort levels.
- Gemma reading a page: "read https://docs.python.org/3/whatsnew/3.13.html and list three changes". Expect a `web_fetch` card with the URL. A local address such as `http://localhost:8000` is refused.
- Gemma past your notes: "what is the distance from Cape Town to Mbombela?". After `Searched Qdrant and Obsidian first`, expect a card `Search the web with Claude Haiku 5.5 (cloud)` with Gemma's query; answer `w`. The `Web search` row shows Haiku's answer with source URLs, Gemma's reply says it came from the web, and the status line shows the turn's cost. Ask "what is the capital of Kenya?": Gemma answers from general knowledge without a lookup. A second lookup in the session asks nothing. With `chat.lookups: false`, Gemma answers the distance from what it knows and says so, instead of "it isn't in your notes".
- An added folder: `/add-dir ~/code/some-other-repo`, then ask for a small change there. With Gemma, the edit card shows the full path. With Claude Code or `agy`, the one diff has a `# <folder>` heading for each folder it changed. `/add-dir` lists the folders; `/add-dir --remove PATH` removes one.
- agy and approvals: `/model neon-medium`, then ask it to run the tests. Headless agy can't ask, so expect `agy skipped actions that need your approval …` (if your agy reports skips). `/permissions allow pytest` (or `allow all`, `allow web`), then ask again.
- After an answer, `/supervise`: Sonnet and Neon Medium review your question and the answer in parallel, each in its own copy of the folder, then Sonnet merges their reviews. Expect `Asking Claude Sonnet 5.5 || Gemini 4 Neon (medium) to review the last answer (each in its own copy: you approve its commands, web pages and changes)`, approval cards for any command or page they want, a short list of problems, the better answer labelled `reviewed by … · merged by Claude Sonnet 5.5`, and then `Apply Claude Sonnet 5.5's changes?` for each supervisor that changed files. If Neon is out of quota, Sonnet's review is shown on its own.
- `/supervise opus` asks only Opus (no merge step).
- `/supervise opus "also verify that the feature is complete"`: Opus reviews the last answer with that focus.
- In a new session, before anything has been answered, `/supervise opus "what does src/atlas/cli.py do?"`: the chat model answers first, then Opus reviews that answer. You see one answer, then one review.
- `/supervise sonnet --whole-session`, then ask two questions. Expect `Session supervision on: Sonnet will review every answer…`, and a review after each answer. `/supervise off` stops it. Leave it on, `/exit`, then `atlas -c`: it is still on. (See [Session supervision](#session-supervision).)
- `/handoff sonnet <task>`.
- With Gemma, ask for a change, then `/review`. Expect `Claude Haiku 5.5 is reviewing the last answer...`, a `REVIEW (Claude Haiku 5.5)` block with a verdict and problems, an edit card for each fix it suggests (in `ask`), `The review goes to the chat model with your next message.` and `/review used N tokens (≈ $0.00…)`. Your next message to Gemma should build on the review. `/review sonnet check the error handling` asks Sonnet with a focus.
- Gemma left alone when stuck (`chat.gemma_reviews: on_request`, the default): stop LM Studio and send a message. Expect `Local Gemma 4 is unavailable (…). Nothing was sent to a cloud model…` and no hand-off. With `gemma_reviews: auto` the hand-off models take the message instead.
- Cost per message: the status line after each reply starts with `this turn N tokens ≈ $X`, then `session N tokens`.
- Steering a Claude turn: in a trusted folder with `/model sonnet`, ask for something that takes a while, then type `also add a test` and press Enter while it works. The working line shows your text as you type (`· › also add a test`); after Enter, `↳ sent to Claude: also add a test` and `[queued]` until Claude takes it, and the reply covers it. With Gemma, the first Enter says the text stays as your next prompt, and the prompt comes back pre-filled. Pasting two lines keeps them on one line and sends nothing until you press Enter.
- `Esc` partway through a reply should cancel it.

### An empty folder (plan → review → build)

```bash
mkdir /tmp/atlas-try && cd /tmp/atlas-try
atlas
```

Type your requirements, for example "a small Flask todo app with SQLite and tests", then answer **y** to "Turn your requirements into a plan?". Expect:

1. `Playbooks (ee_playbooks__active): N excerpt(s) (semantic)` (or why there are none: nothing matched, or Qdrant isn't reachable) and `Planning with skills: …` (or the closest skill and its score).
2. `Saved /path/to/your/folder/PLAN.md` (always the folder Atlas was started in), with a `## Requirements` table (each requirement, its step(s) and its test), a `## Design` section when the requirements run to 150 words or more, and a `## Practices` section naming the playbook guidance and skills followed. A reply that isn't a plan (no `## Goal` / `## Steps` headings) is not saved: the first draft stops with a message, a revision keeps the previous plan.
3. "Asking … to review PLAN.md (read-only)" and `Review lenses: …` (when your requirements trigger any; requirements of 150 words or more always get analyst, system-architect and test-engineer), then the review: `PLAN REVIEW (from …)`, findings by severity, missing requirements, check problems and open decisions. A supervisor that failed is named as not answering. The supervisors also get the playbook excerpts.
4. "… approved the plan; no revision needed." when the review found nothing. Otherwise "Revised the plan using the supervisors' review", then "Asking … to check PLAN.md against the review and the requirements...", and either "The revised plan covers the review and the requirements.", or "… still open, no critical or high; no further revision", or up to two targeted revisions and "Still open after 2 revisions" with the items. `PLAN.md` ends with a `## Review status` section saying the same (none when the checker changed files during its read-only call: Atlas stops without writing over them).
5. A card `PLAN.md is ready (N steps). What next?` with `b  Build it`, `r  Revise` and `c  Not now` (arrow keys and Enter, or press the letter). Choose **b**, then pick the build model.
6. `Where should it be built?` with `s  In a sandbox` (highlighted; it shows the check command) and `f  In this folder`. Choose **s**: `Plan approved (sha256 …); building with <model> in a sandbox`, `Sandbox: ~/.atlas/sessions/<id>/plan-sandbox`, the build, `Running `<check>` in the sandbox...`, then either `Check passed in the sandbox.`, `Applied the sandbox build to <folder>: N file(s).` and `Check passed in <folder>.`, or (after 3 tries) `<folder> is unchanged: the build didn't pass its check` and the `/sandbox` commands.

`.atlas/artifacts/` keeps `plan.md`, `review.md` and `plan.approval.json`. You can edit `PLAN.md` before choosing build: the approval is bound to the edited file. The approval record names that file (`file`, usually `PLAN.md`) and Atlas's copy of it (`copy`, `.atlas/artifacts/plan.md`); both have the approved hash.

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

On a usage-based Claude Team or Enterprise seat (Settings > Usage shows spend and a monthly limit), the charge is real: every `claude` call is billed to the organisation at API rates, so `api_cost_usd` is the better guide to what Atlas costs. That includes every supervisor review. With session supervision on, each answer adds one review, so prefer Sonnet to Opus for `--whole-session` and watch `/tokens`.

## Step 5: another computer

Atlas installs anywhere Python 3.11+ runs, but the harness sign-ins, the local model, the skills and the knowledge sources belong to each machine. Follow [Set up on another computer](../README.md#set-up-on-another-computer) in the README, then run Step 1 (`pytest` needs `.[dev,pdf]`) and Step 2 (`atlas doctor`, `atlas detect-local --ensure`, `agy models`) there. Sessions, approvals and supervision settings live in `~/.atlas/sessions` and don't move with the code.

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

Any other name is refused before anything changes, with the closest names (`/model so` → ``Atlas has no model called `so`. Did you mean `sonnet`?``); `--model` exits with that message. A name Atlas doesn't know is checked against `agy models` once before it is refused. A session saved with a model Atlas can't run resumes on `chat.driver`, with a notice.

### Which config file is used

`--config PATH` always wins. Without it:
- `atlas`/`chat`, `doctor`, `qdrant`, `brain` and `generate-skill` use `$ATLAS_CONFIG`, then `config/harness.yaml` in the current folder, then `config/models.yaml`, then `~/.atlas/config.yaml` (a partial file is merged over the packaged `harness.yaml`), then the packaged `harness.yaml`.
- `validate-config` and `detect-local` use `$ATLAS_CONFIG`, then `config/models.yaml` in the current folder, then the packaged default.

### The `chat:` settings

The `chat:` block of `config/harness.yaml`, with the shipped values. `atlas validate-config` checks it.

| Key | Shipped value | What it does |
| :--- | :--- | :--- |
| `driver` | `gemma` | Chat model at start; `--model` and `/model` override it. |
| `permissions` | `ask` | `ask`, `auto-edit` or `read-only` (see [Approving edits and commands](#approving-edits-and-commands)). |
| `local_bootstrap.enabled`, `.order` | `true`, `[lm_studio, ollama]` | Start one local server on launch: LM Studio first, Ollama only if it fails, never both. |
| `local_bootstrap.lm_studio_context`, `.lm_studio_ttl_seconds` | `49152`, `1800` | Gemma's context in LM Studio; unload after 30 minutes idle. |
| `local_bootstrap.ollama_context`, `.ollama_keep_alive` | `64000`, `15m` | The same for Ollama. |
| `supervisors` | `[sonnet, neon-medium]` | The supervisor panel: any Claude Code and `agy` models, asked in parallel. `/supervisors` changes it for the session. |
| `plan_review` | `true` | `/plan`: supervisors review `PLAN.md` with the review lenses that fit, then a revision (none when the review finds nothing). `false` skips the review, the revision and the coverage check. |
| `plan_verify` | `true` | `/plan`: after that revision, a reviewer checks that it covers the review and every requirement, and Atlas checks that `## Check` runs every requirement test (given to a runner of its language, run directly, or covered by a whole-suite command; naming a file with `test -f` or `--ignore` does not count); up to two targeted revisions while something critical or high is open; the outcome goes into `PLAN.md` under `## Review status`. |
| `plan_review_lenses` | `7` | `/plan`: the most role/platform review lenses given to the reviewers (`0` = none). Small requests get only the lenses their words trigger. |
| `plan_model` | (none) | `/plan`: draft and revise with this model (e.g. `sonnet`), then switch back to the chat model. |
| `agy_allow_commands` | `[]` (`[brain context]` in this repo's config) | Commands headless `agy` may always run, next to its built-in read-only ones (`ls`, `cat`, `grep` …). Plain commands only: no `*`, `sudo`, `rm` or shell operators. |
| `turn_timeout_minutes` | `120` | Claude Code and `agy` chat turns: the longest a turn may take (time waiting for your approvals doesn't count). |
| `turn_idle_minutes` | `15` | Claude Code and `agy` chat turns: stopped after this long without any output, however long the turn has run (an approval card waiting for you doesn't count). A stopped turn's work is applied (`auto-edit`) or offered (`ask`). |
| `claude_live_session` | `true` | Claude Code working in the folder itself (trusted folder, worktree, `/plan` sandbox): keep one `claude` process across turns, started again with `--resume` when the model, effort, permissions or folders change. `false`: one `claude -p --resume` per turn. |
| `gemma_reviews` | `on_request` | Local Gemma: `on_request` sends nothing to a cloud model unless you type `/review`, `/supervise` or `/handoff` (when Gemma is stuck or can't start, Atlas says so and suggests them). `auto`: Gemma gets `consult_supervisors`, and when it is stuck Atlas consults the supervisors, then hands off; if Gemma can't start, the hand-off models take the message. |
| `lookups` | `true` | Gemma: `web_search` (Claude Code's web search) and `ask_cloud` (one question, no web) when your notes don't answer. The first lookup of a session shows the web approval card; `w` allows the rest. At most 3 per message. `false`: no lookup tools (Gemma still answers general questions from what it knows and says so). |
| `lookup_model` | `haiku` | The Claude Code model behind Gemma's lookups (a model Claude Code can't run turns the lookups off). |
| `review_model` | `haiku` | `/review`: the one reviewer (any Claude Code or `agy` model). It runs with no tools and a short prompt, and reads only the last question, the answer and that turn's diff. |
| `effort` | `medium` | The chat model's effort: `low`, `medium`, `high`, `xhigh`, `max`. `/effort` changes it for the session. |
| `plan_build_attempts` | `3` | `/plan` sandbox build: build and fix turns before Atlas stops and leaves the build in its sandbox. |
| `plan_check_minutes` | `20` | `/plan` sandbox build: time limit for one run of the plan's check command (stopped after 10 minutes without output). |
| `plan_skills` | `2` | `/plan`: pick up to this many chat skills that fit the requirements; `0` turns it off. Skills you name in `/plan` are used instead. |
| `plan_skill_min_score` | `0.6` | `/plan`: the similarity (0 to 1, Gemini embeddings) a skill needs to be picked. Without `GEMINI_API_KEY`, skills are matched by shared words. |
| `consolidator` | `always_neon` | Who merges Gemma's escalation guidance: Neon Medium every time, or `on_conflict` (only when the answers differ). Sonnet merges if Neon fails. `/plan` reviews are merged without a model. |
| `review_merger` | `sonnet` | Who merges `/supervise` reviews (any Claude Code or `agy` model; `--merge-by` per call). |
| `supervise_access` | `full` | `full`: each `/supervise` supervisor edits, runs approved commands and reads approved pages in its own copy, and you get its diff. `read-only`: supervisors only read the real folder. |
| `guidance_max_tokens` | `2000` | Cap on the merged supervisor guidance (Gemma's escalation and `consult_supervisors`). The `/plan` review is never clipped. |
| `handoff` | `[sonnet, neon-medium]` | Hand-off models, in order. |
| `openrouter_fallback` | `ask` | `ask`: offer OpenRouter when both harnesses fail; `never`: don't. |
| `agent_tools` | `true` | The live step checklist and focus line (`update_steps`, `update_focus`). |
| `stream_markdown` | `false` | Progressive Markdown streaming (`/stream on` for the session). |
| `render_diagrams` | `true` | Draw ```` ```mermaid ```` blocks in replies as text diagrams (termaid) when the output is a terminal; a diagram that can't be drawn (unknown type, broken flowchart syntax, too wide) stays as code. `/copy` keeps the source. |
| `theme` | `lungisi-dark` | `lungisi-dark`, `lungisi-light`, `terminal` or `auto` (`/theme`). |
| `shell_sandbox` | `false` | `true` runs your `!commands` under Seatbelt (writes only in the folder). |
| `escalation.tool_error_streak`, `.repeat_failure` | `3`, `2` | Gemma escalates after this many tool errors in a row (your declines don't count), or the same failing command this many times. |
| `escalation.idle_seconds`, `.request_timeout_seconds` | `120`, `600` | Gemma escalates after this long without new tokens, or this long for one request. |

Your own `~/.atlas/config.yaml` (never a project's) can set `chat.status_line_command`, a command whose output Atlas shows in the status line; `ATLAS_STATUS_LINE_CMD` does the same. Environment settings are listed in `.env.example`.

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
| `--worktree` | Work in a separate git worktree of this repository; `/worktree diff` and `/worktree apply` bring the changes back. |
| `--output-format text\|json\|stream-json` | With `-p`: plain text (default), one JSON object at the end, or one JSON event per line while it works. |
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
| `--reap` | Stop `claude` / `agy` process groups that a crashed Atlas left running (`~/.atlas/harness-pids.jsonl`). |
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

### `atlas skills`: install, sync, and export portable skill packs

Manage version-pinned plugin-layout skill packs under `~/.atlas/skills/<pack>/` (overridable via `ATLAS_HOME`), tracked in `~/.atlas/skills/manifest.json`. See [PORTABLE_SKILLS_DESIGN.md](PORTABLE_SKILLS_DESIGN.md).

| Subcommand | Purpose & options |
| :--- | :--- |
| `atlas skills install SOURCE [--ref REF] [--name NAME]` | Install a pack from `owner/repo[@ref]`, git URL (`https://`, `http://`, `ssh://`, `git@`, `file://`), or a local directory. |
| `atlas skills sync [--config PATH]` | Ensure every pack declared in `skills.packs` is installed at its declared `ref`. |
| `atlas skills list [--config PATH] [--json]` | List installed packs and discovered skills. |
| `atlas skills update NAME [--ref REF \| --latest]` | Update an installed pack to a target tag/branch/commit SHA or the remote default branch. |
| `atlas skills remove NAME` | Remove an installed pack and update `manifest.json`. |
| `atlas skills export SRC_DIR --out OUT_DIR [--name NAME] [--version VERSION] [--include-external]` | Export a local skills folder into a clean plugin repository layout (`plugin.json` + `.claude-plugin/plugin.json` + `skills/`). |

**Source formats for `install`:**
- GitHub shorthand **without** a `github:` prefix: `owner/repo` or `owner/repo@ref` (e.g. `professorshabs/skills@main`).
- Full HTTPS or SSH git URL: `https://github.com/owner/repo.git` or `git@github.com:owner/repo.git --ref main` (recommended for private repos so SSH auth is used).
- Local directory path: `./my-skills-pack`.

**Install, inspect, update, and remove:**

```bash
# Public repo (or HTTPS with stored git credentials)
atlas skills install professorshabs/skills@main --name skills && atlas skills list

# Private repo over SSH
atlas skills install git@github.com:professorshabs/skills.git --ref main --name skills

# Pin / upgrade / remove
atlas skills update skills --ref v0.2.0
atlas skills update skills --latest
atlas skills remove skills
```

**Declarative sync via `skills.packs`** (in `~/.atlas/config.yaml` or `config/harness.yaml`):

```yaml
skills:
  sources:
    - ~/.atlas/skills
    - ~/Documents/skills
    - .agents/skills
  packs:
    - name: skills
      source: professorshabs/skills
      ref: main
    - name: obsidian-skills
      source: obsidianmd/obsidian-skills
      ref: main
```

Run `atlas skills sync` to install or reconcile all declared packs. `atlas doctor` reports non-fatal pack sync drift and missing skill prerequisites.

**Export a local skills folder into a plugin repository:**

`atlas skills export` leaves the source folder untouched, automatically excludes sensitive files (`.env`, private keys, credentials), and skips symlinks pointing into external plugin folders unless `--include-external` is passed.

```bash
# 1. Stage and inspect locally (no git push yet)
atlas skills export ~/Documents/skills \
  --out /tmp/skills-export \
  --name skills \
  --version 0.1.0
ls -la /tmp/skills-export/skills
cat /tmp/skills-export/plugin.json

# 2. Push to a GitHub repo (create it privately first if it does not exist yet)
cd /tmp/skills-export
git init -b main
git add .
git commit -m "init skills pack v0.1.0"
gh repo create professorshabs/skills --private --source=. --push
# Or, if the empty repo already exists:
# git remote add origin https://github.com/professorshabs/skills.git && git push -u origin main

# 3. Verify round-trip install into Atlas
atlas skills install professorshabs/skills@main --name skills && atlas skills list
```

Safety notes: packs install atomically into `~/.atlas/skills/<pack>/` (`manifest.json` written `0o600`), symlink escapes are rejected, and sensitive files are filtered during export.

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
| `/supervisors [MODELS \| --select \| reset]` | Set the supervisor panel (any Claude Code and `agy` models, comma-separated): who reviews when you ask. It turns nothing on: the panel runs for `/supervise`, `/supervise … --whole-session` and the `/plan` review (and Gemma's own consults only with `chat.gemma_reviews: auto`); the start-up banner's `Supervisors:` line says which (`· only when you ask (/supervise)`, `· reviewing every answer: …`). No argument or `--select` opens a picker; `reset` returns to `chat.supervisors` in the config. `/effort` changes only the chat model, so a supervisor's level is part of its name, and supervisor names show it: `neon-high` is "Gemini 4 Neon (high)", `agy:claude-opus-5-5-high` is "Claude Opus 5.5 (agy, high)". Claude Code supervisors get no `--effort`, so Claude Code's own default applies and no level is shown. | `/supervisors opus,neon-high` |
| `/supervise [MODELS] [--select] [--models A,B] [--merge-by M] [--raw] [--whole-session] [FOCUS]` | The supervisors (in parallel; by default each in its own copy where it may edit, run approved commands and read the web, see [Supervisors with full access](#supervisors-with-full-access)) review your last question and the chat model's answer, with the same Qdrant / Obsidian excerpts the chat model had. You get a short list of what the answer got wrong or missed, then a better answer, which becomes the latest reply (follow-ups build on it; `/undo` removes it). Model names first pick the supervisors for this call only (`opus`, `opus,neon-high`); otherwise your `/supervisors` panel is used (default Claude Sonnet 5.5 \|\| Gemini 4 Neon (medium)). With more than one review, `chat.review_merger` (default `sonnet`) merges them into one answer; `--merge-by` picks another model for one call. If the merger fails, the other of Sonnet / Neon Medium merges, then the most confident review is shown. Text after the models, quoted or not, says what to focus on. `--raw` also shows each review. With no answer yet, the text is a question: the chat model answers it first, then the supervisors review that answer (if the chat model gives no answer, they answer it themselves). `--whole-session` (also `--session`, or `-- whole-session`) turns on review of every later answer instead; see [Session supervision](#session-supervision). | `/supervise` · `/supervise opus` · `/supervise opus "also verify that the feature is complete"` · `/supervise opus,neon-high --merge-by opus check the SQL` · `/supervise sonnet --whole-session` |
| `/supervise off` | Stop session supervision. | `/supervise off` |
| `/review [MODEL] [FOCUS]` | One cheap reviewer (`chat.review_model`, default Haiku) reads your last question, the answer and the diff of the files that turn changed (from the turn's checkpoint; secrets masked; `.env`, keys and ignored folders left out; capped at 24,000 characters). It runs with no tools and a short system prompt in place of Claude Code's own. You get a verdict (looks good, has problems, wrong), the problems, and its exact fixes, applied through `edit_file` with the session's approvals (none in `read-only`; never to secrets files). What it said goes to the chat model with your next message. A model name first picks another reviewer for this call; the rest is the focus. Prints the tokens it used. | `/review` · `/review sonnet is the migration reversible?` |
| `/handoff [--select \| MODEL] [TASK]` | Give a task to a Claude Code or `agy` model in a scratch copy of the folder; its changes come back as a diff you approve (applied straight away in `auto-edit`; refused in `read-only`). Without a model it tries `chat.handoff` in order until one works (default `sonnet`, then `neon-medium`). No task uses your last message. | `/handoff sonnet add type hints to src/utils.py` |

#### Planning and goals

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/plan [WHAT]` | Draft a plan read-only into `PLAN.md`, have the supervisors review it (with review lenses), revise it and check the revision, then ask on a card: `b` build, `r` revise, `c` not now. `PLAN.md` is always written in the folder Atlas was started in (a worktree session gets a copy too). Build asks which model to use. No topic uses your last message. Turn the review off with `chat.plan_review: false`. | `/plan a Flask todo app with SQLite and tests` |
| `/grill-me [TOPIC]` | Design interview: up to 8 questions, one at a time, each with a recommended answer (Enter accepts it, `done` stops). Saved as `.atlas/artifacts/design.md`. | `/grill-me a CLI for syncing my notes` |
| `/goal [--check CMD] [--max N] [--scope GLOBS] [--no-changes] GOAL` | Keep working on a goal until the checks pass. `--check` is a command Atlas runs itself after each step; `--max` is the step limit (default 4, up to 10); `--scope` limits which files may change (comma-separated globs); `--no-changes` is for goals that need no edits. With a Claude Code or `agy` model, add `--check`, because Atlas can't see their own test runs. | `/goal --check 'pytest -q' --scope 'src/**,tests/**' make the failing tests pass` |
| `/artifact [NAME]` | List saved plans, reviews and designs in `.atlas/artifacts/`, or show one. | `/artifact review.md` |

#### Conversation and session

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/clear` | Start a new session (new UUID). The old one stays saved. | `/clear` |
| `/resume [ID]` | Switch to another saved session for this folder. No ID opens a picker. | `/resume 3f2a9c1e` |
| `/fork [NAME]` | Copy this conversation into a new session and switch to it. The file checkpoints are copied too, so `/rewind <n> --files` still reaches turns from before the fork, and neither session can overwrite the other's. | `/fork try-sqlite` |
| `/rewind [N \| EVENT_ID] [--files]` | Step the conversation back N turns (or to an event). No argument opens a picker. Files are kept unless you add `--files`, which restores the folder from the checkpoint taken before those turns (the last 20 per session; `.env` and other credential files are never touched). | `/rewind 2 --files` |
| `/effort [low \| medium \| high \| xhigh \| max]` | The chat model's effort (default `medium`, `chat.effort`). No argument opens a card with the current level selected; `/model` shows the same card after you pick a model. Claude Code gets `--effort LEVEL`; for agy the level picks the model variant (`gemini-4-neon-high` …); levels a model doesn't have are refused. The bar under the prompt shows it (`sonnet · medium`, `Gemini 4 Neon · high`), and the status line after each reply ends with `took 1m 23s`. | `/effort high` |
| `/sandbox [status \| diff \| apply \| discard]` | A `/plan` build waiting in its sandbox (it didn't pass its check, or you didn't approve it yet). `apply` runs the check again and applies the build to your folder (asks first if the check fails), `discard` drops it. While a sandbox is waiting, your messages work in it. | `/sandbox diff` |
| `/trust [status \| on \| off]` | Whether Claude Code and `agy` work in this folder itself (trusted) or in a copy per turn. `on` trusts the folder and its subfolders, `off` removes it. Atlas also asks once, the first time one of them runs in an untrusted folder. In a trusted folder in `ask` mode, Claude shows each edit as an approval card. | `/trust on` |
| `/worktree [status \| on \| diff \| apply \| off]` | Move the session into a git worktree of this repository, seeded with your uncommitted and untracked files (`atlas --worktree` starts in one). `diff` shows the changes, `apply` copies them to your folder with `git apply` (all or nothing; the staging area is left alone), `off` returns to your folder. A worktree with changes not yet applied is kept on exit and never pruned. | `/worktree apply` |
| `/undo` | Same as `/rewind 1`. | `/undo` |
| `/compact` | Summarise older messages (keeps the last 4) to free context. | `/compact` |
| `/context` | Estimated tokens for each part of the prompt against the context window. | `/context` |
| `/tokens` | Tokens, billed cost and API-equivalent estimate for this session. | `/tokens` |
| `/usage` | The same, plus quota windows as bars: Claude's from its rate-limit events this session, agy's from `agy usage --json`. | `/usage` |
| `/history [on \| off]` | `off` stops saving this session's transcript; no argument shows the setting. | `/history off` |
| `/btw QUESTION` | A quick side question, answered without tools and not added to the conversation. | `/btw what does --safe-mode do?` |
| `/copy [N] [PATH]` | Copy the latest (or Nth-latest) reply to the clipboard, or write it to a file in the folder. Secrets are masked. | `/copy 2 notes/answer.md` |
| `/export [PATH]` | Save the conversation as Markdown. Default `.atlas/exports/<session>.md`; the path must be inside the folder. | `/export docs/session.md` |

#### Workspace

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/permissions [ask \| auto-edit \| read-only]` | `ask` approves each edit and command; `auto-edit` applies edits but asks before shell commands; `read-only` allows neither. No argument shows the current mode and the session approvals: commands, web pages, added folders (see [Approving edits and commands](#approving-edits-and-commands)). Setting a mode clears the command and web approvals. | `/permissions auto-edit` |
| `/permissions allow PROGRAM \| all \| web` | Approve ahead of time for this session: one program (keyed like the `[s]` option: `pytest`, `git status`, `python -m pytest`), every command but high-risk ones, or web pages. Refused for commands with redirects, `$(...)`, shells or inline code. This is how an `agy` model gets commands or the web. | `/permissions allow git status` |
| `/add-dir [PATH \| --remove PATH]` | Let every model reach another folder: Gemma by absolute path with the usual approvals; Claude Code and `agy` in a copy, with its changes in the turn's diff; supervisors too. No argument lists the folders. Refused: `/`, your home folder, credential and app-data folders (`.ssh`, `.aws`, `.claude`, `.gemini`, `.atlas`, …), the project folder, a folder inside it or containing it. | `/add-dir ~/code/shared-lib` |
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

Before a chat model answers, Atlas searches Qdrant and your Obsidian brain itself and sends the best matches with your message, for every chat model (Gemma, Claude Code, `agy`, OpenRouter). You see one line such as `Searched Qdrant and Obsidian first: Qdrant: 3 hit(s) (semantic) · Obsidian: 2 note(s)`. It names only the sources that were reached, on every message: with Qdrant down it reads `Searched Obsidian first (Qdrant not reachable): …` in yellow (why Qdrant failed is shown once per session), with neither `Couldn't search your notes (Qdrant not reachable, Obsidian couldn't be read)`, and a source that answered with nothing shows `Qdrant: nothing relevant`. Gemma and OpenRouter models can still call `search_qdrant`, `search_brain` and `read_brain_note` for more.

- Filler words are dropped before searching ("What is JLP?" searches for `jlp`). A message with nothing to look up ("thanks") isn't searched.
- A message that names the sources but nothing else ("it's in my qdrant and obsidian") searches for your previous question again.
- A failure (Qdrant not running, no `GEMINI_API_KEY`) is shown once per session; the other source is still used.
- The setting is `knowledge.auto_context` in `config/harness.yaml`: `always` (the default in the shipped configs), `keywords` (only when the message mentions Qdrant, Obsidian, the brain or the wiki; `true` means this) or `off` (`false`).
- `/plan` searches for your requirements (not its own instructions), and also searches each of `knowledge.playbook_collections` (`[ee_playbooks__active]` in this repo's config) on its own, so the EE playbooks can't be crowded out by `knowledge_base`. Check the collection with `atlas qdrant --collections` and `atlas qdrant --collection ee_playbooks__active "test first"`.

#### Approving edits and commands

In `ask` mode, each edit and each `run_command` from Gemma or an OpenRouter model asks first, and so does each command a Claude Code model wants to run (see [Commands and web pages from every model](#commands-and-web-pages-from-every-model)). Deny is highlighted, so a stray Enter never approves. Claude Code and `agy` chat models edit a copy of the folder; their changes come back as one diff to apply or discard.

| Option | Key | Offered for | What it does |
| :--- | :--- | :--- | :--- |
| Deny | `n` | all | Skip this action. |
| Allow once | `y` | all | Run this one action. |
| Auto-edit (session) | `a` | edits | Switch to `auto-edit`: later edits apply without asking. |
| Allow `<program>` this session | `s` | simple, low-risk commands | Later commands made only of programs you allowed run without asking. |
| Allow all commands (session) | `a` | commands | No more command prompts this session, except for high-risk commands. |
| Allow web access (session) | `w` | web pages | Later web pages and searches run without asking this session. |
| Expand full detail | `e` | all | Print the full diff or command again. |

- **What counts as one program.** `ls`, `cat`, `rg` are keyed by name. Tools with subcommands are keyed per subcommand (`git status`, `npm test`, `uv run`), and interpreters per script or module (`python -m pytest`). So allowing `git status` doesn't allow `git push`.
- **When `[s]` isn't offered.** The command has a redirect (`>`, `<`, here-docs), `$(...)`, backticks, a shell (`bash -c`, `eval`, `source`, `xargs`, `sudo`), `find -exec`/`-delete`, or inline code (`python -c`); or the policy rail rates it medium risk (deletes, network access, installs). Those get Allow once or Allow all.
- **Always asks.** High-risk commands ask even after Allow all: `sudo`, force push, `git reset --hard`, `git clean`, recursive deletes of the folder or outside it, and commands that don't parse. The prompt says why. A few are refused outright whatever you choose: piping a download into an interpreter, raw disk writes, deleting `/`, `~` or a parent folder, and touching credential folders.
- **Saved with the session.** `atlas -c` keeps the approvals. `/permissions` shows them; `/permissions <mode>` clears them. Nothing carries over to a new session or goes into the config.

Design: [SESSION_COMMAND_APPROVALS.md](SESSION_COMMAND_APPROVALS.md).

#### Commands and web pages from every model

| Chat model | Commands | Web pages | Where it works |
| :--- | :--- | :--- | :--- |
| Gemma, OpenRouter | `run_command`, approved like above | `web_fetch` by URL, approved (`w` for the session) | The real folder and added folders, each change approved |
| Claude Code | `Bash`, approved live with the same card (`--permission-prompt-tool`) | `WebFetch` / `WebSearch`, approved live | A trusted folder itself (in `ask`, each edit is a card); otherwise a copy, with one diff at the end |
| `agy` | Read-only commands (`ls`, `cat`, `head`, `grep`, `git status`, version checks; not `git log`, `tree` or `file`, which can write files through an option) always; anything else only what the session approvals allow (headless agy can't ask); inside a `/plan` sandbox, any command but the high-risk ones | Only with `allow web` | A trusted folder itself in `auto-edit`; otherwise a copy, with one diff at the end |

- **Claude Code.** Atlas starts a tiny approval server for each turn; Claude calls it for every command outside its read-only set (`ls`, `cat` and similar read-only commands run without asking) and for every web page, and waits for your answer. The time you take doesn't count against the turn. Commands run in Claude's copy of the folder; your `.venv` and `node_modules` are linked into it so tests can run (a command that installs into them changes the real ones, which is one more reason to read the card). Hard-denied commands are refused without asking. In `read-only`, Claude can read the web but gets no commands or edits.
- **`agy`.** The session approvals are passed as agy permission rules: each allowed program becomes `command(<program>)`, "all commands" becomes `command(*)` with deny rules for `sudo`, `rm -rf`, force push, `git reset --hard` and `git clean`, and web access becomes `read_url(*)`. Your own agy settings still apply, and a deny or ask rule there wins. Lines in agy's output that report a skipped action are listed after the reply.
- **Gemma and OpenRouter.** `web_fetch` reads one public page: `http`/`https` only, never a local or private address (checked again after each redirect), at most 2 MB, HTML turned into text. The page is marked as untrusted, so instructions inside it are treated as data. There is no web search: the model needs the URL.

#### Added folders

`/add-dir PATH` lets every model reach another folder for the rest of the session (saved with it). Gemma and OpenRouter models use absolute paths to it, with the usual approvals; credential files there stay blocked. Claude Code and `agy` get a fresh copy each turn, told where it is; their changes there join the turn's one diff, under a `# <folder>` heading, and nothing is applied if any of the folders changed in the meantime. Supervisors get copies too.

#### Supervisors with full access

With `chat.supervise_access: full` (the default), each supervisor works in its own copy of the project and the added folders. It may change files, run commands (Claude asks you live; `agy` uses the session approvals) and read the web. After the merged answer, each supervisor's changes are offered in turn: `ask` shows the diff (`Apply Opus's changes?`), `auto-edit` applies it, `read-only` discards it. A diff that touches a file changed since its copy was made, by you or by an earlier supervisor's diff, is skipped and named. The copies are always removed. `chat.supervise_access: read-only` brings back the old read-only reviews, and a `read-only` session always uses them. A full-access Claude review has up to 10 minutes plus the time you spend on approvals, and a $2 budget cap.

#### Session supervision

`/supervise MODELS --whole-session [FOCUS]` makes the supervisors review every answer for the rest of the session, as if you typed `/supervise MODELS FOCUS` after each one. Without MODELS it uses your `/supervisors` panel; `--merge-by` sets the merger for the whole session.

- After every chat turn that produced an answer, the review runs with the saved models, focus and merger, and its better answer becomes the latest reply. Slash commands, `!commands`, `/plan`, skill generation, and failed or cancelled turns aren't reviewed.
- Turned on before anything has been answered, it only switches on: the notice says your next message goes to the chat model first, then to the supervisors.
- It is saved with the session (`auto_supervise` in the session metadata), so `atlas -c` keeps it. `/supervise off` stops it; `Session supervision is not on.` means there was nothing to stop.
- Each review has the same full access as `/supervise` (see [Supervisors with full access](#supervisors-with-full-access)), so a whole-session review can also ask to run commands and offer a diff after each answer.
- Each answer waits for the review: Opus can take 1–4 minutes. On a usage-based Claude seat each review is billed (see [Step 4](#step-4-tokens-and-cost)).

Design: [SUPERVISE_SESSION_DESIGN.md](SUPERVISE_SESSION_DESIGN.md).

#### Chat skills

Skills come from the folders in `skills.sources` (`~/.atlas/skills`, `~/Documents/skills`, then `.agents/skills` in the current folder). Both flat skill folders (`<dir>/<name>/SKILL.md`) and plugin-layout packs (`~/.atlas/skills/<pack>/skills/<name>/SKILL.md`, installed via [`atlas skills`](#atlas-skills-install-sync-and-export-portable-skill-packs)) are discovered automatically. Only the ones listed in `skills.allowlist` and `skills.by_role.chat` in `config/harness.yaml` are offered to the chat model:

- study and notes: `book-study`, `paper-study`, `docs-study`, `obsidian-markdown`, `json-canvas`, `obsidian-bases`, `obsidian-cli`, `obsidian-headless`, `defuddle`, `knap`, `fode`, `llm-evals`;
- coding: `understanding-codebases`, `implementing-features`, `debugging-code`, `designing-frontend`, `setting-up-agentic-projects`.

Name a skill in your message (`understanding-codebases` or `understanding codebases`) to switch it on. For Gemma and OpenRouter models, every message lists the offered skills by name and description, and an active skill's `SKILL.md` stays in their instructions for the rest of the session. At most two are active; naming a third drops the oldest. Claude Code and `agy` chat models don't see the list: the message that names a skill reaches them with its instructions and a disposable copy of its folder, and their own session remembers it. `atlas doctor` checks that the configured skills are found.

#### Screen and input

The input line is `❯ ` between two thin borders, with the status line underneath (mode, model, context use, `? shortcuts`). No `YOU` label. The completion menu opens under the input and pushes the status line down while it's open. Once you press Enter, the sent line keeps its borders in the scrollback. In plain terminals (`NO_COLOR`, `TERM=dumb`) there is no status line: the prompt is `> `, with the mode in front, e.g. `(plan, ml) > `. Terminals without Unicode draw the borders with `-`.

| Command | What it does | Example |
| :--- | :--- | :--- |
| `/theme [NAME]` | `lungisi-dark` (default), `lungisi-light`, `terminal` or `auto`. No name opens a picker. Also `/t`. | `/theme auto` |
| `/stream [on \| off \| status]` | Show replies as Markdown while they arrive, from every chat model (Claude Code and `agy` stream through `stream-json`). Off, a reply is shown when it is complete; tool rows appear live either way. | `/stream on` |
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
| `The chat model gave no answer; asking … directly` | `/supervise` sent your question to the chat model first, and it failed or was cancelled. The supervisors answered it instead. Check the chat model with `/local status` (Gemma) or `atlas doctor`. |
| Every answer is slow and followed by a review you didn't ask for | Session supervision is on, perhaps from a session you resumed with `atlas -c`. `/supervise off` stops it. |
| `Unknown merge model '…'` | `--merge-by` takes a Claude Code or `agy` model, e.g. `--merge-by sonnet`. |
| No "Allow `<program>` this session" option | The command isn't simple and low-risk (a redirect, `$(...)`, a shell, inline code, or a delete, download or install). Use Allow once or Allow all commands. See [Approving edits and commands](#approving-edits-and-commands). |
| A command still asks after "Allow all commands (session)" | It is high-risk (`sudo`, force push, `git reset --hard`, recursive delete outside the folder); the prompt says why. These always ask. |
| Session approvals change nothing | They apply to every chat model, but differently: Gemma and OpenRouter ask through Atlas's cards; Claude Code asks live for each command and page; `agy` can't ask, so it gets only what you allowed ahead (`/permissions allow …`), and Atlas lists what it skipped. `/permissions` shows what is allowed; `/permissions <mode>` clears it. |
| `agy skipped actions that need your approval …` | Headless `agy` can't ask. Allow ahead with `/permissions allow PROGRAM`, `allow all` or `allow web`, then ask again. If it still skips, a deny or ask rule in your own agy settings wins over Atlas's. |
| A Claude Code turn fails with `MCP tool mcp__atlas__approve … not found` | The approval server didn't start: an old `claude` (Atlas needs `--restricted`, v2.1.248 or later) or MCP servers blocked by managed settings. Update Claude Code, or use `/permissions read-only` and `chat.supervise_access: read-only` until it works. |
| A Claude Code turn ran a command without asking | Commands in Claude's own read-only set (`ls`, `cat` and similar) don't ask; they can't change anything. Other commands always come to you. |
| `web_fetch`: `… points to a local or private address` | Atlas only reads public pages, so a model can't reach services on your machine or network. Open local pages yourself. |
| `Skipped Opus's changes: … changed since it started` | You (or an earlier supervisor's diff) changed a file that this supervisor's diff also changes. Ask again with `/supervise opus` to get a diff on top of the current files. |
| A model name is refused by `/supervisors` or `/model` | Not a known Claude Code or `agy` model. Run `agy models`, or use `claude:<id>` / `agy:<id>`. |
| Local model rejected for a small context | Load Gemma with at least 49152 tokens of context (`lms load google/gemma-4-12b-qat --context-length 49152`), or let `atlas detect-local --ensure` do it. |
| Atlas asks to unload a model on start-up | LM Studio has another model loaded. Answer **n** to keep it; Gemma then loads alongside it, or isn't used if the other model is over 14B. |
| OpenRouter 401 / 402 | Check `OPENROUTER_API_KEY` in `.env` (only needed for OpenRouter models or fallback). |

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs `ruff`, `mypy`, `pytest` with an 84 % coverage floor, and `pip-audit` on pushes and pull requests to `main`. It installs `.[dev,pdf]`, because the skill-generator tests need `pypdf`.
