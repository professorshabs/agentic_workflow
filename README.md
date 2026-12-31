# Atlas (Lungisi) — a harness-driven coding agent for your terminal

<p><img src="docs/assets/lungisi-logo.png" width="160" alt="Lungisi (Atlas) logo"></p>

Atlas is a terminal coding agent that works through the model harnesses you already use. Open it in any folder and it reads the codebase and makes edits with the model you choose:

- local **Gemma 4** (LM Studio or Ollama, started for you);
- any **Claude Code** model (`claude`: Sonnet, Opus, Haiku, Fable);
- any **Antigravity** model (`agy`: Neon, Carbon, Hydrogen and the rest that `agy models` lists);
- an **OpenRouter** model, only when you choose one.

In an empty folder, type what you want built. Atlas writes a plan to `PLAN.md` (grounded in your EE playbooks and the skills that fit), has your supervisors review it, revises it, checks that the revision covers the review and every requirement, and builds it with the model you pick, in a sandbox that moves into your folder once the plan's check passes.

```text
requirements -> playbooks + skills -> PLAN.md -> supervisors review (read-only, with role/platform review lenses) -> revision -> coverage check -> build / revise / not now -> build in a sandbox with the model you pick -> check passes -> your folder
```

The command is `atlas`; the interface is branded Lungisi.

> The spec-to-app pipeline (`atlas run/build/plan`, the workflow UI, `atlas deploy-check`, `atlas changed-specs` and `specs/`) was removed on 2026-12-03. Git history still has it.

## Install

### Quick install (macOS & Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/professorshabs/agentic_workflow/main/scripts/install.sh | sh
```

This verifies SHA-256 checksums, installs an isolated Python 3.12 runtime under `~/.atlas/runtime/`, and links both `atlas` and `lungisi` into `~/.local/bin` (upgrade later with `atlas update`, remove with `atlas uninstall`).

### From source (development)

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,pdf]"
cp .env.example .env                  # optional: OPENROUTER_API_KEY, GEMINI_API_KEY
atlas doctor                          # checks claude, agy, LM Studio / Ollama, keys and skills
```

`atlas` is on your PATH only while this venv is active. To run it in any folder (once per machine, from the repository root):

```bash
mkdir -p "$HOME/.local/bin"
ln -sfn "$PWD/.venv/bin/atlas" "$HOME/.local/bin/atlas"

grep -Fqx 'export PATH="$HOME/.local/bin:$PATH"' "$HOME/.zshrc" ||
  printf '\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$HOME/.zshrc"

export PATH="$HOME/.local/bin:$PATH"
atlas --version
```

The link runs the venv's own Python, so no venv needs to be active, and from any folder Atlas still reads this repository's `.env` and `config/harness.yaml` (unless that folder has its own `config/`). Details: [docs/TESTING_AND_DEPLOYING.md](docs/TESTING_AND_DEPLOYING.md#run-atlas-from-any-folder).

What each model needs:

| Model | Needs |
| :--- | :--- |
| Gemma 4 (local) | LM Studio (`google/gemma-4-12b-qat`) or Ollama (`gemma4:12b-mlx` / `gemma4:12b`). Atlas starts one of them on launch and loads Gemma with at least a 49K context (`--no-local-start` skips this). |
| Claude Code | The `claude` CLI, signed in (subscription). |
| Antigravity | The `agy` CLI, signed in. |
| OpenRouter | `OPENROUTER_API_KEY` in `.env`. Used only when you pick an OpenRouter model, or say yes when both harnesses fail. |

## Set up on another computer

Atlas itself installs anywhere Python 3.11+ runs, but the harnesses, the local model and the knowledge sources are per machine. On a new computer:

1. **Code.** Clone and install, then link `atlas` into `~/.local/bin` as in [Install](#install):

   ```bash
   git clone https://github.com/professorshabs/agentic_workflow.git atlas
   cd atlas
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[pdf]"        # add ",dev" to run the tests
   cp .env.example .env           # fill in only what you use; .env never goes to git
   ```

2. **At least one model**, signed in on this machine (see the table above):
   - **Claude Code:** install `claude`, then `claude auth login` with a Pro, Max, Team or Enterprise plan. On a machine without a browser, run `claude setup-token` on one that has one and put the token in `CLAUDE_CODE_OAUTH_TOKEN` (see `.env.example`).
   - **Antigravity:** install the `agy` CLI, run `agy` once to sign in, and check that `agy models` works.
   - **Gemma:** LM Studio or Ollama with Gemma 4 12B (about 8.5 GB), loaded with at least 49,152 tokens of context. 16 GB of RAM or more is safest.
   - **OpenRouter:** `OPENROUTER_API_KEY` in `.env`.

3. **Config that matches what you installed.** `config/harness.yaml` assumes all three harnesses: chat on `gemma`, supervisors and hand-off on `[sonnet, neon-medium]`. With only Claude Code, start with `atlas --model sonnet --no-local-start`, or change `chat.driver`, `chat.supervisors` and `chat.handoff`.

4. **Local paths.** These settings point at folders on the original Mac; recreate them or change the settings:

   | Setting | Points at | If it's missing |
   | :--- | :--- | :--- |
   | `skills.sources` | `~/.atlas/skills`, `~/Documents/skills`, then `.agents/skills` | Install portable skill packs with `atlas skills install <owner/repo[@ref]>` (or declare `skills.packs` and run `atlas skills sync`). See [atlas skills](docs/TESTING_AND_DEPLOYING.md#atlas-skills-install-sync-and-export-portable-skill-packs). |
   | `knowledge.qdrant_url` | Qdrant at `http://localhost:6333` (`knowledge_base`, `ee_playbooks__active`) | Each turn notes `Qdrant auto-search skipped`. Set `knowledge.auto_context: keywords` or `off`. |
   | `knowledge.brain_path` | `~/Documents/brain/open_brain` | No Obsidian excerpts. |
   | `skill_gen.library_dirs`, `skill_gen.output_dir` | Folders under `~/Documents` | Change them to folders that exist before `atlas generate-skill`. |

5. **macOS-only parts.** The Seatbelt sandbox for commands and starting the LM Studio app are macOS-only; other systems are untested.

6. **Check it:** `atlas doctor` (exits 1 if something needed is unhealthy), `atlas detect-local --ensure`, `agy models`.

Nothing else needs copying: sessions (`~/.atlas/sessions`), `~/.atlas/usage/`, `~/.atlas/projects/`, `runs/` and `app/` belong to each machine.

## Use it

```bash
cd ~/code/my-project
atlas                         # new chat in this folder (same as `atlas chat`)
atlas --model opus            # start with a Claude Code model; or neon-high, gemini-4-carbon-high, gemma, ...
atlas -c                      # continue the latest session for this folder
atlas --resume                # pick a saved session (or --resume <uuid>)
atlas -p "explain src/app.py" # one prompt, no TUI (`-c -p` / `--resume <id> -p` also reattach any preserved worktree)
atlas --worktree              # work in a separate git worktree; /worktree apply copies the changes back (preserved on exit and reattached by `atlas -c` / `--resume`)
```

### In an existing codebase

Ask questions or ask for changes. Before each answer, Atlas searches your Qdrant store and Obsidian notes and sends the best matches with your message (see [Knowledge sources](#knowledge-sources)). The chat model reads files, searches, edits and runs commands through Atlas's tools. Each edit and command follows the permission mode:

- **ask** (default): every edit and command asks first.
- **auto-edit**: edits apply without asking; commands still ask.
- **read-only**: nothing changes.

Switch with `/permissions` or `Shift+Tab` (which also offers "plan (next)").

A command prompt also offers two session options. **Allow `ls` this session** `[s]` lets later commands made only of programs you allowed run without asking (simple, low-risk commands: no redirects, `$(...)` or shells; `git status` and `python -m pytest` count per subcommand or module). **Allow all commands (session)** `[a]` stops command prompts for the session. High-risk commands (`sudo`, force push, recursive deletes outside the folder) still ask either way. `atlas -c` keeps these approvals; `/permissions` shows them and `/permissions <mode>` clears them. See [docs/SESSION_COMMAND_APPROVALS.md](docs/SESSION_COMMAND_APPROVALS.md).

The file tools reach the folder you started Atlas in, plus any folder you add with `/add-dir PATH` (by absolute path, with the same approvals). For anything else, such as cloning a repository or a download, the model uses `run_command`, so you approve the exact command. Simplest: start `atlas` in the folder you want changed. Gemma and OpenRouter models can also read a web page with `web_fetch` (by URL; public pages only; you approve each page, or **Allow web access (session)** `[w]`). The model is told to do the work itself. If it stops to ask you to run a command or paste output without trying its tools, or claims a change no tool made, Atlas sends it back once, and warns you if it still claims an unmade change.

**Reviews when you ask for them.** With Gemma, nothing goes to a cloud model unless you ask (`chat.gemma_reviews: on_request`, the default). When Gemma gets stuck (tool errors in a row, the same failing command, repetition, the time limit, an empty answer) or can't start, Atlas says so and suggests what to type:
- `/review` (cheapest): one reviewer, Haiku by default (`chat.review_model`), with no tools and a short prompt, reads only your last question, the answer and the diff of the files that turn changed (secrets masked, `.env` and keys left out). You get a verdict and a list of problems; its exact fixes go through the same edit approvals, and what it said goes to Gemma with your next message. `/review sonnet check the error handling` picks another model and a focus. Measured with the same question, answer and diff, one review reads about 1,060 input tokens, against about 3,600 for each `/supervise` reviewer before it opens any file, and `/supervise` runs two of them plus a merger on pricier models: a review costs a fraction of a cent, roughly 50 to 100 times less.
- `/supervise` for the full review, `/handoff` to let Claude Code or `agy` do the task in a copy, `/model` to switch.

`chat.gemma_reviews: auto` brings back the automatic path: Gemma gets the `consult_supervisors` tool; when it is stuck, the supervisors give guidance (in parallel, read-only, merged by Neon Medium), then the task goes to the hand-off models (Sonnet, then Neon Medium; their diff is applied only after you approve it), and OpenRouter only if you say yes. If Gemma can't start, the hand-off models take the message. Design: [docs/GEMMA_ON_REQUEST_REVIEW_DESIGN.md](docs/GEMMA_ON_REQUEST_REVIEW_DESIGN.md).

**What each message costs.** The status line after a reply shows what that message used (`this turn 12,340 tokens ≈ $0.0412`: the chat model and every other model call it made) and then the session totals. A command that calls a model prints one line when it finishes, e.g. `/review used 1,350 tokens (≈ $0.0016)`.

**Trusted folders.** Atlas works in the folder you start it in, shown first in the bar under the prompt. Once you trust a folder (`/trust on`, or answer yes the first time a Claude Code or `agy` model runs there), those models work in it directly with your session's permissions: in `auto-edit` their edits land as they make them, in `ask` Claude shows each edit and command as an approval card (agy, which can't ask, keeps the copy described next), and `/rewind <n> --files` undoes a turn. Trusting a folder also trusts its subfolders; `/` and your home folder can't be trusted; the list is `~/.atlas/trusted-folders.json`. Design: [docs/FOLDER_TRUST_DESIGN.md](docs/FOLDER_TRUST_DESIGN.md). While Claude Code works in the folder itself (a trusted folder, a worktree, a `/plan` sandbox), one `claude` process serves turn after turn, so a reply doesn't wait for Claude Code to start; changing the model, effort, permissions or folders starts a new one that carries on the same conversation, and `chat.claude_live_session: false` goes back to one process per turn ([docs/CLAUDE_LIVE_SESSION_DESIGN.md](docs/CLAUDE_LIVE_SESSION_DESIGN.md)). While such a turn runs you can type a message under the working line (`Running sonnet... · › check the edge cases`) and press Enter: it goes to Claude mid-turn (`↳ sent to Claude: …`, `[queued]` until Claude takes it). With any other model the text stays as your next prompt. A paste stays on one line and is never sent by its line breaks ([docs/STEER_INPUT_DESIGN.md](docs/STEER_INPUT_DESIGN.md)).

In a folder you haven't trusted, Claude Code and `agy` chat models run their own tools in a copy of the folder (and of any `/add-dir` folders), under `~/.atlas/sessions/<id>/harness-workspaces/`; that is the path you see in their tool rows, and the model is told which real folder it stands for. Their changes come back to your folder as one diff at the end of the turn: in `ask` mode you approve it, in `auto-edit` it applies, and in `read-only` it is discarded. What install and build commands made in the copy (`node_modules/`, `dist/`, `build/`) moves into your folder with the diff; a `.venv` can't be moved, so Atlas tells you to create it in your folder. A turn may run as long as it keeps working: it is stopped after 15 minutes without output or 2 hours in all (`chat.turn_idle_minutes`, `chat.turn_timeout_minutes`). If the turn fails or is stopped, the work done so far is applied (`auto-edit`) or offered (`ask`) rather than lost. The copy is deleted after every turn, a session's skill copies when it ends, and copies left by a crash the next time Atlas starts. A Claude Code model can also run commands (for example your tests: the folder's `.venv` and `node_modules` are linked into the copy) and read or search the web; each command and page shows the same approval card while Claude waits, and the session approvals apply. Headless `agy` can't ask while it works, so it gets read-only commands (`ls`, `cat`, `grep`, `git status`, `git log` …), the commands in `chat.agy_allow_commands` (this repo's config lists `brain context`), plus what you allowed for the session (inside a `/plan` sandbox, any command but the high-risk ones); when a refused command makes it stop without a reply, Atlas asks it once to carry on without that command; allow ahead with `/permissions allow pytest`, `/permissions allow all` or `/permissions allow web`, and Atlas lists what agy skipped.

For a second opinion on any answer, run `/supervise`. Your supervisors (Sonnet and Neon Medium by default) review your question and the answer in parallel, with the same Qdrant and Obsidian excerpts. Each works in its own copy of the folder: it may change files, run commands such as the tests, and read the web, and you approve its commands and pages as they come up. After the better answer, each supervisor's changes are offered as a diff, one at a time; a diff that touches a file changed since (by you or an earlier supervisor) is skipped. Set `chat.supervise_access: read-only` for the old read-only reviews (a `read-only` session always gets them). Sonnet merges their reviews (`chat.review_merger`). You see a short list of what the answer got wrong or missed, then the better answer, which becomes the latest reply. `/supervise opus` asks only Opus. Add a focus in quotes: `/supervise opus "also verify that the feature is complete"`. If nothing has been answered yet, the text is a question: the chat model (Gemma or a cloud model) answers it first, then the supervisors review that answer.

To supervise the whole session, run `/supervise opus --whole-session` (optionally with a focus). From then on, after every answer the chat model gives, Opus reviews it and writes the better answer, until `/supervise off`. The setting is saved with the session, so `atlas -c` keeps it. Each turn then takes longer: a review adds a supervisor call. See [docs/SUPERVISE_SESSION_DESIGN.md](docs/SUPERVISE_SESSION_DESIGN.md).

The input line is `❯` between two thin borders, with the status line underneath: the folder and context use on the left, and mode · model · effort on their own at the right, as agy shows them (`ask · sonnet · medium`). In plain terminals (`NO_COLOR`, `TERM=dumb`) it is `> `, with the mode in front, e.g. `(plan) > `.

### In an empty folder

Type your requirements. Atlas asks once whether to turn them into a plan, then:

1. **Plans.** Atlas searches the EE playbooks and picks the chat skills that fit (see `/plan` below), then the chat model writes the plan read-only, with the design guidance of the review lenses that fit your requirements. The plan has a `## Requirements` table (every requirement, the step that meets it and the test that proves it), a `## Design` section when your requirements run to 150 words or more, a `## Practices` section (the guidance it follows) and a `## Check` command. It is saved to `PLAN.md` in the folder you started Atlas in, with a hashed copy under `~/.atlas/projects/<key>/artifacts/plan.md`. If you already have a `PLAN.md` that Atlas didn't write, it asks before overwriting it.
2. **Reviews.** Your active supervisors read `PLAN.md`, read-only, each with the checklists of the review lenses that fit. They return findings by severity (critical, high, medium, low), the requirements the plan misses, problems with its `## Check` and open decisions. Their review goes under `~/.atlas/projects/<key>/artifacts/review.md`, and its token use goes into the session's totals.
3. **Revises and checks.** The planner applies the whole review (a review that finds nothing means no revision). A reviewer then checks that the revision covers the review and every requirement. Up to two targeted revisions follow, but only while something critical or high is open. What stays open is written into `PLAN.md` under `## Review status`.
4. **Asks** with a card: `b  Build it`, `r  Revise` or `c  Not now` (arrow keys and Enter, or the letter). On build, it asks which model to use: Gemma, any Claude Code model or any `agy` model, starting on your current model. You can edit `PLAN.md` first: the approval is bound to the file's hash at that moment.
5. **Builds** with that model, in a sandbox by default (below). It stays the chat model afterwards; `/model` switches back.

`/plan <requirements>` runs the same flow in any folder. First it searches the playbook collections (`knowledge.playbook_collections`, the EE playbooks) for your requirements and picks up to two chat skills that fit them (`chat.plan_skills`); it prints what it found. Name a skill in the request to choose it yourself. The supervisors then review `PLAN.md` read-only against your requirements, guided by the role and platform review lenses that fit them (`chat.plan_review_lenses`, default 7): the data, platform and role specialists your requirements' words point to (an ordinary word alone, such as "workflows" or "composer", doesn't pick a platform lens), platform lenses first, plus the analyst, system architect and test engineer whenever the requirements run to 150 words or more. Each finding has a severity, and they also list requirements the plan misses, problems with its `## Check` and open decisions. The first draft also follows those lenses' design guidance. The planner gets the whole review, and a reviewer then checks that the revision covers it and every requirement. Atlas also checks, without a model, that `## Check` runs every test file named in `## Requirements`. Up to two targeted revisions follow, but only while something critical or high is open (`chat.plan_verify`). What stays open is written into `PLAN.md` under `## Review status`, so the plan says what it doesn't cover yet. `chat.plan_model` makes the planning turns use another model (for example `sonnet` while you chat with Gemma). Turn the review off with `chat.plan_review: false`. Design: [docs/PLAN_REVIEW_UPGRADE_DESIGN.md](docs/PLAN_REVIEW_UPGRADE_DESIGN.md).

A plan build runs **in a sandbox** by default: after `b  Build it` and the model, a card offers `s  In a sandbox` (apply to your folder when the plan's `## Check` command passes, e.g. `npm install && npm test -- --run && npm run build`) or `f  In this folder`. Atlas runs the check itself, sends failures back to the model up to 3 times (`chat.plan_build_attempts`), and only then applies the build to your folder (in `ask` mode after you approve the diff; if a file in your folder changed while Atlas was asking, nothing is applied and it asks again with `/sandbox apply`), moves `node_modules/` and `dist/` over, and runs the check once more there. A build that never passes leaves your folder untouched and waits in its sandbox: `/sandbox status | diff | apply | discard`, and `atlas -c` picks it up again. Designs: [docs/PLAN_GROUNDING_DESIGN.md](docs/PLAN_GROUNDING_DESIGN.md) (playbooks and skills) and [docs/PLAN_SANDBOX_DESIGN.md](docs/PLAN_SANDBOX_DESIGN.md) (sandbox builds).

### Chat commands

`/help` lists them all; [Inside chat](docs/TESTING_AND_DEPLOYING.md#inside-chat) in the testing guide has every option and the keyboard shortcuts.

| Command | What it does |
| :--- | :--- |
| `/plan <what>` | Search the EE playbooks and pick the skills that fit, plan to `PLAN.md`, supervisor review with review lenses, revision and coverage check, then build with a picked model. |
| `/model [name] [effort]` | Switch chat model (picker without a name, then an effort card with `medium` selected): `gemma`, any Claude Code or `agy` model, or an OpenRouter id. `/model sonnet high` sets both. |
| `/effort [low\|medium\|high\|xhigh\|max]` | The chat model's effort, `medium` by default (`chat.effort`). Claude Code gets `--effort`; for agy the level picks the model variant (Neon High …). Shown next to the model in the bar under the prompt (`sonnet · medium`), and each reply's status line ends with the time the turn took. Gemma and OpenRouter models have no levels. |
| `/supervisors [models\|reset]` | Pick the supervisor panel (any mix of Claude Code and `agy` models): who reviews when you ask (`/supervise`, the `/plan` review). It doesn't turn on supervision; the start-up banner's `Supervisors:` line says when they run (`· only when you ask`, or `· reviewing every answer` after `/supervise … --whole-session`). `/effort` changes only the chat model, so supervisor names show their own level: `neon-high` is Gemini 4 Neon (high). Claude Code supervisors run at Claude Code's default, shown without a level. |
| `/supervise [models] [--merge-by M] [--whole-session] [focus]` | The supervisors review your last question and the answer in parallel, list what was wrong or missing, and write a better answer that becomes the latest reply. Bare: your panel (Claude Sonnet 5.5 \|\| Gemini 4 Neon (medium)), merged by Claude Sonnet 5.5. `/supervise opus` asks only Opus; `--merge-by` picks another merger for one call; `--raw` also shows each review. With no answer yet, the chat model answers the focus text first. `--whole-session` reviews every later answer; `/supervise off` stops. |
| `/review [model] [focus]` | One cheap reviewer (`chat.review_model`, default Haiku; no tools) checks your last question, the answer and that turn's diff: a verdict, the problems, and exact fixes applied with your usual approvals. What it said goes to the chat model with your next message. |
| `/handoff [--select\|<model>] [task]` | Give the task to a Claude Code or `agy` model in a scratch copy; you approve the diff. |
| `/permissions [ask\|auto-edit\|read-only]` | Approval mode. Without a mode it also shows the session approvals (commands, web, added folders); setting a mode clears the approvals. |
| `/permissions allow <program>\|all\|web` | Approve ahead for this session: one program (`pytest`, `git status`), all commands but high-risk ones, or web pages. Needed for `agy`, which can't ask. |
| `/add-dir [path\|--remove path]` | Let every model reach another folder (Gemma by absolute path; Claude Code and `agy` in a copy). No argument lists them. |
| `/goal [--check 'pytest -q'] <objective>` | Keep working until the checks pass. |
| `/grill-me <topic>` | Design interview, one question at a time; saves `design.md`. |
| `/learn @path <note>`, `/btw <question>`, `/artifact [name]` | Save a lesson about a file after you confirm it; ask a side question that isn't added to the conversation; list saved plans and designs, or show one. |
| `/diff`, `/rewind`, `/undo`, `/fork`, `/compact`, `/clear`, `/resume`, `/history off` | Changes, conversation and session control. `/undo` is `/rewind 1`; rewinding keeps files unless you add `--files` (`/rewind 2 --files`), which restores the folder as it was before those turns (disabled while `/history off` is active, since no checkpoints are written). |
| `/trust [status\|on\|off]` | Whether Claude Code and `agy` work in this folder itself (trusted) or in a copy per turn; `on` trusts it and its subfolders. |
| `/sandbox [status\|diff\|apply\|discard]` | A `/plan` build waiting in its sandbox: show it, apply it to your folder (after its check), or drop it. |
| `/worktree [status\|on\|diff\|apply\|off]` | Work in a git worktree of this repository (with your uncommitted and untracked files), then copy the changes back with `apply`. Your staging area is left alone; unapplied worktrees are preserved on exit and reattached by `atlas -c` / `--resume` (including `-p` headless runs). |
| `/tokens`, `/usage`, `/context` | Session usage and cost estimate; the same plus Claude and `agy` quota windows as bars; what fills the context window. |
| `/qdrant`, `/brain` | Search the local Qdrant collections or the Obsidian brain. |
| `/generate-skill <source>` | Turn a PDF or docs folder into an Agent Skill. |
| `/verify`, `/doctor`, `/local` | Run checks, diagnostics, local model control. |
| `!cmd`, `Ctrl+B`, `/jobs` | Run a shell command yourself, in the foreground or background. |
| `/copy [n] [path]`, `/export [path]`, `/expand [n]` | Copy a reply as Markdown to the clipboard, export the conversation to Markdown, open a stored detail panel. |
| `/edit-prompt`, `/multiline` (`/ml`), `/theme`, `/stream` | Edit the draft in `$VISUAL` / `$EDITOR`, multiline input, colour theme (`lungisi-dark`, `lungisi-light`, `terminal`, `auto`), progressive Markdown streaming (replies from every chat model). |
| `/help`, `?`, `/exit` | All commands, the keyboard shortcuts, save and quit. |

### Other commands

| Command | What it does |
| :--- | :--- |
| `atlas verify [--app-dir DIR] [--test-hygiene] [--product-contract]` | Detect the stack (Python, Node) and run its tests, compile, lint and build checks; no model calls. |
| `atlas tokens [--all \| --session <uuid> \| runs/<id>]` | Token use and cost: a run folder, the whole ledger, or one chat session. |
| `atlas validate-config [--config PATH]` | Check a config file. |
| `atlas doctor [--live] [--conformance] [--json] [--reap]` | Harness CLIs, sign-in status, local daemons, skills, terminal; `--reap` stops `claude` / `agy` processes left by a crash. |
| `atlas detect-local [--ensure]` | Probe LM Studio and Ollama and rank local models (`--ensure` starts one). |
| `atlas stop-local` | Stop or unload only what Atlas started. |
| `atlas qdrant [query]`, `atlas brain [query]` | Knowledge search from the shell. |
| `atlas generate-skill <pdf\|folder\|name>` | Document-to-skill generator ([plan](docs/SKILL_GENERATOR_PLAN.md)). |
| `atlas skills <install\|sync\|list\|update\|remove\|export>` | Install, sync, inspect, update, remove, and export version-pinned portable skill packs under `~/.atlas/skills/<pack>/` ([design](docs/PORTABLE_SKILLS_DESIGN.md)). |
| `atlas update [--version vX.Y.Z] [--channel stable\|nightly]` | Install another release from GitHub Releases, SHA-256 checked (installs made with `scripts/install.sh`); nothing to do when that version is already installed. |
| `atlas uninstall [--purge] [--yes]` | Remove the `atlas` / `lungisi` links and runtime; `--purge` also deletes `~/.atlas` (sessions, config, `.env`). |

## Configuration

`atlas` picks the config in this order:
1. `--config` or `ATLAS_CONFIG`;
2. `config/harness.yaml` in the current folder;
3. `config/models.yaml` in the current folder;
4. `~/.atlas/config.yaml` (a partial file is merged over Atlas's own `harness.yaml`);
5. Atlas's own `config/harness.yaml`.

- [`config/harness.yaml`](config/harness.yaml), the everyday profile:
  - `chat:` holds the default driver (`gemma`), permissions, local start-up, `gemma_reviews` (`on_request`: cloud reviewers only when you ask; `auto`: Gemma consults and hands off by itself), `review_model` (`/review`; `haiku`), `lookups` and `lookup_model` (Gemma's `web_search` / `ask_cloud`; `haiku`), supervisors, consolidator (merges Gemma's escalation guidance), `plan_review`, `plan_verify`, `plan_review_lenses` and `plan_model` (`/plan`), `review_merger` (merges `/supervise` reviews; `sonnet`), `supervise_access` (`full`: supervisors work in copies with approved commands, web and diffs; `read-only`), `plan_review`, hand-off order, OpenRouter fallback (`ask`/`never`), escalation thresholds, the size of supervisor guidance (`guidance_max_tokens`), the live step checklist (`agent_tools`), theme, streaming, and Seatbelt for `!commands` (`shell_sandbox`). Every key is listed in [The `chat:` settings](docs/TESTING_AND_DEPLOYING.md#the-chat-settings);
  - `backends.builder` holds the local Gemma choice (LM Studio first, then Ollama; 12B only; at least 49K context);
  - `knowledge:` and `skill_gen:` are also here.
- [`config/models.yaml`](config/models.yaml) is a pure-OpenRouter profile.
- `~/.atlas/config.yaml` (yours, never a project's) can set `chat.status_line_command`: a command whose output Atlas shows in the status line. `ATLAS_STATUS_LINE_CMD` does the same.
- Environment settings (keys, paths, knowledge sources) are listed with comments in [`.env.example`](.env.example).

## Knowledge sources

Every chat model can use two local, read-only sources (`knowledge:` in the config):

- **Qdrant** at `http://localhost:6333`: collections `knowledge_base` and `ee_playbooks__active`. With `GEMINI_API_KEY` it embeds queries with `gemini-embedding-2`; without it, it falls back to lexical scoring.
- **The Obsidian brain** at `~/Documents/brain/open_brain`: `machine/wiki/`, `machine/` and `human/`. `.obsidian/`, `.git/`, `~/Documents/brain/personal/` and path traversal are blocked.

**Search first.** Before any chat model answers, Atlas searches both sources for your message (filler words dropped) and sends the best matches with it. Every message says which sources were actually searched: `Searched Qdrant and Obsidian first: Qdrant: 3 hit(s) (semantic) · Obsidian: 2 note(s)`, or, in yellow, `Searched Obsidian first (Qdrant not reachable): Obsidian: 4 note(s)` when Qdrant is down (the reason is shown once per session). `knowledge.auto_context` sets this: `always` (the shipped configs), `keywords` (only when the message mentions Qdrant, Obsidian, the brain or the wiki; `true` means this) or `off`. Gemma and OpenRouter models can also call `search_qdrant`, `search_brain` and `read_brain_note` as tools for more, and `/qdrant` and `/brain` add results to your next message for any model. `/supervise` gives the supervisors the same excerpts.

**Past your notes.** Your notes are not the only source. When they don't answer a general question, Gemma answers a well-known, stable fact itself and says it is general knowledge. For numbers, distances, prices, versions, current events or anything it is unsure of, it calls `web_search`: Haiku, through Claude Code, searches the web and returns a short answer with sources. For a question the web won't answer, it calls `ask_cloud`: one question to Haiku, with no web. The first lookup of a session shows the web approval card, and `w` allows web pages, searches and cloud questions for the rest of the session. At most 3 lookups per message; secrets are masked first; the status line shows what they cost. `chat.lookups: false` turns them off and `chat.lookup_model` picks another Claude Code model ([docs/GEMMA_LOOKUP_DESIGN.md](docs/GEMMA_LOOKUP_DESIGN.md)).

## Chat skills

Skills are read from `skills.sources` (`~/.atlas/skills`, `~/Documents/skills`, then `.agents/skills` in the current folder). The chat model is offered the ones in both `skills.allowlist` and `skills.by_role.chat`: the study and Obsidian skills (`book-study`, `paper-study`, `docs-study`, `obsidian-*`, `json-canvas`, `defuddle`, `knap`, `fode`, `llm-evals`) and the coding skills `understanding-codebases`, `implementing-features`, `debugging-code`, `designing-frontend` and `setting-up-agentic-projects`.

Name a skill in your message ("use understanding-codebases to explain this repo") to switch it on for the rest of the session; at most two are active. Gemma and OpenRouter models also see the list of offered skills with each message. Claude Code and `agy` chat models get the named skill's instructions and a disposable copy of its folder. Details: [docs/TESTING_AND_DEPLOYING.md](docs/TESTING_AND_DEPLOYING.md#chat-skills).

To install or share portable version-pinned skill packs under `~/.atlas/skills/<pack>/` (no `github:` prefix on `owner/repo[@ref]`):

```bash
atlas skills install professorshabs/skills@main --name skills   # or git@github.com:professorshabs/skills.git --ref main
atlas skills list
atlas skills sync                                               # sync packs declared in skills.packs
atlas skills update skills --ref v0.2.0                         # or --latest
atlas skills export ~/Documents/skills --out /tmp/skills-export --name skills --version 0.1.0
```

Full reference (flags, private repos, `skills.packs` YAML, export & round-trip checks): [atlas skills](docs/TESTING_AND_DEPLOYING.md#atlas-skills-install-sync-and-export-portable-skill-packs) and [docs/PORTABLE_SKILLS_DESIGN.md](docs/PORTABLE_SKILLS_DESIGN.md).

## Tokens and cost

`~/.atlas/usage/ledger.jsonl` gets one line per chat session (`mode: chat`) and per skill-generator run (tagged with the workspace path; filter per folder with `atlas tokens --all --project <dir>`, or override with `--ledger` / `ATLAS_LEDGER_FILE`). It counts every chat turn, supervisor and consolidator call, hand-off, plan review and plan coverage check.

- `cost_usd` is real billed cost.
- `api_cost_usd` estimates what your subscription calls (Claude Code, `agy`) would cost at pay-per-token prices. It is not a charge.
- An unknown cost is never shown as $0.

On a usage-based Claude Team or Enterprise seat, every `claude` call, including each supervisor review, is billed to the organisation at API rates, so there `api_cost_usd` is an estimate of a real charge. `/supervise --whole-session` adds one review per answer; Sonnet costs less than Opus for it.

See `atlas tokens --all` and `/tokens`.

## Main files

- `src/atlas/tui/`: the chat session (`app.py`); terminal UI port (`ui_port.py`: `TerminalUI`, `SessionTerminalUI`, `ScriptedUI`); chat models (`drivers.py`); tools and approvals (`tools.py`); supervisors (`supervisors.py`); the `/plan` orchestrator (`plan_workflow.py`: `PlanHost`, `PlanWorkflow`), deterministic check linter (`plan_check_lint.py`), review and coverage check (`plan_review.py`, lenses in `src/atlas/review_lenses/`); hand-off (`handoff.py`); other ergonomic commands (`ergonomics.py`, `slash_handlers.py`); the `/plan` sandbox (`plan_sandbox.py`); effort levels and turn time (`effort.py`); the model catalog and capability helpers (`models.py`); sessions in `~/.atlas/sessions/`.
- `src/atlas/state_paths.py`: canonical `~/.atlas/` runtime state home (`~/.atlas/usage/ledger.jsonl` and `~/.atlas/projects/<key>/` for artifacts, lessons, exports, and copy backups so working folders stay clean). `src/atlas/isolated_workspace.py`: unified isolated working-copy lifecycle (clean copies without `.venv`/`node_modules`, 3-way conflict detection, fail-closed TOCTOU apply). `src/atlas/trust.py`: trusted folders (`~/.atlas/trusted-folders.json`). `src/atlas/workspace_checkpoints.py`: per-turn shadow-repo checkpoints (`/rewind --files`, `~/.atlas/sessions/<id>/shadow-git` with read-only git `alternates`) and resumable session worktrees (`load_session_worktree`).
- `src/atlas/harnesses/`: `claude_code`, `antigravity` (`agy`), `dispatcher` (`HarnessDispatcher`), `process_group` (`CLIRunner`, `SubprocessCLIRunner`, `MockCLIRunner`, process-group streaming/teardown), `local_openai` (local tool loop), `acp`, `approval_bridge` and `approval_mcp` (live approvals for `claude -p`), plus `doctor` and conformance.
- `src/atlas/engine/`: the inner coding engine (`policy.py` `SessionPolicy` & unified sensitive-path rules, `workspace_tools.py`, edits, sandbox, secret masking, stuck detection, condensing, trajectory, goal critics).
- `src/atlas/verify.py`, `skills.py`, `skill_packs.py`, `knowledge.py`, `webfetch.py` (pages for `web_fetch`), `skill_gen/`, `router.py`, `telemetry.py`, `local_bootstrap.py`, `local_models.py`.
- [ARCHITECTURE.md](ARCHITECTURE.md): how it fits together. [docs/TESTING_AND_DEPLOYING.md](docs/TESTING_AND_DEPLOYING.md): testing Atlas locally. [ROADMAP.md](ROADMAP.md): what's next.
- [AGENTS.md](AGENTS.md): rules for coding agents working on this repo.

Current design notes in `docs/`: [PORTABLE_SKILLS_DESIGN.md](docs/PORTABLE_SKILLS_DESIGN.md) (portable version-pinned skill packs and `atlas skills`), [GEMMA_LOOKUP_DESIGN.md](docs/GEMMA_LOOKUP_DESIGN.md) (Gemma's web search and cloud question when your notes don't answer), [GEMMA_ON_REQUEST_REVIEW_DESIGN.md](docs/GEMMA_ON_REQUEST_REVIEW_DESIGN.md) (Gemma's reviewers only on request, the cheap `/review`, cost per message), [STEER_INPUT_DESIGN.md](docs/STEER_INPUT_DESIGN.md) (typing a message into a running Claude turn), [CLAUDE_LIVE_SESSION_DESIGN.md](docs/CLAUDE_LIVE_SESSION_DESIGN.md) (one live `claude` process across chat turns, measured stream-json protocol), [ATLAS_STATE_HOME_DESIGN.md](docs/ATLAS_STATE_HOME_DESIGN.md) (`~/.atlas/` runtime state home), [ISOLATED_WORKSPACE_DESIGN.md](docs/ISOLATED_WORKSPACE_DESIGN.md) (isolated working copies), [ARCHITECTURE_DEEPENING_PHASE2_DESIGN.md](docs/ARCHITECTURE_DEEPENING_PHASE2_DESIGN.md) (`CLIRunner`, `PlanHost`, `ScriptedUI` deepening), [AGY_READONLY_SUPERVISORS_DESIGN.md](docs/AGY_READONLY_SUPERVISORS_DESIGN.md) (read-only `agy` supervisors & hardened sensitive-path scanner), [RESUMED_TOKEN_LEDGER_DESIGN.md](docs/RESUMED_TOKEN_LEDGER_DESIGN.md) (per-turn token deltas on resumed Claude/`agy` turns), [WORKTREE_RESUME_DESIGN.md](docs/WORKTREE_RESUME_DESIGN.md) (resuming preserved worktrees across restarts & `/clear`), [SHADOW_REPO_CHECKPOINTS_DESIGN.md](docs/SHADOW_REPO_CHECKPOINTS_DESIGN.md) (shadow-repo checkpoints with read-only git `alternates`), [FOLDER_TRUST_DESIGN.md](docs/FOLDER_TRUST_DESIGN.md) (trusted folders), [PLAN_GROUNDING_DESIGN.md](docs/PLAN_GROUNDING_DESIGN.md), [PLAN_REVIEW_UPGRADE_DESIGN.md](docs/PLAN_REVIEW_UPGRADE_DESIGN.md) and [PLAN_SANDBOX_DESIGN.md](docs/PLAN_SANDBOX_DESIGN.md) (`/plan`), [SUPERVISE_SESSION_DESIGN.md](docs/SUPERVISE_SESSION_DESIGN.md) (`/supervise`, live approvals, web access, `/add-dir`), [SESSION_COMMAND_APPROVALS.md](docs/SESSION_COMMAND_APPROVALS.md), [HARNESS_FULL_POWER_PLAN.md](docs/HARNESS_FULL_POWER_PLAN.md) (the next harness work; §6 is the 2026-12-05 research update), [HARNESS_QUICK_WINS_DESIGN.md](docs/HARNESS_QUICK_WINS_DESIGN.md), [SKILL_GENERATOR_PLAN.md](docs/SKILL_GENERATOR_PLAN.md) and the decision records in `docs/decisions/`. Older documents (harness plan, workflow UI, superpowers alignment, harness upgrade build plan) describe the removed pipeline and are kept as history.
