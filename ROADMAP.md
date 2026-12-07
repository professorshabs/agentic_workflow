# Atlas Roadmap

## Current: a harness-driven coding agent

Atlas runs in any folder and edits it with the model you choose: local Gemma 4, any Claude Code model, any `agy` model, or OpenRouter on request.

It includes:

- **The chat session** (`atlas`):
  - permission modes;
  - diff-approved edits;
  - session approvals for commands (per program, or all commands; high-risk ones still ask);
  - session resume;
  - interrupts (`Esc` / `Ctrl+C`).
- **Acting, not handing work back**: Gemma and OpenRouter models are sent back once if they stop to ask you to run something, or claim a change no tool made.
- **Escalation** from the local model: read-only supervisors (any mix of Claude Code and `agy` models, merged by Neon Medium), then a hand-off in a scratch copy, then OpenRouter only with your yes.
- **`/supervise`**: the supervisors review your last question and answer in parallel and write a better answer (merged by Sonnet by default), which becomes the latest reply. It takes a focus (`/supervise opus "check the edge cases"`); with no answer yet, the chat model answers first. `--whole-session` reviews every answer until `/supervise off`. Each supervisor works in its own copy: it may edit, run approved commands and read approved web pages, and its changes are offered as a diff.
- **Access for every model**: Claude Code chat models run commands and read the web with live approvals (`--permission-prompt-tool`); `agy` gets the session approvals as settings (`/permissions allow …`); Gemma reads web pages with `web_fetch`; `/add-dir` adds folders every model can reach.
- **The plan flow**: requirements → `PLAN.md` → supervisor review → one revision → build with a picked model. An empty folder offers it on the first message.
- **Local model start-up** (LM Studio first, then Ollama) that asks before unloading anything it didn't load.
- **Knowledge search** (Qdrant, the Obsidian brain), searched before every chat answer (`knowledge.auto_context: always`), chat skills, and the document-to-skill generator (`atlas generate-skill`).
- **`atlas verify`** for Python and Node projects, with no model calls.
- **Token and cost tracking** per session in `usage/ledger.jsonl`, with API-equivalent estimates for subscription calls.
- **The inner engine** (`src/atlas/engine/`): edits, policy and sandbox, secret masking, stuck detection, condensing, goal critics.

## Next

- [ ] Use it on real repositories and empty-folder builds, and tune the escalation thresholds and the plan prompts from what happens (supervisor review quality, how often the build needs a hand-off).
- [ ] Stream replies from Claude Code and `agy` chat models (they arrive whole today).
- [ ] Add verification for more stacks when real projects need it (Go, TypeScript, dbt).
- [ ] Decide whether `atlas` gets a `lungisi` command name.
- [ ] Make `agy` supervisors truly read-only: `agy` says `--mode plan` has no effect while `--disable-slash-commands` is set (Atlas passes both). Google documents that plan mode adds a `/plan` prefix to prompts, which that flag probably cancels; enforce read-only with permission deny rules instead ([plan §6.3](docs/HARNESS_FULL_POWER_PLAN.md)). Needs a live `agy` test.
- [ ] Check the token ledger for resumed Claude Code turns. Anthropic documents that `claude -p --resume` reports the conversation's running total, so adding each turn's `modelUsage` may count earlier turns again. Run three resumed turns and compare the envelopes; store per-turn differences if the totals are cumulative ([plan §6.2](docs/HARNESS_FULL_POWER_PLAN.md)).
- [ ] Measure search-first on real questions: relevance of the excerpts, and the extra second per question for the Qdrant embedding.
- [ ] Check Phase 2 access live on the Mac: a Claude chat turn and a full-access `/supervise` with the approval cards, agy `--settings` rules and skipped-action reports, Gemma's `web_fetch` on real tasks. The list is in [docs/SUPERVISE_SESSION_DESIGN.md](docs/SUPERVISE_SESSION_DESIGN.md#not-checked-on-the-mac-yet).
- [ ] Harness quick wins 18 and 16: no orphaned `claude` / `agy` processes after Esc or a crash, and a fresh session when `--resume` finds none. Design note [docs/HARNESS_QUICK_WINS_DESIGN.md](docs/HARNESS_QUICK_WINS_DESIGN.md) awaits approval.
- [ ] Give each harness its full power (Atlas MCP server, Claude live session, `agy acp` driver, worktrees and checkpoints, usage limits): [docs/HARNESS_FULL_POWER_PLAN.md](docs/HARNESS_FULL_POWER_PLAN.md). Its §6 (research, 2026-12-05) keeps the plan with five amendments and sets the order: measure, ten quick fixes, then checkpoints, an in-process MCP server, the Claude live session, the `agy acp` driver and snapshot worktrees. Each step needs its own design note.
- [ ] Publish the skills. Today `skills.sources` reads `~/Documents/skills` on this Mac, and several skills there are links into `~/Documents/brain/_backend/skills` and `~/.gemini/config/plugins`, so another computer has none of them. Move them to a GitHub repository that installs with one command, as a Claude Code / `agy` plugin or an npm package, pin a version, and point `skills.sources` at the installed folder. Needs a design note first (where the plugin installs, how Atlas finds it, how updates work).

## Later

A hosted version would only make sense after the terminal agent has been used enough to know its typical cost, its escalation rate, and how often plans survive review unchanged.
