# Atlas Roadmap

## Current: a harness-driven coding agent

Atlas runs in any folder and edits it with the model you choose: local Gemma 4, any Claude Code model, any `agy` model, or OpenRouter on request.

It includes:

- **The chat session** (`atlas`):
  - permission modes;
  - diff-approved edits;
  - session approvals for commands (per program, or all commands; high-risk ones still ask);
  - session resume;
  - interrupts (`Esc` / `Ctrl+C`);
  - replies, tool calls and subagents streamed live from every chat model;
  - a shadow-repo checkpoint before every turn under `~/.atlas/sessions/<id>/shadow-git` (`/rewind <n> --files` restores the files without writing to your `.git/`) and resumable session worktrees (`atlas --worktree`, `/worktree apply`, reattached by `atlas -c` / `--resume`);
  - effort levels (`/effort`, `medium` by default; Claude Code `--effort`, the agy model variant), shown next to the model, and the time each turn took;
  - turn limits that follow activity: 15 minutes without output or 2 hours in all, and a stopped or failed turn keeps its work.
- **Trusted folders** (`/trust`): Claude Code and `agy` work in your folder directly, with the session's permissions (in `ask`, Claude shows each edit as an approval card); an untrusted folder gets a per-turn copy that is deleted afterwards. The folder is shown first in the bar under the prompt.
- **Acting, not handing work back**: Gemma and OpenRouter models are sent back once if they stop to ask you to run something, or claim a change no tool made.
- **Escalation** from the local model: read-only supervisors (any mix of Claude Code and `agy` models, merged by Neon Medium), then a hand-off in a scratch copy, then OpenRouter only with your yes.
- **`/supervise`**: the supervisors review your last question and answer in parallel and write a better answer (merged by Sonnet by default), which becomes the latest reply. It takes a focus (`/supervise opus "check the edge cases"`); with no answer yet, the chat model answers first. `--whole-session` reviews every answer until `/supervise off`. Each supervisor works in its own copy: it may edit, run approved commands and read approved web pages, and its changes are offered as a diff.
- **Access for every model**: Claude Code chat models run commands and read the web with live approvals (`--permission-prompt-tool`); `agy` gets the session approvals as settings (`/permissions allow …`); Gemma reads web pages with `web_fetch`; `/add-dir` adds folders every model can reach.
- **The plan flow**: requirements, grounded in the EE playbooks and the chat skills that fit → `PLAN.md` (with a Requirements table, Practices and a Check command) in the folder Atlas started in → supervisor review with the role and platform lenses that fit → a revision → a coverage check (up to two targeted revisions while something critical or high is open; what stays open goes under `## Review status` in the plan) → `b` build / `r` revise / `c` not now → build with a picked model, by default in a sandbox that is applied to your folder only after the plan's check passes (`/sandbox` for a build that didn't pass). An empty folder offers it on the first message.
- **Local model start-up** (LM Studio first, then Ollama) that asks before unloading anything it didn't load.
- **Knowledge search** (Qdrant, the Obsidian brain), searched before every chat answer (`knowledge.auto_context: always`), chat skills, and the document-to-skill generator (`atlas generate-skill`).
- **`atlas verify`** for Python and Node projects, with no model calls.
- **Token and cost tracking** per session in `usage/ledger.jsonl`, with API-equivalent estimates for subscription calls.
- **The inner engine** (`src/atlas/engine/`): edits, policy and sandbox, secret masking, stuck detection, condensing, goal critics.

## Next

- [ ] Use it on real repositories and empty-folder builds, and tune the escalation thresholds and the plan prompts from what happens (supervisor review quality, how often the build needs a hand-off).
- [ ] Add verification for more stacks when real projects need it (Go, TypeScript, dbt).
- [x] Make `agy` supervisors truly read-only: dropped the conflicting `--mode plan` flag when `--disable-slash-commands` is set, switched `agy_readonly_settings` (`engine/policy.py`, [design](docs/AGY_READONLY_SUPERVISORS_DESIGN.md)) to `toolPermission: request-review` + `permissions.allow: ["read_file(<workspace>)"]` + `permissions.deny` (`command(*)`, `write_file(*)`, URLs, `mcp(*)`, and concrete sensitive `read_file(<path>)` rules via BFS), added one-shot `denied_actions` continuation recovery, and verified live on `agy 1.5.15` (`ATLAS_LIVE_HARNESS_TESTS=1 pytest tests/test_phase1_harness_fixes.py -k test_live_agy_readonly_supervisor`: reads normal files, blocks writes and `.env` reads, zero `--mode plan` warning).
- [x] Check the token ledger for resumed Claude Code turns (and `agy`): measured live on 2026-12-15 (`claude 2.1.332` `--resume` and `agy 1.5.15` `--conversation`, both `json` and `stream-json`): both report cumulative running totals. Persisted per-session baselines (`SessionMetadata.harness_usage_totals`, `delta_harness_turn_usage`, [design](docs/RESUMED_TOKEN_LEDGER_DESIGN.md)) so resumed turns record exact per-turn deltas across turns and `atlas -c` restarts, and fixed `agy` denied-action continuation merging (`_merge_agy_continuation_usage`).
- [ ] Measure search-first on real questions: relevance of the excerpts, and the extra second per question for the Qdrant embedding.
- [ ] Check Phase 2 access live on the Mac: a Claude chat turn and a full-access `/supervise` with the approval cards, agy `--settings` rules and skipped-action reports, Gemma's `web_fetch` on real tasks. The list is in [docs/SUPERVISE_SESSION_DESIGN.md](docs/SUPERVISE_SESSION_DESIGN.md#not-checked-on-the-mac-yet).
- [ ] Check the Dec 7–8 work live on the Mac with the real `claude` and `agy`: the Read deny rules and edit approval cards in a trusted folder, agy in a trusted folder in `auto-edit`, a sandbox `/plan` build with a real model and a real `## Check`, `--effort` and the agy variants, the turn limits on a long build, and an `acp:agy` chat turn (it now runs with network access inside the sandbox and keeps agy's own model; HTTP MCP may also need `agy acp --process-per-session`). The manual steps are in [docs/TESTING_AND_DEPLOYING.md](docs/TESTING_AND_DEPLOYING.md).
- [ ] Rerun `/plan` on the data_dev fraud/chargeback spec on the Mac with the review upgrade (phases 1 and 2, built 2026-12-11/12, committed 2026-12-14 in `4741a72`; the code-review fixes of 2026-12-14 change the check lint and lens selection too) and record the before/after in [docs/PLAN_REVIEW_UPGRADE_DESIGN.md](docs/PLAN_REVIEW_UPGRADE_DESIGN.md): whether the coverage check settles, what `## Review status` lists, and whether `## Check` runs every requirement test. Prompts are behaviour code, so this run is their evidence.
- [ ] Decide whether the core review lenses (analyst, system architect, test engineer) review every `/plan`. Today they join only when the requirements run to 150 words or more, or when the request's words trigger them.
- [ ] Verify Neon Medium's `run_structured` fix on a live `/plan` review: root cause found on 2026-12-15 (`_READ_ONLY_SETTINGS` set `toolPermission: strict`, causing headless `agy 1.5.15` to auto-deny `ReadFile` and exit 0 with `response: ""`; fixed by switching to `toolPermission: request-review` + `permissions.allow: ["read_file(<workspace>)"]` under `Deny > Allow` plus one-shot `denied_actions` continuation recovery in `AntigravityCLIAdapter.run_structured`).
- [ ] Tune `chat.plan_skill_min_score` (0.6) on real `/plan` requests with Gemini embeddings: which skills it picks and which it misses.
- [x] Deepen the working-copy module (`src/atlas/isolated_workspace.py`, top candidate of the 2026-12-14 architecture review, [design](docs/ISOLATED_WORKSPACE_DESIGN.md)): unified all four flows (`HarnessChatDriver`, hand-off, full-access `/supervise`, `/plan` sandbox) onto one 3-way per-file conflict rule with fail-closed TOCTOU verification inside `apply()` (`ApplyResult`), and stopped symlinking `.venv` / `node_modules` into copies.
- [x] Decide where checkpoints live: moved all per-turn checkpoints (`WorkspaceCheckpointStore`) into per-session bare shadow repositories under `~/.atlas/sessions/<id>/shadow-git` (`0o700`, read-only git `alternates` to reuse repo blobs without writing to `.git/`, independent root commits, fail-closed restore check if objects were pruned, startup `prune_old_shadow_repos(keep_last=20)`, and legacy fallback; [design](docs/SHADOW_REPO_CHECKPOINTS_DESIGN.md)).
- [x] Resume a worktree session after a restart (`atlas -c` / `--resume` — including `-p` headless runs — validates and reattaches preserved `<session>/worktree` directories via `load_session_worktree`, persisting `worktree_active` / `worktree_base_commit` / `worktree_owner_session_id` across restarts, `/clear`, and `/worktree apply` base advances; [design](docs/WORKTREE_RESUME_DESIGN.md)).
- [ ] Decide whether `usage/ledger.jsonl` and the folder's `.atlas/` (artifacts, plan approvals) move under `~/.atlas`, so a working folder keeps only what you asked for.
- [ ] The rest of the full-power plan: the Claude live session (one `claude -p --input-format stream-json` process per session), a long-lived `agy acp` chat driver, the Phase 0 measurements and usage limits: [docs/HARNESS_FULL_POWER_PLAN.md](docs/HARNESS_FULL_POWER_PLAN.md) §11. Streaming, checkpoints, worktrees, the localhost MCP server, process groups and the `--resume` fallback are done. Each remaining step needs its own design note.
- [ ] Publish the skills. Today `skills.sources` reads `~/Documents/skills` on this Mac, and several skills there are links into `~/Documents/brain/_backend/skills` and `~/.gemini/config/plugins`, so another computer has none of them. Move them to a GitHub repository that installs with one command, as a Claude Code / `agy` plugin or an npm package, pin a version, and point `skills.sources` at the installed folder. Needs a design note first (where the plugin installs, how Atlas finds it, how updates work).

## Later

A hosted version would only make sense after the terminal agent has been used enough to know its typical cost, its escalation rate, and how often plans survive review unchanged.
