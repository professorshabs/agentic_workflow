# Working on Atlas — instructions for coding agents

> **Scope.** This file is for agents working on Atlas itself (this repository). If Atlas
> started you as a supervisor, consolidator, hand-off target or skill-generator role, or you
> are working in another folder through Atlas, **ignore this file** and follow only the
> instructions in your prompt.

Atlas is a terminal coding agent: it works in any folder through the model harnesses (local
Gemma 4, Claude Code, `agy`, OpenRouter on request), with supervisors that run when the user
asks (`/supervise`, each in its own copy; the `/plan` review; `/review`, one cheap Haiku
reviewer), and a plan -> review -> build flow for new projects. With Gemma nothing goes to a
cloud model on its own (`chat.gemma_reviews: on_request`) except the lookups the user approves
once per session (`web_search`, `ask_cloud`). Claude Code and `agy` chat models work in the
user's folder once it is trusted (`/trust`) and in a per-turn copy otherwise; Claude Code in
the folder keeps one live `claude` process across turns. `/plan` builds in a sandbox and
applies the result only after the plan's check passes. Read [ARCHITECTURE.md](ARCHITECTURE.md)
first.
The spec-to-app pipeline was removed on 2026-12-03; older plans in `docs/` are history.

## Standing rules from the owner

1. **Never delete or change anything outside this repository folder.** Do throwaway
   experiments in your own scratch space, not in someone else's folders.
2. **Harness first, OpenRouter only as fallback.** Every harness stage in
   `config/harness.yaml` keeps `fallback: router`
   (`test_every_harness_stage_falls_back_to_openrouter` enforces it); in chat, OpenRouter is
   used only when the user picks it or says yes (`chat.openrouter_fallback`).
3. **Say up front when a test can't use the owner's harnesses** (`agy`, `lms`, `ollama`,
   LM Studio, the owner's `claude` login) and ask before substituting an OpenRouter-only or
   mocked run.
4. **Keep personal data and keys out of git:** `.env`, `answers.json`, `runs/`, `app/`.
5. **Do not install the upstream superpowers plugin** into Claude Code or `agy`. Atlas ships
   its own skills; its headless role calls must stay free of ambient plugins
   (`claude --safe-mode`, see `src/atlas/harnesses/claude_code.py`).
6. Several agents work in this folder. Re-read a file before editing it, and don't revert
   changes you didn't make.

## How work is done here

1. **Design before build.** Anything bigger than a small fix gets a short design note in
   `docs/` (why, goals, non-goals, approaches, decision) that the owner approves first.
2. **Plan in small tasks** with exact files, the test for each, and the command that proves it.
3. **Test first.** Write the failing test, run it and watch it fail for the right reason, then
   write the code. Never weaken, skip or delete a test to get green.
4. **Evidence before claims.** Don't say "done", "fixed" or "passes" without having run the
   command in this session and read its output. An agent's report is checked against the diff.
5. **Debug from the root cause.** Reproduce, read the full error, find the cause, fix it once.
   After three failed fixes, stop and question the design with the owner.
6. **Review before merge.** A fresh reviewer reads the diff; findings are graded
   Critical / Important / Minor, and only Critical/Important block.
7. **Finish cleanly.** Short-lived `feat/…` or `fix/…` branch → PR into `main` → CI green.
   Never force-push, never discard work without the owner's typed confirmation.

## Definition of done

Run from the repo root (in a sandbox, keep caches off):

```bash
ruff check .                                  # ruff check --no-cache . in a sandbox
mypy src/ --ignore-missing-imports            # add --no-incremental --cache-dir=/dev/null
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider
```

All must pass. CI (`.github/workflows/ci.yml`) also runs `pip-audit` and a coverage floor.
Install the hooks once per clone: `pre-commit install --hook-type pre-commit --hook-type pre-push`.

## Things that need extra care

- **Prompts and role configs are behavior code.** Changes to `src/atlas/prompts/*.md`, the
  chat/plan/supervisor prompts in `src/atlas/tui/`, `config/*.yaml`, or skills need
  before/after evidence on real tasks (answers, escalations, hand-offs, tokens, cost), not
  just unit tests.
- **Tests never call the real harnesses.** Stub `consult_supervisors_parallel` (for `/plan`:
  `review_plan_parallel` and `verify_plan_revision`), the chat drivers, `run_scratch_handoff`,
  `ClaudeCodeAdapter.run_structured` (`/review`, Gemma's lookups) and
  `discover_available_harness_models` (it runs `agy models`); `tests/conftest.py` refuses to
  start a live `claude` process (`_spawn_live_process`). See
  `tests/test_plan_review_build.py` and `tests/test_plan_review_upgrade.py`.
- **Tests never touch the owner's own files.** `tests/conftest.py` strips credential
  variables, stubs `atlas.cli._checkout_dotenv_path` (the checkout's real `.env` is never
  loaded) and points `ATLAS_TRUST_FILE` at a temp file (the real
  `~/.atlas/trusted-folders.json` is never read or changed). New user-level state gets an
  environment override and an autouse fixture in the same way.
- **Real CLI and live tests are opt-in:**
  - `ATLAS_CLAUDE_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_claude`: the
    installed `claude` against a mock Anthropic API in a throwaway HOME (never the owner's login).
  - `ATLAS_AGY_CONTRACT=1 … -k real_agy` (model: `ATLAS_AGY_CONTRACT_MODEL`, default
    `gemini-4-neon-medium`), `ATLAS_ACP_CONTRACT=1 pytest tests/test_acp_adapter.py` and
    `ATLAS_LIVE_HARNESS_TESTS=1 pytest tests/test_skill_gen_m2.py`: the owner's real `agy` /
    `claude` login and a few tokens: ask the owner before running them.
  - `ATLAS_SEATBELT_CONTRACT=1`: the macOS Seatbelt sandbox, no tokens.
- Commit messages follow the existing style: `feat: …`, `fix: …`, `refactor: …`, `docs: …`.
