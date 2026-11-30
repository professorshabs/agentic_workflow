# Working on Atlas — instructions for coding agents

> **Scope.** This file is for agents working on the Atlas framework itself (this repository).
> If your working directory is inside `app/` (a product Atlas is building), or you were started
> by Atlas as a pipeline role (parser, researcher, judge, e2e, builder, fixer, supervisor),
> **ignore this file** and follow only the instructions in your prompt.

Atlas turns a Markdown spec into a verified app under `app/<spec-name>/`. Read
[ARCHITECTURE.md](ARCHITECTURE.md) first. The current engineering plan is
[docs/SUPERPOWERS_ALIGNMENT_PLAN.md](docs/SUPERPOWERS_ALIGNMENT_PLAN.md).

## Standing rules from the owner

1. **Never delete or change anything outside this repository folder.** Do throwaway
   experiments in your own scratch space, not in someone else's folders.
2. **Harness first, OpenRouter only as fallback.** Every harness stage in
   `config/harness.yaml` keeps `fallback: router`
   (`test_every_harness_stage_falls_back_to_openrouter` enforces it).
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
ruff check .                                  # ruff --no-cache check . in a sandbox
mypy src/ --ignore-missing-imports            # add --no-incremental --cache-dir=/dev/null
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider
```

All must pass. CI (`.github/workflows/ci.yml`) also runs `pip-audit` and a coverage floor.
Install the hooks once per clone: `pre-commit install --hook-type pre-commit --hook-type pre-push`.

## Things that need extra care

- **Prompts and role configs are behavior code.** Changes to `src/atlas/prompts/*.md`,
  `config/*.yaml` roles, or skills need before/after evidence on fixture specs (status, fix
  rounds, offloads, tokens, cost), not just unit tests.
- **Products are standalone.** Code under `app/<spec-name>/` never imports `atlas`, never
  reaches outside its folder, and carries its own tests, README and dependency file.
- **Real CLI contract tests are opt-in** and never use the owner's login:
  `ATLAS_CLAUDE_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_claude`
  (mock Anthropic API, throwaway HOME). `ATLAS_AGY_CONTRACT=1 … -k real_agy` uses the real
  `agy` login and a few tokens.
- Commit messages follow the existing style: `feat: …`, `fix: …`, `refactor: …`, `docs: …`.
