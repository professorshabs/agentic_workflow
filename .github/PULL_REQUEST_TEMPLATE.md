<!--
Fill in every section. Delete the section that doesn't apply (Atlas change vs product build).
Atlas itself is built by people and agents (Claude Code, Gemini/Antigravity); say which.
-->

## Summary (written by a human, under 200 words)
<!-- Why this change exists and what you checked before approving it. -->

## Who or what wrote this
| Field | Value |
| --- | --- |
| Agent / model (or "by hand") | |
| Harness + version | |
| Plugins or skills in use | |
| Human who reviewed the full diff | |

## Atlas change
- Problem it solves (what broke, which run, which command):
- What changed (1–3 sentences):
- Plan / design doc it implements (if any):

### Evidence (paste the commands and their results)
- [ ] `ruff check .`
- [ ] `mypy src/ --ignore-missing-imports`
- [ ] `pytest` — N passed, N skipped
- [ ] New or changed behavior has a test that failed before the change

### Evals (required when `src/atlas/prompts/*.md`, role configs or skills change)
<!-- Fixture specs and runs before/after: status, fix rounds, offloads, tokens, cost.
     "It works" is not an eval. -->

## Product build (spec-to-app PRs)
- Spec file: `specs/...`
- [ ] Generated app tests and checks pass (`runs/<run-id>/verification.json`)
- [ ] Tests cover the spec's acceptance criteria and important edge cases
- [ ] I reviewed the generated code and run instructions
- Token usage & cost: see the run report table
