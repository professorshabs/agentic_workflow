# Atlas (`Lungisi`) × Superpowers: Build, Test, Deploy & Core Skills Plan

> **History (2026-12-03).** Most of this plan targeted the spec-to-app pipeline (E2E red check, fix loop, graded reviews, deploy-check, run ledger), which was removed. The working rules it introduced live on in [AGENTS.md](../AGENTS.md). Kept as a record.

> **Status:** All decisions locked · Phases 0–1 implemented & verified on branch `fix/phase-0-1-review-and-ci` (see Implementation status) · 2026-11-30.
> **Compared:** [`obra/superpowers`](https://github.com/obra/superpowers) v7.0.2 (`22f0b46`, 2026-11-03) against Atlas `main` at `2c4a6a5` + `c69996a` (ADR 0002, `knowledge.py`, TUI changes, Lungisi logo, Phase 0–1 gates).
> **Related:** [Architecture](../ARCHITECTURE.md) · [Harness Plan](HARNESS_PLAN.md) · [Interactive CLI Plan](INTERACTIVE_CLI_PLAN.md) · [Testing & Deploying](TESTING_AND_DEPLOYING.md)
> **Section numbers** (§) are used for cross-references; P1–P16 are the superpowers practices listed in §2.

## Implementation status (updated 2026-11-30)

| Phase | Status | Notes |
| :--- | :--- | :--- |
| 0 — Hygiene & harness isolation | **Done** (two repo/GitHub settings need owner action) | `AGENTS.md`/`CLAUDE.md`/`GEMINI.md`, `.pre-commit-config.yaml` (pre-commit + pre-push hooks installed), `ci.yml` (`push: [main]`, coverage floor 84%), PR template moved into place; `answers.json` untracked (`git rm --cached`) and `.gitignore`d while kept locally for `--answers answers.json`. Claude Code role calls run with `--safe-mode`, and live `ATLAS_AGY_CONTRACT=1 pytest -k real_agy` **passed** (`agy` ignores parent `AGENTS.md`/`GEMINI.md`). **Still needs owner action:** confirm whether `professorshabs/agentic_workflow` is public and scrub `answers.json` from pushed git history if so; optional one-off `ruff format .` commit. |
| 1 — Pipeline, testing & deploy gates | **Done** | E2E red check, `test-hygiene`, Global Constraints/Review Focus, product git history + revert, failure fingerprints + escalation + breaker, graded/scoped supervisor reviews, run ledger, `atlas deploy-check` (final-stage multi-stage Dockerfile checks + streaming/fail-closed secret scan + `--build` smoke test). Removed `spec-to-app.yml`, `cd.yml`, and `verify-app` from this repo so `.github/workflows/ci.yml` tests Lungisi (Atlas) itself; generated products deploy from their own repos. |
| 2 — Core skills & dynamic chat routing | **On hold (owner, 2026-11-30)** | Paused while the harness upgrade ([HARNESS_UPGRADE_BUILD_PLAN.md](HARNESS_UPGRADE_BUILD_PLAN.md)) lands. The skill-related parts of that plan (C4 skill/plugin discovery, `PathTrigger`) wait with it. |
| 3 — Approval gate, task builds, `--worktree` | **Not started** | |
| 4 — Evals, local finish, releases | **Not started** | |

### Still to do (as of 2026-11-30)

1. **Owner actions from Phases 0–1:**
   - Confirm whether `professorshabs/agentic_workflow` is public. If it is, scrub `answers.json` from the pushed history.
   - Optionally make a one-off `ruff format .` commit, then add `ruff format --check` to CI.
2. **Phase 2 (on hold):**
   - `src/atlas/core_skills/` (the 10+1 pack plus its MIT licence) and structural tests.
   - `SkillContextRouter`: `include_core`, `max_active_skills: 2`, `max_skill_tokens: 2000`.
   - `read_skill` tool, `/skills add|remove|pin|unpin|auto|clear`, `<ACTIVE_SKILLS>` injection, `/compact` re-injection, pipeline role wiring.
   - Defanging of untrusted `.agents/skills`.
   - Chat evals under `evals/chat/`.
3. **Phase 3:**
   - Design and approval gate: `atlas approve`, `pipeline.require_approval`, `runs/<id>/DESIGN.md`, `Why`/`Anti-goals` spec fields, optional `plan_check`.
   - Task builds: a `planner` role writing `TASKS.md` and `tasks.json`; complexity routing; opt-in `builder.mode: tasks` with RED/GREEN commits verified by Atlas.
   - BASE/HEAD regression proof for review findings, in a temporary worktree.
   - `--worktree` isolation for existing repos.
4. **Phase 4:**
   - `evals/specs/`, `atlas eval`, `atlas eval compare`.
   - `/finish`, `atlas finish`, `atlas export`.
   - `RELEASE-NOTES.md`, the `0.3.0` bump, pinned Action SHAs.
5. **Deferred from Phase 0–1:**
   - Raise the coverage floor from 84% toward 90%.
   - Add an `agy` isolation flag if `agy` ever starts reading parent `AGENTS.md`/`GEMINI.md`. The live contract test currently says it does not.

Deviations from the text below, with reasons:

- **Coverage floor is 84%, not 90%:** line coverage is 84–85% today, so 90% would turn CI red.
- **`ruff format` is not enforced yet:** the hook is manual and CI has no format check. Formatting 56 files now would mix with uncommitted work.
- **A patch without evidence is accepted and flagged, not repaired:** a repair call re-sends the whole file snapshot.
- **What "stuck" means:** the same failure in two rounds in a row. A stuck code failure gets one last round on the escalation fixer.
- **"Decisions made for you" lists only judge picks below high confidence.**
- **The E2E red check and test hygiene run when the config asks for them:** both shipped configs turn them on.

---

## 0. Summary

Superpowers is a development method for coding agents, shipped as 15 skills. You agree the design before anything is built. Plans are cut into small tasks, and each task goes red-then-green under test. Reviews are graded by severity. Nobody says "done" without fresh evidence, and the human decides how the work is merged. The superpowers repo holds itself to the same rules: a skill change needs before/after evals, release notes report measured results, and one script keeps every version field in sync.

Atlas already does some of this better than a chat agent can, because a pipeline can enforce rules in code rather than relying on an agent's discipline. A different model writes the black-box E2E tests before the build, and they are hash-protected. Verification runs real commands and records their exit codes. The fix loop has a round cap, and two read-only reviewers audit the result. The gaps are in seven places:

1. **Finish the approval gate.** `runner.record_approval()` already ties an approval to the plan's SHA-256, but no CLI command calls it, and `atlas build` never checks it. Add `atlas approve` and make local builds wait for it (§3.2).
2. **Build task by task, not all at once (opt-in first).** A planner step should cut the plan into small tasks (files, interfaces, test, expected output) while keeping `whole` (`build_mode: workspace`) as the default until evals prove otherwise. In a task loop, *Atlas* runs each test: it must fail before the code is written and pass after. This is also the best route to a useful Gemma 12B. It gets a 2–4K-token task brief instead of a ~21K-char `BUILD_BRIEF.md`. None of the 15 runs under `runs/` was built by the local model; since the local builder was added, every run that produced an app was offloaded to Sonnet or Hydrogen/Neon (§3.3–3.4).
3. **Give each product its own git history (and `--worktree` for existing repos).** Run `git init` in `app/<spec>/` and commit after each task and each fix round, and support safe `--worktree` isolation when targeting an existing git repo. Reviewers then get diffs, a fix round that makes things worse can be reverted, and "the agent changed X" can be checked against `git diff` (§3.5).
4. **Stop the fix loop and reviews from wasting rounds.** Fingerprint each failure: the same failure twice means stop and escalate. Require structured 4-phase root-cause diagnoses and go one model tier up in the last round. Give supervisor findings a severity, scope round `>= 2` re-reviews to prior open findings + fix diff only, and require each accepted finding to have a regression test that fails on the old commit and passes on the new one (§3.6–3.7).
5. **Check product containers locally & remove unused repo CD workflows (Atlas-specific safeguard).** Removed the unused `spec-to-app.yml` and `cd.yml` template workflows so `.github/workflows/ci.yml` only tests Lungisi (Atlas) itself. For generated products, `atlas deploy-check` enforces container hardening (`.dockerignore`, non-root final stage, `HEALTHCHECK`, streaming/fail-closed secret scan, mandatory `docker run` smoke test) locally before shipping from a product's own repo (§3.9).
6. **Treat prompts the way superpowers treats skills.** `src/atlas/prompts/*.md` and the role configs shape behavior. Changes to them should come with before/after evals on fixture specs, built on the ledger Atlas already writes (§3.11).
7. **Ship a core skill pack loaded dynamically per chat context:** ten everyday skills plus one for maintaining them, adapted from superpowers and trimmed to fit Gemma's context. They ship inside the `atlas` package (`src/atlas/core_skills/`), stay lean at 0 pinned skills + a `~250`-token index by default, add/subtract dynamically per turn (`max_active_skills: 2`, `<= 2000` tokens), and wire to chat and pipeline roles (§5).

**Two things found during the inspection need attention whatever you decide above:**

- **`answers.json` was pushed:** it holds your phone number and email. It was committed in `80a60aa` and pushed to `origin/main` (`professorshabs/agentic_workflow`), and `.gitignore` doesn't cover it.
- **Do NOT install the upstream superpowers plugin into Claude Code or `agy` yet.** Atlas's headless `claude` (and `agy`) calls don't currently exclude user plugins and hooks. Those calls are the judge, E2E, fixer, builder offload and supervisor. Superpowers' start-up hook runs on session start and tells the model nothing may be built before a design is approved, so the Sonnet builder offload would probably stop and wait instead of building. Isolate those headless calls first (§3.12); this resolves the conflict noted between the two earlier drafts.

---

## 1. Where superpowers applies to Atlas

Superpowers assumes one agent chatting with one human. Atlas plays three roles, so each practice lands in one of three places:

| Where | What it is | How superpowers applies |
| :--- | :--- | :--- |
| **A. The `atlas build` pipeline** | Atlas drives agents headlessly: parse → research → clarify → judge → E2E → build → verify → fix → review → report | The runner enforces the method in code: approval gates, red/green checks, test-hygiene, severity-graded scoped reviews, ledgers. A headless role call can't decide to use a skill, so the pipeline has to. |
| **B. Atlas chat** (`atlas`, the TUI) | You talk to Gemma 4 12B (or Sonnet / Opus / Neon / OpenRouter) with dual supervisors and hand-off targets | Lean core skills shipped inside Atlas, dynamically added/subtracted per turn (`SkillContextRouter`) within Gemma's memory/context budget, with `/skills` controls and `read_skill`. |
| **C. The Atlas repository** | Built by you, Claude Code and Gemini (Antigravity) agents | The repo's own workflow: `AGENTS.md`/`CLAUDE.md`/`GEMINI.md`, short-lived branches, TDD, evidence, review, release notes. |

### What to Keep, Adopt, and Skip/Adapt for a 24 GB M5 Mac

| Decision | Items | Why |
| :--- | :--- | :--- |
| **Keep from Atlas** | `verify_app` subprocess checks, hash-protected pre-seeded E2E tests, `credential_free_env()`, `<= 14B` local memory guard, LM Studio → Ollama exclusive bootstrap, Qdrant/Obsidian untrusted knowledge search (`wrap_untrusted_knowledge`), API-equivalent token ledger. | Deterministic enforcement in Python catches failures prompt instructions miss, and protects the 24 GB Mac from OOM swaps. |
| **Adopt from Superpowers** | Approval gate (`DESIGN.md` + `atlas approve`), `Review Focus` & `Global Constraints`, task-by-task TDD (opt-in) & pre-build E2E RED baseline, general `test-hygiene` anti-skip/tautology gate, product git history + revert on regression, failure fingerprints + 4-phase root cause, severity-graded + round-2 scoped supervisor re-reviews + BASE/HEAD regression tests, `ledger.md` rulings, hardened gated deploys + `/finish`, dynamic core skill pack, repo workflow + evals. | Closes real failures seen in runs (like `20261126T095231Z` burning all 3 fix rounds, shallow tests, unreviewed `:latest` pushes, and 12B whole-app stalls). |
| **Skip / Adapt** | **Skip** parallel local 12B subagent fan-out (Gemma 4 12B shares one local inference slot). **Adapt** superpowers' multi-thousand-token skills (`3–20 KB`) into concise `<= 6 KB` (`<= 1,000` tokens) skills routed dynamically (`max_active_skills: 2`, `<= 2,000` tokens total). | Parallel local fan-out serializes on one GPU and overflows local KV cache; dynamic loading preserves local speed while giving frontier rigor. |

---

## 2. The superpowers practices that matter for building, testing and deploying

| # | Practice | Where in superpowers | The rule, paraphrased |
| :--- | :--- | :--- | :--- |
| **P1** | Design before build | `brainstorming` | Find out *why* first. Lay out 2–3 approaches and recommend one. Write a design doc and get it approved: nothing is built before that. Before handing the doc over, a fresh agent reads it and lists the questions it would still need answered. |
| **P2** | Plans written for an implementer with no context | `writing-plans` | Tasks take a few minutes each and list exact files, an *Interfaces* block (what the task consumes and produces), the test with its assertions, the command with its expected output, and a commit. The plan header holds *Global Constraints* and a *Review Focus*: the five likeliest failure modes no test covers. The planner then self-reviews spec coverage, type consistency and proportion. |
| **P3** | Isolated workspace, clean baseline | `using-git-worktrees` | Work on a branch or worktree, and run the suite first so later failures aren't ambiguous. |
| **P4** | Execute with a ledger | `executing-plans`, `subagent-driven-development` | One ledger file per plan, with one line per finished task giving its commit range and test result. Every deviation is logged as `Ruling: what — why — cost if wrong`. After context compaction, trust the ledger and `git log` over memory. Only four things stop a run: an irreversible step, a security-sensitive step, a side effect outside the workspace, or a plan too broken to guess at. |
| **P5** | TDD | `test-driven-development`, `writing-good-tests.md` | No production code without a test you watched fail. Run the whole suite, not just your own test. Each test names the bug it catches, and expected values are worked out by hand. Never assert on mocks. Before finishing, ask which realistic mutation of the code no test would catch. |
| **P6** | Review in two stages | `subagent-driven-development`, `requesting-code-review` | A task review (spec compliance, then quality) after each task, and a whole-branch review on the most capable model at the end. Reviewers are read-only and never spawn their own sub-reviewers. They list what they *declined to judge* and grade findings Critical, Important or Minor. The executor then re-grades each finding by its effect on a real user. |
| **P7** | Capped fix loop with escalation | `subagent-driven-development/references/fix-loop.md` | At most five rounds. Rounds 1–3 go back to the same implementer; rounds 4–5 go to a fresh implementer one model tier up. Each fix gets a re-review of its own diff only. At the cap, each open finding is decided and recorded ("parked") with a ruling, never dropped silently. The final review gets one fix wave, not more. |
| **P8** | Systematic debugging | `systematic-debugging` | Find the root cause before any fix. One hypothesis, one change at a time. After three failed fixes, stop and question the architecture. |
| **P9** | Verify before claiming completion | `verification-before-completion` | No claim of success without running the command that proves it, in the same turn. An agent's "done" is checked against the diff in version control. |
| **P10** | Receiving review | `receiving-code-review` | Check each finding against the code and push back with evidence. "Do it properly" suggestions get a YAGNI check (is anything actually using this?). Fix one item at a time and test each. |
| **P11** | Finishing | `finishing-a-development-branch` | The full suite must pass on the exact tree being merged. The human chooses: merge, open a PR, or keep. Work is discarded only on a typed confirmation. Never force-push or force-remove. |
| **P12** | Model selection | `subagent-driven-development` | Use the cheapest model that can do the task. The number of turns matters more than the per-token price. Always name the model explicitly. |
| **P13** | Skills are code | `writing-skills`, `AGENTS.md` | Write the failing scenario first (the agent misbehaves without the skill), then the skill. A skill's description says *when* to use it, not its workflow. Keep `SKILL.md` under 20 KB (Claude Code cuts longer ones after compaction), with detail in `references/`. Changes to behavior-shaping text need before/after evals. |
| **P14** | Start-up bootstrap and acceptance test | `using-superpowers`, `hooks/session-start` | A short entry skill is injected when a session starts and after compaction. Every harness integration must pass one test: "Let's make a react todo list" must trigger brainstorming before any code is written. |
| **P15** | Release discipline | `RELEASE-NOTES.md`, `scripts/bump-version.sh`, `.github/PULL_REQUEST_TEMPLATE.md` | Work lands on `dev`; releases go to `main`. One script bumps every version field and flags any that drift. Release notes report measured before/after results ("8 of 8 runs"). PRs name the model and harness that wrote them and carry a summary written by a human. |
| **P16** | Diagnose from evidence | `diagnosing-superpowers` | "What went wrong in this session?" is answered from the transcript. Every finding cites `path:line`, and every number comes from a file or a command, never from memory. |

**How superpowers tests itself:** deterministic tests (bash, node, python, no LLM) live in `tests/`. Live-LLM behavior evals live in a separate eval lab that runs on demand, never on public CI. The repo has **no GitHub Actions workflow** at all; scripts, templates and evals do the enforcing.

---

## 3. Gap analysis: Atlas today against those practices

Each subsection says what Atlas does today, what to change, and how to tell the change is done. Priority: **H**igh / **M**edium / **L**ow.

### 3.1 Already aligned (keep these)

- **P5/P9 at product level:** `pipeline/e2e.py` has a different model write the black-box E2E tests *before* the build. They are SHA-256-protected and restored if anyone tampers with them. `fix.md` forbids weakening, deleting or skipping tests. This is stronger than superpowers, which relies on the agent's own discipline.
- **P9:** `verify_app` runs real commands in an environment stripped of credentials (`credential_free_env()`). It records each command, exit code, stdout and stderr in `verification.json`, and the run status comes from exit codes, not from anything a model said.
- **P2 spec coverage:** the `spec-coverage` check needs every requirement ID to appear in a test.
- **P6 final review:** two read-only supervisors (Opus/Sonnet and Neon Medium) with `tools: [Read, Grep, Glob]`.
- **P7 cap:** `max_fix_rounds: 3`, with `previous_diagnoses` carried from round to round.
- **P1, in part:** the researcher asks clarifying questions (`--clarify`), and the judge produces 2–3 options with a pick for each requirement.
- **P12:** models are set explicitly per role, and the offload chain is a form of escalation.
- **Untrusted knowledge boundary (`src/atlas/knowledge.py`):** Qdrant and Obsidian search results pass through `wrap_untrusted_knowledge()` (defanging `<`/`>` and never entering `role: "system"` history), providing a template for workspace-local skill/input safety.
- **Cost telemetry:** the ledger, budgets and API-equivalent cost go beyond anything superpowers has; it measures tokens only inside its tests.
- **ADR 0002 already plans matching items:** A5 StuckDetector (≈ P7/P8 repeat detection), A7 Verify-on-Stop (≈ P9 in chat) and B4 `AGENTS.md` discovery (≈ P14). The proposals below build on these rather than duplicating them.

### 3.2 Design and approval gate (P1): **H**

**Today**

- `runner.record_approval(run_dir, plan_sha256=…)` writes `approval.json` tied to the plan hash, and `run_plan` sets the status to `plan_ready`.
- Nothing else uses this. No CLI command records an approval, and `run_build` and `--from-run` never check for one. ROADMAP still lists "Decide whether a human plan approval step is useful".
- `specs/TEMPLATE.md` covers users, requirements, constraints, acceptance criteria and out of scope. It has no "why", no measure of success and no anti-goals (what would make the result a failure even if it technically works).

**Proposal**

- `atlas plan` also writes `runs/<id>/DESIGN.md`, which covers:
  - why, goals, non-goals and anti-goals;
  - the judge's options for each requirement, with its pick and the reason;
  - the decisions made for you (clarify defaults);
  - what is left to the builder.
- `atlas approve runs/<id>` shows the plan, spec, and input digests and records the approval through `record_approval` (source `cli`), binding `approval.json` to **`(plan_sha256, spec_sha256, inputs_sha256)`** (where `inputs_sha256` covers clarify answers and resolved run inputs) so edits to the spec, clarify answers, or plan artifacts after approval invalidate stale approval rather than letting a tampered run proceed.
- With `pipeline.require_approval: true`, `atlas build --from-run runs/<id>` refuses to start without matching `plan_sha256`, `spec_sha256`, and `inputs_sha256`. A one-shot `atlas run` prints the plan and asks y/N. In CI, merging the spec stays the approval (documented).
- Spec template: add `## Why` and `## Anti-goals`. The parser carries them into `ParsedSpec`, and the E2E, builder and supervisor prompts receive them.
- **Plan check** (superpowers' fresh-reader check): one cheap read-only call reads `DESIGN.md` and the plan, and returns only the questions a builder would have to guess at, ranked. Answered ones feed into clarify. Optional, under `backends.plan_check`.

**Done when:** `--from-run` without an approval refuses and prints the command to approve, and tests show that changing `plan.json`, the spec, or clarify inputs invalidates an old approval.

### 3.3 Planning in tasks, Global Constraints, Review Focus & complexity routing (P2, P12): **H**

**Today**

- The judge produces a `Plan` (a tool decision per requirement), rendered as `PLAN.md`. On example-app that was ~124K chars, and `BUILD_BRIEF.md` (~21K chars) was made for the local builder.
- The builder writes the whole app in one session.
- Of the 15 runs under `runs/` (latest 27 Nov), none was built by the local model. Since the local builder was added, every build that produced an app was offloaded to Sonnet or Hydrogen/Neon.

**Proposal:** extend `Plan`/`judge.md` and add a `planner` role (adapted from `writing-plans`) that writes `TASKS.md` plus `tasks.json` (a new Pydantic `TaskPlan`):

- **Header (`Plan` + `TaskPlan` + `BUILD_BRIEF.md` + `e2e_tests.md`):**
  - goal, stack;
  - `global_constraints: list[str]` — spec constraints, version floors, offline rules, and clarifications copied verbatim;
  - `review_focus: list[str]` — up to **five edge-case failure modes** not explicit in happy-path requirements that are most likely to bite real users (empty files, malformed inputs, concurrent writes, non-ASCII text, zero/negative bounds). Flow these upfront into `e2e_tests.md` and `BUILD_BRIEF.md` too.
- **Each task:**
  - its id and files (create or modify);
  - *Interfaces*: what it consumes and produces, with signatures;
  - the tests to write, with their assertions ("Name the Break" + hand-derived literals);
  - the command and its expected output;
  - the requirement IDs it covers;
  - `complexity: mechanical | integration | design`.
- **Pre-flight checks in code** (no model involved):
  - every requirement ID appears in at least one task;
  - every `consumes` matches an earlier `produces`;
  - every pre-seeded E2E test is owned by some task.
- **Routing by complexity (P12):**
  - `mechanical` → local 12B (Gemma 4);
  - `integration` → Sonnet;
  - `design` → Opus or Neon high.

  This changes the 12B's job from "build the whole app", which it hasn't managed, to "make this one test pass", which it might. The ledger will show which.

**Done when:** example-app plans into tasks whose briefs are each under ~4K tokens, `BUILD_BRIEF.md` + `e2e_tests.md` carry `Global Constraints` and `Review Focus`, and planner tests reject a plan with an uncovered requirement or a dangling interface.

### 3.4 Task loop, E2E RED baseline & general `test-hygiene` (P4, P5, P9): **H**

**1. Pre-build E2E RED-baseline check — CONFIRMED (independent of task mode, run right after `generate_e2e_tests`):**

- On clean/new builds, run syntax/collection (`pytest --collect-only` or `node --check`) and execute the E2E suite in the empty product folder *before* launching the Builder.
- Collection/syntax must pass (no broken imports or syntax errors), and test execution must **fail cleanly** (`exit_code != 0`). If a newly generated E2E test already passes on an empty app folder, reject it as tautological and trigger E2E repair before spending builder tokens.

**2. General `test-hygiene` & "Name the Break" gate in `verify.py`:**

- Today `unconditional_skip_lines` runs only on protected E2E files. Add a deterministic `test-hygiene` check across **all** tests in `tests/`:
  - Reject unconditional skips (`@pytest.mark.skip`, `unittest.skip`, `it.skip`, `test.skip`) and empty test bodies.
  - Flag trivial constant-only assertions (`assert True`, `assert 1 == 1`) with no behavioral assertion.
- Embed `"Name the Break"` rules in `e2e_tests.md`, `build_workspace.md`, and `supervisor.md`: hand-derived literal expectations (never recomputed by the helper under test) and observable boundary assertions (exit code, HTTP payload, persisted files), never private helper source text. Keep `spec-coverage` (`R001`) + `test-hygiene` + `e2e-product-tests` tamper protection running together.

**3. Opt-in task loop (`pipeline/tasks.py`, `builder.mode: tasks`) — CONFIRMED (`whole`/`workspace` remains default first):**

- Keep `whole` (`build_app_workspace`) as default until evals show `tasks` beats it; allow `builder.mode: tasks` (or `chunked`) opt-in. For each task:
  1. **Brief.** Write `runs/<id>/tasks/task-N-brief.md`: the task text, the interfaces from earlier tasks, and `Global Constraints`. Never the whole plan.
  2. **RED.** The builder writes only the task's tests: its file tools are limited to the test paths in the brief. Atlas runs them, and they must **fail on an assertion or import, not on a collection or syntax error**. A test that already passes counts as a finding (it tests behavior that already exists) and is sent back once.
  3. **GREEN.** The builder writes the code. Atlas runs the task's tests, then the whole product suite (P5's "other tests"), then lint (`verify_app`).
  4. **Commit** in the product repo (§3.5): `task N: <title> [run <id>]`.
  5. **Ledger line:** `Task N: complete (commits a1b2c3d..e4f5a6b, tests: <cmd> → 7 passed)`. If the task fails, only that task is offloaded to the next model, not the whole build.
  6. **Task review (optional):** a cheap model reviews the task's diff (P6). Off by default for local runs, to save turns.

**Done when:** a deliberately vacuous or syntax-broken E2E test is caught before the build, `@pytest.mark.skip` or `assert True` in a product test fails `test-hygiene`, and an opt-in `tasks` ledger for example-app records each task's red and green commands with observed counts.

### 3.5 A git history for each product & `--worktree` for existing repos (P3, P6, P9): **H**

**Today:** `app/<spec>/` is git-ignored and has no repository of its own; `harnesses/base.py` only runs `git status` for snapshots. Reviewers and the fixer see whole files, and a bad fix round can't be undone. Targeting an existing repo edits the working tree directly.

**Proposal**

- **Standalone products (`app/<spec>/`):**
  - Build start: run `git init` if there's no repo yet, and make a baseline commit of the pre-seeded files (E2E tests, plan).
  - During the build: commit after every task and every fix round, with the run id and round in the message, and record `BASE`/`HEAD` in the manifest.
  - Guards: agents still can't write `.git` (the existing path guards stay).
  - Uses: `git diff BASE..HEAD` is what reviewers get; it checks an agent's "done" claim against actual changed files (P9); and when a product leaves Atlas for its own repo (HARNESS_PLAN §9 / `atlas export`), its history goes with it.
- **Existing git repositories (`--worktree`):**
  - Check `git rev-parse --git-dir` vs `--git-common-dir` + `--show-superproject-working-tree` (never mistake a submodule for a worktree).
  - Create an isolated worktree under `.worktrees/<slug>` **only after** verifying `git check-ignore -q .worktrees` (adding to `.gitignore` if missing), leaving the user's current branch untouched until `/finish`.

**Done when:** a fix round that increases the number of failing checks is reverted automatically (and recorded in the ledger), and `--worktree` refuses an unignored `.worktrees` directory or submodule confusion.

### 3.6 Fix loop & 4-phase root-cause discipline (P7, P8): **H**

**Today:** the fixer alternates Sonnet and Neon Medium by round, up to three rounds, each a fresh call carrying the previous diagnoses. Run `20261126T095231Z` spent all three rounds on two failures in the protected E2E file that no fixer could fix.

**Proposal**

- **Failure fingerprints:** each failing check gets a fingerprint (check name, first error line normalized, file). If the same fingerprint survives two rounds, stop sending it to the fixer. Classify it (protected file, environment or tooling), then escalate or report it. ADR 0002 A5 can share this detector.
- **Regression guard:** if a round increases the number of failing checks, revert that round's commit (§3.5) before the next round.
- **Escalation:** the last round goes one tier up (`fixer.escalate: opus`) with explicit fresh-root-cause framing (`"Prior attempt(s) did not resolve these findings; re-evaluate root cause from scratch"`), not just to the other model in the rotation.
- **Structured 4-phase diagnosis (P8):** upgrade `src/atlas/prompts/fix.md` and `PatchResult` validation so every diagnosis carries:
  1. Exact failing check/error and reproduction evidence (`root_cause`, `evidence`: `file:line` or exact check output line).
  2. Component-boundary trace + why previous diagnoses failed (when `previous_diagnoses` is non-empty).
  3. Single minimal structural `hypothesis` (forbidding test deletion, assertion weakening, or `skip`).
  A patch without evidence gets one repair attempt.
- **Breaker report:** when rounds run out, `report.md` gets an *Open failures* section listing each fingerprint and what was tried, and an *architecture question* when three or more different fixes failed on the same check. Today it only says `verification_failed`.

### 3.7 Grading & scoping supervisor reviews, plus regression proofs (P6, P10): **M**

**Today:** `SupervisorOutput` holds `approved`, `issues: list[str]`, `improvement_plan` and `requirement_notes`, with `mode: unanimous`. A rejection goes straight to the fixer, nitpicks included, and round `>= 2` re-audits the whole codebase from scratch.

**Proposal**

- **Severity schema:** each issue becomes `{severity: critical|important|minor, file, line, problem, why_it_matters, fix}`, and `SupervisorOutput` gains `strengths` and `declined_to_judge`.
- **What blocks approval:** only Critical and Important findings. Atlas first re-grades them: anything that breaks a requirement or an E2E behavior counts as at least Important. Minor findings go into the report under *Deferred minors* and the ledger, never reopening the fix loop.
- **Round-2+ scoped re-review:** Round 1 gets the full read-only audit (`git diff BASE..HEAD`, spec, `DESIGN.md`, `review_focus` — not run history). On Round `>= 2`, pass reviewers **only** `(a) prior open Critical/Important findings`, `(b) the fix diagnosis`, and `(c) the fix diff since the last reviewed snapshot`. Reviewers verdict each prior finding `RESOLVED | UNRESOLVED` and flag only regressions introduced by the fix diff.
- **One fix wave & BASE/HEAD regression proof (P7):** each accepted finding needs a regression test that **fails on `BASE` and passes on `HEAD`**. Atlas verifies this in a temporary worktree (§3.5).
- **Fixer behavior (P10):** `fix.md` tells the fixer to verify each finding against actual code before acting; it may reject a finding with evidence, recorded as a `Ruling:` in the ledger and report.

### 3.8 Run ledger and "decisions made for you" (P4): **M**

- **Ledger:** `runs/<id>/ledger.md` (with rulings surfaced in `rulings.md` / `report.md`), plain text and append-only. It holds:
  - task lines and fix-round lines;
  - `Ruling: <what was decided> — <why> — <what it costs / how to reverse>`: clarify defaults used without a terminal, judge picks, skipped external deps, task offloads, reverted rounds, rejected findings, and circuit-breaker parks;
  - deferred minors.
- **Report:** `report.md` gains *Decisions made for you* (*Rulings & Trade-offs*) and *Deferred minors* sections, read from the ledger.
- **Resume:** `--from-run` restarts at the first task without a completion line.

### 3.9 Hardened product deploy checks & branch finishing (P11, P9): **H — Phase 1 `deploy-check` implemented; `/finish` in Phase 4**

*(Note: container hygiene, final-stage non-root/HEALTHCHECK checks, streaming/fail-closed secret scans, and `docker run` smoke checks are Atlas-specific product safeguards rather than upstream Superpowers prescriptions.)*

**Original gap:**
- Atlas shipped template product workflows (`spec-to-app.yml`, `cd.yml`) in its own framework repo with a `python --version` fallback Dockerfile and no secret scan or runtime smoke test, even though CI/CD for Lungisi (Atlas) only needs `ci.yml` quality checks and generated products belong in their own repos.

**Implemented in Phase 1 / Remaining in Phase 4:**
- **Implemented (`src/atlas/deploy_check.py`, `src/atlas/pipeline/verify.py`, `.github/workflows/`):**
  - Removed `spec-to-app.yml`, `cd.yml`, and `verify-app` from Atlas's repository so `.github/workflows/ci.yml` only runs `ruff`, `mypy`, `pytest`, and `pip-audit` on Atlas itself.
  - Added `atlas deploy-check <dir> [--build]` for generated products: requires Dockerfile + `.dockerignore` for runnable apps, pinned base images, non-root final stage (`USER <name>`), `HEALTHCHECK` on final-stage `EXPOSE`d ports, streaming/fail-closed build-context secret scan (catching secrets past 1 MB and across chunk boundaries, failing closed on unreadable or oversized files), and mandatory `docker run` smoke test (`--network=none` CLI or `/health` loopback probe).
  - Kept the Dockerfile requirement for runnable products in `check_product_contract()` (`verify.py`) so products are ready to containerize when exported to their own repos.
- **Remaining in Phase 4 — Local finish (`/finish` in chat, `atlas finish`, `atlas export`):**
  - Gate on green full verification suite (`verify_app` or repo suite + `ruff`/`mypy`).
  - Detect git topology (`GIT_DIR` vs `GIT_COMMON_DIR`, detached HEAD, base branch) and present bounded options: keep in `app/`, `atlas export app/<spec> --to <dir>` (with full git history), merge locally to base, push & open PR, or discard (requiring typed confirmation). Only clean up Atlas-owned `.worktrees/`, preserving user worktrees.
- **Actions:** upgrade and pin action SHAs/tags in a separate small PR.

### 3.10 The Atlas repo's own workflow (P3, P5, P13, P15): **H** for hygiene items

**Today**

- There is no `AGENTS.md`, `CLAUDE.md` or `GEMINI.md`, although Claude Code and Gemini agents both edit the repo.
- Work goes straight to `main` in large uncommitted batches.
- `ci.yml` runs only on pull requests to `main`, so a direct push is never checked.
- `ruff format` isn't enforced (would reformat ~48 files), there is no `.pre-commit-config.yaml`, the version has stayed `0.2.0` since commit `bbad13a`, and `answers.json` is tracked in git.

**Proposal**

- **Agent instructions:** `AGENTS.md` (main file), plus `CLAUDE.md` and `GEMINI.md` pointers covering standing rules (nothing deleted/changed outside workspace, cache-off sandbox test commands, harness-first with OpenRouter fallback only, disclosure of unrun live harness tests), design → plan → TDD → evidence → review workflow, DoD (`ruff check`, `ruff format --check`, `mypy`, `pytest`), and prompt-eval requirements.
- **Branches:** short-lived `feat/…` or `fix/…` branches (or `.worktrees/`) merged by PR into `main` (§7).
- **CI (`ci.yml`) & Pre-commit (`.pre-commit-config.yaml`):** add `push: branches: [main]` trigger, `ruff format --check` (after one formatting commit), `pytest --cov=atlas --cov-fail-under=90`, keep `pip-audit`, and add pre-commit hooks (`ruff`, `ruff-format`, `detect-private-key`, `check-added-large-files`; `mypy` pre-push).
- **Releases & PR template:** SemVer bump per release, `RELEASE-NOTES.md` reporting measured eval results, git tags, and PR template fields for model/harness/version, human summary, command evidence, and prompt/config *Evals*.
- **Hygiene:** stop tracking `answers.json` and add it to `.gitignore` (§0).

### 3.11 Prompts and role configs are behavior code (P13): **M**

Superpowers treats skill text as code: no change without a failing scenario first, and before/after evals. Atlas's equivalents are `src/atlas/prompts/*.md` (~15 KB across 8 files) and `config/harness.yaml`.

**Proposal**

- **Fixtures (`evals/specs/`):** 3–5 specs (example-app, a small Python CLI, a Node API, a static page) plus deliberately broken "red" fixtures (e.g., E2E file with skip, conflicting requirements) to verify the pipeline catches them.
- **Commands:** `atlas eval --specs evals/specs --runs 3 --config config/harness.yaml` writes `evals/results/<date>-<sha>.jsonl` (status, fix rounds, offloads, tokens, cost, timing per stage), and `atlas eval compare a.jsonl b.jsonl` diffs runs side by side.
- **Cadence:** run on demand and before releases/prompt changes — never in PR CI (~$1.6–6.7 API-equivalent per run, mostly subscription-covered).

### 3.12 Isolate headless harness calls before installing superpowers anywhere (P14): **H**, a precondition

**Today:** `ClaudeCodeAdapter` builds `claude` commands (`--model`, `--effort`, `--output-format`, `--json-schema`, `--tools`, `--permission-mode`, `--restricted`, `--max-budget-usd`, `--no-session-persistence`) and `AntigravityAdapter` builds `agy` commands, neither excluding ambient user plugins, hooks, or `CLAUDE.md`/`AGENTS.md` startup hooks.

**Risk:** superpowers' `session-start` hook fires on `startup|clear|compact` and instructs the model not to write code without design approval — which could stall Atlas's headless Sonnet/Neon builder, fixer, judge, E2E, or supervisor calls.

**Proposal (must land before installing upstream superpowers in Claude Code or `agy`):**

1. Identify the exact CLI flags on installed Claude Code and `agy` that disable ambient user plugins/hooks/project-memory while preserving subscription login.
2. Add those isolation flags to Atlas's headless role adapters.
3. Add an opt-in contract test (`ATLAS_CLAUDE_CONTRACT=1` and `ATLAS_AGY_CONTRACT=1`) asserting a role call starts with zero injected plugin context.

---

## 4. Target `atlas build` flow

```mermaid
flowchart TD
    S["Spec (+ Why, Anti-goals)"] --> P["parse"] --> R["research"] --> C["clarify"] --> J["judge: options + pick + Constraints + Review Focus"]
    J --> D["DESIGN.md + plan check"] --> A{"atlas approve"}
    A -- "approved" --> E["E2E tests (Name the Break) + test-hygiene"]
    E --> ER["Pre-build E2E RED check (syntax ok + fails before build)"]
    ER --> T["planner: TASKS.md (files, interfaces, test, complexity)"]
    T --> G["git init app/spec (or --worktree) + baseline commit"]
    G --> Mode{"builder.mode"}
    Mode -- "whole (default)" --> BW["build_app_workspace (BUILD_BRIEF.md <= 6K tokens)"]
    Mode -- "tasks (opt-in)" --> B["task brief (<= 4K tokens)"]
    B --> RED["builder writes test; Atlas checks RED fail"]
    RED --> GREEN["builder writes code; Atlas checks task + full suite + lint"]
    GREEN --> CM["commit + ledger line"]
    CM -- "more tasks" --> B
    CM -- "all tasks done" --> V["verify_app + test-hygiene + e2e tamper guard"]
    BW --> V
    V -- "fail" --> F["fix loop: fingerprints, 4-phase root cause, revert on regression, last tier up, breaker"]
    F --> V
    V -- "pass" --> RV1["Supervisor Round 1: full read-only audit (Critical/Important/Minor)"]
    RV1 -- "Critical/Important" --> FW["Fix wave + scoped Round >= 2 re-review + BASE/HEAD test check"] --> V2["verify_app"] --> RP["report.md + ledger rulings + deferred minors"]
    RV1 -- "clean" --> RP
    RP --> FIN{"finish: keep / export / merge / PR / discard"}
    FIN --> DEP["Optional per-product deploy: atlas deploy-check --build -> product repo CI/CD"]
```

---

## 5. Core everyday skills for Atlas

**How they were chosen:**

- Used most days, in chat (`atlas`) or in a pipeline role (`atlas build`).
- General (not tied to one stack).
- Concise enough for Gemma 4 12B's context on a 24 GB M5 Mac: **<= 6 KB (`<= 1,000` tokens) per `SKILL.md`**, with deeper reference tables in `references/` when needed.

### 5.1 The pack: ten everyday skills plus one for maintaining them

| # | Atlas skill | Adapted from | Use when… | Used by |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `using-atlas-skills` | `using-superpowers` | Always (lean bootstrap rule + catalog index): injected at chat start and after `/compact`. Check for matching skills before acting; user instructions always override skills. | every chat driver |
| 2 | `shaping-a-spec` | `brainstorming` | Someone wants something built or changed without settled why, trade-offs, or definition of "done". | chat; `spec_writer` before `/build` |
| 3 | `planning-tasks` | `writing-plans` | An approved spec/design needs slicing into tasks with `Global Constraints` and top-5 `Review Focus`. | `planner` role; chat multi-step edits |
| 4 | `test-driven-development` | same + `writing-good-tests.md` ref | Implementing features, bugfixes, or tests ("Name the Break", RED before GREEN). | builder, fixer, `e2e`, chat |
| 5 | `systematic-debugging` | same (`root-cause-tracing`, `condition-based-waiting` refs) | A test, build, CI check, or runtime flow fails (4-phase root cause before any edit). | fixer, chat |
| 6 | `verification-before-completion` | same | About to claim fixed, passes, done, or ready to commit/hand back (fresh command evidence in current turn). | every writing role; chat verify-on-stop |
| 7 | `reviewing-code` | `requesting-code-review` | Reviewing a diff, PR, build output, or `/supervise` follow-up (scoped by diff & severity). | supervisor reviewers, task review, chat `/review` |
| 8 | `acting-on-review` | `receiving-code-review` | Responding to review findings (verify against codebase with evidence; YAGNI check). | fixer, chat |
| 9 | `finishing-and-deploying` | `finishing-a-development-branch` + `using-git-worktrees` + Docker deploy hygiene | Containerizing, gating deploys (`.dockerignore`, non-root, secret scan, `docker run` smoke), or merging/exporting via `/finish`. | chat `/finish`, CD/deploy checks |
| 10 | `diagnosing-a-run` | `diagnosing-superpowers` | Answering *"why did run X fail, stall, or cost that much?"* from `runs/…` artifacts (`path:line` evidence only). | chat; later `atlas diagnose <run>` |
| 11 | `writing-atlas-skills` | `writing-skills` | Creating or editing an Atlas skill or role prompt (`src/atlas/prompts/`). | you and agents working on Atlas |

**Existing personal skills stay:** `developing-fullstack-apps`, `writing-clean-code`, and `writing-ee-blogin-posts` in `~/Documents/skills` keep their role assignments; check for overlap with #4 and #7 when wiring `by_role`.

**Not adopted as separate skills, and why:** `subagent-driven-development`, `executing-plans`, `dispatching-parallel-agents` (these belong in Atlas's Python runner; local 12B stays single-agent), `using-git-worktrees` standalone (handoff already uses scratch worktrees and essentials live in `finishing-and-deploying`), and the brainstorming visual companion (Atlas has its own UI).

### 5.2 Dynamic context-aware activation, `/skills` controls & wiring (`config/harness.yaml`) — CONFIRMED

To avoid dumping 10+ full skills (`~10K+` tokens) into every local Gemma 4 12B turn, Atlas loads skills **dynamically (adding and subtracting per turn as chat context shifts)** with a strict token budget:

1. **Lean Baseline (`0` Full Skills + `~250`-Token Catalog Index):**
   - Start every session with `default_pinned: []` (`0` full skill bodies preloaded).
   - `gemma` and OpenRouter receive `using-atlas-skills` (short ~15-line entry rule) plus a compact 1-line `<id>: <trigger>` catalog index (`<= 250` tokens via `format_role_skill_index()`), alongside the read-only `read_skill(name)` tool ([`src/atlas/tui/tools.py`](../src/atlas/tui/tools.py), permitted even in `read-only` mode). Ordinary Q&A stays at `0` full skill bodies loaded.
2. **Dynamic `SkillContextRouter` (Add & Subtract Per Turn for Interactive Chat):**
   - **Scope:** `max_active_skills: 2` and `max_skill_tokens: 2000` govern interactive chat (`by_role.chat_available`). Headless pipeline roles (`builder`, `fixer`, `planner`, `supervisor`, `e2e`, `spec_writer`) use their own explicit `by_role.<role>` budgets rather than the 2-skill chat cap.
   - On every chat turn, `SkillContextRouter` inspects the user prompt and recent turn/tool signals (errors/tracebacks, failing tests, `git diff`, `/spec`, `/build`, Docker/git cues, completion questions) and diffs against the previous turn's active set:
     - **Hard ceiling:** `max_active_skills: 2` and `max_skill_tokens: 2000` (including pinned skills).
     - **Deterministic priority order (when candidates exceed the cap):** `(1) user-pinned/added skills (in pin order) > (2) current-turn phase matches (ordered by specificity: systematic-debugging / reviewing-code / finishing-and-deploying > acting-on-review / verification-before-completion > test-driven-development > planning-tasks > shaping-a-spec > diagnosing-a-run) > (3) prior-turn carry-over`.
     - **Pin-cap overflow rule:** `/skills pin <name>` refuses if adding `<name>` would exceed `max_active_skills` or `max_skill_tokens`, reporting which pinned skill to `/skills unpin` first. If YAML `default_pinned` exceeds either limit, router validation logs a warning and truncates deterministically instead of silently overflowing the cap.
     - **Add:** phase triggers add matching skills within remaining slots (e.g., failing test/traceback → `+systematic-debugging`, `+test-driven-development`; new feature/`/spec` → `+shaping-a-spec`; `/review`/PR diff → `+reviewing-code`; `/finish`/Dockerfile → `+finishing-and-deploying`, `+verification-before-completion`; `"done?/ship it"` → `+verification-before-completion`).
     - **Subtract:** when the conversation moves to a different phase, stale dynamic skills are automatically removed (e.g., `-shaping-a-spec +systematic-debugging`), printing a one-line notice (`Skills: +systematic-debugging -shaping-a-spec`).
3. **Explicit `/skills` Controls & Harness Injection:**
   - `/skills` (`list`), `/skills add <name>`, `/skills remove <name>` (drops and suppresses auto-add for the session until re-added or `/skills auto`), `/skills pin <name>` / `/skills unpin <name>` (locks against auto-subtraction), `/skills auto`, `/skills clear`.
   - `HarnessChatDriver` (`claude -p`, `agy -p`) receives currently active/pinned skills as per-turn `<ACTIVE_SKILLS>` reference context (the same channel as `<RETRIEVED_KNOWLEDGE>`), re-injecting the `using-atlas-skills` bootstrap rule after `/compact`.
4. **Prompt-Injection & Untrusted-Data Boundary:**
   - Never append skill bodies into `self.history` as `role: "system"` messages; pass active skills only on the outgoing turn inside `<ACTIVE_SKILLS>`.
   - Workspace-local skills loaded from `.agents/skills` (repo-supplied) are defanged (`<`/`>` → `‹`/`›`) and labeled as untrusted repository data before reaching any model.

```yaml
skills:
  include_core: true                  # built-in pack at src/atlas/core_skills/
  sources:
    - ~/Documents/skills              # personal domain skills
    - .agents/skills                  # current project's skills, if any
  discovery_mode: progressive
  activation_mode: dynamic            # add & subtract per chat turn
  max_active_skills: 2                # cap per turn to protect 24 GB KV cache
  max_skill_tokens: 2000              # hard token ceiling for active bodies
  default_pinned: []                  # 0 full bodies pinned at startup
  bootstrap: using-atlas-skills       # concise rule injected at start & after /compact
  allowlist:
    - using-atlas-skills
    - shaping-a-spec
    - planning-tasks
    - test-driven-development
    - systematic-debugging
    - verification-before-completion
    - reviewing-code
    - acting-on-review
    - finishing-and-deploying
    - diagnosing-a-run
    - writing-atlas-skills
    - developing-fullstack-apps
    - writing-clean-code
    - writing-ee-blogin-posts
  by_role:
    builder: [test-driven-development, verification-before-completion, developing-fullstack-apps, writing-clean-code]
    fixer: [systematic-debugging, test-driven-development, acting-on-review, verification-before-completion, writing-clean-code]
    planner: [planning-tasks]
    supervisor: [reviewing-code]
    e2e: [test-driven-development]
    spec_writer: [shaping-a-spec]
    chat_available:
      - shaping-a-spec
      - planning-tasks
      - test-driven-development
      - systematic-debugging
      - verification-before-completion
      - reviewing-code
      - acting-on-review
      - finishing-and-deploying
      - diagnosing-a-run
      - writing-atlas-skills
```

### 5.3 How to adapt & test them

- **Keep the behavior-shaping parts close to the original:** the "iron laws", red-flag tables, and lists of excuses tuned through superpowers evals. Adapt only superpowers-specific script/subagent references to Atlas (`atlas verify`, `runs/<id>/verification.json`, `runs/<id>/ledger.md`).
- **Attribution:** superpowers is MIT-licensed (© 2025 Jesse Vincent). Keep the license in `src/atlas/core_skills/LICENSE-superpowers` and note `"Adapted from obra/superpowers v7.0.2"` in each adapted skill.
- **Deterministic tests (`tests/`):** every `SKILL.md` has `name` and `description` starting `"Use when"`, fits size cap (`<= 6 KB`), contains zero dev/test/scenario files in skill directories, resolves every `references/` link, satisfies `allowlist`/`by_role` integrity, enforces `SkillContextRouter` add/subtract + cap (`2` skills / `2000` tokens) + `/skills remove` suppression + `read_skill` in `read-only` mode, and defangs untrusted `.agents/skills` content.
- **Live chat evals (`evals/chat/`):** record baseline *without* the skill first (P13), then verify with the skill: `"build me a habit tracker"` → `shaping-a-spec`; `"pytest fails in tests/test_router.py, fix it"` → `systematic-debugging`; `"done? ship it"` → `verification-before-completion`; `"review my last commit"` → `reviewing-code`; `"why did run 20261126T095231Z fail?"` → `diagnosing-a-run`.

---

## 6. Phased rollout

Each change is built test-first (`ruff check`, `ruff format --check`, `mypy`, `pytest`, branch diff review):

### Phase 0: Hygiene & Harness Isolation (no behavior change)
1. Untrack `answers.json`, add it to `.gitignore`, and check whether `professorshabs/agentic_workflow` is public before deciding on git history rewrite (§7).
2. Commit current uncommitted work cleanly in coherent commits on a branch (ADR 0002 + `knowledge.py`, TUI fixes, Lungisi logo).
3. Add `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.pre-commit-config.yaml`, `ci.yml` (`push: [main]`, `ruff format --check`, `>= 90%` coverage), and updated PR template.
4. Isolate headless `claude` / `agy` role calls from ambient plugins/hooks while preserving subscription auth, plus opt-in contract tests (§3.12).

*Done when:* CI is green on `main`, `AGENTS.md` is picked up by Claude/`agy`, and contract tests confirm isolated headless role calls.

### Phase 1: High-Leverage Pipeline, Testing & Deploy Gates
1. **Confirmed Pre-build E2E RED baseline check** (§3.4) + general **`test-hygiene`** check (`tests/` anti-skip/empty/tautology gate) in `verify.py`.
2. Add `global_constraints` and `review_focus` (top 5 edge cases) to `Plan`, `BUILD_BRIEF.md`, and `e2e_tests.md` (§3.3).
3. Product `git init` in `app/<spec>/`, baseline + per-round commits, and automatic revert on regression (§3.5).
4. Failure fingerprints (stop after 2 repeats), structured 4-phase root-cause schema in `fix.md`, final-round escalation one tier up, and breaker report (§3.6).
5. Severity-graded supervisor output (`critical`/`important`/`minor`), **scoped Round `>= 2` re-reviews**, and deferred minors (§3.7).
6. Append-only `runs/<id>/ledger.md` (`Ruling:` entries) rendered into `report.md` (§3.8).
7. **Confirmed Hardened `atlas deploy-check` & framework-only CI:** `.dockerignore`, non-root final-stage Dockerfile, `HEALTHCHECK`, build-context secret scan, mandatory `docker run --build` smoke test, and remove `spec-to-app.yml` / `cd.yml` / `verify-app` from the Atlas framework repo (§3.9).

*Done when:* replaying run `20261126T095231Z`'s unfixable failure stops after 2 rounds with a clear report, broken/vacuous E2E or skipped tests fail pre-build/verify gates, `atlas deploy-check` rejects secret leaks or crashing containers, and `.github/workflows/ci.yml` checks Atlas itself.

### Phase 2: Bundled Core Skills & Dynamic Chat Routing
1. Add `src/atlas/core_skills/` (10+1 pack + MIT license) and deterministic structural/layout tests (§5.1, §5.3).
2. Implement `include_core`, `SkillContextRouter` (dynamic per-turn add/subtract, `max_active_skills: 2`, `max_skill_tokens: 2000`), untrusted defanging for `.agents/skills`, `read_skill` tool, `/skills add|remove|pin|unpin|auto|clear`, `<ACTIVE_SKILLS>` injection across all drivers, `/compact` bootstrap re-injection, and pipeline role wiring (§5.2).
3. Record baseline + skill chat evals under `evals/chat/` (§5.3).

### Phase 3: Approval Gate, Opt-In Task Builds & `--worktree`
1. `atlas approve`, `pipeline.require_approval`, `runs/<id>/DESIGN.md`, `Why`/`Anti-goals` spec fields, and optional `plan_check` (§3.2).
2. `planner` role (`TASKS.md` + `tasks.json`), pre-flight coverage/interface checks, complexity routing (`mechanical` → 12B, `integration` → Sonnet, `design` → Opus/Neon high), and **opt-in `builder.mode: tasks`** loop with Atlas-verified RED/GREEN commits, keeping `whole`/`workspace` as default (§3.3–3.4).
3. BASE/HEAD regression test verification in temporary worktree for review findings (§3.7), plus `--worktree` submodule-safe isolation for existing git repos (§3.5).

### Phase 4: Evals, Local Finish & Release Discipline
1. `evals/specs/` fixture + broken-red specs, `atlas eval`, and `atlas eval compare` comparing `whole` vs `tasks` (§3.11).
2. `/finish` in chat, `atlas finish`, and `atlas export` with git history (§3.9).
3. `RELEASE-NOTES.md` with measured eval results, SemVer bump to `0.3.0`, and pinned GitHub Actions SHAs.

---

## 7. Confirmed Decisions (All Locked)

| Decision | Locked Choice | Implementation Note |
| :--- | :--- | :--- |
| **Core skills activation (Phase 2)** | **Dynamic context-aware subset (add & subtract per turn)** | Start at `0` full skills loaded (only `~250`-token catalog index + `using-atlas-skills`), cap at `max_active_skills: 2` / `max_skill_tokens: 2000`, drop stale skills on phase switch, expose `/skills add|remove|pin|unpin|auto|clear` + `read_skill`. |
| **Upstream Superpowers plugin** | **Do NOT install into Claude Code or `agy`** | Ship Atlas's native 10+1 skill pack inside `src/atlas/core_skills/`, and still isolate headless `claude`/`agy` role calls in Phase 0 (§3.12). |
| **Pre-build E2E RED baseline (Phase 1)** | **Enabled — test-first before building** | Run E2E collection/syntax + RED execution before Builder starts on clean builds to reject broken/tautological tests early. |
| **Container smoke gate & secret scan (Phase 1)** | **Mandatory `docker run` smoke test + secret scan via `atlas deploy-check`** | Enforce secret-context scan, `.dockerignore`, final-stage non-root/`HEALTHCHECK`, and container smoke test locally via `atlas deploy-check --build` (and reuse in product repos if containerized); removed `cd.yml` & `spec-to-app.yml` from the Atlas repo. |
| **Local build mode default (Phase 3)** | **Keep `whole`/`workspace` default; opt-in `tasks`/`chunked` first** | Keep existing single-workspace build as default until `atlas eval` proves `builder.mode: tasks` outperforms it for Gemma 4 12B. |
| **Approval gate default (Phase 3)** | **On (`require_approval: true`) locally; off in CI** | Interactive local runs pause for `atlas approve`; automated spec runs treat spec merge as approval. |
| **Branch model (Phase 0)** | **Short-lived branches merged into `main` via PR** | Use `feat/…` or `fix/…` branches (or `.worktrees/`) merged via PR directly into `main`. |
| **Framework vs. product CI/CD (Phase 1)** | **Framework CI only (`ci.yml`) in the Atlas repo** | Atlas's `.github/workflows/ci.yml` checks `ruff`, `mypy`, `pytest`, and `pip-audit` on Atlas itself; generated products run their own CI/deploy pipelines in their own exported repos. |
| **Skill precedence on clash (Phase 2)** | **Built-in `src/atlas/core_skills/` beats `~/Documents/skills`** | Ensures consistent behavior across repos and templates; personal domain skills still load when names don't collide. |
| **Prompt-eval sweep budget (Phase 4)** | **Manual `4 specs × 2 runs` on harness subscriptions** | Run on demand for prompt/role changes and releases (never PR CI); OpenRouter only as fallback. |
| **`answers.json` handling (Phase 0)** | **Keep locally for `--answers answers.json`; untrack & `.gitignore`** | `git rm --cached answers.json` + add to `.gitignore` so local workflows keep working without pushing PII; confirm whether `professorshabs/agentic_workflow` is public before deciding on git history scrub. |

---

## 8. What was checked, and what wasn't

- **Read in superpowers (`v7.0.2`):** README, `AGENTS.md`, skills + key references (`fix-loop.md`, `final-review.md`, `writing-good-tests.md`, `preflight.md`, `resuming.md`, `root-cause-tracing.md`, `condition-based-waiting.md`, `defense-in-depth.md`), hooks (`hooks.json`, `session-start`), `tests/`, `RELEASE-NOTES.md`, `.version-bump.json`, `scripts/bump-version.sh`, `.github/PULL_REQUEST_TEMPLATE.md`.
- **Read in Atlas:** README, ARCHITECTURE, ROADMAP, TESTING_AND_DEPLOYING, ADR 0001 and 0002, `.github/workflows/`, `.github/PULL_REQUEST_TEMPLATE.md`, `pyproject.toml`, `config/harness.yaml`, `src/atlas/prompts/*.md`, `skills.py`, `knowledge.py`, `verify.py`, `build.py`, `runner.py`, `schemas.py`, `runs/`, and both prior drafts (`SUPERPOWERS_ALIGNMENT_PLAN.md` and the now-merged/removed `SUPERPOWERS_DESIGN_PLAN.md`).
- **Not run in that earlier review (since confirmed clean elsewhere on the Qdrant/TUI branch):** live chat evals and your personal skills inside `~/Documents/skills`.
- **To confirm empirically in Phase 0 (§3.12):** whether ambient superpowers `session-start` hooks fire during headless `claude -p` / `agy -p` calls (covered by the opt-in isolation contract test).

---

## Appendix A: Where each practice lives in superpowers (`v7.0.2`)

| Practice | Files |
| :--- | :--- |
| P1 design gate | `skills/brainstorming/SKILL.md`, `skills/brainstorming/builder-check-prompt.md` |
| P2 plans | `skills/writing-plans/SKILL.md` |
| P3 workspace | `skills/using-git-worktrees/SKILL.md` |
| P4 ledger and execution | `skills/executing-plans/SKILL.md`, `skills/subagent-driven-development/SKILL.md`, `…/references/preflight.md`, `…/references/resuming.md` |
| P5 TDD | `skills/test-driven-development/SKILL.md`, `…/writing-good-tests.md` |
| P6 reviews | `skills/requesting-code-review/code-reviewer.md`, `skills/subagent-driven-development/task-reviewer-prompt.md`, `…/references/final-review.md` |
| P7 fix loop | `skills/subagent-driven-development/references/fix-loop.md` |
| P8 debugging | `skills/systematic-debugging/` (`root-cause-tracing.md`, `defense-in-depth.md`, `condition-based-waiting.md`) |
| P9 verification | `skills/verification-before-completion/SKILL.md` |
| P10 receiving review | `skills/receiving-code-review/SKILL.md` |
| P11 finishing | `skills/finishing-a-development-branch/SKILL.md` |
| P12 model selection | `skills/subagent-driven-development/SKILL.md` ("Model Selection") |
| P13 skills as code | `skills/writing-skills/`, `tests/skill-size/test-skill-size.sh`, `tests/skill-layout/test-no-dev-files-in-skills.sh` |
| P14 bootstrap | `skills/using-superpowers/SKILL.md`, `hooks/hooks.json`, `hooks/session-start` |
| P15 releases | `RELEASE-NOTES.md`, `scripts/bump-version.sh`, `.version-bump.json`, `.github/PULL_REQUEST_TEMPLATE.md`, `AGENTS.md` |
| P16 diagnosis | `skills/diagnosing-superpowers/SKILL.md` |
