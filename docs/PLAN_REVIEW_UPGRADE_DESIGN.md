# `/plan` review upgrade: plan-shaped review, specialist lenses, checked revisions

Status: phase 1 built 2026-12-11, phase 2 built 2026-12-12 (below). Not committed yet, and not
yet run against the real `claude` / `agy` (see Evidence). Owner request: upgrade `/plan`
with the findings from comparing Atlas's plan with Lungisi's plan for the same Databricks
spec (`~/Documents/test/data_dev/PLAN.md` vs `~/Downloads/plan-2026-12-11T12-16-10-generated.md`).

## Problem (checked against the code and the run's `.atlas/artifacts/review.md`)
1. **The reviser gets a clipped review.** `/plan` passes `format_guidance_for_gemma(guidance)`
   (`tui/supervisors.py`) to the revision turn: about 8,000 chars, `steps[:10]`, `target_files[:12]`,
   `commands_to_verify[:4]`, `risks[:5]`. In the data_dev run it cut 7 of Sonnet's 8 risks
   (corrected resends changing published gold, Auto Loader not seeing missing files, the PII
   scanner leaking values, the UC access mode).
2. **Plan review uses the stuck-debugger schema.** `SupervisorAdvice` and `_SUPERVISOR_SYSTEM`
   ("advising a local coding agent on a hard problem") ask for one root cause, steps, files,
   commands and risks. There is no verdict, no severity, no list of requirements the plan
   misses, no open decisions, and no review of the `## Check` command.
3. **Nothing checks the revision.** Sonnet's review step 8 asked for published freshness,
   completeness and duplicate-rate measures; step 9 asked for `Trigger.AvailableNow`; step 7
   for an EU region. The single revision dropped all three, and the plan was offered for build.
4. **The template has no place for requirements.** `_PLAN_PROMPT` has 7 fixed headings built
   for small repo changes. A 20-clause platform spec has nowhere to show which step and test
   covers each clause, so clauses vanish silently.
5. **The check command is broken twice.** `plan_check_command` joins a fenced block's lines
   with `&&` but does not handle `\` line continuations: the data_dev plan's check becomes
   `cmd && \ && cmd2 …`, which exits 127 (`: command not found`). Separately, the revision
   copied Sonnet's `grep -rniE 'serverless' … # expect only explicit denials` into the chain
   as `grep … &&`, which passes only when the word *is* found.
6. **review.md overstates who reviewed.** Neon Medium returned empty output (the known
   `run_structured` failure, `claude/atlas-plan-review-check-2026-12-10.md`), yet the header
   reads "from Claude Sonnet 5.5 || Gemini 4 Neon (medium)". The raw reports also omit
   `commands_to_verify`.
7. **Long requirements are clipped for reviewers:** `_review_context` keeps `topic[:3000]`
   and the brief keeps `context[-4000:]`. The data_dev spec (~2,750 chars) only just fit.

Corrections to the Gemini write-up: Lungisi's lenses are general checklists. The "same S3
key resend" and "instance profiles bypass UC" points came from its Sonnet reviewers, not
from the checklists. Reviewers also err: Sonnet called Plan 2's
`decision_time > label_known_time` test "backwards", but it is a valid sanity check. The real
gap is that no test covers "no input dated after the decision". So the revision has to be
checked against the requirements, not just against the review.

## Goals
- G1 The reviser sees the whole review (no clipping on the `/plan` path).
- G2 Plan review has its own schema and prompt: verdict, findings by severity
  (critical/high/medium/low, each with a fix), missing requirements, open decisions and check
  issues.
- G3 Every plan has a `## Requirements` table: each requirement or constraint mapped to the
  step(s) and test that satisfy it, or to an open decision.
- G4 After the revision, a gate checks that every critical/high finding and every missing
  requirement is addressed (at most 2 more revision rounds), and the check command is linted
  deterministically.
- G5 Role and platform review lenses (checklists and anti-patterns) guide the reviewers.
- G6 The check parser handles `\` continuations; review.md names only supervisors that
  answered and shows their verify commands.

## Non-goals
- Fixing Neon Medium's `run_structured` failure (separate investigation).
- Lungisi-style 7 reviewer reports in PLAN.md: full reports stay in `.atlas/artifacts/review.md`.
- Starting `/grill-me` automatically; open decisions go in the plan instead.
- An OpenRouter fallback for supervisors (chat policy, standing rule 2).
- Changing the build or sandbox flow.

## Design
1. **`PlanReview` schema** (`tui/plan_review.py`): `verdict` (approve | needs_revision),
   `findings[{severity, issue, fix}]`, `missing_requirements[]`, `open_decisions[{decision,
   options, recommendation}]`, `check_issues[]`, `confidence`. Its own system prompt (plan
   reviewer, not debugger) and question. `consult_supervisors_parallel` gains a schema and
   prompt parameter so `/plan` reuses its parallel calls, agy write detection and notices.
   Merging: deduplicate findings by text, keep the highest severity, union the lists; the
   verdict is needs_revision if any reviewer says so. There is no arbiter call (the reports
   are lists, not competing diagnoses), which also removes the Neon consolidation step from
   `/plan`.
2. **Full review to the reviser:** `format_plan_review(review)` renders every finding
   (critical first), missing requirements, open decisions and check issues, with no cap.
   review.md gets the same text, plus each reviewer's raw report.
3. **Lenses:** see Decision 1. Selected lenses are listed in the review notice and in review.md.
4. **Template:** `## Requirements` goes after `## Goal` in every plan (a table: requirement |
   step(s) | test), and "Risks and open questions" asks for options, a recommendation and an
   owner per decision. When the requirements are long (≥ 150 words), a `## Design` heading
   (data model, contracts and invariants, security and governance controls) is required too.
5. **Gate:** after the revision, one read-only call (the first supervisor that answered)
   returns `PlanVerification {unaddressed[{item, severity, missing}]}` for the critical/high findings,
   missing requirements and check issues it is given, and every requirement. Anything
   unaddressed gets a targeted revision with only those items, and the revision is checked
   again. There are at most 2 such revisions (so at most 3 checks); then the plan is offered
   with the remaining items shown and added to review.md. Every check gets the original
   items, so a later revision that undoes a fix is caught. A finding the plan rejects with a
   reason that the requirements support counts as addressed (reviewers can be wrong); the
   reviser is told it may do that. If the checker changes files during its read-only call,
   the gate stops and says so. `chat.plan_verify: true` (false = off).
6. **Check lint** (`lint_check_command`, deterministic, no model) flags three things:
   - a bare `grep` gating `&&` (one with an unquoted pipe is exempt);
   - `terraform apply` / `bundle deploy` / `kubectl apply` / a `prod` target;
   - a cloud CLI that needs credentials (`terraform plan`, `databricks bundle validate`,
     `aws …` except `--version`).

   It is advisory: its findings go into the review revision's feedback and are shown before
   build, but they are not gate items (a `grep` that must find something is legitimate).
7. **Fixes:**
   - `plan_check_command` handles `\` continuations (a `\` inside a comment continues
     nothing), lines ending in `&&`, `||`, `|` or `;`, inline comments, and `# comment` lines
     inside the fence. Before, such a line ended the Check section and the check became
     "```sh".
   - review.md has an honest header.
   - Raw reports include the verify commands.
   - Plan-review requirements are clipped at 12,000 chars, not 3,000.
   - The PLAN.md overwrite question is asked at most once per `/plan`.
   - `chat.plan_model` restores both the model and its effort.

## Decisions (owner, 2026-12-11)
1. **Lenses: vendored and grouped.** Lungisi's 14 lenses (MIT) are copied into
   `src/atlas/review_lenses/`. Always-include lenses plus trigger matches are selected (cap
   `chat.plan_review_lenses`, default 7, Lungisi's own cap; platform lenses first;
   `conflicts_with` respected; a request under 150 words gets only the lenses it triggers),
   and their checklists and anti-patterns go into each supervisor's review prompt, so there
   are still 2 calls. Rejected: one call per lens (3–4× the cost), and reading the Lungisi
   folder in place (it ties Atlas to that repo on one machine).
2. **Gate: LLM coverage check**, as in Design 5 (`chat.plan_verify`, default true).
3. **`chat.plan_model`** (default null / omitted = the current chat model): `/plan` switches to it for
   the draft and revision turns through the same path as `/model`, then switches back.
4. **Evidence:** this session cannot use the owner's `claude`/`agy` logins (its shell is a
   Linux VM without them), so unit tests stub every model call. The owner reruns `/plan` on
   the data_dev spec on the Mac for the before/after evidence that prompt changes need.

## Tests (written first)
`tests/test_plan_review_upgrade.py`: PlanReview merge (dedupe, severity, verdict); the full
review reaches the revision prompt (nothing clipped); the gate runs a second revision only
for unaddressed items and stops after 2 rounds; continuation-aware `plan_check_command`;
`lint_check_command` cases; lens selection (always-include, triggers, cap, conflicts);
template headings (Requirements always, Design for long requirements); an honest review.md
header. Every model call is stubbed, as in `tests/test_plan_review_build.py`.

## Phase 2 (2026-12-12): tuning after the first real runs
The owner asked for these after comparing the 16:56 Atlas plan with Lungisi's fix-pass plan
(`claude/atlas-plan-review-upgrade-2026-12-11.md` in the project). Owner request: "Let's do this
fixes".

**What the runs showed**
- **The gate never converged.** It ran 3 checks and 2 revisions, and 16 items stayed open (4 high,
  8 medium, 4 low). The checker raised new medium and low points every round.
- **PLAN.md hid the open items.** It said nothing about them; they were only in review.md and
  on the screen.
- **The check did not run the riskiest tests.** It ran 4 of the 9 test files the
  `## Requirements` table names (backtest, maturity, manifest, card-number removal and
  versioning were missing), and no model call caught it.
- **The advice made the check vacuous.** The check lint and the plan prompt told the planner to
  write `! grep …`. That passes on an empty or missing folder, and it fails on a cluster policy
  that names serverless in order to deny it.
- **Lungisi's plan went deeper.** It covered same-name resends, a validated prefix, an orphan
  table, rebuildable gold snapshots, a switch-over checklist and metric thresholds. Its draft
  prompt includes the lens guidance, and its fix pass applies 20 fixes one by one.

**Design**
1. **Gate severity rule.** A targeted revision runs only while a critical or high item is open.
   That revision lists every open item, critical and high first, so medium and low items are
   fixed when it costs nothing. They never cause another round. The cap stays at 2 revisions.
2. **Review status in PLAN.md.** When the gate ends, Atlas appends `## Review status` to the
   plan, saved like any other plan (not when the checker changed files during its read-only
   check: then you read the plan first). It says one of three things:
   - "covers the review and the requirements";
   - the open items by severity, each with what is missing;
   - "not checked", with the reason.
3. **Requirements vs Check, without a model** (`missing_check_tests`). Every test file named in
   `## Requirements` must be run by `## Check`. A file counts as run when:
   - its path or name appears in the check;
   - a test-runner argument is a folder that contains it;
   - or the check runs a whole suite (`pytest` with no paths, `npm test`, `go test ./...`,
     `cargo test`, `make test`).

   Missing files go into the review revision's feedback and the notice shown before build. In
   the gate they count as a high item, because the check cannot prove those requirements.
4. **No more `! grep` advice.** The lint's grep message and the plan prompt's Check guidance
   point to a real assertion instead: a pytest on the output, or a policy test on generated
   config.
5. **Depth, without hard-coding a domain.**
   - (a) The selected lenses' `## Design heuristics` go into the planner's prompt, for the
     first draft only: revisions are steered by the review, and repeating the guidance would
     fill a small model's context. The reviewers still get the checklists and anti-patterns.
   - (b) The `## Design` heading asks for the following, which brings out resend, orphan,
     snapshot and cut-over handling for any data spec:
     - failure handling: late, duplicate, replayed, corrected or orphaned input, partial
       failure, re-runs and backfills;
     - how published outputs are rebuilt exactly;
     - rollout and switch-over.
6. **The check parser moved** from `ergonomics.py` to `plan_review.py` (`plan_check_command`,
   imported back by `ergonomics.py`), next to the command reader that `missing_check_tests`
   uses. That reader looks past runner prefixes (environment variables, `uv run`,
   `poetry run`, `npx`, `timeout`, `python -m`), follows `cd`, and understands `npm --prefix`
   and `make -C`. Shell `test` and `[` are not test runs.

**Not done**
- No second Claude reviewer by default. Owner decision (2026-12-12): Opus is called when it is
  needed, not by default (`/supervisors sonnet,neon-medium,opus` adds it for one session).
- No Lungisi-style section-by-section fix pass. Atlas keeps one whole-plan revision per round.

**Owner principles (2026-12-12)**
- Atlas plans any project, so nothing domain-specific is hard-coded: the lenses are chosen
  from what the request asks for, and the `## Design` heading names general concerns, not
  Databricks items.
- The core review lenses always ship with Atlas (`src/atlas/review_lenses/`).
- The planner is not always Gemma: `chat.plan_model`, or whatever the chat model is, drafts
  and revises, so the prompts are written for any model.
- Open question: should the core lenses (analyst, system-architect, test-engineer) review
  every `/plan`? Today they join only for requirements of 150 words or more, or when the
  request's words trigger them.

**Evidence**
- Unit tests stub every model, as before.
- The prompt changes need the owner's rerun of `/plan` on the data_dev spec.
- Tests: `tests/test_plan_review_upgrade.py` has the phase 2 cases (the gate severity rule,
  `## Review status`, `missing_check_tests` with runner prefixes and `cd`, the grep lint message,
  lens guidance in the first draft only).
- Fresh reviews: phase 1 had 4 Important findings, then 1 more on re-review; phase 2 had three
  rounds (2 Important, then 1, then none) and its Minor `make -C` point. All were fixed with
  tests.

## Fixes after the code review (2026-12-14)

A two-axis review (standards and spec) of the unpushed work found these; each has a test in
`tests/test_code_review_fixes.py` that failed before the fix.

- **`missing_check_tests` counted tests that don't run.** A plain text match on the path
  decided first, so `test -f tests/test_api.py`, `ls …` and `pytest --ignore=…` all "ran" the
  file (this also masked the phase 2 `test -f` fix). Now a test counts only when a runner is
  given it (or a folder holding it), when it is run directly (`python tests/test_a.py`,
  `python -m unittest …`, `./tests/test_a.py`, `node --test`), or when a whole-suite command
  covers it. Runners are language-aware: `pytest -q` covers `.py` tests only, `go test` Go
  tests, vitest/jest/mocha/playwright/cypress/`node --test`/`bun test` JS/TS tests; `npm test`,
  `npm run test:unit`, `make test` and test scripts may run anything. `--ignore` and a
  whole-file `--deselect` exclude. Wrappers are looked through: `uv run`, `uvx`, `pipx run`,
  `conda run`, `npx`, `pnpm exec` / `dlx` / `pnpm vitest`, `xvfb-run`, `timeout`,
  `bash -c '…'`. (The fresh review caught the first version dropping these forms.)
- **`~~~` fences** are read like ```` ``` ```` fences (the check, the section reader and the
  structure lint).
- **The lint looks through `VAR=value` prefixes** (`AWS_PROFILE=dev aws s3 ls` is flagged),
  and still reads them for the real-environment rule (`DEPLOY_ENV=prod pytest …` is flagged).
- **A pasted spec's headings were read as the plan's.** PLAN.md starts with
  `# Plan: {request}`; a spec with its own `## Requirements` or `## Check` came first, so the
  pre-build lint and the build's check read the spec. A request of several lines is now quoted
  under a title from its first line (`plan_file_header`); one-line requests are unchanged.
- **Ordinary words picked platform lenses** ("keyboard shortcuts" → Microsoft Fabric, "GitHub
  workflows" → Databricks, "composer" → GCP), and their design heuristics went into the first
  draft. A trigger in `review_lenses.COMMON_WORD_TRIGGERS` alone no longer picks its platform
  lens; it counts next to any other trigger of that lens or in a qualified form ("Vertex AI").
  The set holds only words that are ambiguous in ordinary requests; product names such as
  Cloud Run, Looker, Synapse or Purview still pick their lens alone. The vendored lens files
  are unchanged. The data_dev spec still gets the same 7 lenses.
- **A cap smaller than the core lenses dropped the platform lens.** Roles are dropped first;
  the order is unchanged when everything fits.
- **The coverage check could switch harness.** A reply records the bare model name; an
  agy-run `claude-opus-6-high` was then asked again on Claude Code.
  `models.harness_qualified_name` adds `agy:` / `claude:` when the bare name would resolve
  elsewhere.

- **The sandbox apply** (`apply_plan_sandbox`, not a `/plan` review item but found in the same
  pass) looked at your folder before the approval card and wrote after it. It now takes the
  changes again right before writing and applies nothing if the file set or the diff changed
  (an edit to a file you already agreed to overwrite included).

Fresh review (AGENTS.md step 6): round 1 found 3 Important (wrapper and package-manager forms
no longer counted, the ordinary-word list holding product names, `ENV=prod` no longer flagged)
and 4 Minor; all fixed with tests.

Not changed (owner's call, or needs real-harness evidence): the prompt and lens changes still
need the data_dev rerun on the Mac; the `/plan` review has no verify-commands field (the
escalation report has one).
