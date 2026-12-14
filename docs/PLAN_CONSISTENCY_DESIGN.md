# `/plan` consistency upgrade (Phase 3): reaching ≥85/100 reliably across specs

Status: **built (2026-12-14)** on branch `feat/plan-consistency-phase3` (after committing
Phase 1 & Phase 2 on `feat/plan-review-upgrade`, commit `4741a72`).
Builds on Phase 1 & Phase 2 in [PLAN_REVIEW_UPGRADE_DESIGN.md](PLAN_REVIEW_UPGRADE_DESIGN.md).

## 1. Why

Comparing Atlas and Lungisi across the December 11 runs showed that Phase 1 lifted Atlas's
`PLAN.md` from **55.0 → 77.5 / 100**, and Phase 2 closed the biggest convergence gaps
(severity-only gate retries, `missing_check_tests`, `! grep` removal, `## Review status`).
Five generator-level weaknesses still prevent Atlas from hitting **≥85/100 consistently**
(high mean and low variance across different specs):

1. **Deterministic checks stop at `## Check`.** `missing_check_tests` scans `## Requirements`
   but not `## Files`; `lint_check_command` ignores live-cloud commands (`terraform plan`,
   `databricks bundle validate`) in the `## Requirements` test column; `## Check` shell syntax
   is never checked (`bash -n`); duplicate headings, out-of-order phases, and stale dates pass
   silently.
2. **Verification checks *presence*, not *logical soundness*.** `_VERIFIER_SYSTEM` accepts
   anything "concrete" for a gate item, so inverted formulas, impossible timestamp fixtures,
   or cross-section contradictions (e.g., "no PII reaches Bronze" in `## Design` vs. "mask PII
   in Silver" in `## Steps`) can pass unchecked.
3. **Whole-plan retries stall on small local models.** When Gemma 12B fails to resolve
   `critical`/`high` items in Round 1, retrying Gemma 12B with the same whole-plan rewrite in
   Round 2 compresses away details instead of converging.
4. **Single-reviewer silent degradation.** In both Dec 11 runs, `neon-medium` errored
   (empty stdout, then 429 quota), quietly collapsing `/plan` to one reviewer (Sonnet).
5. **No multi-domain eval suite.** Judging prompt/gate edits on one Databricks spec risks
   overfitting and cannot measure whether Atlas hits ≥85/100 across backend, frontend, ML,
   ambiguous, and small-fix specs.

## 2. Goals

- **G1 — Zero-token structural floor:** Catch broken shell syntax (`bash -n`), missing test
  coverage across *both* `## Requirements` and `## Files`, live-cloud commands in
  `## Requirements`, duplicate headings, out-of-order phases, and incomplete open decisions
  deterministically before any build is offered.
- **G2 — Adversarial invariant & contradiction auditing (0 extra calls):** Inside the existing
  `verify_plan_revision` call, actively try to break every formula, inequality, timestamp
  boundary, join cardinality, and negative test with a counterexample, and flag cross-section
  contradictions as `critical`/`high`.
- **G3 — Escalate on stall:** When a local chat model (`gemma`) still has open `critical`/`high`
  items entering a gate revision, automatically escalate that revision to an optional
  configured harness model (`chat.plan_escalate_model`), then restore the original model/effort.
- **G4 — Resilient ≥2-reviewer panel:** Support harness-only `chat.supervisor_fallbacks` so an
  `agy` empty-stdout or 429 error fails over cleanly instead of silently running solo.
- **G5 — Tight prompt hygiene:** Inject today's ISO date, require a concise `### Invariants`
  list under `## Design` for ≥150-word specs, require explicit `[Assumed — confirm with <owner>]`
  tags on unconfirmed defaults, require ≥2 options in `## Approach`, and drop unmapped
  `## Practices`.
- **G6 — Multi-domain eval harness:** Ship 6 diverse golden specs + an offline/opt-in-live
  scorer targeting **Mean ≥ 85, Min ≥ 80, 0 critical invariant bugs, 0 deterministic lint
  failures**.

## 3. Non-goals

- Lungisi-style 20+ call section-by-section rewriting (Atlas stays fast and compact; escalate
  the model on stall instead).
- Silent OpenRouter fallback for supervisors (standing rule 2: harness-first; OpenRouter only
  when explicitly chosen).
- Embedding raw reviewer essays into `PLAN.md` (they remain in `.atlas/artifacts/review.md`).
- Changing the sandbox build / apply mechanics.

## 4. Approaches Considered

| Decision Area | Option A (Chosen) | Option B (Rejected) | Why Option A |
|---|---|---|---|
| **Invariant & contradiction checking** | Extend existing `verify_plan_revision` schema & prompt with `broken_invariants[]` and `contradictions[]` (same single call). | Add a separate 3rd LLM stage ("Counterexample Auditor") after verification. | Same detection power with zero extra latency/token cost per gate round. |
| **Handling 12B revision stalls** | Escalate stalled Round-2+ gate revisions to `chat.plan_escalate_model` (frontier harness), restoring model/effort afterward. | Port Lungisi's per-section AST rewriter to Atlas. | Avoids Lungisi's cross-section drift & 10+ call overhead while directly curing 12B compression loss. |
| **Reviewer 429 / empty-output resilience** | Ordered harness fallback map `chat.supervisor_fallbacks` inside `run_supervisors_structured`. | Hardcode a second Claude model (`[sonnet, opus]`) in `chat.supervisors`. | Zero extra cost on healthy runs; fails over only when a supervisor errors. |
| **Measuring ≥85% consistency** | 6-spec multi-domain benchmark with offline deterministic scorer (CI) + opt-in `ATLAS_PLAN_EVAL=1` live scorer. | Continue ad-hoc manual runs on the Databricks spec alone. | Prevents overfitting and guards small tasks against over-engineering. |

## 5. Implementation Plan (Small Tasks)

> **Prerequisite:** Commit the existing Phase 1 & Phase 2 `/plan` upgrade (`PLAN_REVIEW_UPGRADE_DESIGN.md`, `plan_review.py`, `review_lenses/`, tests) on a clean `feat/` branch before starting Phase 3.

### Task 1 — Expand deterministic plan lint & test-graph closure
- **Files:**
  - `src/atlas/tui/plan_review.py`:
    - Add `check_shell_syntax(check: str) -> str | None` using `bash -n` (offline, 5s timeout, no-op if `bash` missing).
    - Extend `missing_check_tests(plan_text)` to union test files from both `## Requirements` and `## Files`.
    - Add `lint_requirements_tests(plan_text) -> list[str]` to flag live-cloud / mutating / `grep` commands in the `Test` column of `## Requirements`.
    - Add `lint_plan_structure(plan_text) -> list[str]` checking duplicate normalized headings, non-monotonic phase/step numbers, and open decisions missing options or owner/decider.
  - `src/atlas/tui/ergonomics.py`:
    - Wire new checks into `_plan_lint` and treat `check_shell_syntax` + `missing_check_tests` + duplicate headings as `high` gate items inside `_check_revision`.
- **Tests:** `tests/test_plan_consistency.py` — unit tests for `bash -n` syntax errors, `## Files` + `## Requirements` union, cloud commands in `## Requirements`, duplicate headings, phase ordering, and open-decision completeness.
- **Proof command:**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests/test_plan_consistency.py -k "lint or structure or syntax"
  ```

### Task 2 — Adversarial invariant & contradiction checks in `verify_plan_revision`
- **Files:**
  - `src/atlas/tui/plan_review.py`:
    - Extend `PlanVerification` with `broken_invariants: list[UnaddressedItem]` and `contradictions: list[UnaddressedItem]` (default empty lists for backwards compatibility).
    - Update `_VERIFIER_SYSTEM` to: (a) check every formula, inequality, timestamp boundary, join cardinality, and negative test via counterexample construction; (b) flag conflicting rules across sections; (c) keep the blocking checklist frozen to `items_to_check` + spec requirements (never invent new medium/low polish on later rounds).
  - `src/atlas/tui/ergonomics.py`:
    - Merge `broken_invariants` and `contradictions` into `open_items` in `_check_revision` (minimum severity `high`, `critical` for inverted formulas/leakage) so they block approval and appear under `## Review status`.
- **Tests:** `tests/test_plan_consistency.py` — stubbed verifier returning a counterexample / contradiction triggers another revision even when `unaddressed` is empty, and shows up in `## Review status`.
- **Proof command:**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests/test_plan_consistency.py -k "invariant or contradiction"
  ```

### Task 3 — Escalate stalled gate revisions (`chat.plan_escalate_model`)
- **Files:**
  - `src/atlas/config_loader.py`: validate `chat.plan_escalate_model` (optional non-empty string).
  - `config/harness.yaml`, `src/atlas/defaults/harness.yaml`: add commented/default `plan_escalate_model: ""` (or owner-approved default, see §6).
  - `src/atlas/tui/ergonomics.py`: in `_check_revision`, when `revisions >= 1` (a `critical`/`high` item survived the first revision) and `chat.plan_escalate_model` is set and differs from the active driver, switch to it via `/model`, run the targeted revision, and restore original driver + effort in `_release_plan_model`.
- **Tests:** `tests/test_plan_consistency.py` — verify escalation triggers only on stall, switches model, passes open items + invariants, and restores previous driver and effort (including on failure/cancellation).
- **Proof command:**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests/test_plan_consistency.py -k "escalate"
  ```

### Task 4 — Resilient reviewer fallback chain (`chat.supervisor_fallbacks`)
- **Files:**
  - `src/atlas/config_loader.py`: validate `chat.supervisor_fallbacks` (mapping of `str -> list[str]`, harness models only).
  - `config/harness.yaml`, `src/atlas/defaults/harness.yaml`: document `supervisor_fallbacks: {}` (or owner-approved mapping, see §6).
  - `src/atlas/tui/supervisors.py`: in `run_supervisors_structured`, accept optional `fallbacks: dict[str, list[str]]`; when a supervisor raises or returns invalid JSON, try the first fallback not already in `selected`, appending the failover reason to `run.notices`.
  - `src/atlas/tui/plan_review.py`, `src/atlas/tui/ergonomics.py`: thread `chat.supervisor_fallbacks` into `review_plan_parallel` and `verify_plan_revision`.
- **Tests:** `tests/test_plan_consistency.py` — failing `agy` supervisor falls back cleanly to configured backup; skips models already in the panel; records notice in `review.md`.
- **Proof command:**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests/test_plan_consistency.py -k "fallback"
  ```

### Task 5 — Prompt hygiene: date injection, `### Invariants`, `[Assumed]`, Option 2, mapped `## Practices`
- **Files:**
  - `src/atlas/tui/ergonomics.py`:
    - Inject `Today's date: YYYY-MM-DD` into `_PLAN_PROMPT`.
    - Require ≥2 concrete options in `## Approach` (and instruct `_REVIEW_FEEDBACK` / `_GATE_FEEDBACK` not to drop Option 2 on revision).
    - Require `## Practices` to cite the step/design item applying each practice and omit irrelevant ones.
    - For ≥150-word specs, require a `### Invariants` bullet list under `## Design` and `[Assumed — confirm with <owner>]` tags on unconfirmed business defaults.
- **Tests:** `tests/test_plan_consistency.py` — assert prompt rendering for short vs. long specs includes date, invariants rule, assumption rule, and mapped-practices rule.
- **Proof command:**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests/test_plan_consistency.py -k "prompt"
  ```

### Task 6 — Multi-domain 6-spec Plan Eval Suite & Scorer
- **Files:**
  - `evals/plan_eval/specs/`:
    - `01_databricks_fraud.md` (regulated batch data platform)
    - `02_payments_api_refactor.md` (brownfield service refactor + SLA/auth)
    - `03_fullstack_dashboard.md` (Next.js + FastAPI + E2E/a11y)
    - `04_ml_training_pipeline.md` (ML training + leakage/drift)
    - `05_ambiguous_client_brief.md` (underspecified brief -> blocking decisions)
    - `06_small_cli_bugfix.md` (small 3-file fix -> conciseness check)
  - `evals/plan_eval/scorer.py` + `scripts/eval_plans.py`:
    - Offline deterministic rubric checks (structure, test closure, check/requirements lint, `bash -n`, length cap for small specs).
    - Opt-in live runner (`ATLAS_PLAN_EVAL=1`) executing `/plan` on the owner's harnesses and scoring against the 8-criterion rubric (pass bar: **Mean ≥ 85, Min ≥ 80, 0 critical invariant bugs, 0 lint errors**).
- **Tests:** `tests/test_plan_eval_scorer.py` — offline tests running `scorer.py` on synthetic good/bad plans (zero live model calls).
- **Proof command:**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider tests/test_plan_eval_scorer.py
  ```

### Final Verification (Definition of Done)
```bash
ruff --no-cache check .
mypy src/ --ignore-missing-imports --no-incremental --cache-dir=/dev/null
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider
```
Plus an owner-approved live before/after run (`ATLAS_PLAN_EVAL=1`) on the Mac covering `01_databricks_fraud.md` and at least 2 other specs (tokens, cost, convergence rounds, and 8-criterion scores).

## 6. Owner Decisions (2026-12-14)

1. **`chat.plan_escalate_model`:** `sonnet` in `config/harness.yaml` (omitted in packaged defaults).
2. **`chat.supervisor_fallbacks`:** `sonnet: [neon-medium]` in `config/harness.yaml` (omitted in packaged defaults).
3. **Commit boundary:** Committed Phase 1 + Phase 2 first on `feat/plan-review-upgrade` (`4741a72`), then implemented Phase 3 on `feat/plan-consistency-phase3`.

## 7. Risks

- **Prompt/schema edits are behavior code:** Changing `_VERIFIER_SYSTEM` and `_PLAN_PROMPT` can cause over-triggering (false-positive counterexamples) or verbosity on tiny specs. Mitigated by Task 6's `06_small_cli_bugfix.md` conciseness spec and before/after live runs on the Mac.
- **Reviewer fallback cost:** Failing over from `neon-medium` to `opus` increases latency/usage when `agy` quota is exhausted; clearly surfaced via a notice in chat and `review.md`.
- **`bash -n` portability:** Only validates POSIX/bash syntax, not fish/zsh-specific idioms; skipped cleanly if `bash` is not on `PATH`.
