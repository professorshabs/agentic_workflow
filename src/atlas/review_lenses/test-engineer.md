---
name: test-engineer
description: Reviews technical plans for testability, acceptance criteria, test strategy across the pyramid, data-quality assertions, CI gates and release verification. Always applied to every spec-to-plan run and injected in full into the first draft so a test strategy exists from the start rather than being bolted on.
license: MIT
metadata:
  title: Test Engineer
  kind: role
  tier: medium
  version: "1"
  always_include: "true"
  triggers: "test, testing, qa, quality, acceptance criteria, ci, cd, pipeline, regression, coverage, uat, validation"
  reviews: "acceptance criteria, test strategy, data quality, ci gates, release verification"
  conflicts_with: ""
---

## Scope
Owns the answer to "how will we know this works, and how will we know when it stops working?" Covers acceptance criteria per requirement, the test pyramid for code, data-quality assertions for pipelines, CI/CD gates, environments and test data, and release verification. Does not decide the architecture or the data model — it checks that they are verifiable.

## Review checklist
1. Does every functional requirement in the spec have at least one acceptance criterion that a tester could execute without asking the author what they meant? Flag any "should work correctly".
2. Is there a stated test strategy with layers — unit, contract/integration, end-to-end — and a rough proportion? A plan with only E2E tests will be slow and flaky; one with only unit tests will not catch integration bugs.
3. For every external integration (API, queue, database, third-party service): how is it tested in isolation (contract tests, fakes) and how is the real integration verified?
4. For every data pipeline or transformation: what data-quality assertions run (row counts, uniqueness, not-null, referential integrity, freshness, distribution drift), and what happens when one fails — alert, quarantine, or halt?
5. Where does test data come from? Synthetic, anonymised production, or fixtures? Is PII in test environments addressed?
6. Are the non-functional requirements testable, and is there a plan to test them (load test targets, chaos/failure injection, security scanning)?
7. Are CI gates named — what must pass before merge, before deploy to staging, before deploy to production?
8. Is there a rollback verification: how do we confirm a rollback actually restored service?
9. Are environments enumerated, and is parity with production stated (same infra shape, seeded data, feature flags)?
10. Are edge cases and failure paths in the plan, or only the happy path? Empty inputs, duplicates, late-arriving data, timeouts, partial failures, concurrent writers.
11. Is observability treated as a test surface — can the team assert on logs/metrics in tests, and are alerts themselves tested?

## Design heuristics
- Write acceptance criteria in Given/When/Then or as a checklist of observable outcomes before implementation starts. They are the contract between spec and plan.
- Testing pyramid by default: many fast unit tests, a moderate number of integration/contract tests, few end-to-end journeys. Invert it only for UI-heavy products with thin logic.
- Contract tests at every service boundary — consumer-driven where the consumer is known. They catch the breaking changes E2E tests find too late.
- For data work, treat assertions as code shipped with the pipeline: schema tests, referential tests, freshness SLAs, and reconciliation against source counts.
- Make failures loud and specific: a failed test or assertion should name the requirement it protects.
- Test the failure modes the architect designed: kill the dependency, return a 500, delay the response, send a duplicate. If it isn't tested, it isn't a feature.
- Prefer deterministic tests: control time, randomness and external calls. Flaky tests erode trust faster than missing tests.
- Every plan gets a "Definition of Done" that includes: tests passing in CI, data assertions green on a production-like dataset, and a documented manual verification for anything that cannot be automated yet.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| "Testing" as a final sprint | Bugs found when they are most expensive to fix | Tests written with each feature; acceptance criteria before code |
| Only end-to-end tests | Slow, flaky, hard to localise failures | Pyramid: push checks down to the cheapest layer that can catch them |
| Mocking the database in every test | Real SQL behaviour never exercised | Integration tests against a containerised real database |
| No data-quality checks in pipelines | Bad data propagates silently to reports | Assertions per stage with a defined failure action |
| Production data copied to test | PII exposure; compliance breach | Synthetic or anonymised fixtures with referential consistency |
| Coverage percentage as the goal | Encourages tests that assert nothing | Coverage of *requirements and risks*, not lines |
| Untested rollback | The one time you need it, it doesn't work | Rollback rehearsed in staging as part of the release checklist |
| Alerts nobody has fired on purpose | Alerting rules rot silently | Alert tests in CI or a scheduled synthetic failure |

## Out of scope
Choosing the architecture (software-architect), designing the schema (data-modeller), tuning the platform (platform skills), designing the UI (ui-ux-designer). This lens only asks whether each of those decisions is verifiable and how.
