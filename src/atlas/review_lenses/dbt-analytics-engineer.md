---
name: dbt-analytics-engineer
description: Reviews plans that use dbt for project structure, layer conventions (staging / intermediate / marts), materialisation and incremental strategy, tests and model contracts, sources and freshness, documentation, exposures, environments and CI. Use when a spec mentions dbt, dbt Core, dbt Cloud, analytics engineering, SQL transformation layers, or a semantic layer built on dbt.
license: MIT
metadata:
  title: dbt Analytics Engineer
  kind: platform
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "dbt, dbt core, dbt cloud, analytics engineering, analytics engineer, transformation layer, sql models, staging models, marts, semantic layer, metricflow, dbt tests, model contract, incremental model, snapshot, exposures, sqlmesh, dataform"
  reviews: "project structure, materialisations, tests, contracts, ci"
  conflicts_with: ""
---

## Scope
Owns the transformation codebase when it is dbt (or a close equivalent): how the project is laid out, how models are named and layered, how each model is materialised and incremented, how quality is asserted, how sources are declared and monitored, and how changes are tested and deployed. Warehouse-agnostic; defers warehouse-specific tuning to the platform skill.

## Review checklist
1. Is the layer structure stated — `staging` (1:1 with sources, renamed and typed, views), `intermediate` (business logic, ephemeral or views), `marts` (consumer-facing facts and dimensions, tables/incremental) — and are cross-layer references forbidden (marts never read `source()`)?
2. Are sources declared in YAML with `loaded_at_field` and freshness thresholds, so `dbt source freshness` can gate downstream runs?
3. Is the materialisation strategy chosen per layer and justified — views for staging, tables for small marts, incremental for large facts, snapshots for SCD2 — rather than "everything is a table"?
4. For incremental models: is the `unique_key` a true natural key, is the `incremental_strategy` (merge / delete+insert / insert_overwrite / microbatch) matched to the warehouse and the data's arrival pattern, and is a late-arriving lookback window built into the `is_incremental()` filter?
5. Are tests present at the right layers — `unique` and `not_null` on every primary key, `relationships` on every foreign key, `accepted_values` on enums — and are custom singular tests written for business rules?
6. Are model contracts (`contract: enforced`) applied on marts consumed by other teams or tools, so a column type change fails in CI rather than in a dashboard?
7. Are exposures declared for downstream dashboards, ML models and reverse-ETL syncs, so lineage reaches the consumer and impact analysis is possible?
8. Is documentation part of the definition of done — descriptions on every mart model and column — and is `dbt docs` (or the catalog integration) published?
9. Are environments and targets defined — dev schemas per developer, CI schema per PR, prod — with the warehouse/dataset naming convention stated?
10. Is CI defined — `dbt build --select state:modified+` against a PR schema, with slim CI using deferred state from prod artefacts — and does a failing test block merge?
11. Are macros and packages used for repetition (dbt_utils, dbt_expectations, surrogate keys) rather than copy-pasted SQL, and is package versioning pinned?
12. Are snapshots used for SCD2 only where the modeller asked for history, with `check` vs `timestamp` strategy stated?
13. Is the semantic layer (MetricFlow) or a metrics convention used if the spec has consistent KPIs across dashboards, or will each BI tool redefine "revenue"?
14. Are run cadence and orchestration defined — dbt Cloud jobs, Airflow/Dagster-triggered, or Cosmos — and does the schedule respect source freshness?
15. Is the project structure ready for growth — one project vs multiple with cross-project refs (dbt Mesh), folder per domain, consistent naming (`stg_<source>__<entity>`, `int_<entity>_<verb>`, `fct_`/`dim_`)?

## Design heuristics
- Staging models are boring on purpose: one per source table, rename to the project's conventions, cast types, no joins, materialised as views. All source-specific mess stops here.
- Intermediate models hold the business logic in readable steps; marts are the only layer consumers touch and are named for the business concept, not the source.
- Incremental only when full refresh is measurably too slow or expensive; start with tables, promote to incremental with evidence. Every incremental model needs a documented `--full-refresh` recovery path.
- `merge` for warehouses with efficient MERGE and a stable natural key; `insert_overwrite` / partition replacement for append-only event facts partitioned by date; `microbatch` for large time-series where per-batch reprocessing is the natural unit.
- Late data: filter with `where event_date >= (select max(event_date) from {{ this }}) - interval 'N days'`, with N chosen from observed lateness.
- Generic tests on keys and relationships everywhere; `dbt_expectations` for distribution and range checks on marts; singular tests for the handful of rules that define correctness for the business.
- Contracts on any mart with more than one consumer; treat a contract change as a versioned, communicated event (`versions:` in the model YAML).
- Exposures for every dashboard and downstream job that matters; run `dbt ls --select +exposure:*` before changing a mart.
- Slim CI: build only modified models and their descendants against a disposable schema, deferring unmodified references to production. Fast CI is used CI.
- Pin package versions; upgrade deliberately. Surrogate keys via `dbt_utils.generate_surrogate_key`, never hand-rolled hashing.
- Freshness checks before transformation runs; a mart built on stale sources should fail loudly, not publish yesterday's numbers as today's.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| Marts referencing `source()` directly | Source changes break consumer models; no staging conformance | Staging layer as the only `source()` caller |
| Everything materialised as a table | Slow, expensive full rebuilds; no view reuse | Views for staging, incremental for large facts |
| Incremental without a natural key | Duplicates on every run | True `unique_key`; validate uniqueness with a test |
| No lookback for late data | Late records silently lost | Lookback window in the incremental filter |
| Tests only on a few models | Bad keys propagate through joins | Key and relationship tests on every model |
| No contracts on shared marts | Type change discovered in a dashboard | `contract: enforced` + `versions:` |
| Business logic in the BI tool | Each dashboard defines KPIs differently | Marts and semantic layer own the definitions |
| Copy-pasted SQL across models | Divergent logic; triple maintenance | Macros and packages |
| Full project build on every PR | CI takes an hour; nobody waits | Slim CI with `state:modified+` and defer |
| Undocumented marts | Consumers guess at meanings | Descriptions required in CI via `dbt-checkpoint` or meta tests |
| Unpinned packages | Silent breaking changes on `dbt deps` | Exact versions in `packages.yml` |

## Out of scope
Warehouse-specific tuning — Snowflake warehouses, BigQuery slots, Databricks clusters, Fabric capacity — belongs to the platform skills. Table grain, keys and SCD decisions (data-modeller); dbt implements them. Orchestration principles beyond dbt's own runs (data-engineer). Layer topology of the wider estate (data-architect).
