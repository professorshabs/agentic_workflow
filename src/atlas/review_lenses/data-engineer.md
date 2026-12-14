---
name: data-engineer
description: Reviews plans for pipeline orchestration, idempotency, incremental and backfill strategies, late and duplicate data handling, scheduling, SLAs, observability and cost of data movement. Use when a spec involves ETL/ELT pipelines, ingestion, streaming, orchestration tools like Airflow or Dagster, or moving data between systems on a schedule.
license: MIT
metadata:
  title: Data Engineer
  kind: role
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "pipeline, etl, elt, ingestion, ingest, airflow, dagster, prefect, orchestration, dag, spark, kafka, streaming, batch, backfill, incremental, watermark, cdc, debezium, fivetran, airbyte, deduplication, late arriving, sla, data quality, freshness"
  reviews: "orchestration, idempotency, incremental loads, failure handling, observability"
  conflicts_with: ""
---

## Scope
Owns how data actually moves and transforms in production: the orchestration, the incremental logic, what happens on failure and re-run, how late and duplicate records are handled, and how the team knows a pipeline is healthy. The data architect says what should flow where; this lens checks that it can run reliably every day.

## Review checklist
1. Is every pipeline idempotent — can any run be repeated for the same window without creating duplicates or double-counting? If the plan uses INSERT without a merge/replace-partition strategy, it is not.
2. Is the incremental strategy stated per source — full refresh, high-watermark on a reliable column, CDC — and is the watermark column actually monotonic and non-null at the source?
3. Is backfill a first-class operation: can the team re-run a date range on demand, and does the design (partitioned by load date, parameterised windows) make that cheap?
4. How are late-arriving records handled — lookback windows, reprocessing recent partitions, or an explicit "we accept loss after N days"?
5. How are duplicates detected and resolved — at source, in staging by natural key + latest timestamp, or never?
6. Is the orchestration tool chosen with a reason, and are dependencies between tasks explicit rather than time-based ("runs at 3am because upstream is usually done by 2")?
7. What happens on failure at each stage — retry policy, alerting, partial-write cleanup, downstream blocking? Does a failed task leave a half-loaded partition?
8. Are SLAs stated per dataset (freshness, completeness) and is there monitoring that checks them rather than just checking the job ran?
9. Is schema drift handled — new columns, type changes, dropped fields — with a defined behaviour (fail loudly, auto-evolve with alert, quarantine)?
10. Are data-quality checks placed at stage boundaries with a defined failure action, and are they part of the pipeline code rather than a separate manual process?
11. Is the cost of the movement considered — egress, API rate limits, compute for reprocessing, storage for raw retention?
12. Is secret and credential handling for every source connector specified (secret manager, rotation)?
13. For streaming: exactly-once vs at-least-once semantics stated, consumer lag monitored, checkpointing and replay covered?

## Design heuristics
- Partition landing and staging tables by load date or event date and write with replace-partition or MERGE semantics; idempotency then falls out of the design.
- Parameterise every pipeline by a time window from the start. A pipeline that only knows "now" cannot be backfilled.
- Extract raw first, transform second; keep the extraction dumb and reliable and put the intelligence in transformations that can be re-run.
- Use data-driven dependencies (sensors on upstream partitions, asset-based orchestration) over clock-driven schedules wherever possible.
- Lookback windows for late data: reprocess the last N partitions each run, sized to the observed lateness distribution plus margin.
- Deduplicate deterministically: natural key + a stated tie-breaker (latest updated_at, then source sequence). Document the rule next to the code.
- Treat quality checks as gates: fail the stage, quarantine the offending rows, or alert-and-continue — chosen deliberately per check.
- Instrument by dataset, not by job: rows in, rows out, freshness, check results. A green DAG with an empty table is a failure.
- Prefer managed connectors for commodity SaaS sources; write custom extraction only where the connector's semantics don't fit.
- Design for replay: raw retention plus parameterised transforms mean any bug can be fixed by re-running, never by patching data by hand.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| Append-only loads without dedup | Every retry doubles the data | Replace-partition or MERGE on natural key |
| Watermark on `updated_at` the source doesn't reliably set | Silent data loss | Verify the column; fall back to CDC or full refresh |
| Schedule-based dependencies | Race conditions when upstream is slow | Sensors / asset dependencies |
| No backfill path | Historical fixes need bespoke scripts | Window-parameterised pipelines from day one |
| Quality checks in a separate notebook | Never run before data is consumed | Checks in the pipeline with failure actions |
| Monitoring "job succeeded" only | Empty or stale tables pass green | Row-count, freshness and reconciliation metrics |
| Hand-patching production data | Untracked; recurs on next run | Fix the transform, replay from raw |
| Streaming a daily report feed | Cost and complexity with no latency need | Batch; match pattern to consumer latency |
| Credentials in DAG code | Leak in version control | Secret manager references |
| One giant DAG for everything | One failure blocks all datasets | DAG per domain/dataset group with explicit cross-deps |

## Out of scope
Layer topology and ownership (data-architect). Table grain and keys (data-modeller). Platform-specific mechanics — Delta/Unity Catalog, BigQuery/Dataflow, Snowpipe/Tasks, Fabric pipelines, dbt materialisations — belong to the respective platform skills; this lens covers the pipeline principles they must all satisfy.
