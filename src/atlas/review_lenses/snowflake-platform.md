---
name: snowflake-platform
description: Reviews plans that target Snowflake for virtual warehouse sizing and workload separation, micro-partition and clustering strategy, RBAC and masking, Snowpipe / Streams / Tasks / Dynamic Tables pipeline choices, credit cost control, and Snowpark and Cortex usage. Use when a spec mentions Snowflake, Snowpipe, Snowpark, Dynamic Tables, Streams and Tasks, Cortex or virtual warehouses.
license: MIT
metadata:
  title: Snowflake Platform Specialist
  kind: platform
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "snowflake, snowpipe, snowpark, virtual warehouse, dynamic table, dynamic tables, streams and tasks, snowflake task, cortex, zero-copy clone, time travel, fail-safe, micro-partition, clustering key, search optimization, snowsight, snowflake marketplace, secure share, data sharing"
  reviews: "warehouse design, storage layout, security, pipelines, cost"
  conflicts_with: "databricks-platform, microsoft-fabric-platform"
---

## Scope
Owns the Snowflake-specific decisions: how compute is separated and sized, how large tables are laid out, how access and masking are governed through roles, which pipeline primitive runs each transformation, and where the credits will go. Assumes architecture and model are decided; checks that Snowflake is used the way it bills and performs best.

## Review checklist
1. Are virtual warehouses separated by workload (load, transform, BI/ad-hoc, data science) so a heavy transform never contends with dashboards, and is each sized with a starting point and a scaling rule?
2. Are `AUTO_SUSPEND` (60 seconds or less for bursty work) and `AUTO_RESUME` set on every warehouse? Are multi-cluster warehouses used only where concurrency, not raw speed, is the problem?
3. Are resource monitors defined per warehouse or account with credit quotas and notify/suspend actions? A plan without resource monitors has no cost ceiling.
4. For multi-terabyte tables: is a clustering key proposed only where query pruning is demonstrably poor, on low-to-medium cardinality columns in WHERE/JOIN predicates? Clustering small tables wastes credits on automatic re-clustering.
5. Is Search Optimization Service considered for point-lookup or selective-filter patterns on large tables, and is its cost acknowledged?
6. Is the pipeline primitive chosen per transformation — Dynamic Tables (declarative, default for standard flows), Streams + Tasks (imperative CDC with procedural logic), Snowpipe / Snowpipe Streaming (continuous file or row ingestion) — with `TARGET_LAG` values set per layer?
7. Are Tasks resumed after creation, scheduled with `WHEN SYSTEM$STREAM_HAS_DATA` where stream-driven, and does the DAG avoid views between Dynamic Tables?
8. Is RBAC designed with functional roles (analyst, engineer) inheriting from access roles per database/schema, granted to groups via SSO/SCIM, with `ACCOUNTADMIN` locked down to break-glass?
9. Are masking policies applied to PII columns and row access policies for tenant or regional isolation, rather than duplicated filtered views?
10. Are Time Travel retention (default 1 day; up to 90 on Enterprise) and Fail-safe understood as storage cost, and set per table type — transient tables for staging to avoid both?
11. Is data loading done in bulk with appropriately sized files (100–250 MB compressed) via `COPY INTO` or Snowpipe, not row-by-row inserts?
12. Is external data via Iceberg tables, external tables or Marketplace shares considered before copying data in?
13. Is dbt (or another SQL transformation framework) the transformation layer, and does it use `transient` and `incremental`/`dynamic_table` materialisations appropriately?
14. Is credit consumption observable from day one — `ACCOUNT_USAGE` views queried, warehouses tagged with `QUERY_TAG`/object tags, a cost dashboard planned?
15. If Snowpark or Cortex AI is proposed: is the per-token / per-call cost estimated and are the current `AI_*` function names used (not the deprecated `COMPLETE`, `SUMMARIZE`, `CLASSIFY_TEXT`)?

## Design heuristics
- One warehouse per workload class, starting X-Small or Small; scale *up* for slow single queries, scale *out* (multi-cluster) for queued concurrency. Never share the BI warehouse with loads.
- `AUTO_SUSPEND = 60` and resource monitors with a suspend action on every warehouse — these two settings prevent the majority of Snowflake bill surprises.
- Let micro-partitioning work: load data roughly sorted by the common filter column and skip explicit clustering until pruning statistics prove it is needed.
- Dynamic Tables as the default transformation primitive: declare the query, set `TARGET_LAG` tighter at the top of the DAG and looser downstream, and let Snowflake manage refresh. Streams + Tasks only for logic a declarative query can't express.
- Transient tables for staging and intermediate layers (no Fail-safe, minimal Time Travel); permanent tables with appropriate retention for curated layers only.
- RBAC as a hierarchy: object access roles → functional roles → users/groups. Grant future privileges at the schema level so new tables inherit access.
- Masking and row-access policies attached once to the governed table; every consumer sees the right view of one copy.
- `COPY INTO` from a stage with files sized 100–250 MB compressed; Snowpipe for continuous arrival; Snowpipe Streaming when row latency matters.
- Zero-copy clones for dev/test environments and for pre-deploy validation of transformations — clone, run, compare, drop.
- Query tag every workload and pipe `ACCOUNT_USAGE.QUERY_HISTORY` and `WAREHOUSE_METERING_HISTORY` into a cost dashboard in the first sprint.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| One warehouse for everything | Loads queue behind dashboards and vice versa | Warehouse per workload class |
| `AUTO_SUSPEND` at 10 minutes or unset | Paying for idle compute all day | 60 seconds; rely on `AUTO_RESUME` |
| No resource monitors | Unbounded credit burn | Monitors with notify at 75%, suspend at 100% |
| Clustering keys on every large table | Re-clustering credits with no pruning gain | Cluster only when `SYSTEM$CLUSTERING_INFORMATION` shows poor depth |
| Row-by-row INSERTs from an application | Slowest and most expensive load path | Stage files + `COPY INTO` / Snowpipe |
| Permanent tables for staging | Time Travel and Fail-safe storage for disposable data | Transient tables |
| Filtered views per tenant instead of policies | View sprawl; policy drift | Row access policies on one table |
| Granting to individual users | Unmanageable; audit nightmare | Grant to roles; roles to SSO groups |
| Tasks created but never resumed | Pipeline silently never runs | `ALTER TASK ... RESUME`; verify with `TASK_HISTORY` |
| `SELECT *` in Dynamic Tables | Upstream schema change breaks the DT | Explicit column lists |
| Views between Dynamic Tables in a DAG | Not supported; refresh fails | DT → DT directly |
| Deprecated Cortex function names | Will be removed | `AI_COMPLETE`, `AI_CLASSIFY`, `AI_EXTRACT` etc. |

## Out of scope
Whether Snowflake is the right platform versus Databricks or Fabric — if the spec includes more than one, the conflict is surfaced for a human decision. Grain and keys (data-modeller). Layer topology (data-architect). Generic pipeline principles (data-engineer). dbt project structure (dbt-analytics-engineer), though this lens does check the Snowflake-specific materialisation configs.
