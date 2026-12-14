---
name: databricks-platform
description: Reviews plans that target Databricks for Unity Catalog governance, Delta Lake table design, medallion layout, compute and cluster policy, Delta Live Tables / Lakeflow pipelines, Photon and serverless cost, streaming foot-guns and workspace organisation. Use when a spec mentions Databricks, Delta Lake, Unity Catalog, DLT, Lakeflow, Spark on Databricks or Databricks SQL.
license: MIT
metadata:
  title: Databricks Platform Specialist
  kind: platform
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "databricks, delta lake, delta table, unity catalog, dlt, delta live tables, lakeflow, photon, databricks sql, dbsql, workflows, asset bundle, dab, mlflow, liquid clustering, auto loader, autoloader, structured streaming, spark"
  reviews: "governance, table design, compute, pipelines, cost"
  conflicts_with: "snowflake-platform, microsoft-fabric-platform"
---

## Scope
Owns the Databricks-specific decisions: how the lakehouse is governed in Unity Catalog, how Delta tables are laid out and maintained, which compute runs what, how pipelines are built (DLT/Lakeflow vs jobs vs notebooks), and where the DBU spend will go. Assumes the data architecture and model have been decided; checks that Databricks is used the way it wants to be used.

## Review checklist
1. Is Unity Catalog the governance layer from day one, with the three-level namespace (catalog.schema.table) mapped to environments and domains? Hive metastore in a new plan is a migration debt being created on purpose.
2. Is the catalog/schema layout stated per environment (dev/test/prod as catalogs, or as workspaces) with the isolation pattern justified?
3. Are external locations and storage credentials planned per landing zone, and is direct cloud-storage access by clusters prohibited in favour of UC-managed access?
4. Is every table Delta, and for large tables is there a layout decision — Liquid Clustering (preferred for new tables) vs partitioning vs Z-ORDER — driven by the query predicates?
5. Are OPTIMIZE and VACUUM scheduled, with VACUUM retention set consciously (default 7 days) and checked against any time-travel or streaming-checkpoint dependency?
6. For each pipeline: is it DLT/Lakeflow Declarative Pipelines (declarative, with expectations), a Workflows job, or an ad-hoc notebook? Notebooks in production without a job wrapper are a red flag.
7. Is Auto Loader used for file ingestion with schema evolution mode stated (`addNewColumns`, `rescue`, `failOnNewColumns`)?
8. Are compute choices matched to workload — serverless SQL warehouses for BI, job clusters (not all-purpose) for scheduled work, Photon enabled where SQL/DataFrame-heavy — and are cluster policies enforcing instance types, autotermination and tags?
9. Are streaming pipelines protected from the known foot-guns: concurrent MERGE conflicts, VACUUM breaking checkpoints, `CREATE OR REPLACE` on a streamed-from table, RocksDB state store sizing?
10. Is deployment via Databricks Asset Bundles (or Terraform) with CI/CD, rather than notebooks edited in the workspace UI?
11. Is cost observable — system tables (`system.billing.usage`) queried, tags on every job and cluster, budgets/alerts set?
12. Are Delta Sharing, lakehouse federation or Iceberg UniForm needed for external consumers, and is the read path for BI tools defined (DBSQL warehouse vs direct)?
13. For ML: is MLflow the experiment and model registry, and are feature tables in UC?

## Design heuristics
- Unity Catalog everywhere; one metastore per region; catalogs for environment or domain isolation; schemas for medallion layer or subject area. Grant on groups, never on users.
- Medallion as a default layer convention: bronze append-only raw Delta, silver cleansed and deduplicated with expectations, gold aggregated for consumers. Do not let consumers read bronze.
- Liquid Clustering for new tables with unpredictable or evolving query patterns; partition only on low-cardinality columns that every query filters on (usually date). Never partition on high-cardinality keys.
- Declarative pipelines (DLT/Lakeflow) for the standard bronze→silver→gold flow: expectations give you data-quality gates, lineage and retries for free. Reserve custom Spark jobs for logic DLT can't express.
- Job clusters for scheduled work; all-purpose clusters for interactive only, with autotermination ≤ 60 minutes. Serverless where available removes the sizing problem entirely.
- Photon on for SQL and DataFrame workloads; off for heavy Python UDF or RDD code where it pays the premium without the speedup.
- MERGE into Delta with a natural key for idempotent upserts; use `replaceWhere` for partition-level idempotent overwrites in batch.
- VACUUM retention ≥ the longest streaming checkpoint interval and any time-travel requirement — a VACUUM that removes files a stream still references is a production outage.
- Asset Bundles for everything deployable: jobs, pipelines, DLT configs, permissions. The workspace UI is for exploration, not for production state.
- Tag every compute resource with owner, cost centre and environment; the billing system tables are only useful if tags exist.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| New build on Hive metastore | No lineage, row filters or cross-workspace governance; migration later | Unity Catalog from the first table |
| Partitioning on high-cardinality key | Millions of tiny files; small-file problem | Liquid Clustering or date partitioning |
| All-purpose clusters running jobs | 2-3× the DBU cost of job clusters | Job clusters or serverless jobs |
| Production notebooks run manually | No retries, no alerting, no lineage | Workflows/DLT with bundles |
| VACUUM with 0-hour retention | Breaks time travel and streaming readers | Retention ≥ checkpoint interval; default 7 days |
| Consumers querying bronze | Coupled to source quirks; no quality gate | Gold (or governed silver) as the read surface |
| Photon on UDF-heavy Python | Premium paid, no speedup | Benchmark; disable for non-SQL workloads |
| Streaming MERGE on a Liquid-Clustered table without isolation | ConcurrentAppend/Delete exceptions | Single writer per table, or partition-disjoint writers |
| Untagged clusters | Bill cannot be attributed | Cluster policies enforcing tags |
| Reading tables via cloud storage paths | Bypasses UC permissions and lineage | Three-level names only |

## Out of scope
Whether Databricks is the right platform versus Snowflake, BigQuery or Fabric — if the spec includes more than one, the conflict is surfaced for a human decision. Table grain and keys (data-modeller). Layer topology and ownership beyond the medallion convention (data-architect). Generic pipeline principles (data-engineer). dbt project structure when dbt is used on Databricks (dbt-analytics-engineer).
