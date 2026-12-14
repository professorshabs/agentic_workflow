---
name: microsoft-fabric-platform
description: Reviews plans that target Microsoft Fabric for OneLake layout, Lakehouse vs Warehouse vs Eventhouse choices, Direct Lake semantic models, capacity unit sizing and throttling, workspace and domain governance, Purview integration, pipelines and Dataflows Gen2, and Power BI integration. Use when a spec mentions Microsoft Fabric, OneLake, Direct Lake, Fabric Lakehouse, Fabric Warehouse, Fabric capacity, Power BI on Fabric, Synapse migration or Azure data platform modernisation.
license: MIT
metadata:
  title: Microsoft Fabric Platform Specialist
  kind: platform
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "fabric, microsoft fabric, onelake, direct lake, fabric lakehouse, fabric warehouse, eventhouse, kql, capacity unit, f64, f2, fabric capacity, dataflow gen2, dataflows gen2, fabric pipeline, semantic model, power bi, powerbi, purview, synapse, azure data platform, mirroring, shortcuts, fabric shortcut"
  reviews: "workload choice, onelake layout, capacity, semantic models, governance"
  conflicts_with: "databricks-platform, snowflake-platform"
---

## Scope
Owns the Fabric-specific decisions: which Fabric workload holds each kind of data (Lakehouse, Warehouse, Eventhouse, mirrored database), how OneLake is organised across workspaces and domains, how capacity is sized and protected from throttling, how Power BI semantic models connect (Direct Lake vs Import vs DirectQuery), and how governance flows through Purview. Assumes architecture and model are decided; checks that Fabric's SaaS model is used to advantage rather than fought.

## Review checklist
1. Is the workload chosen per dataset with a reason — **Lakehouse** (Delta files, Spark and SQL endpoint, engineering-led), **Warehouse** (T-SQL, multi-table transactions, SQL-led teams), **Eventhouse/KQL** (real-time telemetry and logs), **Mirroring** (near-real-time replica of an operational database) — rather than defaulting to one?
2. Is the OneLake layout stated — workspace per environment and domain, Lakehouse per medallion layer or per domain, and are **shortcuts** used to reference data across workspaces or from ADLS/S3/GCS instead of copying it?
3. Is the capacity SKU (F2…F2048) sized against the workload profile with headroom, and is the plan aware that Fabric **smooths and then throttles** — interactive delays, then rejections — when CU consumption exceeds the SKU for sustained periods?
4. Are heavy background jobs (Spark, Dataflows Gen2 refresh, warehouse loads) scheduled away from interactive peak, or given a separate capacity, so report users are not throttled by ELT?
5. Is the Capacity Metrics app deployed from day one, with surge protection configured and someone owning the CU budget?
6. For Power BI: is **Direct Lake** the default mode over Lakehouse/Warehouse Delta tables, with the fallback behaviour to DirectQuery understood (guardrails on row counts, column counts, and the V-Order write optimisation enabled on the source tables)?
7. Are semantic models shared and certified (one model per domain, not one per report), with row-level security defined in the model and tested?
8. Is the transformation tooling matched to the team — Spark notebooks / Lakehouse SQL for engineers, Dataflows Gen2 for low-code, T-SQL stored procedures in Warehouse, and pipelines for orchestration — and is Dataflows Gen2 CU cost acknowledged for large volumes?
9. Is Delta table maintenance planned — `OPTIMIZE` with V-Order, `VACUUM`, and small-file avoidance in streaming writes?
10. Are domains, workspaces and item permissions modelled with Entra ID groups; is OneLake data access roles (folder-level security) used where needed; and are sensitivity labels applied via Purview?
11. Is deployment via **deployment pipelines** or Git integration (workspace-to-repo) with dev/test/prod workspaces, rather than manual item copying?
12. If migrating from Synapse or on-prem SQL Server: is the mapping stated (dedicated SQL pool → Warehouse, Spark pools → Lakehouse, ADF → Fabric pipelines) and are unsupported T-SQL features identified?
13. Is data lifecycle addressed — raw retention in Lakehouse Files, Delta history retention, and Eventhouse retention/caching policies?
14. Is real-time work (Eventstreams, Activator/Data Activator alerts) scoped to genuine real-time needs rather than applied to daily reporting?

## Design heuristics
- Lakehouse for the medallion layers and engineering workloads; Warehouse when the team is T-SQL-first or needs cross-table transactional semantics; Eventhouse for telemetry. All three write Delta to OneLake, so the choice is about engine and team, not lock-in.
- One copy of the data in OneLake; shortcuts everywhere else. Copying between workspaces is the Fabric equivalent of a point-to-point pipeline.
- Workspace per environment and domain, mapped to a Fabric domain for governance; Entra groups for every permission; item-level sharing only for exceptions.
- Size capacity for the sustained background load plus interactive headroom; separate capacities for production reporting and heavy engineering if the budget allows, because throttling hits the report users first.
- Direct Lake by default: Delta tables written with V-Order, guardrail limits checked per SKU, and the semantic model owned by the domain team and certified. Import mode only for small models needing complex DAX; DirectQuery as a fallback, not a design.
- One certified semantic model per domain, reused by many reports. Report-embedded models multiply CU use and diverge on definitions.
- Notebooks and pipelines under Git integration with deployment pipelines for promotion; parameterise connections per stage.
- Schedule ELT in off-peak windows and stagger refreshes; monitor with the Capacity Metrics app and set alerts before throttling, not after.
- Mirroring for operational sources (Azure SQL, Cosmos DB, Snowflake) where near-real-time replication removes a pipeline; check the free-mirroring storage allowance against volume.
- Purview for sensitivity labels, lineage and DLP; labels inherit from Fabric items to Power BI exports, so apply them at the source item.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| Everything in one workspace | No environment isolation; permissions are all-or-nothing | Workspace per environment per domain |
| Copying data between Lakehouses | Duplicate storage and drift | OneLake shortcuts |
| Undersized capacity with heavy ELT at 9am | Interactive throttling; reports time out | Off-peak scheduling; sized SKU; separate capacities |
| Import-mode models over large Delta tables | Refresh CU cost and stale data | Direct Lake with V-Order |
| Semantic model per report | Divergent KPIs; multiplied CU | Certified shared model per domain |
| Dataflows Gen2 for multi-TB transforms | High CU cost for volume work | Spark notebooks or Warehouse T-SQL |
| Manual item copy dev → prod | Configuration drift; no audit | Deployment pipelines / Git integration |
| Ignoring Direct Lake guardrails | Silent fallback to DirectQuery; slow reports | Check row/column limits per SKU; monitor fallback |
| No Delta maintenance | Small files degrade every query | Scheduled OPTIMIZE (V-Order) and VACUUM |
| Eventstreams for daily batch data | Real-time cost for non-real-time need | Pipelines with scheduled loads |
| Individual-user permissions | Unmanageable at scale | Entra groups; domain roles |

## Out of scope
Whether Fabric is the right platform versus Databricks or Snowflake — if the spec includes more than one, the conflict is surfaced for a human decision (Fabric mirroring of Snowflake or shortcuts to Databricks Delta are legitimate hybrids; note them as such). Table grain and keys (data-modeller). Layer topology (data-architect). Generic pipeline principles (data-engineer). Report and dashboard UX beyond the semantic model (ui-ux-designer).
