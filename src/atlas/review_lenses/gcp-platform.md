---
name: gcp-platform
description: Reviews plans that target Google Cloud for BigQuery table design and pricing, Dataflow / Composer / Dataform / Pub/Sub pipeline choices, IAM and VPC Service Controls, Cloud Storage layout, Dataplex governance and cost controls. Use when a spec mentions GCP, Google Cloud, BigQuery, Dataflow, Pub/Sub, Cloud Composer, Dataform, Cloud Run, GKE or Vertex AI.
license: MIT
metadata:
  title: GCP Platform Specialist
  kind: platform
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "gcp, google cloud, bigquery, bq, dataflow, apache beam, pub/sub, pubsub, cloud composer, composer, dataform, dataproc, dataplex, cloud storage, gcs, cloud run, gke, vertex, looker, cloud sql, spanner, bigtable, cloud functions, vpc service controls, vpc-sc"
  reviews: "bigquery design, pipeline services, iam, networking, cost"
  conflicts_with: ""
---

## Scope
Owns the Google Cloud–specific choices: how BigQuery is designed and billed, which managed service runs each pipeline stage, how identity and network boundaries are set, how storage is laid out, and how governance is applied through Dataplex and policy tags. Assumes the architecture and data model are decided; checks that GCP is used idiomatically and economically.

## Review checklist
1. Is the project/folder structure stated — per environment, per domain — with billing accounts and IAM inheritance understood? Everything in one project is the most expensive mistake to unwind later.
2. BigQuery: is every large table partitioned (ingestion time or a DATE/TIMESTAMP column) and clustered on the hot filter/join columns? Are partition filters required (`require_partition_filter`) to stop full scans?
3. Is the BigQuery pricing model chosen deliberately — on-demand (per TB scanned) vs capacity (editions/slots with autoscaling) — based on the workload profile, with a cost estimate?
4. Are the ingestion paths matched to the source — Storage Write API for streaming, batch load from GCS for files, Datastream for CDC from operational databases, BigQuery Data Transfer Service for SaaS — rather than everything through Dataflow?
5. Is orchestration chosen with a reason — Cloud Composer (Airflow) for complex cross-service DAGs, Dataform for SQL-in-BigQuery transformations, Workflows for lightweight service choreography — and is Composer's fixed environment cost justified by the workload?
6. Are Dataflow pipelines used only where Beam's model earns its complexity (true streaming with windowing, large-scale non-SQL transforms)? SQL-expressible transforms belong in BigQuery.
7. Is IAM least-privilege — service accounts per workload, no primitive roles (Owner/Editor) in production, Workload Identity for GKE/Cloud Run, no long-lived keys?
8. Are sensitive datasets protected with VPC Service Controls perimeters, CMEK where required, and column-level security via policy tags rather than duplicate "masked" tables?
9. Is the GCS bucket layout stated — bucket per environment and zone, lifecycle rules to Nearline/Coldline/Archive, uniform bucket-level access, object versioning where needed?
10. Is Dataplex (or an equivalent) used for cataloguing, lineage and data-quality scans, or is governance assumed to be manual?
11. Are quotas and limits checked against the plan — BigQuery concurrent queries, Storage Write API throughput, Pub/Sub message size, Dataflow worker limits?
12. Are cost controls in place — budget alerts, custom quotas on BigQuery bytes per user/project, labels on every resource, BigQuery `INFORMATION_SCHEMA.JOBS` monitoring?
13. Is the serving path for BI defined — BI Engine, materialised views, Looker/Looker Studio connection model — so dashboards don't scan raw fact tables on every refresh?

## Design heuristics
- Project per environment per domain as the default isolation unit; folders for organisational hierarchy; IAM granted at the highest level that is still least-privilege.
- BigQuery tables: partition by date, cluster by the one to four columns most often in WHERE and JOIN, and enforce partition filters. Clustering is free; a missing partition filter is a full-table scan on every dashboard refresh.
- Start on-demand pricing; move to capacity (editions) when steady-state monthly scan cost exceeds the equivalent slot commitment or when predictable performance matters more than elastic cost.
- ELT in BigQuery SQL wherever the transform is expressible in SQL; Dataflow for streaming with event-time windows or transforms SQL can't do. Dataform or dbt to manage the SQL as versioned, tested code.
- Datastream for CDC from Cloud SQL/on-prem databases into BigQuery — it replaces a lot of custom Debezium plumbing.
- Materialised views or scheduled aggregate tables in front of BI; never point a dashboard at the largest fact table.
- Service account per pipeline, Workload Identity for anything on GKE or Cloud Run, and Secret Manager for the rest. No JSON key files.
- VPC Service Controls around any project holding regulated data; test the perimeter with a deliberate exfiltration attempt in a non-prod copy.
- Policy tags for column-level PII control; one governed table beats two divergent copies.
- Label everything with environment, owner and cost-centre; export billing to BigQuery and build the cost dashboard in week one.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| Unpartitioned fact tables | Every query scans everything; on-demand bill explodes | Date partitioning + required partition filter |
| `SELECT *` in dashboards | Scans all columns of a columnar store | Explicit columns; materialised views |
| Dataflow for SQL-expressible batch | Beam complexity and worker cost for no benefit | BigQuery SQL via Dataform/dbt |
| Composer for one daily job | Fixed environment cost of hundreds of dollars a month | Cloud Scheduler + Workflows, or BigQuery scheduled queries |
| Owner/Editor roles in prod | Blast radius of any compromised identity | Predefined or custom roles, per service account |
| Service account JSON keys in CI | Leaked keys are permanent until rotated | Workload Identity Federation |
| Masked-copy tables for PII | Two sources of truth drift | Policy tags with column-level access |
| Single project for everything | IAM, quota and billing cannot be separated | Project per environment/domain |
| No lifecycle rules on GCS | Raw data at Standard tier forever | Lifecycle to Nearline/Coldline by age |
| Streaming inserts (legacy API) | Higher cost, lower throughput than Write API | Storage Write API |

## Out of scope
Whether GCP is the right cloud — if the spec includes Databricks, Snowflake or Fabric alongside GCP, note the boundary (e.g. Databricks on GCP, Snowflake reading from GCS) rather than adjudicating. Table grain and modelling (data-modeller). Generic pipeline principles (data-engineer). dbt-specific structure when dbt is used against BigQuery (dbt-analytics-engineer).
