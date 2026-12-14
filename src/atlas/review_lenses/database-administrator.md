---
name: database-administrator
description: Reviews plans for indexing, partitioning, query performance, connection management, high availability, backup and recovery, capacity, maintenance and operational safety of relational and analytical databases. Use when a spec involves PostgreSQL, MySQL, SQL Server, Oracle or any database that must be operated in production.
license: MIT
metadata:
  title: Database Administrator
  kind: role
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "postgres, postgresql, mysql, sql server, mssql, oracle, database, rdbms, index, indexing, partition, partitioning, replication, failover, backup, restore, point-in-time, vacuum, connection pool, pgbouncer, deadlock, query plan, oltp, migration, alembic, flyway, liquibase"
  reviews: "performance, availability, recovery, capacity, operations"
  conflicts_with: ""
---

## Scope
Owns the database as a production system: how it performs under the plan's access patterns, how it stays available, how it is backed up and restored, how schema changes are deployed safely, and how it is monitored and maintained. Covers operational stores and, where relevant, the relational parts of an analytics estate.

## Review checklist
1. Are the dominant access patterns stated (top queries by frequency and by cost), and is the indexing strategy derived from them rather than guessed?
2. For large tables: is partitioning proposed, on what key, and does that key appear in the WHERE clause of the hot queries? Partitioning on a column nobody filters by is pure overhead.
3. Is there a connection management strategy — pool sizing relative to CPU cores, a pooler (PgBouncer/ProxySQL) in front of the database, and limits per application?
4. What are the availability requirements, and does the topology meet them — synchronous vs asynchronous replicas, automatic failover, and what the application does during failover?
5. Are RPO and RTO stated, and does the backup approach deliver them — continuous WAL archiving for point-in-time recovery, or nightly dumps that lose a day?
6. Has a restore actually been planned as a rehearsed procedure, not just a backup job?
7. How are schema changes deployed — versioned migrations, backward-compatible expand/contract for zero-downtime, locking behaviour of each DDL understood?
8. Is maintenance addressed — autovacuum tuning for high-churn tables, statistics refresh, index bloat, table bloat, log rotation?
9. Are capacity numbers present — row counts, growth per month, IOPS, storage — and a trigger point for scaling?
10. Is security handled at the database layer — least-privilege roles per application, no shared superuser, encryption at rest and in transit, audit logging where required?
11. Are long-running transactions, lock contention and deadlock scenarios considered for the write patterns described?
12. Is the plan's ORM or query layer inspected for N+1 patterns and unbounded result sets?

## Design heuristics
- Index for the queries you have, not the ones you might have; every index costs write throughput and space. Composite index column order follows equality-then-range-then-sort.
- Partition when a table's hot working set is a small fraction of its total and a natural time or tenant key exists; otherwise a good index beats partitioning.
- Pool connections at the application and in front of the database; a database with 500 direct connections is already in trouble.
- Continuous archiving plus a base backup gives point-in-time recovery; snapshots alone do not. Restore rehearsals are the only proof a backup works.
- Zero-downtime schema changes use expand → migrate → contract: add the new column nullable, backfill in batches, switch the code, drop the old column later. Never rename in place on a live table.
- Prefer a managed service for HA/backup mechanics unless the spec has a reason not to; spend the saved effort on query and schema quality.
- Treat autovacuum settings per table for anything with high update/delete churn; default settings assume a quiet database.
- Monitor from day one: replication lag, connection count, cache hit ratio, slowest queries, bloat, and disk. Alert on trend, not just threshold.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| Index on every column | Write amplification; planner confusion | Indexes derived from actual query plans |
| Backups never restored | Silent corruption discovered during the incident | Scheduled restore rehearsal with timing |
| Application connects directly, unpooled | Connection storms on scale-out | Pooler with per-app limits |
| Big-bang migration with table lock | Outage proportional to table size | Expand/contract, batched backfill |
| Single instance with "backups" as HA | RTO measured in hours | Replica + automatic failover if the SLA needs it |
| Shared superuser credentials | No audit trail; blast radius is everything | Per-service roles with least privilege |
| Default autovacuum on hot tables | Bloat and wraparound risk | Per-table tuning; monitor dead tuples |
| SELECT without LIMIT in application code | One bad query exhausts memory | Pagination or streaming cursors |
| Partitioning by a column no query filters on | All partitions scanned; overhead only | Partition key aligned with hot predicates |

## Out of scope
What the tables mean and how they relate (data-modeller). Cloud warehouse tuning — Snowflake warehouses, BigQuery slots, Databricks clusters — belongs to the platform skills. Pipeline load patterns (data-engineer). This lens covers relational databases operated as systems.
