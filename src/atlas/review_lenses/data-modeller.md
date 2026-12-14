---
name: data-modeller
description: Reviews plans for entity definitions, grain, keys, dimensional vs Data Vault vs normalised modelling choices, slowly-changing-dimension strategy, history handling and naming conventions. Use when a spec involves designing tables, schemas, facts, dimensions, entities, a semantic layer or any structured data model.
license: MIT
metadata:
  title: Data Modeller
  kind: role
  tier: medium
  version: "1"
  always_include: "false"
  triggers: "data model, schema, entity, fact table, dimension, star schema, snowflake schema, data vault, normalised, normalized, 3nf, grain, surrogate key, natural key, scd, slowly changing, history, erd, semantic layer, customer 360, single view, conformed"
  reviews: "grain, keys, modelling approach, history, naming"
  conflicts_with: ""
---

## Scope
Owns the logical and physical shape of the data: which entities exist, what one row means, how entities relate, how change over time is represented, and what the keys are. Applies equally to warehouse dimensional models, lakehouse curated tables, and operational relational schemas.

## Review checklist
1. For every table or dataset the plan proposes, is the **grain** stated in one sentence ("one row per order line per day")? A table without a declared grain will be joined wrongly.
2. Is the modelling approach chosen and justified — dimensional (star), Data Vault, 3NF, one-big-table, or a mix by layer? The wrong approach for the consumer is the most expensive modelling mistake.
3. Are natural keys identified per entity, and is a surrogate key strategy stated (hash, sequence, UUID) with the reason?
4. How is history handled per dimension — SCD type 1 overwrite, type 2 versioned rows with validity ranges, or snapshot tables? Is the choice driven by a stated business need for "as-was" reporting?
5. Are conformed dimensions (date, customer, product, geography) shared across facts, or does each fact bring its own definition?
6. Are many-to-many relationships resolved explicitly (bridge tables, or a stated denormalisation) rather than left as a join trap?
7. Are nullability, default values and the meaning of NULL vs "unknown" member defined for dimension keys?
8. Are naming conventions stated (case, prefixes for facts/dims, suffixes for keys, singular vs plural) and applied consistently in the examples?
9. Are data types deliberate — money as decimal not float, timestamps with timezone semantics stated, identifiers as strings when they can have leading zeros?
10. Does the model support the questions the spec actually asks? Walk two or three of the spec's reporting or query needs through the model.
11. Is late-arriving data (facts before their dimension rows, corrections to history) representable without rewriting the model?

## Design heuristics
- Declare the grain first; everything else follows from it. If two stakeholders disagree on the grain, that is a business conversation, not a modelling one.
- Dimensional models for analytical consumers who ask "measure by attribute" questions. Data Vault when you need auditable, source-faithful integration of many systems that change independently and you can afford the downstream marts. 3NF for operational systems. One-big-table for a single well-understood consumer where join cost dominates.
- Surrogate keys in the warehouse; never expose source system keys as the primary key of a conformed dimension. Hash keys when loads must be parallel and deterministic; sequences when a single loader is fine.
- SCD type 2 only where the business asks "what did we believe at the time?" Everywhere else type 1 — type 2 by default triples storage and doubles query complexity for questions nobody asks.
- Every fact table gets a date dimension key and a load timestamp; every dimension gets an "unknown" member row so facts are never orphaned.
- Conform once, reuse everywhere: a shared customer dimension with a documented owner, not one per mart.
- Model the business process, not the source system. Source tables are inputs to the model, not the model.
- Write the model as DDL or a dbt schema early so it can be reviewed and tested, not as boxes on a slide.

## Anti-patterns
| Anti-pattern | Why it fails | Better approach |
|---|---|---|
| Tables with undeclared grain | Double counting on the first join | Grain sentence in the table's description |
| Source schema copied as the model | Analysts must know every source system's quirks | Model the business process; conform on load |
| SCD2 on every dimension | Storage and complexity with no consumer | SCD1 default; SCD2 justified per dimension |
| Floats for money | Rounding errors in financial reports | DECIMAL with explicit scale |
| Natural keys as warehouse PKs | Breaks on source re-keying or multi-source merge | Surrogate keys; natural keys as attributes |
| Snowflaked dimensions "for normalisation" | Extra joins in every BI query | Flatten dimensions; normalise only the staging layer |
| Many-to-many left implicit | Fan-out inflates every measure | Bridge table with weighting, or explicit allocation rule |
| Naive timestamps | Daylight saving and cross-region bugs | Store UTC; carry source timezone as an attribute |
| Reusing a dimension key to mean "no value" | Ambiguous with a real member | Dedicated unknown/not-applicable member rows |

## Out of scope
Where tables live and how data flows between layers (data-architect). Indexing, partitioning and storage tuning (database-administrator, platform skills). Pipeline implementation and incremental load mechanics (data-engineer, dbt-analytics-engineer). The modeller specifies what the tables mean; others decide how they are built and stored.
