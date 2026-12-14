---
id: 02_payments_api_refactor
title: Brownfield Payments Settlement API Refactor
kind: backend-service
---
Refactor an existing FastAPI settlement service that currently processes merchant payouts synchronously in a single Postgres transaction and times out above 400 requests per minute. Keep the public POST /v1/payouts contract backwards compatible while introducing an idempotency key header (Idempotency-Key) that safely replays identical requests for 24 hours and returns 409 Conflict if the same key is reused with a different payload. Move bank-rail dispatch to an asynchronous outbox worker so POST /v1/payouts meets a p99 latency budget under 150 ms. All internal service-to-service calls require mTLS and scoped OAuth2 JWTs; raw bank account numbers must never be written to application logs or dead-letter queues. The migration from the legacy synchronous endpoint must be zero-downtime with a feature flag, parallel-run reconciliation, and a documented rollback procedure. Deploy via existing GitHub Actions CI with automated contract tests, database migration checks, and load tests.
