---
id: 03_fullstack_dashboard
title: Customer Disputes Triage Dashboard (Next.js + FastAPI)
kind: fullstack-web
---
Add a customer disputes triage dashboard to an existing Next.js App Router frontend and FastAPI backend. Analysts need a paginated, filterable queue of open disputes (filter by card scheme, age bucket, status, and amount range), a detail drawer showing timeline events and linked evidence without exposing raw card numbers (last 4 digits only), and bulk status updates (assign, request evidence, resolve) with optimistic UI feedback and clean rollback on server error. Role-based access control must ensure read-only auditors cannot invoke mutation endpoints or see action buttons, and every status mutation writes an immutable audit trail entry with actor, timestamp, and reason code. The UI must meet WCAG 2.1 AA keyboard navigation and screen-reader standards, stay responsive down to 768 px, and be verified with unit tests, API integration tests, and Playwright E2E journeys in CI.
