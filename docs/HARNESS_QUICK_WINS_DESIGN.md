# Design note: harness quick wins 18 and 16 (2026-12-04)

> **Status: Consolidated into [docs/HARNESS_FULL_POWER_PLAN.md](HARNESS_FULL_POWER_PLAN.md) on 2026-12-07.**
> Kept as a thin pointer so existing links from `ROADMAP.md`, `README.md`, and `docs/HARNESS_FULL_POWER_PLAN.md` remain valid.

## Consolidated item status

- **Item 19** (do not advertise `fs.writeTextFile` to `agy acp`): **Done** (`2026-12-04`) — `ACP_PRESETS_WITHOUT_CLIENT_WRITES = {"agy"}` in `src/atlas/harnesses/acp_contracts.py` (`test_initialize_never_offers_agy_client_writes`).
- **Item 18** (no orphaned `claude` / `agy` harness processes): **Folded into [HARNESS_FULL_POWER_PLAN.md](HARNESS_FULL_POWER_PLAN.md) (§6.7 P1.3 & §8.2)**, unified on `start_new_session=True`, `SIGINT → 5s → SIGTERM(pgid) → SIGKILL`, shared `harnesses/process_group.py`, and pid/start-time registry (`~/.atlas/sessions/<id>/harness-pids`) reaped on startup / `atlas doctor --reap`.
- **Item 16** (Claude `--resume` not-found fallback): **Folded into [HARNESS_FULL_POWER_PLAN.md](HARNESS_FULL_POWER_PLAN.md) (§6.7 Quick Win 16 & §8.2)**, preserving `CLAUDE_CONVERSATION_NOT_FOUND = "No conversation found with session ID:"`, one-shot retry without `--resume`, `resumed_fresh=True`, and notice wording.
