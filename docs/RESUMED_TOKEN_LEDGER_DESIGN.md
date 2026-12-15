# Resumed Harness Token Ledger Delta Fix — Design Note

**Status:** Approved (2026-12-15)
**Branch:** `fix/resumed-token-ledger`
**Roadmap item:** `ROADMAP.md` line 36 (`docs/HARNESS_FULL_POWER_PLAN.md` §6.2)

---

## 1. Live Measurements (2026-12-15, Mac)

Three minimal 1-line turns (`"Reply with only the digit 1/2/3"`) were run against both installed CLIs in a throwaway folder:

### Claude Code `2.1.332` (`claude -p --resume <sid>`, `haiku`)
- Both `--output-format json` and `--output-format stream-json` report **cumulative running totals** in `modelUsage` and `total_cost_usd`, while top-level `usage` is per-turn (excluding background/subagent models):
  - Turn 1: `modelUsage` `in=2, out=3, cache_w=13,158`, `total_cost_usd=$0.002633`
  - Turn 2: `modelUsage` `in=4, out=182, thinking=176, cache_r=12,733, cache_w=19,059`, `total_cost_usd=$0.004031`
  - Turn 3: `modelUsage` `in=6, out=185, thinking=176, cache_r=13,588, cache_w=29,722`, `total_cost_usd=$0.006173`

### Antigravity CLI `1.5.15` (`agy -p --conversation <cid>`, `gemini-4-hydrogen-low`)
- Both `--output-format json` and `--output-format stream-json` report **cumulative running totals** in `usage`:
  - `json` Turn 1 → 2 → 3: `input_tokens` `25,264 → 27,721 → 53,489`, `output_tokens` `35 → 70 → 105`, `thinking_tokens` `33 → 66 → 99`, `cache_read_tokens` `0 → 23,059 → 23,059`, `total_tokens` `25,299 → 27,791 → 53,594`.
  - `stream-json` Turn 1 → 2: `input_tokens` `2,204 → 4,649`, `cached_tokens` `23,071 → 46,145`, `output_tokens` `31 → 57`, `total_tokens` `2,235 → 4,706`.

---

## 2. Decisions

1. **Session-level cumulative-to-delta tracker (`src/atlas/tui/session.py`, `src/atlas/tui/app.py`):**
   - Add persisted `harness_usage_totals: dict[str, dict[str, Any]] = Field(default_factory=dict)` to `SessionMetadata`, keyed by `f"{harness}:{harness_session_id}"`.
   - Add `delta_harness_turn_usage(meta: SessionMetadata, res: DriverTurnResult, *, prices: dict[str, dict[str, float]] | None = None) -> DriverTurnResult` called in `AtlasInteractiveSession._record_turn` before recording calls.
   - On a monotonic cumulative continuation (`cur >= prev` on prompt/completion/total tokens and provider-reported `cost_usd`, with at least one counter strictly increasing), emit exact per-turn deltas and update the stored baseline. Price-list `api_cost_usd` estimates (`api_cost_source == "price_list"`) never gate monotonicity (since cache-read jumps can lower cumulative estimated cost) and are recomputed from the delta tokens via `api_equivalent_cost`. All-zero envelopes never overwrite an existing baseline, and transient `None`-cost turns preserve prior cost baselines.
   - Fresh sessions (`resumed_fresh=True`, new session ID) start at zero automatically; non-monotonic envelopes (older per-turn CLIs or constant-fixture mocks) are never zeroed out.
2. **Intra-turn `agy` continuation merge (`src/atlas/harnesses/antigravity.py`):**
   - Add `_merge_agy_continuation_usage(first_usage, second_usage, *, same_conversation: bool)` used by both `run_chat_turn` and `run_structured`: when `same_conversation=True` and `second` is cumulatively `>= first`, take `second` directly instead of double-counting `first + second`.
