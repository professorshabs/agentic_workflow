"""Tests for the multi-domain plan evaluation suite and offline deterministic scorer."""

from __future__ import annotations

from pathlib import Path

from evals.plan_eval.scorer import (
    EvalSpec,
    load_specs,
    score_plan_offline,
    summarize_suite,
)

SPECS_DIR = Path(__file__).resolve().parents[1] / "evals" / "plan_eval" / "specs"


GOOD_LARGE_PLAN = """\
# Plan: Fraud platform

## Goal
Build a governed Databricks fraud-label and backtesting platform.

## Requirements
| Requirement | Step(s) | Test |
| :--- | :--- | :--- |
| Parquet & CSV ingest | 1 | `pytest tests/test_bronze.py` |
| Silver dedup & linkage | 2 | `pytest tests/test_silver.py` |
| Weekly Gold & backtesting | 3 | `pytest tests/test_gold.py` |

## Design
### Invariants
- Backtest features use only rows with `event_ts <= decision_ts`.
- Training labels require `decision_ts + maturity_days <= as_of_ts` [Assumed — confirm with DS].
- Zero PANs or direct identifiers enter Bronze.

## Approach
- **Option 1 (Chosen):** Medallion Delta + pre-bronze gate + Workflows (`availableNow`).
- **Option 2 (Rejected):** DLT expectations cannot move bad files outside analytics storage.

## Practices
- **IaC pipelines** — applied in Step 1 (`infrastructure/terraform/`).

## Files
- `pipelines/bronze.py`
- `pipelines/silver.py`
- `pipelines/gold.py`
- `tests/test_bronze.py`
- `tests/test_silver.py`
- `tests/test_gold.py`

## Steps
1. Implement Bronze pre-validation and Auto Loader (`pytest tests/test_bronze.py`).
2. Implement Silver dedup and bitemporal chargeback log (`pytest tests/test_silver.py`).
3. Implement weekly Gold cohorts and backtesting (`pytest tests/test_gold.py`).

## Check
```sh
pytest tests/test_bronze.py tests/test_silver.py tests/test_gold.py
```

## Risks and open questions
- **Open Decision:** Maturity window per scheme.
  - *Options:* Global 120d; Per-scheme configurable window.
  - *Recommendation:* Per-scheme configurable window.
  - *Decider:* Fraud Data Science Lead.

## Review status
Checked by Claude Sonnet 5.5: the plan covers the review and the requirements.
"""


def test_load_specs_loads_all_six_diverse_specs():
    specs = load_specs(SPECS_DIR)
    assert len(specs) == 6
    ids = [s.id for s in specs]
    assert "01_databricks_fraud" in ids
    assert "06_small_cli_bugfix" in ids
    # Covers both small (<150 words) and large (>=150 words) specs
    assert any(s.word_count >= 150 for s in specs)
    assert any(s.word_count < 150 and s.max_lines is not None for s in specs)


def test_score_plan_offline_passes_good_plan():
    spec = EvalSpec(id="large", title="Large", text="word " * 160, max_lines=None)
    result = score_plan_offline(GOOD_LARGE_PLAN, spec)
    assert result.score >= 85.0
    assert result.blocking_errors == []
    assert result.passed is True


def test_score_plan_offline_flags_defects_and_small_spec_bloat():
    bad_plan = """\
## Goal
Fix bug
## Requirements
| R1 | 1 | `terraform plan` |
## Approach
Option 1 only.
## Files
- `tests/test_fix.py`
## Steps
1. Fix it
## Design
Copy A
## Design
Copy B
## Check
```sh
! grep -r "serverless" infra/ && if true; then pytest
```
## Review status
Checked by Claude Sonnet 5.5: still open after 2 revisions.
- [high] Unresolved bug
"""
    small_spec = EvalSpec(id="small", title="Small", text="Fix CLI exit code.", max_lines=10)
    result = score_plan_offline(bad_plan, small_spec)
    assert result.passed is False
    assert result.score < 60.0
    joined = "\n".join(result.blocking_errors + result.warnings).lower()
    assert "syntax" in joined
    assert "grep" in joined
    assert "duplicate" in joined
    assert "test_fix.py" in joined
    assert "terraform plan" in joined
    assert "review status" in joined or "high" in joined
    assert "lines" in joined or "concise" in joined


def test_summarize_suite_enforces_mean_85_and_floor_80():
    good_spec = EvalSpec(id="s1", title="S1", text="word " * 160, max_lines=None)
    s1 = score_plan_offline(GOOD_LARGE_PLAN, good_spec)
    summary_ok = summarize_suite([s1])
    assert summary_ok.passed_gate is True
    assert summary_ok.mean >= 85.0
    assert summary_ok.minimum >= 80.0

    bad = score_plan_offline("## Goal\nOnly goal\n", good_spec)
    summary_fail = summarize_suite([s1, bad])
    assert summary_fail.passed_gate is False
    assert summary_fail.minimum < 80.0
