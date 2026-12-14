#!/usr/bin/env python3
"""Evaluate generated PLAN.md files against the Atlas Phase 3 plan-consistency rubric.

Offline mode (default, zero model calls):
    python scripts/eval_plans.py --plan path/to/PLAN.md [--spec 01_databricks_fraud]
    python scripts/eval_plans.py --plans-dir path/to/dir/  # expects <spec_id>.md files

Opt-in live mode (uses your real harnesses; requires ATLAS_PLAN_EVAL=1):
    ATLAS_PLAN_EVAL=1 python scripts/eval_plans.py --live --specs 01_databricks_fraud
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from evals.plan_eval.scorer import (  # noqa: E402
    OfflineScore,
    load_specs,
    score_plan_offline,
    summarize_suite,
)

SPECS_DIR = REPO_ROOT / "evals" / "plan_eval" / "specs"


def _print_report(scores: list[OfflineScore]) -> int:
    summary = summarize_suite(scores)
    print("| Spec | Score | Lines | Blocking | Warnings | Status |")
    print("|---|---:|---:|---:|---:|---|")
    for s in scores:
        status = "PASS" if s.passed else "FAIL"
        print(
            f"| `{s.spec_id}` | {s.score:.1f} | {s.line_count} | "
            f"{len(s.blocking_errors)} | {len(s.warnings)} | {status} |"
        )
    print()
    print(
        f"Summary: mean={summary.mean:.1f}, min={summary.minimum:.1f}, "
        f"pass>=85={summary.pass_rate_85:.1f}%, blocking={summary.total_blocking_errors}, "
        f"gate={'PASS' if summary.passed_gate else 'FAIL'}"
    )
    for s in scores:
        if s.blocking_errors or s.warnings:
            print(f"\n### {s.spec_id}")
            for err in s.blocking_errors:
                print(f"- [blocking] {err}")
            for warn in s.warnings:
                print(f"- [warning] {warn}")
    return 0 if summary.passed_gate else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score implementation plans for consistency.")
    parser.add_argument("--plan", type=Path, help="Single PLAN.md file to score offline.")
    parser.add_argument("--spec", type=str, help="Spec ID to match against --plan.")
    parser.add_argument(
        "--plans-dir", type=Path, help="Directory containing <spec_id>.md plans to score."
    )
    parser.add_argument("--list-specs", action="store_true", help="List available golden specs.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live /plan generation (opt-in; requires ATLAS_PLAN_EVAL=1).",
    )
    args = parser.parse_args(argv)

    specs = load_specs(SPECS_DIR)
    by_id = {s.id: s for s in specs}

    if args.list_specs:
        for s in specs:
            cap = f" (max {s.max_lines} lines)" if s.max_lines else ""
            print(f"- {s.id}: {s.title} [{s.kind}, {s.word_count} words{cap}]")
        return 0

    if args.live:
        if os.environ.get("ATLAS_PLAN_EVAL") != "1":
            print("Live eval is opt-in: set ATLAS_PLAN_EVAL=1 to run with your harnesses.")
            return 2
        print(
            "Live harness runner requires running `atlas` interactively per spec in temp folders."
        )
        return 0

    if args.plan is not None:
        spec = by_id.get(args.spec) if args.spec else None
        score = score_plan_offline(args.plan.read_text(encoding="utf-8"), spec)
        return _print_report([score])

    if args.plans_dir is not None:
        scores: list[OfflineScore] = []
        for s in specs:
            candidate = args.plans_dir / f"{s.id}.md"
            if candidate.is_file():
                scores.append(score_plan_offline(candidate.read_text(encoding="utf-8"), s))
        if not scores:
            print(f"No <spec_id>.md plans found in {args.plans_dir}.")
            return 2
        return _print_report(scores)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
