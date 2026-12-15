"""Tests for per-turn delta accounting on resumed Claude Code and Antigravity CLI sessions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from atlas.harnesses.antigravity import AntigravityCLIAdapter, _merge_agy_continuation_usage
from atlas.harnesses.process_group import MockCLIRunner
from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionMetadata, SessionStore, delta_harness_turn_usage


def _make_session(tmp_path: Path) -> tuple[AtlasInteractiveSession, SessionStore]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="sonnet", permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
    )
    return sess, store


def test_claude_resumed_turns_record_exact_per_turn_deltas_and_survive_reload(
    tmp_path: Path,
) -> None:
    """Reproduces the 2026-12-15 live 3-turn claude 2.1.332 measurement."""
    sess, store = _make_session(tmp_path)
    sid = "99ca7605-adf6-425b-8ac3-87b09502b33b"

    # Turn 1 (fresh)
    t1 = DriverTurnResult(
        text="1",
        driver="haiku",
        model="claude-haiku-5-5",
        harness="claude_code",
        auth_mode="subscription",
        prompt_tokens=13160,
        completion_tokens=3,
        cached_tokens=0,
        reasoning_tokens=0,
        total_tokens=13163,
        cost_usd=None,
        cost_source="subscription",
        api_cost_usd=0.002633,
        harness_session_id=sid,
    )
    # Turn 2 (resumed cumulative envelope from claude --resume)
    t2 = DriverTurnResult(
        text="2",
        driver="haiku",
        model="claude-haiku-5-5",
        harness="claude_code",
        auth_mode="subscription",
        prompt_tokens=31796,
        completion_tokens=182,
        cached_tokens=12733,
        reasoning_tokens=176,
        total_tokens=31978,
        cost_usd=None,
        cost_source="subscription",
        api_cost_usd=0.004031,
        harness_session_id=sid,
    )
    # Turn 3 (resumed cumulative envelope after reloading session from disk, like `atlas -c`)
    t3 = DriverTurnResult(
        text="3",
        driver="haiku",
        model="claude-haiku-5-5",
        harness="claude_code",
        auth_mode="subscription",
        prompt_tokens=43316,
        completion_tokens=185,
        cached_tokens=13588,
        reasoning_tokens=176,
        total_tokens=43501,
        cost_usd=None,
        cost_source="subscription",
        api_cost_usd=0.006173,
        harness_session_id=sid,
    )

    sess._record_turn("one", t1)
    sess._record_turn("two", t2)
    # Simulate `atlas -c`: reload metadata from disk and continue on Turn 3.
    reloaded_meta, _ = store.load_session(sess.meta.session_id)
    assert f"claude_code:{sid}" in reloaded_meta.harness_usage_totals
    sess.meta = reloaded_meta
    sess._record_turn("three", t3)

    # Session totals must equal Turn 3's cumulative total (NOT Turn 1 + Turn 2 + Turn 3).
    assert sess.meta.prompt_tokens == 43316
    assert sess.meta.completion_tokens == 185
    assert sess.meta.cached_tokens == 13588
    assert sess.meta.reasoning_tokens == 176
    assert sess.meta.total_tokens == 43501
    assert sess.meta.api_cost_usd == pytest.approx(0.006173, abs=1e-6)
    assert sess.meta.total_calls == 3

    # Individual ledger call entries hold per-turn deltas.
    assert [c["total_tokens"] for c in sess.session_calls] == [13163, 18815, 11523]
    assert [c["completion_tokens"] for c in sess.session_calls] == [3, 179, 3]
    assert [c["api_cost_usd"] for c in sess.session_calls] == pytest.approx(
        [0.002633, 0.001398, 0.002142], abs=1e-6
    )


def test_agy_resumed_turns_and_fresh_session_reset_and_api_key_cost_delta(tmp_path: Path) -> None:
    """Reproduces the 2026-12-15 live 3-turn agy 1.5.15 measurement + fresh session reset."""
    sess, _ = _make_session(tmp_path)
    cid = "13d0eeca-9d8f-41fd-ac63-bf86dafb84b8"

    for i, (inp, comp, cached, think, total) in enumerate(
        [
            (25264, 35, 0, 33, 25299),
            (27721, 70, 23059, 66, 27791),
            (53489, 105, 23059, 99, 53594),
        ],
        start=1,
    ):
        sess._record_turn(
            f"turn {i}",
            DriverTurnResult(
                text=str(i),
                driver="gemini-4-hydrogen-low",
                model="gemini-4-hydrogen-low",
                harness="agy",
                auth_mode="cached_login",
                prompt_tokens=inp,
                completion_tokens=comp,
                cached_tokens=cached,
                reasoning_tokens=think,
                total_tokens=total,
                harness_session_id=cid,
            ),
        )

    assert sess.meta.prompt_tokens == 53489
    assert sess.meta.completion_tokens == 105
    assert sess.meta.cached_tokens == 23059
    assert sess.meta.reasoning_tokens == 99
    assert sess.meta.total_tokens == 53594
    assert [c["completion_tokens"] for c in sess.session_calls] == [35, 35, 35]

    # A fresh session ID (e.g. after `resumed_fresh=True`) starts its own baseline at 0.
    sess._record_turn(
        "fresh",
        DriverTurnResult(
            text="fresh",
            driver="sonnet",
            model="claude-sonnet-5-5",
            harness="claude_code",
            auth_mode="api_key",
            prompt_tokens=500,
            completion_tokens=50,
            total_tokens=550,
            cost_usd=0.01,
            cost_source="reported",
            harness_session_id="new-sid-1",
        ),
    )
    sess._record_turn(
        "fresh-2",
        DriverTurnResult(
            text="fresh-2",
            driver="sonnet",
            model="claude-sonnet-5-5",
            harness="claude_code",
            auth_mode="api_key",
            prompt_tokens=1200,
            completion_tokens=120,
            total_tokens=1320,
            cost_usd=0.025,
            cost_source="reported",
            harness_session_id="new-sid-1",
        ),
    )
    assert sess.meta.cost_usd == pytest.approx(0.025, abs=1e-6)
    assert sess.session_calls[-1]["cost_usd"] == pytest.approx(0.015, abs=1e-6)
    assert sess.session_calls[-1]["total_tokens"] == 770


def test_delta_harness_turn_usage_preserves_non_monotonic_and_constant_mock_envelopes() -> None:
    meta = SessionMetadata(
        session_id="s1",
        cwd="/tmp",
        created_at="2026-12-15T00:00:00Z",
        updated_at="2026-12-15T00:00:00Z",
    )
    const = DriverTurnResult(
        text="ok",
        driver="sonnet",
        model="sonnet",
        harness="claude_code",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        harness_session_id="mock-sid",
    )
    d1 = delta_harness_turn_usage(meta, const)
    # Identical constant fixture on turn 2 must NOT be zeroed out.
    d2 = delta_harness_turn_usage(meta, const)
    assert d1.total_tokens == 150
    assert d2.total_tokens == 150

    # Smaller non-monotonic turn (per-turn CLI) must NOT subtract to 0.
    smaller = DriverTurnResult(
        text="ok",
        driver="sonnet",
        model="sonnet",
        harness="claude_code",
        prompt_tokens=60,
        completion_tokens=20,
        total_tokens=80,
        harness_session_id="mock-sid",
    )
    d3 = delta_harness_turn_usage(meta, smaller)
    assert d3.total_tokens == 80


async def test_agy_intra_turn_continuation_does_not_double_count_cumulative_envelope(
    tmp_path: Path,
) -> None:
    # Unit test for helper: cumulative same-conversation envelope takes second directly.
    merged = _merge_agy_continuation_usage(
        {"prompt_tokens": 24700, "completion_tokens": 380, "total_tokens": 25080},
        {
            "prompt_tokens": 27820,
            "completion_tokens": 806,
            "cached_tokens": 22430,
            "reasoning_tokens": 721,
            "total_tokens": 28626,
        },
        same_conversation=True,
    )
    assert merged["prompt_tokens"] == 27820
    assert merged["completion_tokens"] == 806
    assert merged["total_tokens"] == 28626

    # Non-cumulative (smaller) mock envelope still sums.
    summed = _merge_agy_continuation_usage(
        {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
        same_conversation=True,
    )
    assert summed["total_tokens"] == 185

    # End-to-end run_structured nudge with real cumulative agy envelope shape.
    first_env = json.dumps(
        {
            "conversation_id": "conv-cum-1",
            "status": "SUCCESS",
            "response": "",
            "usage": {"input_tokens": 24700, "output_tokens": 380, "total_tokens": 25080},
            "denied_actions": [{"action": "write_file", "display_name": "WriteFile"}],
        }
    )
    second_env = json.dumps(
        {
            "conversation_id": "conv-cum-1",
            "status": "SUCCESS",
            "response": '{"ok": true}',
            "usage": {
                "input_tokens": 27820,
                "output_tokens": 806,
                "cache_read_tokens": 22430,
                "thinking_tokens": 721,
                "total_tokens": 28626,
            },
        }
    )
    runner = MockCLIRunner(
        binaries={"agy": "/fake/agy"},
        responses=[
            (0, "1.5.15\n", ""),
            (0, "--settings\n", ""),
            (0, first_env, ""),
            (0, second_env, ""),
        ],
    )
    inv = await AntigravityCLIAdapter(runner=runner).run_structured(
        role="chat_supervisor",
        model="gemini-4-neon-medium",
        system="s",
        user="u",
        json_schema={"type": "object"},
        cwd=tmp_path,
        allow_changes=False,
    )
    assert inv.prompt_tokens == 27820
    assert inv.completion_tokens == 806
    assert inv.total_tokens == 28626


def test_agy_resumed_turns_with_price_list_api_cost_still_delta_when_cache_jumps(
    tmp_path: Path,
) -> None:
    """Critical #1 regression: agy price_list api_equivalent_cost drops when cache_read jumps
    on Turn 2 (e.g. $0.076 -> $0.018), which must NOT abort cumulative token deltaing."""
    from atlas.telemetry import api_equivalent_cost

    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "pricing:\n"
        "  gemini-4-neon:\n"
        "    input: 3.0\n"
        "    output: 15.0\n"
        "    cache_read: 0.15\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg)
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="neon-medium", permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=router,
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
    )
    cid = "13d0eeca-9d8f-41fd-ac63-bf86dafb84b8"
    for i, (inp, comp, cached, think, total) in enumerate(
        [
            (25264, 35, 0, 33, 25299),
            (27721, 70, 23059, 66, 27791),
            (53489, 105, 23059, 99, 53594),
        ],
        start=1,
    ):
        raw_entry = {
            "used_model": "gemini-4-neon-medium",
            "prompt_tokens": inp,
            "completion_tokens": comp,
            "cached_tokens": cached,
            "reasoning_tokens": think,
            "total_tokens": total,
            "cost_usd": None,
            "cost_source": "unavailable",
        }
        est_cost, est_src = api_equivalent_cost(raw_entry, router.pricing())
        assert est_cost is not None and est_src == "price_list"
        sess._record_turn(
            f"turn {i}",
            DriverTurnResult(
                text=str(i),
                driver="neon-medium",
                model="gemini-4-neon-medium",
                harness="agy",
                auth_mode="cached_login",
                prompt_tokens=inp,
                completion_tokens=comp,
                cached_tokens=cached,
                reasoning_tokens=think,
                total_tokens=total,
                cost_usd=None,
                cost_source="unavailable",
                api_cost_usd=est_cost,
                api_cost_source=est_src,
                harness_session_id=cid,
            ),
        )

    # Must delta cleanly (53,594 total, NOT 78,893 from Turn 2 fallback).
    assert sess.meta.total_tokens == 53594
    assert [c["total_tokens"] for c in sess.session_calls] == [25299, 2492, 25803]
    assert all(c["api_cost_usd"] is not None and c["api_cost_usd"] > 0 for c in sess.session_calls)


def test_zero_cost_envelope_and_transient_none_cost_preserve_baseline() -> None:
    meta = SessionMetadata(
        session_id="s1",
        cwd="/tmp",
        created_at="2026-12-15T00:00:00Z",
        updated_at="2026-12-15T00:00:00Z",
    )
    # Turn 1: establishes baseline
    delta_harness_turn_usage(
        meta,
        DriverTurnResult(
            text="1",
            driver="sonnet",
            model="sonnet",
            harness="claude_code",
            prompt_tokens=1000,
            completion_tokens=100,
            total_tokens=1100,
            cost_usd=0.01,
            cost_source="reported",
            harness_session_id="sid-z",
        ),
    )
    # Important #2: 0 tokens with cost_usd=0.0 must NOT clobber baseline.
    delta_harness_turn_usage(
        meta,
        DriverTurnResult(
            text="",
            driver="sonnet",
            model="sonnet",
            harness="claude_code",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            api_cost_usd=0.0,
            harness_session_id="sid-z",
        ),
    )
    assert meta.harness_usage_totals["claude_code:sid-z"]["total_tokens"] == 1100

    # Important #3: transient cost_usd=None on Turn 2 must preserve Turn 1's cost baseline.
    d2 = delta_harness_turn_usage(
        meta,
        DriverTurnResult(
            text="2",
            driver="sonnet",
            model="sonnet",
            harness="claude_code",
            prompt_tokens=1500,
            completion_tokens=150,
            total_tokens=1650,
            cost_usd=None,
            harness_session_id="sid-z",
        ),
    )
    assert d2.total_tokens == 550
    assert meta.harness_usage_totals["claude_code:sid-z"]["cost_usd"] == pytest.approx(0.01)

    d3 = delta_harness_turn_usage(
        meta,
        DriverTurnResult(
            text="3",
            driver="sonnet",
            model="sonnet",
            harness="claude_code",
            prompt_tokens=2000,
            completion_tokens=200,
            total_tokens=2200,
            cost_usd=0.03,
            cost_source="reported",
            harness_session_id="sid-z",
        ),
    )
    assert d3.total_tokens == 550
    assert d3.cost_usd == pytest.approx(0.02, abs=1e-6)


async def test_agy_continuation_merge_guards_cached_drop_and_changed_conv_id(
    tmp_path: Path,
) -> None:
    # Important #4a: if cached_tokens drops from 500 to 0, do not treat as cumulative (sum instead).
    merged = _merge_agy_continuation_usage(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "cached_tokens": 500,
            "total_tokens": 1050,
        },
        {
            "prompt_tokens": 1200,
            "completion_tokens": 60,
            "cached_tokens": 0,
            "total_tokens": 1260,
        },
        same_conversation=True,
    )
    assert merged["cached_tokens"] == 500
    assert merged["total_tokens"] == 2310

    # Important #4b: run_structured checks conversation_id on the continuation response.
    first_env = json.dumps(
        {
            "conversation_id": "conv-old",
            "status": "SUCCESS",
            "response": "",
            "usage": {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050},
            "denied_actions": [{"action": "write_file", "display_name": "WriteFile"}],
        }
    )
    second_env = json.dumps(
        {
            "conversation_id": "conv-brand-new",
            "status": "SUCCESS",
            "response": '{"ok": true}',
            "usage": {"input_tokens": 1200, "output_tokens": 60, "total_tokens": 1260},
        }
    )
    runner = MockCLIRunner(
        binaries={"agy": "/fake/agy"},
        responses=[
            (0, "1.5.15\n", ""),
            (0, "--settings\n", ""),
            (0, first_env, ""),
            (0, second_env, ""),
        ],
    )
    inv = await AntigravityCLIAdapter(runner=runner).run_structured(
        role="chat_supervisor",
        model="gemini-4-neon-medium",
        system="s",
        user="u",
        json_schema={"type": "object"},
        cwd=tmp_path,
        allow_changes=False,
    )
    # Different conversation_id -> summed, not deduplicated.
    assert inv.total_tokens == 2310
