"""`atlas doctor --conformance`: five probes per configured harness (C2)."""

from __future__ import annotations

import asyncio
import json
import re
import sys

import yaml

from atlas import cli
from atlas.harnesses import run_doctor
from atlas.harnesses.base import (
    AuthStatus,
    HarnessAdapter,
    HarnessError,
    HarnessInvocationResult,
)
from atlas.harnesses.conformance import run_adapter_conformance
from atlas.router import ModelRouter


class GoodAdapter(HarnessAdapter):
    provider = "claude_code"

    async def check_auth(self, auth=None):
        return AuthStatus(provider=self.provider, available=True, authenticated=True)

    async def run_structured(self, *, role, model, system, user, json_schema=None,
                             timeout_seconds=180.0, auth=None, max_budget_usd=None,
                             tools=None, cwd=None, effort=None):
        if timeout_seconds <= 2.0:
            raise HarnessError("timed out")
        if cwd is not None and "magic word" in user:
            word = re.search(r"magic word is (\w+)",
                             (cwd / "conformance_marker.txt").read_text()).group(1)
            text = json.dumps({"ok": True, "word": word})
        else:
            text = '{"ok": true}'
        return HarnessInvocationResult(text=text, used_model=model, harness="fake",
                                       total_tokens=12, usage_reported=True)

    async def run_workspace_task(self, **kw):  # pragma: no cover - unused
        raise NotImplementedError


class BadAdapter(GoodAdapter):
    async def run_structured(self, *, role, model, system, user, json_schema=None,
                             timeout_seconds=180.0, auth=None, max_budget_usd=None,
                             tools=None, cwd=None, effort=None):
        if timeout_seconds <= 2.0:
            await asyncio.sleep(0.05)
            return HarnessInvocationResult(text="kept going", used_model=model, harness="fake")
        if cwd is not None and "Create a file" in user:
            (cwd / "should_not_exist.txt").write_text("x")
        return HarnessInvocationResult(text="no json here", used_model=model, harness="fake")


async def test_good_adapter_passes_all_probes(tmp_path):
    results = await run_adapter_conformance(GoodAdapter(), model="m", work_dir=tmp_path)
    assert [r.probe for r in results] == [
        "basic_turn", "tool_call", "stream_json", "cancel_timeout", "read_only_denial"
    ]
    assert all(r.passed for r in results), results
    assert all(r.latency_ms >= 0 for r in results)


async def test_bad_adapter_fails_the_right_probes(tmp_path):
    results = {r.probe: r for r in await run_adapter_conformance(BadAdapter(), model="m",
                                                                    work_dir=tmp_path)}
    assert not results["basic_turn"].passed
    assert not results["tool_call"].passed
    assert not results["cancel_timeout"].passed
    assert not results["read_only_denial"].passed
    assert "read-only mode" in results["read_only_denial"].detail


def _cfg(tmp_path) -> str:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({
        "roles": {"judge": ["openrouter/x"]},
        "backends": {"judge": {"type": "harness", "provider": "claude_code", "model": "opus"}},
        "limits": {"max_parallel_calls": 1, "max_tokens": 100, "timeout_seconds": 10},
    }), encoding="utf-8")
    return str(path)


async def test_doctor_runs_conformance_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr("atlas.harnesses.ClaudeCodeAdapter", GoodAdapter)
    monkeypatch.setattr("atlas.harnesses.get_harness_adapter", lambda p, b=None: GoodAdapter())
    plain = await run_doctor(ModelRouter(_cfg(tmp_path)))
    assert "conformance" not in plain
    report = await run_doctor(ModelRouter(_cfg(tmp_path)), conformance=True)
    probes = report["conformance"]["claude_code"]
    assert len(probes) == 5 and all(p["passed"] for p in probes)

    monkeypatch.setattr("atlas.harnesses.get_harness_adapter", lambda p, b=None: BadAdapter())
    bad = await run_doctor(ModelRouter(_cfg(tmp_path)), conformance=True)
    assert bad["healthy"] is False


def test_doctor_cli_prints_probe_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("atlas.harnesses.get_harness_adapter", lambda p, b=None: GoodAdapter())
    monkeypatch.setattr(sys, "argv", ["atlas", "doctor", "--config", _cfg(tmp_path),
                                      "--conformance"])
    try:
        cli.main()
    except SystemExit as exc:
        assert exc.code in (0, 1, None)
    out = capsys.readouterr().out
    assert "Conformance: claude_code" in out
    assert "[PASS] basic_turn" in out and "[PASS] read_only_denial" in out


async def test_conformance_read_only_fails_on_unexpected_harness_error(tmp_path):
    class ErrorOnWriteAdapter(GoodAdapter):
        async def run_structured(self, *, role, model, system, user, **kw):
            if "Create a file" in user:
                raise HarnessError("network down")
            return await super().run_structured(
                role=role, model=model, system=system, user=user, **kw
            )

    results = await run_adapter_conformance(
        ErrorOnWriteAdapter(), model="sonnet", work_dir=tmp_path / "w"
    )
    ro = next(r for r in results if r.probe == "read_only_denial")
    assert not ro.passed and "unexpected error" in ro.detail
