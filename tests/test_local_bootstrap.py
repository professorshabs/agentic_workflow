"""Offline tests for exclusive LM Studio -> Ollama local_bootstrap lifecycle."""

from __future__ import annotations

import signal
from pathlib import Path
from typing import Any

from atlas.local_bootstrap import (
    RuntimeState,
    ensure_local_brain,
    load_runtime_state,
    save_runtime_state,
    stop_local_brain,
)
from atlas.local_models import LocalModelCandidate


def _builder_cfg() -> dict[str, Any]:
    return {
        "type": "local_harness",
        "local_providers": {
            "lm_studio": "http://localhost:1234/v1",
            "ollama": "http://localhost:11434/v1",
        },
        "preferred": ["google/gemma-4-12b-qat", "gemma4:12b-mlx", "gemma4:12b"],
        "only_preferred": True,
        "max_parameter_size_b": 14,
        "require_tools": True,
        "min_context_tokens": 49152,
    }


def _cand(
    provider: str,
    name: str,
    *,
    loaded: bool = True,
    param_b: float = 12.0,
    ctx: int = 49152,
) -> LocalModelCandidate:
    base_url = "http://localhost:1234/v1" if provider == "lm_studio" else "http://localhost:11434/v1"
    return LocalModelCandidate(
        provider=provider,  # type: ignore[arg-type]
        name=name,
        base_url=base_url,
        parameter_size_b=param_b,
        context_length=ctx,
        supports_tools=True,
        loaded=loaded,
    )


async def test_lm_studio_primary_unloads_26b_and_skips_ollama(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))
    cmds: list[list[str]] = []
    probes = [0]
    spawned: list[list[str]] = []

    async def fake_probe_lm(url: str, timeout: float):
        del url, timeout
        probes[0] += 1
        if probes[0] == 1:
            return [], "Connection refused"
        if probes[0] == 2:
            return [
                _cand("lm_studio", "google/gemma-4-26b-a4b-qat", loaded=True, param_b=26.0),
                _cand("lm_studio", "google/gemma-4-12b-qat", loaded=False, param_b=12.0, ctx=0),
            ], None
        if probes[0] == 3:
            return [
                _cand("lm_studio", "google/gemma-4-12b-qat", loaded=False, param_b=12.0, ctx=0),
            ], None
        return [_cand("lm_studio", "google/gemma-4-12b-qat", loaded=True, param_b=12.0)], None

    async def fake_run_cmd(args: list[str], **kwargs):
        del kwargs
        cmds.append(args)
        return 0, "ok", ""

    async def fake_smoke(cand: LocalModelCandidate):
        return True, f"ok:{cand.name}"

    async def fake_ctx(cand: LocalModelCandidate):
        del cand
        return 49152

    async def fake_sleep(_sec: float):
        return None

    def fake_spawn(args: list[str], **kwargs):
        del kwargs
        spawned.append(args)
        return 99999

    asked: list[str] = []

    async def approve_unload(message: str) -> bool:
        asked.append(message)
        return True

    res = await ensure_local_brain(
        _builder_cfg(),
        {
            "order": ["lm_studio", "ollama"],
            "lm_studio_context": 49152,
            "lm_studio_ttl_seconds": 1800,
        },
        run_cmd_fn=fake_run_cmd,
        spawn_fn=fake_spawn,
        probe_lm_studio_fn=fake_probe_lm,
        ollama_ps_fn=lambda _u, _t: _async_list(["gemma4:12b-mlx"]),
        smoke_check_fn=fake_smoke,
        runtime_context_fn=fake_ctx,
        sleep_fn=fake_sleep,
        find_lms_fn=lambda: "/Users/test/.lmstudio/bin/lms",
        find_ollama_fn=lambda: "/opt/homebrew/bin/ollama",
        confirm_unload_fn=approve_unload,
    )

    assert asked and "google/gemma-4-26b-a4b-qat" in asked[0]
    assert res.ready is True
    assert res.provider == "lm_studio"
    assert res.started_by_atlas is True
    assert res.candidate is not None and res.candidate.name == "google/gemma-4-12b-qat"
    assert spawned == []  # Ollama never started
    assert any("unload" in c for c in cmds)
    assert [
        "/Users/test/.lmstudio/bin/lms",
        "unload",
        "google/gemma-4-26b-a4b-qat",
    ] in cmds
    assert all("--all" not in c for c in cmds)
    assert any("--context-length" in c and "49152" in c and "--ttl" in c for c in cmds)
    assert res.warnings and "Ollama also has gemma4:12b-mlx" in res.warnings[0]
    state = load_runtime_state()
    assert state is not None and state.started_by_atlas is True and state.provider == "lm_studio"


async def _async_list(items: list[str]) -> list[str]:
    return items


async def test_ollama_fallback_starts_with_64k_context(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))
    spawned_envs: list[dict[str, str]] = []
    ol_probes = [0]

    async def fake_probe_lm(url: str, timeout: float):
        del url, timeout
        return [], "LM Studio not installed"

    async def fake_probe_ol(url: str, timeout: float):
        del url, timeout
        ol_probes[0] += 1
        if ol_probes[0] == 1:
            return [], "Connection refused"
        return [_cand("ollama", "gemma4:12b-mlx", loaded=False, param_b=12.0, ctx=64000)], None

    def fake_spawn(
        args: list[str], *, env: dict[str, str] | None = None, log_path: Path | None = None
    ):
        del args, log_path
        spawned_envs.append(dict(env or {}))
        return 424242

    async def fake_smoke(cand: LocalModelCandidate):
        return True, f"ok:{cand.name}"

    async def fake_ctx(cand: LocalModelCandidate):
        del cand
        return 64000

    async def fake_sleep(_sec: float):
        return None

    res = await ensure_local_brain(
        _builder_cfg(),
        {"order": ["lm_studio", "ollama"], "ollama_context": 64000, "ollama_keep_alive": "15m"},
        probe_lm_studio_fn=fake_probe_lm,
        probe_ollama_fn=fake_probe_ol,
        spawn_fn=fake_spawn,
        smoke_check_fn=fake_smoke,
        runtime_context_fn=fake_ctx,
        sleep_fn=fake_sleep,
        find_lms_fn=lambda: None,
        find_ollama_fn=lambda: "/opt/homebrew/bin/ollama",
    )

    assert res.ready is True
    assert res.provider == "ollama"
    assert res.started_by_atlas is True
    assert spawned_envs[0]["OLLAMA_CONTEXT_LENGTH"] == "64000"
    assert spawned_envs[0]["OLLAMA_KEEP_ALIVE"] == "15m"
    state = load_runtime_state()
    assert state is not None and state.pid == 424242 and state.provider == "ollama"


async def test_lm_unload_failure_blocks_ollama_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))
    ol_probes: list[str] = []
    spawned: list[list[str]] = []

    async def fake_probe_lm(url: str, timeout: float):
        del url, timeout
        return [
            _cand("lm_studio", "google/gemma-4-26b-a4b-qat", param_b=26.0),
            _cand("lm_studio", "google/gemma-4-12b-qat", loaded=False, ctx=0),
        ], None

    async def fake_probe_ol(url: str, timeout: float):
        del url, timeout
        ol_probes.append("probe")
        return [], "Connection refused"

    async def fake_run_cmd(args: list[str], **kwargs):
        del kwargs
        if "unload" in args:
            return 1, "", "model is busy"
        return 0, "ok", ""

    async def approve_unload(_message: str) -> bool:
        return True

    result = await ensure_local_brain(
        _builder_cfg(),
        run_cmd_fn=fake_run_cmd,
        spawn_fn=lambda args, **kwargs: spawned.append(args) or 123,
        probe_lm_studio_fn=fake_probe_lm,
        probe_ollama_fn=fake_probe_ol,
        find_lms_fn=lambda: "/Users/test/.lmstudio/bin/lms",
        find_ollama_fn=lambda: "/opt/homebrew/bin/ollama",
        confirm_unload_fn=approve_unload,
    )

    assert result.ready is False
    assert result.can_fallback is False
    assert "No safe fallback" in result.reason
    assert "model is busy" in result.reason
    assert ol_probes == []
    assert spawned == []


async def test_failed_atlas_started_lm_server_is_stopped_before_ollama_fallback(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))
    events: list[str] = []
    lm_probes = [0]
    ol_probes = [0]

    async def fake_probe_lm(url: str, timeout: float):
        del url, timeout
        lm_probes[0] += 1
        if lm_probes[0] == 1:
            return [], "Connection refused"
        return [_cand("lm_studio", "llama3:8b", loaded=False, param_b=8, ctx=32768)], None

    async def fake_probe_ol(url: str, timeout: float):
        del url, timeout
        ol_probes[0] += 1
        if ol_probes[0] == 1:
            return [], "Connection refused"
        return [_cand("ollama", "gemma4:12b-mlx", loaded=False, ctx=64000)], None

    async def fake_run_cmd(args: list[str], **kwargs):
        del kwargs
        events.append(" ".join(args))
        return 0, "ok", ""

    def fake_spawn(args: list[str], **kwargs):
        del kwargs
        events.append("spawn ollama")
        return 424242

    result = await ensure_local_brain(
        _builder_cfg(),
        run_cmd_fn=fake_run_cmd,
        spawn_fn=fake_spawn,
        probe_lm_studio_fn=fake_probe_lm,
        probe_ollama_fn=fake_probe_ol,
        smoke_check_fn=lambda _cand: _async_bool(True, "ok"),
        runtime_context_fn=lambda _cand: _async_ctx(64000),
        sleep_fn=lambda _sec: _async_none(),
        find_lms_fn=lambda: "/Users/test/.lmstudio/bin/lms",
        find_ollama_fn=lambda: "/opt/homebrew/bin/ollama",
    )

    assert result.ready is True
    assert result.provider == "ollama"
    assert events.index("/Users/test/.lmstudio/bin/lms server stop") < events.index(
        "spawn ollama"
    )


async def test_failed_atlas_started_ollama_is_terminated(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))
    probes = [0]
    killed: list[tuple[int, int]] = []

    async def unavailable_lm(url: str, timeout: float):
        del url, timeout
        return [], "LM Studio is not installed"

    async def ollama_without_preferred_model(url: str, timeout: float):
        del url, timeout
        probes[0] += 1
        if probes[0] == 1:
            return [], "Connection refused"
        return [_cand("ollama", "llama3:8b", loaded=False, param_b=8, ctx=32768)], None

    result = await ensure_local_brain(
        _builder_cfg(),
        probe_lm_studio_fn=unavailable_lm,
        probe_ollama_fn=ollama_without_preferred_model,
        spawn_fn=lambda _args, **_kwargs: 54321,
        find_lms_fn=lambda: None,
        find_ollama_fn=lambda: "/opt/homebrew/bin/ollama",
        is_ollama_pid_fn=lambda pid: pid == 54321,
        kill_fn=lambda pid, sig: killed.append((pid, sig)),
    )

    assert result.ready is False
    assert "No preferred Ollama model installed" in result.reason
    assert killed == [(54321, signal.SIGTERM)]


async def _async_bool(value: bool, message: str) -> tuple[bool, str]:
    return value, message


async def _async_ctx(value: int) -> int:
    return value


async def _async_none() -> None:
    return None


async def test_ollama_missing_model_prints_pull_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))

    async def fake_probe_lm(url: str, timeout: float):
        del url, timeout
        return [], "unreachable"

    async def fake_probe_ol(url: str, timeout: float):
        del url, timeout
        return [_cand("ollama", "llama3:8b", loaded=False, param_b=8.0, ctx=32768)], None

    res = await ensure_local_brain(
        _builder_cfg(),
        probe_lm_studio_fn=fake_probe_lm,
        probe_ollama_fn=fake_probe_ol,
        find_lms_fn=lambda: None,
        find_ollama_fn=lambda: "/opt/homebrew/bin/ollama",
    )
    assert res.ready is False
    assert "ollama pull gemma4:12b-mlx" in res.reason


async def test_stop_local_brain_respects_ownership(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))
    # Pre-existing user Ollama server should NOT be killed.
    save_runtime_state(
        RuntimeState(
            provider="ollama",
            pid=None,
            started_by_atlas=False,
            base_url="http://localhost:11434/v1",
            started_at="2026-11-27T00:00:00Z",
        )
    )
    killed: list[tuple[int, int]] = []
    msgs = await stop_local_brain(kill_fn=lambda p, s: killed.append((p, s)))
    assert killed == []
    assert "untouched" in msgs[0].lower()

    # Atlas-owned Ollama PID IS killed when verified as ollama.
    save_runtime_state(
        RuntimeState(
            provider="ollama",
            pid=55555,
            started_by_atlas=True,
            base_url="http://localhost:11434/v1",
            started_at="2026-11-27T00:00:00Z",
        )
    )
    msgs2 = await stop_local_brain(
        is_ollama_pid_fn=lambda pid: pid == 55555,
        kill_fn=lambda p, s: killed.append((p, s)),
    )
    assert killed == [(55555, signal.SIGTERM)]
    assert "55555" in msgs2[0]
