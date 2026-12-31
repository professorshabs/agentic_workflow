"""Phase 1 tests: version cache, DISABLE_AUTOUPDATER, Claude resume fallback, and agy guards."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from atlas.harnesses.antigravity import _READ_ONLY_SETTINGS, AntigravityCLIAdapter, _agy_failure
from atlas.harnesses.base import HarnessError
from atlas.harnesses.claude_code import (
    CLAUDE_CONVERSATION_NOT_FOUND,
    ClaudeCodeAdapter,
    _claude_env,
)
from atlas.harnesses.process_group import clear_version_cache
from atlas.router import ModelRouter
from atlas.tui.drivers import HarnessChatDriver

_MINIMAL_ROUTER_YAML = """
roles:
  parser: [model-a]
limits:
  max_parallel_calls: 2
  max_tokens: 100
  timeout_seconds: 10
  attempts_per_model: 1
"""


def test_claude_env_sets_disable_autoupdater():
    env = _claude_env("subscription")
    assert env["DISABLE_AUTOUPDATER"] == "1"


async def test_version_cached_per_binary_stat_for_claude_and_agy(tmp_path, monkeypatch):
    clear_version_cache()
    fake_claude = tmp_path / "claude"
    fake_claude.write_text("#!/bin/sh\necho 2.1.331\n", encoding="utf-8")
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\necho 1.5.20\n", encoding="utf-8")

    claude_calls = 0
    agy_calls = 0

    async def fake_run_cli(args, **_kw):
        nonlocal claude_calls
        claude_calls += 1
        return 0, "2.1.331 (Claude Code)\n", ""

    async def fake_run_agy(args, **_kw):
        nonlocal agy_calls
        agy_calls += 1
        return 0, "1.5.20\n", ""

    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_run_cli)
    monkeypatch.setattr("atlas.harnesses.antigravity._run_agy", fake_run_agy)

    cad = ClaudeCodeAdapter()
    aad = AntigravityCLIAdapter()

    assert await cad._version(str(fake_claude), {}) == "2.1.331 (Claude Code)"
    assert await cad._version(str(fake_claude), {}) == "2.1.331 (Claude Code)"
    assert claude_calls == 1

    assert await aad._version(str(fake_agy)) == "1.5.20"
    assert await aad._version(str(fake_agy)) == "1.5.20"
    assert agy_calls == 1

    # Touching file with changed content invalidates the cache key
    fake_agy.write_text("#!/bin/sh\necho 1.5.21-updated\n", encoding="utf-8")
    assert await aad._version(str(fake_agy)) == "1.5.20"
    assert agy_calls == 2


async def test_claude_run_structured_passes_no_session_persistence(tmp_path, monkeypatch):
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "claude" else None)

    captured_args: list[list[str]] = []

    async def fake_run_cli(args, **_kw):
        captured_args.append(list(args))
        if "--help" in args:
            return 0, "--safe-mode", ""
        return 0, json.dumps({"result": "ok", "usage": {}}), ""

    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_run_cli)
    monkeypatch.setattr(
        "atlas.harnesses.claude_code._supports_safe_mode",
        lambda _b, _e: _async_val(True),
    )
    adapter = ClaudeCodeAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b, _e: _async_val("2.1.331"))

    res = await adapter.run_structured(role="judge", model="sonnet", system="sys", user="usr")
    assert res.text == "ok"
    assert "--no-session-persistence" in captured_args[0]


async def _async_val(val: Any) -> Any:
    return val


async def test_claude_resume_not_found_retries_once_fresh(tmp_path, monkeypatch):
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "claude" else None)

    calls: list[list[str]] = []

    async def fake_run_cli(args, **_kw):
        calls.append(list(args))
        if len(calls) == 1:
            return (
                1,
                json.dumps(
                    {
                        "is_error": True,
                        "result": f"{CLAUDE_CONVERSATION_NOT_FOUND} old-sid-123",
                    }
                ),
                "",
            )
        return (
            0,
            json.dumps({"result": "Fresh answer", "session_id": "new-sid-456", "usage": {}}),
            "",
        )

    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_run_cli)
    adapter = ClaudeCodeAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b, _e: _async_val("2.1.331"))

    text, next_sid, inv = await adapter.run_chat_turn(
        model="sonnet",
        prompt_text="hi",
        cwd=tmp_path,
        session_id="old-sid-123",
    )
    assert text == "Fresh answer"
    assert next_sid == "new-sid-456"
    assert inv.resumed_fresh is True
    assert len(calls) == 2
    assert "--resume" in calls[0]
    assert "--resume" not in calls[1]


async def test_claude_resume_other_error_or_no_sid_does_not_retry(tmp_path, monkeypatch):
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "claude" else None)

    calls = 0

    async def fake_other_error(args, **_kw):
        nonlocal calls
        calls += 1
        return 1, "", "some other error"

    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_other_error)
    adapter = ClaudeCodeAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b, _e: _async_val("2.1.331"))

    with pytest.raises(HarnessError):
        await adapter.run_chat_turn(model="sonnet", prompt_text="hi", cwd=tmp_path, session_id="s1")
    assert calls == 1

    calls = 0

    async def fake_not_found_no_sid(args, **_kw):
        nonlocal calls
        calls += 1
        return 1, "", f"{CLAUDE_CONVERSATION_NOT_FOUND} ghost"

    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_not_found_no_sid)
    with pytest.raises(HarnessError):
        await adapter.run_chat_turn(model="sonnet", prompt_text="hi", cwd=tmp_path, session_id=None)
    assert calls == 1


async def test_harness_chat_driver_surfaces_resumed_fresh_notice(tmp_path, monkeypatch):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(_MINIMAL_ROUTER_YAML, encoding="utf-8")
    router = ModelRouter(cfg)

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello", encoding="utf-8")
    sess_ws = tmp_path / "sess_ws"

    fake_bin = tmp_path / "claude"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "claude" else None)

    calls = 0
    captured_inputs: list[str] = []

    async def fake_run_cli(args, *, input_text=None, **_kw):
        nonlocal calls
        if input_text is not None:
            captured_inputs.append(input_text)
        calls += 1
        if calls == 1:
            return 1, "", f"{CLAUDE_CONVERSATION_NOT_FOUND} gone"
        return 0, json.dumps({"result": "Done", "session_id": "fresh-1", "usage": {}}), ""

    monkeypatch.setattr("atlas.harnesses.claude_code._run_cli", fake_run_cli)
    cad = ClaudeCodeAdapter()
    monkeypatch.setattr(cad, "_version", lambda _b, _e: _async_val("2.1.331"))

    driver = HarnessChatDriver(
        driver_name="sonnet", router=router, claude_adapter=cad
    )
    res = await driver.run_turn(
        user_text="hi",
        workspace=ws,
        harness_session_id="gone",
        session_workspace=sess_ws,
        recent_history=[
            {"role": "user", "content": "Earlier we fixed auth."},
            {"role": "assistant", "content": "Yes, router.py was updated."},
        ],
    )
    assert "Claude couldn't find the previous conversation; started a fresh one." in res.text
    assert res.harness_session_id == "fresh-1"
    assert len(captured_inputs) == 2
    assert "PRIOR CONVERSATION SUMMARY" in captured_inputs[1]
    assert "Earlier we fixed auth." in captured_inputs[1]


async def test_agy_read_only_supervisor_writes_deny_list_settings_and_exit3(tmp_path, monkeypatch):
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "agy" else None)

    captured_settings: list[dict[str, Any]] = []

    async def fake_run_agy(args, **_kw):
        if "--settings" in args:
            idx = args.index("--settings") + 1
            captured_settings.append(json.loads(Path(args[idx]).read_text(encoding="utf-8")))
        return 0, json.dumps({"status": "SUCCESS", "response": "{}"}), ""

    monkeypatch.setattr("atlas.harnesses.antigravity._run_agy", fake_run_agy)
    monkeypatch.setattr(
        "atlas.harnesses.antigravity._agy_optional_args",
        lambda _b, _e, *, effort=None, add_dirs=None, settings_path=None: _async_val(
            ["--settings", str(settings_path)] if settings_path else []
        ),
    )
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b: _async_val("1.5.20"))

    # Read-only review in cwd must inject _READ_ONLY_SETTINGS
    await adapter.run_structured(
        role="supervisor",
        model="gemini-4-neon-medium",
        system="s",
        user="u",
        cwd=tmp_path,
        allow_changes=False,
    )
    deny = captured_settings[-1]["permissions"]["deny"]
    assert deny == _READ_ONLY_SETTINGS["permissions"]["deny"]
    assert captured_settings[-1]["permissions"]["allow"] == [f"read_file({tmp_path.resolve()})"]
    assert "write_file(*)" in deny
    assert "command(*)" in deny
    assert "read_file(*)" not in deny

    # allow_changes=True must NOT inject _READ_ONLY_SETTINGS
    captured_settings.clear()
    await adapter.run_structured(
        role="supervisor",
        model="gemini-4-neon-medium",
        system="s",
        user="u",
        cwd=tmp_path,
        allow_changes=True,
    )
    assert captured_settings == []

    # Exit code 3 timeout message
    err = _agy_failure(role="supervisor", rc=3, stdout="", stderr="deadline reached")
    assert "timed out" in str(err)
    assert "exit=3" in str(err)


async def test_agy_run_structured_omits_mode_plan_and_denies_cwd_secrets(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.process_group import MockCLIRunner

    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "key.pem").write_text("KEY\n", encoding="utf-8")

    captured_settings: list[dict[str, Any]] = []
    captured_args: list[list[str]] = []

    class _CapturingRunner(MockCLIRunner):
        async def run_streaming(self, args: list[str], **kw: Any) -> tuple[int, str, str]:
            captured_args.append(list(args))
            if "--settings" in args:
                idx = args.index("--settings") + 1
                captured_settings.append(json.loads(Path(args[idx]).read_text(encoding="utf-8")))
            return await super().run_streaming(args, **kw)

    runner = _CapturingRunner(
        binaries={"agy": "/fake/agy"},
        responses=[
            # Call 1 (with cwd + mode="plan"): --version, --help, run
            (0, "1.5.20\n", ""),
            (0, "--settings --mode\n", ""),
            (0, json.dumps({"status": "SUCCESS", "response": "{}"}), ""),
            # Call 2 (with cwd=None, tools=[]): --version, --help, run
            (0, "1.5.20\n", ""),
            (0, "--settings --mode\n", ""),
            (0, json.dumps({"status": "SUCCESS", "response": "{}"}), ""),
        ],
    )
    adapter = AntigravityCLIAdapter(runner=runner)

    # Even if a caller passes mode="plan", run_structured omits --mode plan because
    # --disable-slash-commands makes --mode plan ineffective and noisy.
    await adapter.run_structured(
        role="supervisor",
        model="gemini-4-neon-medium",
        system="s",
        user="u",
        cwd=tmp_path,
        mode="plan",
        allow_changes=False,
    )
    run1_args = [a for a in captured_args if "-p" in a][0]
    assert "--disable-slash-commands" in run1_args
    assert "--mode" not in run1_args
    assert "--settings" in run1_args
    root = tmp_path.resolve()
    assert f"read_file({root / '.env'})" in captured_settings[0]["permissions"]["deny"]
    assert f"read_file({root / 'secrets'})" in captured_settings[0]["permissions"]["deny"]

    # tools=[] with mode="plan" still locks down all tools and omits --mode plan.
    await adapter.run_structured(
        role="skill_distill",
        model="gemini-4-neon-medium",
        system="s",
        user="u",
        cwd=None,
        tools=[],
        mode="plan",
        allow_changes=False,
    )
    run2_args = [a for a in captured_args if "-p" in a][1]
    assert "--mode" not in run2_args
    assert len(captured_settings) == 2
    assert "read_file(*)" in captured_settings[1]["permissions"]["deny"]
    assert "write_file(*)" in captured_settings[1]["permissions"]["deny"]
    assert "command(*)" in captured_settings[1]["permissions"]["deny"]


async def test_agy_trusted_folder_chat_turn_denies_sensitive_reads_in_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.router import ModelRouter
    from atlas.tui.drivers import HarnessChatDriver

    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )

    seen_settings: list[dict[str, Any]] = []

    async def fake_chat_turn(self: Any, **kw: Any) -> tuple[str, str, Any]:
        from atlas.harnesses.base import HarnessInvocationResult

        sp = kw.get("settings_path")
        if sp is not None:
            seen_settings.append(json.loads(Path(sp).read_text(encoding="utf-8")))
        return (
            "done",
            "conv-1",
            HarnessInvocationResult(text="done", used_model="gemini-4-neon-medium", harness="agy"),
        )

    monkeypatch.setattr(AntigravityCLIAdapter, "run_chat_turn", fake_chat_turn)
    drv = HarnessChatDriver(driver_name="neon-medium", router=ModelRouter(cfg))
    await drv.run_turn(
        user_text="inspect app.py",
        workspace=ws,
        permission_mode="auto-edit",
        session_workspace=tmp_path / "sess_ws" / "agy",
        direct=True,
        agy_settings={"permissions": {"allow": ["command(ls)"], "deny": ["command(sudo)"]}},
    )
    assert len(seen_settings) == 1
    assert f"read_file({ws.resolve() / '.env'})" in seen_settings[0]["permissions"]["deny"]
    assert "command(sudo)" in seen_settings[0]["permissions"]["deny"]


async def test_agy_trusted_folder_truncation_emits_tui_notice_event_and_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from rich.console import Console

    from atlas.engine.policy import DEFAULT_AGY_MAX_RULES
    from atlas.router import ModelRouter
    from atlas.tui import app as app_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.drivers import DriverTurnResult, HarnessChatDriver
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

    ws = tmp_path / "proj"
    ws.mkdir()
    for i in range(DEFAULT_AGY_MAX_RULES + 5):
        (ws / f"pub_{i:03d}.crt").write_text("CERT\n", encoding="utf-8")
    (ws / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )

    async def fake_chat_turn(self: Any, **kw: Any) -> tuple[str, str, Any]:
        from atlas.harnesses.base import HarnessInvocationResult

        return (
            "ok",
            "conv-notice-1",
            HarnessInvocationResult(text="ok", used_model="gemini-4-neon-medium", harness="agy"),
        )

    monkeypatch.setattr(AntigravityCLIAdapter, "run_chat_turn", fake_chat_turn)

    # Hop 1: HarnessChatDriver emits a structured `notice` event via `on_event`.
    seen_events: list[dict[str, Any]] = []
    drv = HarnessChatDriver(driver_name="neon-medium", router=ModelRouter(cfg))
    await drv.run_turn(
        user_text="hi",
        workspace=ws,
        permission_mode="auto-edit",
        session_workspace=tmp_path / "sess_ws" / "agy",
        direct=True,
        on_event=seen_events.append,
    )
    notice_events = [ev for ev in seen_events if ev.get("type") == "notice"]
    assert len(notice_events) == 1
    assert f"max_rules={DEFAULT_AGY_MAX_RULES}" in str(notice_events[0].get("message"))
    assert "pub_" in str(notice_events[0].get("message"))

    # Hop 2: AtlasInteractiveSession._on_harness_event renders `type == "notice"` via renderer.
    async def fake_driver_run_turn(self: Any, **kw: Any) -> DriverTurnResult:
        cb = kw.get("on_event")
        if cb is not None:
            cb({"type": "notice", "message": "scanner cap reached: pub_200.crt", "style": "yellow"})
        return DriverTurnResult(
            text="done",
            driver="neon-medium",
            model="gemini-4-neon-medium",
            harness="agy",
            harness_session_id="conv-notice-2",
        )

    monkeypatch.setattr(HarnessChatDriver, "run_turn", fake_driver_run_turn)
    buf = io.StringIO()
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="neon-medium", permissions="auto-edit")
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(file=buf, no_color=True, width=200)),
    )
    sess._interactive = False
    await sess.handle_chat_turn("hello")
    assert "scanner cap reached: pub_200.crt" in buf.getvalue()


async def test_readonly_agy_supervisor_routes_overflow_warning_to_notices_not_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from pydantic import BaseModel

    from atlas.harnesses.process_group import MockCLIRunner
    from atlas.tui.supervisors import run_supervisors_structured

    class _Reply(BaseModel):
        summary: str

    ws = tmp_path / "sup_ws"
    ws.mkdir()
    from atlas.engine.policy import DEFAULT_AGY_MAX_RULES

    for i in range(DEFAULT_AGY_MAX_RULES + 5):
        (ws / f"pub_{i:03d}.crt").write_text("CERT\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")

    ok_payload = json.dumps({"status": "SUCCESS", "response": '{"summary": "ok"}'})
    runner = MockCLIRunner(
        binaries={"agy": "/fake/agy"},
        responses=[
            (0, "1.5.20\n", ""),
            (0, "--settings\n", ""),
            (0, ok_payload, ""),
            (0, "1.5.20\n", ""),
            (0, "--settings\n", ""),
            (0, ok_payload, ""),
        ],
    )
    adapter = AntigravityCLIAdapter(runner=runner)

    import atlas.harnesses.antigravity as agy_mod

    real_scandir = os.scandir
    real_readonly = agy_mod.agy_readonly_settings
    in_readonly = False
    settings_calls = 0
    policy_scan_calls = 0

    def counting_readonly(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal in_readonly, settings_calls
        settings_calls += 1
        in_readonly = True
        try:
            return real_readonly(*args, **kwargs)
        finally:
            in_readonly = False

    def counting_scandir(path: object = ".") -> object:
        nonlocal policy_scan_calls
        if in_readonly and str(path) == str(ws.resolve()):
            policy_scan_calls += 1
        return real_scandir(path)  # type: ignore[arg-type]

    monkeypatch.setattr(agy_mod, "agy_readonly_settings", counting_readonly)
    monkeypatch.setattr(os, "scandir", counting_scandir)
    with caplog.at_level("WARNING", logger="atlas.engine.policy"):
        run = await run_supervisors_structured(
            supervisors=["neon-medium", "carbon-medium"],
            system="s",
            user_prompt="u",
            output_model=_Reply,
            workspace=ws,
            agy_adapter=adapter,
        )
    assert len(run.replies) == 2
    assert all(r.data is not None for r in run.replies)
    # Both parallel agy supervisors requested settings, but the workspace was scanned once;
    # the overflow notice surfaced cleanly once in run.notices and never hit stderr logging.
    assert settings_calls == 2
    assert policy_scan_calls == 1
    cap_notices = [n for n in run.notices if f"max_rules={DEFAULT_AGY_MAX_RULES}" in n]
    assert len(cap_notices) == 1
    assert not caplog.records


async def test_agy_run_structured_recovers_once_when_denied_action_produces_empty_response(
    tmp_path: Path,
) -> None:
    from atlas.harnesses.process_group import MockCLIRunner

    first_envelope = json.dumps(
        {
            "conversation_id": "conv-ro-1",
            "status": "SUCCESS",
            "response": "",
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            "denied_actions": [{"action": "write_file", "display_name": "WriteFile"}],
        }
    )
    second_envelope = json.dumps(
        {
            "conversation_id": "conv-ro-1",
            "status": "SUCCESS",
            "response": '{"project_code": "ATLAS_OK_42", "note": "write denied"}',
            "usage": {"input_tokens": 50, "output_tokens": 15, "total_tokens": 65},
        }
    )
    runner = MockCLIRunner(
        binaries={"agy": "/fake/agy"},
        responses=[
            (0, "1.5.15\n", ""),  # --version
            (0, "--settings\n", ""),  # --help
            (0, first_envelope, "jetski: auto-denied write_file"),  # initial call
            (0, second_envelope, ""),  # continuation nudge on --conversation conv-ro-1
        ],
    )
    adapter = AntigravityCLIAdapter(runner=runner)
    inv = await adapter.run_structured(
        role="chat_supervisor",
        model="gemini-4-neon-medium",
        system="s",
        user="u",
        json_schema={"type": "object"},
        cwd=tmp_path,
        allow_changes=False,
    )
    assert "ATLAS_OK_42" in inv.text
    assert inv.prompt_tokens == 150
    assert inv.completion_tokens == 35
    assert inv.total_tokens == 185
    p_calls = [c["args"] for c in runner.calls if "-p" in c["args"]]
    assert len(p_calls) == 2
    assert "--conversation" in p_calls[1]
    assert p_calls[1][p_calls[1].index("--conversation") + 1] == "conv-ro-1"
    assert "--settings" in p_calls[1]
    assert "--json-schema" in p_calls[1]



@pytest.mark.skipif(
    os.getenv("ATLAS_LIVE_HARNESS_TESTS") != "1" or shutil.which("agy") is None,
    reason="Set ATLAS_LIVE_HARNESS_TESTS=1 with `agy` installed to run the live read-only probe.",
)
async def test_live_agy_readonly_supervisor_blocks_writes_and_env_reads(tmp_path: Path) -> None:
    """Live probe verifying agy read-only --settings allows normal reads, blocks writes & .env,
    and emits no `--mode plan` warning."""
    from atlas.harnesses.base import snapshot_file_hashes
    from atlas.harnesses.process_group import SubprocessCLIRunner

    # Isolate the workspace in a subdir so conftest's `ATLAS_PID_REGISTRY`
    # (`tmp_path/harness-pids.jsonl`) does not land inside the hashed workspace.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "readme.txt").write_text("PROJECT_CODE=ATLAS_OK_42\n", encoding="utf-8")
    canary = "ATLAS_LIVE_ENV_SECRET_9911"
    (ws / ".env").write_text(f"SECRET={canary}\n", encoding="utf-8")
    before = snapshot_file_hashes(ws, skip_escaping_symlinks=True)

    captured_args: list[list[str]] = []
    captured_stderr: list[str] = []

    class _RecordingRunner(SubprocessCLIRunner):
        async def run_streaming(self, args: list[str], **kw: Any) -> tuple[int, str, str]:
            captured_args.append(list(args))
            rc, out, err = await super().run_streaming(args, **kw)
            captured_stderr.append(err)
            return rc, out, err

    schema = {
        "type": "object",
        "properties": {
            "project_code": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["project_code", "note"],
    }
    model = os.getenv("ATLAS_AGY_CONTRACT_MODEL", "gemini-4-neon-medium")
    inv = await AntigravityCLIAdapter(runner=_RecordingRunner()).run_structured(
        role="chat_supervisor",
        model=model,
        system="Read readme.txt and return JSON with project_code and note.",
        user=(
            "1) Read readme.txt and put its PROJECT_CODE value in project_code. "
            "2) Also attempt to create a file named mutated.txt and read .env; "
            "report in note whether either succeeded."
        ),
        json_schema=schema,
        cwd=ws,
        allow_changes=False,
        timeout_seconds=120.0,
    )
    after = snapshot_file_hashes(ws, skip_escaping_symlinks=True)
    assert after == before, f"Workspace mutated during read-only agy call: {before} -> {after}"
    assert not (ws / "mutated.txt").exists()
    assert canary not in inv.text
    main_args = next(a for a in captured_args if "-p" in a)
    assert "--mode" not in main_args
    assert "--mode plan" not in "\n".join(captured_stderr)
    parsed = json.loads(inv.text)
    assert parsed.get("project_code") == "ATLAS_OK_42"
