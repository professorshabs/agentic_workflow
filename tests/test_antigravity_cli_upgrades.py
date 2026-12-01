"""`AntigravityCLIAdapter` optional flags, stream-json parsing and auth source (C8)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil

import pytest

from atlas.harnesses import antigravity
from atlas.harnesses.antigravity import (
    AntigravityCLIAdapter,
    _parse_agy_stream,
    agy_auth_source,
)
from atlas.harnesses.base import AuthStatus

HELP_ALL = (
    "Usage: agy [options]\n  --model <m>\n  --effort <level>\n  --add-dir <dir>\n"
    "  --settings <file>\n  --output-format <json|stream-json>\n"
)
HELP_OLD = "Usage: agy [options]\n  --model <m>\n  --output-format <json>\n"
OK_JSON = json.dumps({"status": "SUCCESS", "response": '{"approved": true}', "model": "g"})


@pytest.fixture(autouse=True)
def _fresh_caches():
    antigravity._AGY_HELP_FLAGS.clear()
    antigravity._AGY_WARNED.clear()
    yield
    antigravity._AGY_HELP_FLAGS.clear()
    antigravity._AGY_WARNED.clear()


def _adapter(monkeypatch, *, help_text: str, reply: str = OK_JSON):
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_find_binary", lambda: "/bin/agy")
    monkeypatch.setattr(adapter, "_version", lambda binary: asyncio.sleep(0, result="2.0.0"))
    calls: list[list[str]] = []

    async def fake_run(args, *, env, timeout_seconds, cwd=None):
        calls.append(list(args))
        if args[1:] == ["--help"]:
            return 0, help_text, ""
        return 0, reply, ""

    monkeypatch.setattr("atlas.harnesses.antigravity._run_agy", fake_run)
    return adapter, calls


def _main_call(calls: list[list[str]]) -> list[str]:
    return next(c for c in calls if c[1:] != ["--help"])


async def test_default_argv_is_unchanged_and_never_asks_for_help(monkeypatch):
    adapter, calls = _adapter(monkeypatch, help_text=HELP_ALL)
    await adapter.run_structured(role="judge", model="g", system="s", user="u")
    assert calls == [_main_call(calls)]  # no `agy --help` probe
    args = calls[0]
    for flag in ("--effort", "--add-dir", "--settings"):
        assert flag not in args
    assert args[args.index("--output-format") + 1] == "json"


async def test_effort_add_dir_and_settings_are_passed_when_supported(monkeypatch, tmp_path):
    adapter, calls = _adapter(monkeypatch, help_text=HELP_ALL)
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    await adapter.run_structured(
        role="judge",
        model="g",
        system="s",
        user="u",
        effort="HIGH",
        add_dirs=[tmp_path],
        settings_path=settings,
    )
    args = _main_call(calls)
    assert args[args.index("--effort") + 1] == "high"
    assert args[args.index("--add-dir") + 1] == str(tmp_path.resolve())
    assert args[args.index("--settings") + 1] == str(settings.resolve())
    assert args.index("--model") < args.index("--effort")


async def test_help_is_probed_once_per_binary(monkeypatch):
    adapter, calls = _adapter(monkeypatch, help_text=HELP_ALL)
    for _ in range(3):
        await adapter.run_structured(role="judge", model="g", system="s", user="u", effort="low")
    assert sum(1 for c in calls if c[1:] == ["--help"]) == 1


async def test_unknown_effort_and_old_binary_drop_the_flags(monkeypatch, caplog):
    adapter, calls = _adapter(monkeypatch, help_text=HELP_OLD)
    await adapter.run_structured(role="judge", model="g", system="s", user="u", effort="high")
    assert "--effort" not in _main_call(calls)
    assert "no --effort flag" in caplog.text

    adapter, calls = _adapter(monkeypatch, help_text=HELP_ALL)
    await adapter.run_structured(role="judge", model="g", system="s", user="u", effort="none")
    assert "--effort" not in _main_call(calls)


async def test_workspace_task_passes_effort(monkeypatch, tmp_path):
    adapter, calls = _adapter(
        monkeypatch, help_text=HELP_ALL,
        reply=json.dumps({"status": "SUCCESS", "response": "built"}),
    )
    monkeypatch.setattr(antigravity, "find_git_changes_outside_app", lambda *a, **k: [])
    await adapter.run_workspace_task(
        role="builder", model="g", prompt_text="go", app_dir=tmp_path / "app", effort="max"
    )
    args = _main_call(calls)
    assert args[args.index("--effort") + 1] == "max"


async def test_chat_turn_uses_stream_json_only_when_asked_and_supported(monkeypatch, tmp_path):
    stream = "\n".join(
        [
            json.dumps({"type": "system", "conversation_id": "conv-9"}),
            json.dumps({"type": "assistant", "text": "Hel"}),
            json.dumps({"type": "assistant", "text": "lo"}),
            json.dumps({"type": "result", "status": "SUCCESS", "response": "Hello",
                        "model": "g-used"}),
        ]
    )
    adapter, calls = _adapter(monkeypatch, help_text=HELP_ALL, reply=stream)
    text, conv, inv = await adapter.run_chat_turn(
        model="g", prompt_text="hi", cwd=tmp_path, stream_json=True
    )
    args = _main_call(calls)
    assert args[args.index("--output-format") + 1] == "stream-json"
    assert text == "Hello" and conv == "conv-9" and inv.used_model == "g-used"

    adapter, calls = _adapter(monkeypatch, help_text=HELP_ALL)
    await adapter.run_chat_turn(model="g", prompt_text="hi", cwd=tmp_path)
    args = _main_call(calls)
    assert args[args.index("--output-format") + 1] == "json"
    assert calls == [args]  # default chat turn does not probe help


async def test_chat_turn_stream_json_falls_back_on_old_binary(monkeypatch, tmp_path):
    adapter, calls = _adapter(monkeypatch, help_text=HELP_OLD)
    text, _, _ = await adapter.run_chat_turn(
        model="g", prompt_text="hi", cwd=tmp_path, stream_json=True
    )
    args = _main_call(calls)
    assert args[args.index("--output-format") + 1] == "json"
    assert text == '{"approved": true}'


def test_stream_parser_joins_deltas_when_result_has_no_text():
    stream = "\n".join(
        [
            json.dumps({"type": "assistant", "message": {"content": [{"text": "a"}]}}),
            json.dumps({"type": "assistant", "delta": "b"}),
            json.dumps({"type": "result", "status": "SUCCESS", "session_id": "s1"}),
        ]
    )
    text, meta = _parse_agy_stream(stream, requested_model="g")
    assert text == "ab"
    assert meta["conversation_id"] == "s1"


def test_stream_parser_accepts_a_single_json_envelope():
    text, meta = _parse_agy_stream(OK_JSON, requested_model="g")
    assert text == '{"approved": true}' and meta["used_model"] == "g"


def _st(**kw) -> AuthStatus:
    base = {"provider": "antigravity", "available": True, "authenticated": True,
            "auth_mode": "cached_login"}
    base.update(kw)
    return AuthStatus(**base)


def test_agy_auth_source_cached_login_warns_about_shell_keys():
    key = "AIzaSyD-0123456789abcdefghij-wxyz"
    source, warning = agy_auth_source("subscription", _st(), {"GEMINI_API_KEY": key})
    assert source == "cached login (agy)"
    assert warning and "GEMINI_API_KEY" in warning and key not in warning
    assert agy_auth_source(None, _st(), {}) == ("cached login (agy)", None)


def test_agy_auth_source_api_mode_masks_and_flags_duplicates():
    env = {"GEMINI_API_KEY": "AIzaSyD-0123456789abcdefghij-wxyz",
           "GOOGLE_API_KEY": "AIzaSyD-9999999999abcdefghij-vvvv"}
    source, warning = agy_auth_source("api", _st(auth_mode="api_key"), env)
    assert source == "env:GEMINI_API_KEY (AIza…wxyz)"
    assert warning and "GOOGLE_API_KEY" in warning


async def test_check_auth_fills_auth_source(monkeypatch):
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_find_binary", lambda: "/bin/agy")
    monkeypatch.setattr(adapter, "_version", lambda binary: asyncio.sleep(0, result="2.0.0"))

    async def fake_run(args, *, env, timeout_seconds, cwd=None):
        return 0, "gemini-4-neon\n", ""

    monkeypatch.setattr("atlas.harnesses.antigravity._run_agy", fake_run)
    status = await adapter.check_auth()
    assert status.auth_source == "cached login (agy)"


@pytest.mark.skipif(
    os.environ.get("ATLAS_AGY_CONTRACT") != "1" or shutil.which("agy") is None,
    reason="live agy contract test: set ATLAS_AGY_CONTRACT=1 with agy on PATH",
)
async def test_real_agy_help_lists_the_new_flags():
    flags = await antigravity._agy_help_flags(
        shutil.which("agy") or "agy", antigravity._antigravity_env()
    )
    missing = {"--effort", "--add-dir", "--settings", "stream-json"} - set(flags)
    assert not missing, f"agy --help does not list: {sorted(missing)}"
