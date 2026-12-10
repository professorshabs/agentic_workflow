"""agy chat models and the session approvals (docs/SUPERVISE_SESSION_DESIGN.md, Phase 2).

Headless `agy` can't ask while it runs, so the session approvals become an `agy --settings` file
and the actions agy skipped are reported. Rule syntax per Google's Antigravity permission docs
(`command(git)`, `read_url(*)`; Deny > Ask > Allow). Not run against a real agy here.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from atlas.harnesses import HarnessInvocationResult, antigravity
from atlas.harnesses.antigravity import AntigravityCLIAdapter, agy_skipped_actions
from atlas.router import ModelRouter
from atlas.tui.drivers import HarnessChatDriver
from atlas.tui.tools import agy_permission_settings

HELP_ALL = "Usage: agy\n  --model <m>\n  --add-dir <dir>\n  --settings <file>\n"
OK_JSON = json.dumps({"status": "SUCCESS", "response": "done", "model": "g"})


def test_no_approvals_still_allows_read_only_commands() -> None:
    """Without session approvals agy still gets its read-only commands (`ls`, `cat` …) and
    the high-risk deny rules (tests/test_agy_read_only_commands.py)."""
    rules = agy_permission_settings(allowed_commands=[], auto_run_commands=False, allow_web=False)
    assert "command(ls)" in rules["permissions"]["allow"]
    assert "command(*)" not in rules["permissions"]["allow"]
    assert "read_url(*)" not in rules["permissions"]["allow"]


def test_session_approvals_become_agy_rules() -> None:
    rules = agy_permission_settings(
        allowed_commands=["git status", "python -m pytest"],
        auto_run_commands=False,
        allow_web=True,
    )
    allow = rules["permissions"]["allow"]
    for rule in ("command(git status)", "command(python -m pytest)", "read_url(*)"):
        assert allow.count(rule) == 1
    assert allow[-1] == "read_url(*)"


def test_all_commands_still_denies_high_risk_ones() -> None:
    rules = agy_permission_settings(allowed_commands=[], auto_run_commands=True, allow_web=False)
    assert rules is not None
    assert rules["permissions"]["allow"] == ["command(*)"]
    deny = rules["permissions"]["deny"]
    for risky in ("command(sudo)", "command(rm -rf)", "command(git push --force)",
                  "command(git reset --hard)"):
        assert risky in deny


def test_skipped_actions_are_found_in_agy_output() -> None:
    stderr = "\n".join(
        [
            "I1205 cli_setting_manager.go:96] CLI settings initialized",
            'jetski: a tool required the "command" permission that headless mode cannot '
            "prompt for, so it was auto-denied",
            "read_url https://x.example soft-denied",
            "done",
        ]
    )
    found = agy_skipped_actions(stderr)
    assert len(found) == 2 and "auto-denied" in found[0] and "soft-denied" in found[1]
    assert agy_skipped_actions("all good") == []


@pytest.fixture(autouse=True)
def _fresh_caches():
    antigravity._AGY_HELP_FLAGS.clear()
    antigravity._AGY_WARNED.clear()
    yield
    antigravity._AGY_HELP_FLAGS.clear()


async def test_adapter_passes_settings_and_collects_skips(monkeypatch, tmp_path) -> None:
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_find_binary", lambda: "/bin/agy")
    monkeypatch.setattr(adapter, "_version", lambda binary: asyncio.sleep(0, result="1.5.20"))
    calls: list[list[str]] = []

    async def fake_run(args, *, env, timeout_seconds, cwd=None):
        calls.append(list(args))
        if args[1:] == ["--help"]:
            return 0, HELP_ALL, ""
        return 0, OK_JSON, "tool needed the command permission; auto-denied (headless)\n"

    monkeypatch.setattr("atlas.harnesses.antigravity._run_agy", fake_run)
    settings = tmp_path / "s.json"
    settings.write_text("{}", encoding="utf-8")
    skipped: list[str] = []
    text, _, _ = await adapter.run_chat_turn(
        model="g", prompt_text="hi", cwd=tmp_path, settings_path=settings, skipped=skipped
    )
    main = next(c for c in calls if c[1:] != ["--help"])
    assert main[main.index("--settings") + 1] == str(settings.resolve())
    assert text == "done" and skipped and "auto-denied" in skipped[0]


class _RecordingAgy:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.settings_seen: dict | None = None

    async def run_chat_turn(self, **kwargs):
        self.calls.append(kwargs)
        if "settings_path" in kwargs:
            self.settings_seen = json.loads(Path(kwargs["settings_path"]).read_text())
        kwargs["skipped"].append("command `npm test` auto-denied")
        return (
            "Could not run the tests.",
            "conv-1",
            HarnessInvocationResult(
                text="x", used_model="gemini-4-neon-medium", harness="agy",
                auth_mode="subscription",
            ),
        )


def _router(tmp_path: Path) -> ModelRouter:
    cfg = tmp_path / "h.yaml"
    cfg.write_text(
        "roles:\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    return ModelRouter(cfg)


async def test_driver_gives_agy_the_approvals_and_reports_skips(tmp_path) -> None:
    ws = tmp_path / "project"
    ws.mkdir()
    agy = _RecordingAgy()
    driver = HarnessChatDriver(
        driver_name="neon-medium",
        router=_router(tmp_path),
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    rules = agy_permission_settings(
        allowed_commands=["npm run lint"], auto_run_commands=False, allow_web=True
    )
    session_ws = tmp_path / "s" / "harness-workspaces" / "neon-medium"
    res = await driver.run_turn(
        user_text="run the tests",
        workspace=ws,
        permission_mode="ask",
        session_workspace=session_ws,
        agy_settings=rules,
    )
    assert agy.settings_seen == rules
    settings_file = Path(agy.calls[0]["settings_path"])
    assert not settings_file.exists()  # removed after the turn
    assert "npm test" in res.text and "/permissions allow" in res.text

    plain = _RecordingAgy()
    driver = HarnessChatDriver(
        driver_name="neon-medium",
        router=_router(tmp_path),
        agy_adapter=plain,  # type: ignore[arg-type]
    )
    await driver.run_turn(
        user_text="x", workspace=ws, permission_mode="ask", session_workspace=session_ws
    )
    assert "settings_path" not in plain.calls[0]
