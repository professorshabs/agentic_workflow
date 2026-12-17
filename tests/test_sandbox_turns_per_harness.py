"""A message while a `/plan` sandbox build is waiting ("continue with the build"), for each
harness, through Atlas's real driver code; only the CLI call is a stand-in.

- Claude Code works in the sandbox itself, edits without asking (they are reviewed when the
  build is applied), still asks before every command, and can't read `.env`.
- agy works in the sandbox itself and may run any command but the high-risk ones (it can't
  ask); outside the sandbox it is back to read-only commands plus the session approvals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses import HarnessInvocationResult
from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.harnesses.claude_live import ClaudeLiveConfig, ClaudeLiveSessionManager
from atlas.router import ModelRouter
from atlas.tui import app as app_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


async def _empty(*_a: Any, **_kw: Any) -> str:
    return ""


def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver: str) -> Any:
    monkeypatch.setenv("ATLAS_TRUST_FILE", str(tmp_path / "trusted.json"))
    ws = tmp_path / "tmp"
    ws.mkdir()
    (ws / "PLAN.md").write_text("# Plan\n## Steps\n1. Horse\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), Console(width=160)),
    )
    sess._interactive = False
    monkeypatch.setattr(app_module.AtlasInteractiveSession, "_auto_knowledge", _empty)
    return sess


def _record(
    monkeypatch: pytest.MonkeyPatch, cls: type, harness: str, *, write: bool = True
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def fake_turn(self: Any, **kw: Any) -> Any:
        seen.update(kw)
        if kw.get("settings_path"):
            seen["settings"] = json.loads(Path(kw["settings_path"]).read_text())
        cwd = Path(kw["cwd"])
        if not write:
            return "PLAN.md has one step.", "sid-1", HarnessInvocationResult(
                text="x", used_model="m", harness=harness, auth_mode="subscription"
            )
        (cwd / "src").mkdir(exist_ok=True)
        (cwd / "src" / "horse.js").write_text("export const horse = 1;\n", encoding="utf-8")
        inv = HarnessInvocationResult(text="Built.", used_model="m", harness=harness,
                                      auth_mode="subscription")
        return "Built.", "sid-1", inv

    monkeypatch.setattr(cls, "run_chat_turn", fake_turn)
    return seen


def _record_claude(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record a Claude Code turn, one-shot or on the live process (`live=True`)."""
    seen = _record(monkeypatch, ClaudeCodeAdapter, "claude_code")
    one_shot = ClaudeCodeAdapter.run_chat_turn

    async def fake_live(
        self: Any, config: ClaudeLiveConfig, prompt_text: str, **kw: Any
    ) -> Any:
        return await one_shot(
            ClaudeCodeAdapter(),
            model=config.model,
            prompt_text=prompt_text,
            cwd=config.cwd,
            tools=list(config.tools),
            permission_mode=config.permission_mode,
            allowed_tools=list(config.allowed_tools),
            disallowed_tools=list(config.disallowed_tools),
            effort=config.effort,
            approver=kw.get("approver"),
            session_id=kw.get("session_id"),
            live=True,
        )

    monkeypatch.setattr(ClaudeLiveSessionManager, "run_turn", fake_live)
    return seen


async def test_claude_code_builds_in_the_sandbox_and_still_asks_for_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session(tmp_path, monkeypatch, "sonnet")
    seen = _record_claude(monkeypatch)
    sandbox = sess.enter_plan_sandbox("test -f src/horse.js")

    await sess.handle_chat_turn("continue with the build")

    assert seen.get("live") is True  # build turns share one live `claude` process
    assert Path(seen["cwd"]).resolve() == sandbox.root.resolve()  # the sandbox, not a copy
    assert seen["permission_mode"] == "default"
    assert seen["approver"] is not None  # commands and web pages ask
    assert {"Edit", "Write"} <= set(seen["allowed_tools"])  # edits land without a card
    assert "Bash" not in seen["allowed_tools"]
    assert "Read(**/.env)" in seen["disallowed_tools"]
    assert seen["effort"] == "medium"
    assert (sandbox.root / "src" / "horse.js").is_file()
    assert not (sess._real_workspace / "src").exists()  # tmp waits for the check

    outcome = await sess.run_sandbox_check(sandbox.check, sandbox.root, place="the sandbox")
    assert outcome.passed


async def test_agy_builds_in_the_sandbox_with_commands_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session(tmp_path, monkeypatch, "neon-medium")
    seen = _record(monkeypatch, AntigravityCLIAdapter, "agy")
    sandbox = sess.enter_plan_sandbox("test -f src/horse.js")

    await sess.handle_chat_turn("continue with the build")

    assert Path(seen["cwd"]).resolve() == sandbox.root.resolve()
    assert seen["mode"] == "accept-edits"
    perms = seen["settings"]["permissions"]
    assert "command(*)" in perms["allow"]  # find, npm, node … don't stall the build
    assert "command(sudo)" in perms["deny"] and "command(rm -rf)" in perms["deny"]
    assert (sandbox.root / "src" / "horse.js").is_file()
    assert not (sess._real_workspace / "src").exists()


async def test_agy_outside_the_sandbox_is_back_to_the_session_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _session(tmp_path, monkeypatch, "neon-medium")
    seen = _record(monkeypatch, AntigravityCLIAdapter, "agy", write=False)

    await sess.handle_chat_turn("what does PLAN.md say?")

    perms = seen["settings"]["permissions"]
    assert "command(*)" not in perms["allow"]
    assert "command(ls)" in perms["allow"]
