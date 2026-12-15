"""A `/plan` build on agy in the sandbox stopped at its first command:

1. your vault's rules tell every agent to run `brain context` first; headless agy can't ask
   for it, so it was refused -> `chat.agy_allow_commands` lists commands agy may always run;
2. the sandbox note said "Install dependencies here", which agy can't do -> agy is told that
   Atlas runs the check (installs included) and to write the files;
3. one refused command made agy stop with no reply -> Atlas asks it once to carry on without
   that command;
4. the plan's check ended in `npm run dev`, a server that never exits -> dropped from the check.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.config_loader import _validate_chat_config
from atlas.harnesses import HarnessError
from atlas.harnesses import antigravity as agy_mod
from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.ergonomics import drop_server_commands, sandbox_note
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.tools import agy_permission_settings

CONV = "c0ffee00-1111-2222-3333-444455556666"


# -- 1. commands agy may always run ------------------------------------------------------------


def test_configured_commands_join_the_read_only_ones() -> None:
    rules = agy_permission_settings(
        allowed_commands=[], auto_run_commands=False, allow_web=False,
        always_allowed=["brain context"],
    )
    allow = rules["permissions"]["allow"]
    assert "command(brain context)" in allow and "command(ls)" in allow


@pytest.mark.parametrize("bad", [["*"], [""], [3], "brain context", ["sudo brain"]])
def test_agy_allow_commands_is_checked(bad: Any) -> None:
    with pytest.raises(ValueError, match="agy_allow_commands"):
        _validate_chat_config({"agy_allow_commands": bad})


def test_the_session_passes_configured_commands_to_agy(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  agy_allow_commands: [brain context]\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="neon-medium", permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), Console()),
    )
    assert "command(brain context)" in sess._agy_settings()["permissions"]["allow"]


def test_the_repo_config_lets_agy_run_brain_context() -> None:
    cfg = ModelRouter(Path("config/harness.yaml")).chat_config()
    assert "brain context" in cfg.get("agy_allow_commands", [])


# -- 2. the sandbox note -----------------------------------------------------------------------


def test_agy_is_told_what_runs_in_the_sandbox() -> None:
    """agy may run commands in the sandbox (`_agy_settings`), so it is told so, and told not
    to start a server; Atlas still runs the check."""
    note = sandbox_note("neon-medium", real=Path("/w/tmp"), check="`npm install && npm test`")
    assert "Atlas runs `npm install && npm test`" in note
    assert "Commands run here without asking, except high-risk ones" in note
    assert "don't start a dev server" in note


def test_claude_may_still_install_in_the_sandbox() -> None:
    note = sandbox_note("sonnet", real=Path("/w/tmp"), check="`npm test`")
    assert "Install dependencies here, not in /w/tmp" in note


# -- 3. one refused command doesn't end the turn -----------------------------------------------


def _line(event: str, payload: dict[str, Any]) -> str:
    return json.dumps({"event": event, "conversation_id": CONV, event: payload})


DENIED = [
    _line("init", {"model": "gemini-4-neon-medium"}),
    _line("step_update", {"step_index": 1, "state": "DONE", "step_type": "tool",
                          "tool_name": "run_command",
                          "tool_info": {"name": "run_command",
                                        "parameters": {"CommandLine": "brain context"},
                                        "error": {"type": "PERMISSION",
                                                  "message": "user denied permission to run "
                                                             "command: brain context"}}}),
    _line("result", {"status": "SUCCESS", "response": "",
                     "usage": {"input_tokens": 50, "output_tokens": 0, "total_tokens": 50}}),
]
REPLY = [
    _line("step_update", {"step_index": 2, "state": "DONE", "step_type": "agent_response",
                          "text_delta": "Built the horse."}),
    _line("result", {"status": "SUCCESS", "response": "Built the horse.",
                     "usage": {"input_tokens": 70, "output_tokens": 10, "total_tokens": 80}}),
]


async def _value(v: Any) -> Any:
    return v


def _adapter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
             runs: list[list[str]]) -> tuple[AntigravityCLIAdapter, list[list[str]]]:
    fake_bin = tmp_path / "agy"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda n: str(fake_bin) if n == "agy" else None)
    monkeypatch.setattr(
        agy_mod, "_agy_help_flags", lambda _b, _e: _value(frozenset({"stream-json"}))
    )
    calls: list[list[str]] = []

    async def fake_stream(args: list[str], *, on_stdout_line: Any = None, **_kw: Any) -> Any:
        calls.append(list(args))
        lines = runs.pop(0)
        for ln in lines:
            if on_stdout_line:
                on_stdout_line(ln)
        return 0, "\n".join(lines), ""

    monkeypatch.setattr(agy_mod, "run_streaming_lines", fake_stream)
    adapter = AntigravityCLIAdapter()
    monkeypatch.setattr(adapter, "_version", lambda _b: _value("1.5.15"))
    return adapter, calls


async def test_a_refused_command_gets_one_nudge_to_carry_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, calls = _adapter(monkeypatch, tmp_path, [DENIED, REPLY])
    skipped: list[str] = []
    text, conv, inv = await adapter.run_chat_turn(
        model="gemini-4-neon-medium", prompt_text="build it", cwd=tmp_path,
        stream_json=True, on_text_delta=lambda _d: None, skipped=skipped,
    )
    assert text == "Built the horse."
    assert conv == CONV
    assert len(calls) == 2
    second = calls[1]
    assert second[second.index("--conversation") + 1] == CONV
    nudge = second[second.index("-p") + 1]
    assert "brain context" in nudge and "carry on" in nudge.lower()
    # agy --conversation reports cumulative totals on the continuation run (not 50 + 80).
    assert inv.total_tokens == 80
    assert any("brain context" in s for s in skipped)


async def test_still_no_reply_after_the_nudge_explains_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, calls = _adapter(monkeypatch, tmp_path, [DENIED, DENIED])
    with pytest.raises(HarnessError, match="cannot prompt for permission") as err:
        await adapter.run_chat_turn(
            model="m", prompt_text="build it", cwd=tmp_path, stream_json=True,
            on_text_delta=lambda _d: None,
        )
    assert "brain context" in str(err.value)
    assert len(calls) == 2  # one nudge, no loop


# -- 4. a check that never exits ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("check", "kept", "dropped"),
    [
        ("npm install && npm run typecheck && npm run build && npm run dev",
         "npm install && npm run typecheck && npm run build", ["npm run dev"]),
        ("npm ci && npm start", "npm ci", ["npm start"]),
        ("npm install && npx vite && npm test", "npm install && npm test", ["npx vite"]),
        ("python -m pytest && python3 -m http.server 8000", "python -m pytest",
         ["python3 -m http.server 8000"]),
        ("npm install && npm run build && npx vite build",
         "npm install && npm run build && npx vite build", []),
        ("npm run dev", None, ["npm run dev"]),
    ],
)
def test_servers_are_dropped_from_the_check(
    check: str, kept: str | None, dropped: list[str]
) -> None:
    assert drop_server_commands(check) == (kept, dropped)


async def test_a_saved_check_with_a_server_still_finishes(tmp_path: Path) -> None:
    """A sandbox made before this fix kept `... && npm run dev` in plan-sandbox.json;
    `/sandbox apply` runs that saved check, so the server part is dropped there too."""
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  plan_check_minutes: 0.05\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="sonnet", permissions="ask")
    console = Console(record=True, width=200)
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), console),
    )
    outcome = await sess.run_sandbox_check(
        "true && python3 -m http.server 8765", ws, place="the sandbox"
    )
    assert outcome.passed
    assert "python3 -m http.server" in console.export_text()  # said what it left out


def test_agy_allows_non_high_risk_commands_inside_plan_sandbox_and_reverts_on_leave(
    tmp_path: Path,
) -> None:
    """Inside an isolated plan sandbox, agy can run find/npm/node without failing mid-build;
    leaving the sandbox immediately restores strict `ask` command rules on the real folder."""
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="neon-medium", permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), Console()),
    )

    before = sess._agy_settings()["permissions"]
    assert "command(*)" not in before["allow"]
    assert "command(ls)" in before["allow"]

    sess.enter_plan_sandbox("npm test")
    inside = sess._agy_settings()["permissions"]
    assert "command(*)" in inside["allow"]
    assert "command(sudo)" in inside["deny"] and "command(rm -rf)" in inside["deny"]

    # Read-only mode inside a sandbox stays restricted.
    sess.meta.permissions = "read-only"
    assert "command(*)" not in sess._agy_settings()["permissions"]["allow"]
    sess.meta.permissions = "ask"

    sess.leave_plan_sandbox(discard=True)
    after = sess._agy_settings()["permissions"]
    assert "command(*)" not in after["allow"]
    assert "command(ls)" in after["allow"]
