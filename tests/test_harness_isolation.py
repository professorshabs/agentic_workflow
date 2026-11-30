"""Pipeline role calls run without the user's ambient Claude Code setup (plan §3.12)."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from atlas.harnesses.claude_code import (
    _SAFE_MODE_SUPPORT,
    SAFE_MODE_FLAG,
    ClaudeCodeAdapter,
    role_isolation_args,
)


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    _SAFE_MODE_SUPPORT.clear()
    yield
    _SAFE_MODE_SUPPORT.clear()


def _fake_claude(tmp_path: Path, *, help_text: str) -> tuple[Path, Path]:
    """A `claude` stand-in whose `--help` prints `help_text` and that records role calls."""
    record = tmp_path / "claude-calls.jsonl"
    script = f"""#!{sys.executable}
import json, os, pathlib, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("2.1.330 (Claude Code)"); sys.exit(0)
if args == ["--help"]:
    pathlib.Path("probe-was-here.txt").write_text("x")
    print({help_text!r}); sys.exit(0)
sys.stdin.read()
with open({str(record)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"args": args, "cwd": os.getcwd()}}) + "\\n")
if "--permission-mode" in args:
    pathlib.Path("app.py").write_text("x = 1\\n", encoding="utf-8")
print(json.dumps({{"result": "{{}}", "structured_output": {{"ok": True}},
                  "usage": {{"input_tokens": 3, "output_tokens": 2}}}}))
"""
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path, record


def _calls(record: Path) -> list[dict]:
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]


async def test_safe_mode_is_added_to_role_calls_when_the_cli_has_it(monkeypatch, tmp_path):
    binary, record = _fake_claude(tmp_path, help_text=f"  {SAFE_MODE_FLAG}   Start with ...")
    monkeypatch.setattr("atlas.harnesses.claude_code.shutil.which", lambda _: str(binary))
    app_dir = tmp_path / "app" / "demo"
    app_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    adapter = ClaudeCodeAdapter()
    await adapter.run_structured(
        role="judge", model="opus", system="s", user="u", auth="subscription", cwd=app_dir
    )
    await adapter.run_workspace_task(
        role="builder", model="sonnet", prompt_text="build", app_dir=app_dir, auth="subscription"
    )

    judge_call, build_call = _calls(record)
    assert judge_call["args"][:2] == ["-p", SAFE_MODE_FLAG]
    assert build_call["args"][:2] == ["-p", SAFE_MODE_FLAG]
    # The probe ran in a throwaway folder, not in the caller's or the product's folder.
    assert not (tmp_path / "probe-was-here.txt").exists()
    assert not (app_dir / "probe-was-here.txt").exists()


async def test_older_cli_without_safe_mode_gets_no_unknown_flag(monkeypatch, tmp_path):
    binary, record = _fake_claude(tmp_path, help_text="  --restricted   Restricted mode")
    monkeypatch.setattr("atlas.harnesses.claude_code.shutil.which", lambda _: str(binary))

    await ClaudeCodeAdapter().run_structured(
        role="supervisor", model="opus", system="s", user="u", auth="subscription"
    )

    (call,) = _calls(record)
    assert SAFE_MODE_FLAG not in call["args"]
    assert await role_isolation_args(str(binary), {}) == []


async def test_chat_turns_keep_the_users_own_setup(monkeypatch, tmp_path):
    binary, record = _fake_claude(tmp_path, help_text=f"  {SAFE_MODE_FLAG}")
    monkeypatch.setattr("atlas.harnesses.claude_code.shutil.which", lambda _: str(binary))

    await ClaudeCodeAdapter().run_chat_turn(
        model="sonnet", prompt_text="hi", cwd=tmp_path, tools=["Read"], auth="subscription"
    )

    (call,) = _calls(record)
    assert SAFE_MODE_FLAG not in call["args"]


async def test_missing_binary_probe_is_treated_as_unsupported(tmp_path):
    assert await role_isolation_args(str(tmp_path / "no-such-claude"), {}) == []
