"""Fixes from the TUI Tier 1 review (docs/TUI_TIER1_DESIGN.md §9).

Approval cards start on Deny; prompts quiet the spinner and the live stream; streaming keeps
turn order, shows hand-off answers and follows CommonMark fences; tool blocks are drawn; files
are written without following symlinks; `!commands` get no keyboard and run in their own
process group; the toolbar keeps its badges next to a user status line.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import re
import signal
import stat
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from test_tui_ergonomics_integration import (  # type: ignore[import-not-found]
    _answers,
    _script_model,
    _session,
)

from atlas.artifacts import ArtifactStore, workspace_artifacts_dir
from atlas.lessons import LessonSection, LessonStore
from atlas.router import ModelRouter
from atlas.tui import app as app_mod
from atlas.tui import branding
from atlas.tui.app import _HINT_SECONDS, format_bottom_toolbar
from atlas.tui.background import BackgroundTaskManager, signal_process_group
from atlas.tui.branding import BrandIdentity
from atlas.tui.clipboard import MAX_OSC52_BYTES, copy_text, write_private_text
from atlas.tui.pickers import PickerOption, PickerState, select_option
from atlas.tui.renderer import TUIRenderer
from atlas.tui.slash import parse_user_input
from atlas.tui.streaming import LiveMarkdownStreamer, MarkdownStreamBuffer
from atlas.tui.tool_blocks import describe_tool_call, describe_tool_start

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


# -- 1. approval cards and pickers -----------------------------------------------------------


async def test_approval_card_starts_on_deny_with_letter_keys(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    monkeypatch.setattr(sess, "_use_interactive_picker", lambda: True)
    seen: dict[str, Any] = {}

    async def fake_select(title: str, options: list[PickerOption], **kw: Any) -> Any:
        seen.update(kw, options=[o.value for o in options])
        return None  # Esc

    monkeypatch.setattr(app_mod, "select_option", fake_select)
    verdict = await sess._approval_cb("edit_file", "Edit a.py", "--- a\n+++ b\n")
    assert verdict == "no"
    assert seen["options"][0] == "no" and seen["initial_value"] == "no"
    assert seen["allow_hotkeys"] is False and seen["allow_filter"] is False
    assert seen["shortcuts"] == {"y": "yes", "n": "no", "e": "expand", "a": "auto"}

    seen.clear()
    assert await sess._diff_approval_cb("Apply diff?", "--- a\n+++ b\n") is False
    assert seen["options"][0] == "no" and seen["initial_value"] == "no"


async def test_prompts_pause_spinner_and_commit_the_stream(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    events: list[str] = []

    class FakeStatus:
        def stop(self) -> None:
            events.append("spinner-stop")

        def update(self, _label: str) -> None: ...

    class FakeStreamer:
        def break_block(self) -> None:
            events.append("stream-commit")

    sess._working._status = FakeStatus()
    monkeypatch.setattr(sess._working, "start", lambda label="": events.append("spinner-start"))
    sess._active_streamer = FakeStreamer()  # type: ignore[assignment]

    async def fake_select(*_a: Any, **_kw: Any) -> Any:
        events.append("picker")
        assert sess._working._status is None  # nothing animates over the card
        return None

    monkeypatch.setattr(app_mod, "select_option", fake_select)
    await sess._pick_option("t", [PickerOption("a", "A")])
    assert events == ["stream-commit", "spinner-stop", "picker", "spinner-start"]


def test_picker_initial_value_and_digits_filter_when_filtering():
    opts = [PickerOption("no", "Deny"), PickerOption("yes", "Allow")]
    assert PickerState(opts, initial_value="no").current().value == "no"
    assert PickerState(opts, initial_value="missing").current().value == "no"


async def test_fallback_list_shows_brackets_and_accepts_letter_keys():
    console = Console(record=True, width=100)
    opts = [
        PickerOption("s1", "fix [/x] parser", "regex [a-z]+"),
        PickerOption("yes", "Allow once"),
    ]

    async def ask_letter(_m: str) -> str:
        return "y"

    chosen = await select_option(
        "Pick", opts, console=console, ask_fn=ask_letter, interactive=False,
        shortcuts={"y": "yes"},
    )
    out = console.export_text()
    assert chosen is not None and chosen.value == "yes"
    assert "fix [/x] parser" in out and "[a-z]+" in out


# -- 2. streaming ----------------------------------------------------------------------------


def _streamer(width: int = 100) -> tuple[LiveMarkdownStreamer, Console]:
    con = Console(record=True, width=width, height=12)
    return LiveMarkdownStreamer(TUIRenderer(BrandIdentity(), con), live_enabled=False), con


def test_turn_text_is_committed_before_the_next_turn():
    streamer, con = _streamer()
    streamer.feed("Let me read the file.")
    streamer.break_block()  # the model's turn ended; a tool runs
    con.print("TOOL-BLOCK")
    streamer.feed("The answer is 4.")
    streamer.finish("The answer is 4.")
    out = con.export_text()
    assert out.index("Let me read the file.") < out.index("TOOL-BLOCK") < out.index("answer")
    assert "file.The" not in out
    assert out.count("The answer is 4.") == 1


def test_hand_off_answer_is_shown_when_it_differs_from_the_stream():
    streamer, con = _streamer()
    streamer.feed("I tried to fix it but got stuck")
    streamer.finish("Sonnet's answer: the fix is in app.py")
    out = con.export_text()
    assert "got stuck" in out and "Sonnet's answer" in out and "final answer" in out


def test_closing_fence_cannot_carry_an_info_string():
    buf = MarkdownStreamBuffer()
    blocks = buf.feed("````md\nExample:\n```python\nprint(1)\n```\n````\n\nafter\n\n")
    assert blocks == ["````md\nExample:\n```python\nprint(1)\n```\n````", "after"]


def test_loose_lists_and_continuations_stay_one_block():
    buf = MarkdownStreamBuffer()
    blocks = buf.feed("1. Install\n\n   Run `uv sync`.\n\n2. Test\n\nDone.\n\n")
    assert blocks == ["1. Install\n\n   Run `uv sync`.\n\n2. Test", "Done."]


def test_crlf_split_across_deltas_is_not_a_blank_line():
    buf = MarkdownStreamBuffer()
    assert buf.feed("line one\r") == []
    assert buf.feed("\nline two\r\n\r\n") == ["line one\nline two"]


def test_tall_live_preview_keeps_the_newest_lines():
    buf = MarkdownStreamBuffer()
    buf.feed("```python\n" + "\n".join(f"line{i}" for i in range(60)) + "\n")
    preview = buf.pending_preview(max_lines=6)
    assert preview.startswith("```python") and "line59" in preview and "line0\n" not in preview
    assert preview.endswith("```")


# -- 3. tool blocks --------------------------------------------------------------------------


def test_describe_tool_calls():
    read = describe_tool_call("read_file", {"path": "a.py"}, "x\ny\nz")
    assert read is not None and read.summary == "a.py (3 lines)" and read.status == "ok"
    edit = describe_tool_call(
        "edit_file", {"path": "a.py", "old_text": "a\nb", "new_text": "a\nc\nd"}, "OK"
    )
    assert edit is not None and edit.summary == "a.py (+2 -1)"
    run = describe_tool_call(
        "run_command", {"command": "pytest -q"},
        "<untrusted_tool_result source=\"run_command\">\nexit_code=1\nstdout:\n1 failed\n"
        "</untrusted_tool_result>",
    )
    assert run is not None and run.status == "failed" and "(exit 1)" in run.summary
    assert run.preview_lines == ("1 failed",)
    denied = describe_tool_call("write_file", {"path": "x"}, "Denied: read-only")
    assert denied is not None and denied.status == "denied"
    assert describe_tool_call("update_steps", {}, "ok") is None
    assert describe_tool_start("run_command", {"command": "npm test"}) == "Bash npm test"
    assert describe_tool_start("update_focus", {"focus": "x"}) is None


async def test_chat_turn_draws_tool_blocks(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    (sess.workspace / "notes.md").write_text("one\ntwo\n", encoding="utf-8")

    async def turn(_text: str, toolkit: Any) -> str:
        await toolkit.dispatch("read_file", json.dumps({"path": "notes.md"}))
        return "Read it."

    _script_model(monkeypatch, turn)
    await sess.handle_chat_turn("read my notes")
    out = console.export_text()
    assert "Read notes.md (2 lines)" in out
    assert sess.renderer.expandable_details  # the output is kept for /expand


# -- 4. file writes --------------------------------------------------------------------------


def test_write_private_text_refuses_symlinks_and_escaping_folders(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".atlas").mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    (ws / ".atlas" / "last-copy.txt").symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        write_private_text(ws / ".atlas" / "last-copy.txt", "x", root=ws)
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    (ws2 / ".atlas").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        write_private_text(ws2 / ".atlas" / "out.md", "x", root=ws2)
    assert list(elsewhere.iterdir()) == []


def test_write_private_text_modes(tmp_path):
    new = tmp_path / "new.txt"
    write_private_text(new, "x")
    assert stat.S_IMODE(new.stat().st_mode) == 0o600
    script = tmp_path / "run.sh"
    script.write_text("old", encoding="utf-8")
    script.chmod(0o755)
    write_private_text(script, "new", force_private=False)
    assert stat.S_IMODE(script.stat().st_mode) == 0o755
    assert script.read_text(encoding="utf-8") == "new"


def test_copy_backup_never_follows_a_planted_symlink(monkeypatch, tmp_path):
    from atlas.state_paths import project_state_dir

    monkeypatch.setenv("ATLAS_NO_OSC52", "1")
    monkeypatch.delenv("ATLAS_COPY_FILE", raising=False)
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = project_state_dir(ws, create=True)
    victim = tmp_path / "zshrc"
    victim.write_text("export PATH=x", encoding="utf-8")
    (state_dir / "last-copy.txt").symlink_to(victim)
    with pytest.raises(ValueError):
        copy_text("reply", workspace=ws)
    assert victim.read_text(encoding="utf-8") == "export PATH=x"


def test_oversized_osc52_is_not_reported_as_copied(monkeypatch, tmp_path):
    monkeypatch.delenv("ATLAS_NO_OSC52", raising=False)
    monkeypatch.setattr("atlas.tui.clipboard._native_clipboard_cmd", lambda: None)
    stream = io.StringIO()
    res = copy_text("x" * (MAX_OSC52_BYTES), workspace=tmp_path, osc_stream=stream)
    assert res.route.startswith("backup-only") and stream.getvalue() == ""
    small = copy_text("hi", workspace=tmp_path, osc_stream=stream)
    assert small.route == "osc52" and "\x1b]52;c;" in stream.getvalue()


async def test_copy_to_an_existing_file_asks_first(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "A1"}]
    target = sess.workspace / "app.py"
    target.write_text("print('keep me')", encoding="utf-8")
    _answers(monkeypatch, sess, [], confirms=[False, True])
    await sess.handle_slash("copy", ["app.py"], "app.py")
    assert target.read_text(encoding="utf-8") == "print('keep me')"
    await sess.handle_slash("copy", ["app.py"], "app.py")
    assert target.read_text(encoding="utf-8") == "A1"
    assert "Nothing written." in console.export_text()


def test_artifacts_and_lessons_stay_inside_the_workspace(tmp_path):
    from atlas.state_paths import project_state_dir

    ws = tmp_path / "ws"
    ws.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # Symlinked project state dir under ATLAS_HOME must be refused for both artifacts and lessons.
    state_dir = project_state_dir(ws, create=False)
    state_dir.parent.mkdir(parents=True, exist_ok=True)
    state_dir.symlink_to(elsewhere, target_is_directory=True)
    store = ArtifactStore(workspace_artifacts_dir(ws), root=state_dir)
    with pytest.raises(ValueError, match="symlink|outside"):
        store.write_artifact("plan.md", "# p", summary="p")
    (ws / "a.py").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="symlink|outside"):
        LessonStore().upsert(ws, "a.py", LessonSection(title="t", explanation="e"))
    assert not any(elsewhere.rglob("*.md")) and not any(elsewhere.rglob("*.json"))


# -- 5. !commands and background jobs --------------------------------------------------------


def _alive(pid: int) -> bool:
    """Running (a reaped or zombie process counts as gone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat_file = Path(f"/proc/{pid}/stat")
    if stat_file.exists():
        with contextlib.suppress(OSError):
            return stat_file.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    return True


async def test_shell_command_gets_no_stdin_and_its_own_process_group(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    started = time.monotonic()
    await asyncio.wait_for(sess.handle_shell_command("cat"), timeout=10)  # EOF at once
    assert time.monotonic() - started < 5
    await sess.handle_shell_command(
        f"{sys.executable} -c \"import os; print('GROUP=%d' % os.getpgrp())\""
    )
    found = re.findall(r"GROUP=(\d+)", console.export_text())
    assert found and int(found[-1]) != os.getpgrp()


async def test_killing_a_job_stops_its_children(tmp_path):
    marker = tmp_path / "child.pid"
    proc = await asyncio.create_subprocess_exec(
        "/bin/sh", "-c", f"sleep 30 & echo $! > {marker}; wait",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        process_group=0,
    )
    mgr = BackgroundTaskManager()
    job = mgr.adopt(proc, "sleepy")
    for _ in range(50):
        if marker.exists() and marker.read_text().strip():
            break
        await asyncio.sleep(0.05)
    child = int(marker.read_text().strip())
    await mgr.kill(job.job_id, timeout=2.0)
    for _ in range(40):
        if not _alive(child):
            break
        await asyncio.sleep(0.05)
    assert not _alive(child)


async def test_killing_a_job_stops_children_that_ignore_sigterm(tmp_path):
    marker = tmp_path / "child.pid"
    proc = await asyncio.create_subprocess_exec(
        "/bin/sh",
        "-c",
        f"sh -c 'trap \"\" TERM; exec sleep 30' & echo $! > {marker}; wait",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        process_group=0,
    )
    mgr = BackgroundTaskManager()
    job = mgr.adopt(proc, "stubborn")
    child: int | None = None
    try:
        for _ in range(50):
            if marker.exists() and marker.read_text().strip():
                child = int(marker.read_text().strip())
                break
            await asyncio.sleep(0.05)
        assert child is not None
        await mgr.kill(job.job_id, timeout=1.0)
        for _ in range(40):
            if not _alive(child):
                break
            await asyncio.sleep(0.05)
        assert not _alive(child)
    finally:
        if child is not None:
            with contextlib.suppress(OSError):
                os.kill(child, signal.SIGKILL)


async def test_finished_jobs_are_pruned_and_cleanup_runs(tmp_path):
    mgr = BackgroundTaskManager()
    cleaned: list[int] = []
    for i in range(25):
        proc = await asyncio.create_subprocess_exec(
            "/bin/sh", "-c", "true", stdout=asyncio.subprocess.PIPE, process_group=0
        )
        job = mgr.adopt(proc, f"job{i}", cleanup=lambda i=i: cleaned.append(i))
        await job.wait()
    assert len(cleaned) == 25
    assert len(mgr.list_jobs()) <= 21


async def test_signal_process_group_ignores_finished_processes():
    proc = await asyncio.create_subprocess_exec("/bin/sh", "-c", "true", process_group=0)
    await proc.wait()
    signal_process_group(proc, signal.SIGTERM)  # no error


# -- 6. toolbar, stash, keys, rewind, theme --------------------------------------------------


def test_status_line_is_appended_and_hints_win():
    line = format_bottom_toolbar(
        permissions="auto-edit", plan_next=False, driver="gemma", ctx_pct=10, branch="main",
        stashed=True, bg_count=1, multiline=False, width=140,
        status_line_override="cpu 12%\x07",
    )
    assert "auto-edit" in line and "Stashed" in line and "bg: 1" in line
    # After Atlas's own badges (and without the bell); mode · model stay at the right edge.
    assert "? shortcuts · cpu 12%" in line and "\x07" not in line
    assert line.rstrip().endswith("auto-edit · gemma")
    hinted = format_bottom_toolbar(
        permissions="ask", plan_next=False, driver="gemma", ctx_pct=None, branch=None,
        stashed=False, bg_count=0, multiline=False, width=140,
        transient_hint="Mode: read-only", status_line_override="cpu 12%",
    )
    assert hinted.strip() == "Mode: read-only"


def test_hints_last_a_few_seconds(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    clock = [100.0]
    monkeypatch.setattr(app_mod.time, "monotonic", lambda: clock[0])
    sess._transient_toolbar_hint = "Draft stashed"
    assert sess._current_hint() == "Draft stashed"
    clock[0] += 1.0
    assert sess._current_hint() == "Draft stashed"
    clock[0] += _HINT_SECONDS + 0.1
    assert sess._current_hint() is None


def test_overwritten_stash_goes_to_prompt_history(tmp_path):
    sess, _ = _session(tmp_path)
    sess._prompt_history = InMemoryHistory()
    sess.toggle_draft_stash("first draft")
    _, hint = sess.toggle_draft_stash("second draft")
    assert "history" in (hint or "")
    assert "first draft" in list(sess._prompt_history.load_history_strings())
    sess.handle_idle_escape("third", now=1.0)
    sess.handle_idle_escape("third", now=1.3)
    assert "second draft" in list(sess._prompt_history.load_history_strings())


def test_undo_means_rewind_one_turn():
    assert parse_user_input("/undo").args == ["1"]
    assert parse_user_input("/undo 3").args == ["3"]
    assert parse_user_input("/rewind").args == []


async def test_rewind_picker_works_with_history_off(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    sess.store.disable_history(sess.meta.session_id)
    sess.store.history_enabled = False
    sess.history = [
        {"role": "user", "content": "one"}, {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "two"}, {"role": "assistant", "content": "a2"},
    ]
    monkeypatch.setattr(sess, "_use_interactive_picker", lambda: True)
    seen: list[str] = []

    async def pick(_title: str, options: list[PickerOption], **_kw: Any) -> Any:
        seen.extend(o.label for o in options)
        return options[0]

    monkeypatch.setattr(sess, "_pick_option", pick)
    await sess.handle_slash("rewind", [], "")
    assert any("two" in s for s in seen)
    assert [m["content"] for m in sess.history] == ["one", "a1"]


@pytest.mark.parametrize(
    ("colorfgbg", "expected"), [("0;15", "light"), ("15;0", "dark"), ("0;7", "light")]
)
def test_auto_theme_trusts_the_terminal_first(monkeypatch, colorfgbg, expected):
    monkeypatch.setenv("COLORFGBG", colorfgbg)

    def dark_mac(*_a: Any, **_kw: Any) -> Any:
        class R:
            stdout = "Dark"

        return R()

    monkeypatch.setattr(branding.sys, "platform", "darwin")
    monkeypatch.setattr(branding.subprocess, "run", dark_mac)
    assert branding.detect_os_appearance() == expected


def test_chat_theme_and_shell_sandbox_config(tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text(
        MIN_CFG + "chat:\n  theme: lungisi-light\n  shell_sandbox: true\n", encoding="utf-8"
    )
    router = ModelRouter(good)
    store_root = tmp_path / "s"
    from atlas.tui.session import SessionStore

    store = SessionStore(root=store_root)
    ws = tmp_path / "ws"
    ws.mkdir()
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws, router=router, store=store, meta=store.create_session(cwd=ws),
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
    )
    assert sess.renderer.theme_name == "lungisi-light" and sess._shell_sandbox is True
    for bad in ("chat:\n  theme: neon-pink\n", "chat:\n  shell_sandbox: maybe\n"):
        cfg = tmp_path / "bad.yaml"
        cfg.write_text(MIN_CFG + bad, encoding="utf-8")
        with pytest.raises(ValueError):
            ModelRouter(cfg)
