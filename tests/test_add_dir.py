"""`/add-dir`: other folders every model can reach (docs/SUPERVISE_SESSION_DESIGN.md, Phase 2).

Gemma reaches an added folder by absolute path with the usual approvals; Claude Code and agy
work on a copy, and its changes join the turn's one diff.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from atlas.harnesses import HarnessInvocationResult
from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import HarnessChatDriver
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.tools import WorkspaceToolkit

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _session(tmp_path: Path) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(record=True, width=160)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    return sess, console


async def test_add_list_and_remove_a_folder(tmp_path) -> None:
    sess, console = _session(tmp_path)
    other = tmp_path / "notes"
    other.mkdir()
    await sess.handle_slash("add-dir", [str(other)], str(other))
    assert sess.meta.extra_dirs == [str(other.resolve())]
    assert sess.store.load_session(sess.meta.session_id)[0].extra_dirs == [str(other.resolve())]
    assert sess._make_toolkit().extra_roots == [other.resolve()]

    await sess.handle_slash("add-dir", [], "")
    assert f"Added folders: {other.resolve()}" in console.export_text()

    await sess.handle_slash("add-dir", ["--remove", str(other)], f"--remove {other}")
    assert sess.meta.extra_dirs == []


async def test_risky_or_pointless_folders_are_refused(tmp_path, monkeypatch) -> None:
    sess, console = _session(tmp_path)
    (tmp_path / "home" / ".ssh").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "home"))
    (sess.workspace / "src").mkdir()
    for raw in [
        str(tmp_path / "missing"),
        str(tmp_path / "home"),
        str(tmp_path / "home" / ".ssh"),
        "/",
        "src",
        str(tmp_path),
    ]:
        await sess.handle_slash("add-dir", [raw], raw)
    assert sess.meta.extra_dirs == []
    shown = console.export_text()
    for why in ["is not a folder", "too much", "credentials", "already inside", "contains the"]:
        assert why in shown


# --- Gemma's tools ------------------------------------------------------------------------


def _toolkit(tmp_path: Path, extra: Path, answers: list[str]):
    asked: list[tuple[str, str, str]] = []

    async def approval_cb(action: str, title: str, preview: str) -> str:
        asked.append((action, title, preview))
        return answers.pop(0) if answers else "no"

    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return WorkspaceToolkit(ws, approval_cb=approval_cb, extra_roots=[extra]), asked


async def test_gemma_reads_and_edits_an_added_folder_by_absolute_path(tmp_path) -> None:
    extra = tmp_path / "lib"
    extra.mkdir()
    (extra / "util.py").write_text("A = 1\n", encoding="utf-8")
    (extra / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    tk, asked = _toolkit(tmp_path, extra, ["yes"])

    read = await tk.dispatch("read_file", json.dumps({"path": str(extra / "util.py")}))
    assert "A = 1" in read
    listed = await tk.dispatch("list_files", json.dumps({"path": str(extra)}))
    assert "util.py" in listed
    found = await tk.dispatch("grep_search", json.dumps({"pattern": "A =", "path": str(extra)}))
    assert "util.py" in found

    edit = await tk.dispatch(
        "edit_file",
        json.dumps({"path": str(extra / "util.py"), "old_text": "A = 1", "new_text": "A = 2"}),
    )
    assert edit.startswith("Edited") and (extra / "util.py").read_text() == "A = 2\n"
    assert asked[0][0] == "edit_file" and str(extra / "util.py") in asked[0][1]

    secret = await tk.dispatch("read_file", json.dumps({"path": str(extra / ".env")}))
    assert secret.startswith("Denied:")


async def test_paths_outside_every_folder_stay_refused(tmp_path) -> None:
    extra = tmp_path / "lib"
    extra.mkdir()
    elsewhere = tmp_path / "private"
    elsewhere.mkdir()
    (elsewhere / "x.txt").write_text("no", encoding="utf-8")
    tk, _ = _toolkit(tmp_path, extra, ["yes"])
    out = await tk.dispatch("read_file", json.dumps({"path": str(elsewhere / "x.txt")}))
    assert "escapes" in out or out.startswith("Error")
    sneaky = str(extra / ".." / "private" / "x.txt")
    out = await tk.dispatch("read_file", json.dumps({"path": sneaky}))
    assert "escapes" in out or out.startswith("Error")


# --- Claude Code / agy: copies, one diff ----------------------------------------------------


def _router(tmp_path: Path) -> ModelRouter:
    config = tmp_path / "harness.yaml"
    config.write_text(MIN_CFG, encoding="utf-8")
    return ModelRouter(config)


class _EditsAddedFolder:
    def __init__(self, touch_real: Path | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.touch_real = touch_real

    async def run_chat_turn(self, **kwargs):
        self.calls.append(kwargs)
        copy = Path(kwargs["add_dirs"][0])
        (copy / "util.py").write_text("A = 2\n", encoding="utf-8")
        (Path(kwargs["cwd"]) / "main.py").write_text("print(2)\n", encoding="utf-8")
        if self.touch_real is not None:
            (self.touch_real / "util.py").write_text("A = 99\n", encoding="utf-8")
        return (
            "Edited both.",
            "sid",
            HarnessInvocationResult(
                text="x", used_model="sonnet", harness="claude_code", auth_mode="subscription"
            ),
        )


def _folders(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "project"
    ws.mkdir()
    (ws / "main.py").write_text("print(1)\n", encoding="utf-8")
    extra = tmp_path / "lib"
    extra.mkdir()
    (extra / "util.py").write_text("A = 1\n", encoding="utf-8")
    return ws, extra


async def test_harness_edits_to_an_added_folder_join_one_diff(tmp_path) -> None:
    ws, extra = _folders(tmp_path)
    claude = _EditsAddedFolder()
    driver = HarnessChatDriver(
        driver_name="sonnet",
        router=_router(tmp_path),
        claude_adapter=claude,  # type: ignore[arg-type]
    )
    seen: list[str] = []

    async def approve(title: str, diff: str) -> bool:
        seen.append(diff)
        return True

    session_ws = tmp_path / "s" / "harness-workspaces" / "sonnet"
    res = await driver.run_turn(
        user_text="fix both",
        workspace=ws,
        permission_mode="ask",
        session_workspace=session_ws,
        diff_approval_cb=approve,
        extra_dirs=[extra],
    )
    call = claude.calls[0]
    copy = Path(call["add_dirs"][0])
    assert f"{extra.resolve()} is at {copy}" in call["prompt_text"]
    assert len(seen) == 1
    assert f"# {ws.resolve()}" in seen[0] and f"# {extra.resolve()}" in seen[0]
    assert (extra / "util.py").read_text() == "A = 2\n"
    assert (ws / "main.py").read_text() == "print(2)\n"
    assert "A = 2" in res.diff_text
    assert not copy.exists()  # copies are cleaned up


async def test_declined_or_stale_added_folders_are_left_alone(tmp_path) -> None:
    ws, extra = _folders(tmp_path)

    async def decline(title: str, diff: str) -> bool:
        return False

    driver = HarnessChatDriver(
        driver_name="sonnet",
        router=_router(tmp_path),
        claude_adapter=_EditsAddedFolder(),  # type: ignore[arg-type]
    )
    session_ws = tmp_path / "s" / "harness-workspaces" / "sonnet"
    res = await driver.run_turn(
        user_text="x", workspace=ws, permission_mode="ask", session_workspace=session_ws,
        diff_approval_cb=decline, extra_dirs=[extra],
    )
    assert "declined" in res.text and (extra / "util.py").read_text() == "A = 1\n"

    async def approve(title: str, diff: str) -> bool:
        return True

    stale = HarnessChatDriver(
        driver_name="sonnet",
        router=_router(tmp_path),
        claude_adapter=_EditsAddedFolder(touch_real=extra),  # type: ignore[arg-type]
    )
    res = await stale.run_turn(
        user_text="x", workspace=ws, permission_mode="ask", session_workspace=session_ws,
        diff_approval_cb=approve, extra_dirs=[extra],
    )
    assert f"folder {extra.resolve()} changed" in res.text
    assert (extra / "util.py").read_text() == "A = 99\n"
    assert (ws / "main.py").read_text() == "print(1)\n"
