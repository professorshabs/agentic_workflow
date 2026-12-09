"""Trusted folders (docs/FOLDER_TRUST_DESIGN.md): Claude Code and agy work in the folder Atlas
was started in, with the session's rights; untrusted folders keep the per-turn copy.

No `claude` or `agy` runs: stand-in adapters record how they were called.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses import HarnessInvocationResult
from atlas.harnesses.approval_bridge import ApprovalRequest
from atlas.router import ModelRouter
from atlas.trust import TrustStore
from atlas.tui import app as app_module
from atlas.tui import drivers as drivers_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult, HarnessChatDriver
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.tools import WorkspaceToolkit, make_harness_approver

CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _router(tmp_path: Path) -> ModelRouter:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    return ModelRouter(cfg)


def _inv(model: str = "opus", harness: str = "claude_code") -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text="ok", used_model=model, harness=harness, auth_mode="subscription"
    )


class _Writes:
    """Stand-in `claude` / `agy`: records its call and writes `src/main.js` where it runs."""

    def __init__(self, harness: str = "claude_code") -> None:
        self.harness = harness
        self.kwargs: dict[str, Any] = {}

    async def run_chat_turn(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        cwd = Path(kwargs["cwd"])
        (cwd / "src").mkdir(exist_ok=True)
        (cwd / "src" / "main.js").write_text("console.log('horse');\n")
        return "Built it.", "sid", _inv(harness=self.harness)


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "test"
    ws.mkdir()
    (ws / "PLAN.md").write_text("# Plan\n")
    return ws


# ---------------------------------------------------------------------------
# Trust store
# ---------------------------------------------------------------------------


def test_trust_covers_subfolders_and_persists_privately(tmp_path):
    path = tmp_path / "atlas" / "trusted-folders.json"
    store = TrustStore(path)
    projects = tmp_path / "Documents" / "projects"
    (projects / "game").mkdir(parents=True)
    assert not store.is_trusted(projects / "game")

    store.trust(projects)
    assert TrustStore(path).is_trusted(projects / "game")  # read back from disk
    assert not store.is_trusted(tmp_path / "Documents")
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert json.loads(path.read_text())["trusted"] == [str(projects.resolve())]

    store.untrust(projects)
    assert not TrustStore(path).is_trusted(projects / "game")


def test_root_and_home_cannot_be_trusted(tmp_path):
    store = TrustStore(tmp_path / "t.json")
    for folder in (Path("/"), Path.home()):
        with pytest.raises(ValueError):
            store.trust(folder)


def test_hand_edited_tilde_and_symlink_entries_match(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    real_proj = tmp_path / "code" / "app"
    (real_proj / "src").mkdir(parents=True)
    link_proj = tmp_path / "link-app"
    link_proj.symlink_to(real_proj)

    path = tmp_path / "trusted-folders.json"
    path.write_text(
        json.dumps({"trusted": ["~/code/app", str(link_proj)]}),
        encoding="utf-8",
    )
    store = TrustStore(path)
    assert store.is_trusted(real_proj / "src")
    assert store.trusted_root(real_proj / "src") == real_proj.resolve()
    assert store.untrust(real_proj) is True
    assert not store.is_trusted(real_proj)



# ---------------------------------------------------------------------------
# The harness driver
# ---------------------------------------------------------------------------


async def test_claude_works_in_a_trusted_folder_with_auto_edit(tmp_path):
    ws = _ws(tmp_path)
    claude = _Writes()
    approver_dirs: list[Path] = []
    session_ws = tmp_path / "sessions" / "s1" / "harness-workspaces" / "opus"

    def factory(folder: Path) -> Any:
        approver_dirs.append(folder)
        return lambda _req: None

    res = await HarnessChatDriver(
        driver_name="opus", router=_router(tmp_path), claude_adapter=claude  # type: ignore[arg-type]
    ).run_turn(
        user_text="build", workspace=ws, permission_mode="auto-edit",
        session_workspace=session_ws, approver_factory=factory, direct=True,
    )

    assert Path(claude.kwargs["cwd"]) == ws.resolve()
    assert approver_dirs == [ws.resolve()]
    assert (ws / "src" / "main.js").is_file()
    assert {"Edit", "Write"} <= set(claude.kwargs["allowed_tools"])
    assert "Read(**/.env)" in claude.kwargs["disallowed_tools"]
    assert not session_ws.exists()  # no copy
    assert "src/main.js" in res.text


async def test_claude_asks_before_each_edit_in_a_trusted_folder_in_ask_mode(tmp_path):
    ws = _ws(tmp_path)
    claude = _Writes()
    await HarnessChatDriver(
        driver_name="opus", router=_router(tmp_path), claude_adapter=claude  # type: ignore[arg-type]
    ).run_turn(
        user_text="build", workspace=ws, permission_mode="ask",
        session_workspace=tmp_path / "s" / "harness-workspaces" / "opus",
        approver_factory=lambda _f: (lambda _r: None), direct=True,
    )
    assert Path(claude.kwargs["cwd"]) == ws.resolve()
    assert not {"Edit", "Write"} & set(claude.kwargs["allowed_tools"])  # they ask
    assert "Edit" in claude.kwargs["tools"] and "Write" in claude.kwargs["tools"]


@pytest.mark.parametrize(("mode", "direct"), [("auto-edit", True), ("ask", False)])
async def test_agy_works_in_a_trusted_folder_only_where_it_needs_no_questions(
    tmp_path, mode, direct
):
    ws = _ws(tmp_path)
    agy = _Writes("agy")

    async def approve(_title: str, _diff: str) -> bool:
        return True

    await HarnessChatDriver(
        driver_name="neon-medium", router=_router(tmp_path), agy_adapter=agy  # type: ignore[arg-type]
    ).run_turn(
        user_text="build", workspace=ws, permission_mode=mode,
        session_workspace=tmp_path / "s" / "harness-workspaces" / "neon-medium",
        diff_approval_cb=approve, direct=True,
    )
    assert (Path(agy.kwargs["cwd"]) == ws.resolve()) is direct
    assert (ws / "src" / "main.js").is_file()  # either way the work lands in the folder


async def test_untrusted_folder_keeps_the_copy_and_names_the_real_folder(tmp_path):
    ws = _ws(tmp_path)
    claude = _Writes()
    await HarnessChatDriver(
        driver_name="opus", router=_router(tmp_path), claude_adapter=claude  # type: ignore[arg-type]
    ).run_turn(
        user_text="build", workspace=ws, permission_mode="auto-edit",
        session_workspace=tmp_path / "s" / "harness-workspaces" / "opus",
    )
    assert Path(claude.kwargs["cwd"]) != ws.resolve()
    assert str(ws.resolve()) in claude.kwargs["prompt_text"]
    assert (ws / "src" / "main.js").is_file()


# ---------------------------------------------------------------------------
# Edit approvals for Claude Code in a trusted folder
# ---------------------------------------------------------------------------


def _toolkit(ws: Path, answers: list[str], **kw: Any) -> tuple[WorkspaceToolkit, list[tuple]]:
    asked: list[tuple] = []

    async def approval_cb(action: str, title: str, preview: str) -> str:
        asked.append((action, title, preview))
        return answers.pop(0) if answers else "no"

    return WorkspaceToolkit(ws, approval_cb=approval_cb, **kw), asked


async def test_edit_and_write_requests_show_a_diff_and_follow_the_answer(tmp_path):
    ws = _ws(tmp_path)
    (ws / "app.js").write_text("const speed = 1;\n")
    tk, asked = _toolkit(ws, ["yes", "no"])
    approve = make_harness_approver(tk, who="Opus")

    edit = await approve(ApprovalRequest("Edit", {
        "file_path": str(ws / "app.js"), "old_string": "speed = 1", "new_string": "speed = 2",
    }))
    assert edit.allow
    assert asked[0][0] == "edit_file" and "app.js" in asked[0][1]
    assert "-const speed = 1;" in asked[0][2] and "+const speed = 2;" in asked[0][2]

    write = await approve(ApprovalRequest("Write", {
        "file_path": str(ws / "src" / "horse.js"), "content": "export const horse = 1;\n",
    }))
    assert not write.allow and "declined" in write.message
    assert "+export const horse = 1;" in asked[1][2]


async def test_edits_outside_the_folder_or_to_credentials_are_refused(tmp_path):
    ws = _ws(tmp_path)
    tk, asked = _toolkit(ws, ["yes", "yes"])
    approve = make_harness_approver(tk, who="Opus")
    outside = await approve(ApprovalRequest("Write", {
        "file_path": str(tmp_path / "elsewhere.txt"), "content": "x",
    }))
    secret = await approve(ApprovalRequest("Write", {
        "file_path": str(Path.home() / ".ssh" / "config"), "content": "x",
    }))
    assert not outside.allow and not secret.allow
    assert asked == []  # refused without asking


async def test_auto_edit_session_approves_edits_and_read_only_refuses(tmp_path):
    ws = _ws(tmp_path)
    tk, asked = _toolkit(ws, [], permission_mode="auto-edit")
    req = ApprovalRequest("Write", {"file_path": str(ws / "a.js"), "content": "x\n"})
    assert (await make_harness_approver(tk, who="Opus")(req)).allow and asked == []
    ro, _ = _toolkit(ws, ["yes"], permission_mode="read-only")
    assert not (await make_harness_approver(ro, who="Opus")(req)).allow


# ---------------------------------------------------------------------------
# The session: /trust, the one-time question, the toolbar
# ---------------------------------------------------------------------------


def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AtlasInteractiveSession:
    monkeypatch.setenv("ATLAS_TRUST_FILE", str(tmp_path / "trusted-folders.json"))
    ws = _ws(tmp_path)
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="opus", permissions="auto-edit")
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=_router(tmp_path),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True, width=160)),
    )
    return sess


def _capture_harness(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    async def fake_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        seen.append(kwargs)
        return DriverTurnResult(text="done", driver="opus", model="opus", harness="claude_code")

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_run_turn)
    monkeypatch.setattr(app_module.AtlasInteractiveSession, "_auto_knowledge",
                        lambda self, _t: _empty())
    return seen


async def _empty() -> str:
    return ""


async def test_trust_command_switches_harness_turns_to_the_folder(tmp_path, monkeypatch):
    sess = _session(tmp_path, monkeypatch)
    sess._interactive = False
    seen = _capture_harness(monkeypatch)

    await sess.handle_chat_turn("build it")
    assert seen[-1]["direct"] is False  # untrusted, and headless: never asks

    assert await sess.handle_slash("trust", ["on"], "on") == "continue"
    assert "trusted" in sess._prompt_toolbar_text()
    await sess.handle_chat_turn("build it")
    assert seen[-1]["direct"] is True

    await sess.handle_slash("trust", ["off"], "off")
    await sess.handle_chat_turn("build it")
    assert seen[-1]["direct"] is False


async def test_first_harness_turn_in_a_terminal_asks_once(tmp_path, monkeypatch):
    sess = _session(tmp_path, monkeypatch)
    sess._interactive = True
    seen = _capture_harness(monkeypatch)
    asked: list[str] = []

    async def no(message: str) -> bool:
        asked.append(message)
        return False

    monkeypatch.setattr(sess, "_confirm_yes_no", no)
    await sess.handle_chat_turn("build it")
    await sess.handle_chat_turn("build more")
    assert len(asked) == 1 and str(sess._real_workspace) in asked[0]
    assert [s["direct"] for s in seen] == [False, False]


def test_toolbar_shows_the_folder(tmp_path, monkeypatch):
    sess = _session(tmp_path, monkeypatch)
    assert sess._prompt_toolbar_text().splitlines()[-1].lstrip().startswith("test")
    assert os.environ["ATLAS_TRUST_FILE"].endswith("trusted-folders.json")
