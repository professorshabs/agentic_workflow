"""`/supervise` with full access (docs/SUPERVISE_SESSION_DESIGN.md, Phase 2).

Each supervisor works in its own copy of the folder (and of `/add-dir` folders), may edit, run
commands and read the web with live approvals, and its changes are offered as diffs one at a
time; a diff whose files changed in the meantime is skipped. No real harness runs here.
"""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses import HarnessInvocationResult
from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalRequest
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.router import ModelRouter
from atlas.tui import app as app_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.handoff import copy_folders
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.supervisors import (
    ReviewedAnswer,
    SupervisorEdit,
    apply_supervisor_edits,
    review_answer_parallel,
)

REVIEW = {"verdict": "incomplete", "problems": ["no test"], "better_answer": "Fixed it.",
          "confidence": "high"}


def _inv(model: str, harness: str) -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text=json.dumps(REVIEW), used_model=model, harness=harness, auth_mode="subscription"
    )


class _Claude:
    def __init__(self, edit: dict[str, str]) -> None:
        self.edit = edit
        self.calls: list[dict[str, Any]] = []

    async def run_review_task(self, **kw: Any) -> HarnessInvocationResult:
        self.calls.append(kw)
        decision = await kw["approver"](ApprovalRequest("Bash", {"command": "pytest -q"}))
        assert decision.allow
        for rel, text in self.edit.items():
            target = Path(kw["cwd"]) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        return _inv(kw["model"], "claude_code")

    async def run_structured(self, **kw: Any) -> HarnessInvocationResult:
        raise AssertionError("full access must not use the read-only call")


class _Agy:
    def __init__(self, edit: dict[str, str]) -> None:
        self.edit = edit
        self.calls: list[dict[str, Any]] = []
        self.settings: Any = None

    async def run_structured(self, **kw: Any) -> HarnessInvocationResult:
        self.calls.append(kw)
        if kw.get("settings_path"):
            self.settings = json.loads(Path(kw["settings_path"]).read_text())
        for rel, text in self.edit.items():
            (Path(kw["cwd"]) / rel).write_text(text, encoding="utf-8")
        return _inv(kw["model"], "agy")


def _project(tmp_path: Path) -> Path:
    ws = tmp_path / "project"
    ws.mkdir(parents=True)
    (ws / "a.py").write_text("A = 1\n", encoding="utf-8")
    (ws / "b.py").write_text("B = 1\n", encoding="utf-8")
    return ws


async def _allow(request: ApprovalRequest) -> ApprovalDecision:
    return ApprovalDecision(True)


async def test_each_supervisor_gets_its_own_copy_and_full_tools(tmp_path) -> None:
    ws = _project(tmp_path)
    claude = _Claude({"a.py": "A = 2\n"})
    agy = _Agy({"b.py": "B = 2\n"})
    approver_for: list[tuple[Path, str]] = []

    def factory(work: Path, name: str):
        approver_for.append((work, name))
        return _allow

    edits: list[SupervisorEdit] = []
    reviewed = await review_answer_parallel(
        question="q", answer="a", answered_by="gemma", workspace=ws,
        supervisors=["sonnet", "neon-medium"], merger="sonnet",
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
        access="full", approver_factory=factory,
        agy_settings={"permissions": {"allow": ["command(pytest)"]}},
        edits_out=edits,
    )
    assert reviewed is not None
    c_call, a_call = claude.calls[0], agy.calls[0]
    assert Path(c_call["cwd"]) != ws and Path(a_call["cwd"]) != ws
    assert Path(c_call["cwd"]) != Path(a_call["cwd"])
    assert "You may read and change files" in c_call["system"]
    assert approver_for == [(Path(c_call["cwd"]), "sonnet")]
    assert a_call["mode"] == "accept-edits" and a_call["allow_changes"] is True
    assert agy.settings == {"permissions": {"allow": ["command(pytest)"]}}
    assert json.loads(c_call["user"])["workspace"] == str(c_call["cwd"])

    assert [e.name for e in edits] == ["sonnet", "neon-medium"]
    assert "A = 2" in edits[0].diff_text and "B = 2" in edits[1].diff_text
    assert (ws / "a.py").read_text() == "A = 1\n"  # nothing applied yet

    asked: list[str] = []

    async def approve(title: str, diff: str) -> bool:
        asked.append(title)
        return True

    notes = await apply_supervisor_edits(edits, permission_mode="ask", approval_cb=approve)
    assert (ws / "a.py").read_text() == "A = 2\n" and (ws / "b.py").read_text() == "B = 2\n"
    assert asked == [
        "Apply Claude Sonnet 5.5's changes?",
        "Apply Gemini 4 Neon (medium)'s changes?",
    ]
    assert all(n.startswith("Applied") for n in notes)
    assert all(not e.copies.root.exists() for e in edits)


async def test_a_diff_touching_files_that_changed_is_skipped(tmp_path) -> None:
    ws = _project(tmp_path)
    first = SupervisorEdit("sonnet", copy_folders(ws))
    second = SupervisorEdit("opus", copy_folders(ws))
    third = SupervisorEdit("neon-medium", copy_folders(ws))
    (first.copies.project[1] / "a.py").write_text("A = 2\n")
    (second.copies.project[1] / "a.py").write_text("A = 3\n")
    (third.copies.project[1] / "b.py").write_text("B = 3\n")
    for edit in (first, second, third):
        edit.changes = edit.copies.changes()

    async def approve(title: str, diff: str) -> bool:
        return True

    notes = await apply_supervisor_edits(
        [first, second, third], permission_mode="ask", approval_cb=approve
    )
    assert (ws / "a.py").read_text() == "A = 2\n"  # first wins, second skipped
    assert (ws / "b.py").read_text() == "B = 3\n"  # untouched files still apply
    assert notes[1].startswith("Skipped Claude Opus 5.5's changes") and "a.py" in notes[1]


@pytest.mark.parametrize(
    ("mode", "answer", "expected", "note"),
    [
        ("auto-edit", None, "A = 2\n", "Applied"),
        ("read-only", True, "A = 1\n", "discarded"),
        ("ask", False, "A = 1\n", "declined"),
    ],
)
async def test_permission_modes(tmp_path, mode, answer, expected, note) -> None:
    ws = _project(tmp_path)
    edit = SupervisorEdit("sonnet", copy_folders(ws))
    (edit.copies.project[1] / "a.py").write_text("A = 2\n")
    edit.changes = edit.copies.changes()
    asked: list[str] = []

    async def approve(title: str, diff: str) -> bool:
        asked.append(title)
        return bool(answer)

    notes = await apply_supervisor_edits([edit], permission_mode=mode, approval_cb=approve)
    assert (ws / "a.py").read_text() == expected and note in notes[0]
    assert asked == ([] if mode != "ask" else ["Apply Claude Sonnet 5.5's changes?"])
    assert not edit.copies.root.exists()


async def test_added_folders_are_copied_and_changes_go_back(tmp_path) -> None:
    ws = _project(tmp_path)
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "u.py").write_text("U = 1\n")

    class _ClaudeEditsLib(_Claude):
        async def run_review_task(self, **kw: Any) -> HarnessInvocationResult:
            self.calls.append(kw)
            copy = Path(kw["add_dirs"][0])
            assert json.loads(kw["user"])["added_folders"] == {str(lib.resolve()): str(copy)}
            (copy / "u.py").write_text("U = 2\n")
            return _inv(kw["model"], "claude_code")

    edits: list[SupervisorEdit] = []
    await review_answer_parallel(
        question="q", answer="a", answered_by="gemma", workspace=ws, supervisors=["opus"],
        claude_adapter=_ClaudeEditsLib({}),  # type: ignore[arg-type]
        access="full", approver_factory=lambda w, n: _allow, extra_dirs=[lib], edits_out=edits,
    )
    assert f"# {lib.resolve()}" in edits[0].diff_text
    await apply_supervisor_edits(edits, permission_mode="auto-edit", approval_cb=None)
    assert (lib / "u.py").read_text() == "U = 2\n"


async def test_without_edits_out_the_copies_are_discarded(tmp_path, monkeypatch) -> None:
    ws = _project(tmp_path)
    roots: list[Path] = []
    real_copy = copy_folders

    def spy(project, extras=()):
        copies = real_copy(project, extras)
        roots.append(copies.root)
        return copies

    monkeypatch.setattr("atlas.tui.supervisors.copy_folders", spy)
    await review_answer_parallel(
        question="q", answer="a", answered_by="gemma", workspace=ws, supervisors=["sonnet"],
        claude_adapter=_Claude({"a.py": "A = 9\n"}),  # type: ignore[arg-type]
        access="full", approver_factory=lambda w, n: _allow,
    )
    assert roots and not roots[0].exists()
    assert (ws / "a.py").read_text() == "A = 1\n"


# --- the real adapter call ---------------------------------------------------------------

_FAKE_CLAUDE = r'''
import json, os, subprocess, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("2.1.337 (Claude Code)"); sys.exit(0)
sys.stdin.read()
cfg = json.load(open(args[args.index("--mcp-config") + 1]))
srv = cfg["mcpServers"]["atlas"]
proc = subprocess.Popen([srv["command"], *srv["args"]], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, text=True, env={**os.environ, **srv["env"]})
proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
    "name": "approve", "arguments": {"tool_name": "WebFetch",
    "input": {"url": "https://docs.example", "prompt": "p"}, "tool_use_id": "t"}}}) + "\n")
proc.stdin.flush()
answer = json.loads(json.loads(proc.stdout.readline())["result"]["content"][0]["text"])
proc.stdin.close(); proc.wait()
json.dump({"args": args, "answer": answer}, open(os.environ["CLAUDE_FAKE_RECORD"], "w"))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "result": "{}", "structured_output": {"verdict": "correct", "problems": [],
                  "better_answer": "ok", "confidence": "high"},
                  "usage": {"input_tokens": 3, "output_tokens": 2}}))
'''


async def test_review_task_routes_approvals_and_avoids_safe_mode(monkeypatch, tmp_path) -> None:
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(f"#!{sys.executable}\n{_FAKE_CLAUDE}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    record = tmp_path / "record.json"
    monkeypatch.setenv("CLAUDE_FAKE_RECORD", str(record))
    monkeypatch.setattr("atlas.harnesses.claude_code.shutil.which", lambda _: str(path))
    seen: list[ApprovalRequest] = []

    async def approver(req: ApprovalRequest) -> ApprovalDecision:
        seen.append(req)
        return ApprovalDecision(False, "No web.")

    res = await ClaudeCodeAdapter().run_review_task(
        role="chat_supervisor", model="opus", system="s", user="u",
        json_schema={"type": "object"}, cwd=tmp_path, approver=approver,
        add_dirs=[tmp_path], auth="subscription",
    )
    data = json.loads(record.read_text())
    args = data["args"]
    assert "--safe-mode" not in args  # it would switch the approval server off
    for flag in ("--restricted", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in args
    assert args[args.index("--permission-mode") + 1] == "default"
    assert args[args.index("--allowedTools") + 1] == "Read,Grep,Glob,Edit,Write"
    assert "Bash" in args[args.index("--tools") + 1]
    assert data["answer"] == {"behavior": "deny", "message": "No web."}
    assert seen[0].tool_name == "WebFetch" and json.loads(res.text)["better_answer"] == "ok"


# --- /supervise in the chat ----------------------------------------------------------------

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _session(tmp_path: Path, chat: str = "") -> tuple[AtlasInteractiveSession, Console]:
    ws = _project(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG + chat, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(record=True, width=160)
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), console),
    )
    sess.history = [
        {"role": "user", "content": "Fix a.py"},
        {"role": "assistant", "content": "Done."},
    ]
    sess._last_answer_by = ("Done.", "gemma")
    sess.last_prompt = "Fix a.py"
    return sess, console


def _reviewed() -> ReviewedAnswer:
    return ReviewedAnswer(problems=["no test"], better_answer="Fixed.",
                          consolidator="single_supervisor")


async def test_supervise_offers_the_supervisors_changes_after_the_answer(
    monkeypatch, tmp_path
) -> None:
    sess, console = _session(tmp_path)
    seen: dict[str, Any] = {}

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.update(kw)
        edit = SupervisorEdit("opus", copy_folders(sess.workspace))
        (edit.copies.project[1] / "a.py").write_text("A = 2\n")
        edit.changes = edit.copies.changes()
        kw["edits_out"].append(edit)
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)

    async def approve(title: str, diff: str) -> bool:
        return True

    monkeypatch.setattr(sess, "_diff_approval_cb", approve)
    monkeypatch.setattr(sess, "_auto_knowledge", lambda *a, **k: _none())
    await sess.handle_slash("supervise", ["opus"], "opus")
    assert seen["access"] == "full" and callable(seen["approver_factory"])
    assert (sess.workspace / "a.py").read_text() == "A = 2\n"
    out = console.export_text()
    assert out.index("Fixed.") < out.index("Applied Claude Opus 5.5's changes")


async def _none() -> None:
    return None


async def test_read_only_session_or_config_keeps_supervisors_read_only(
    monkeypatch, tmp_path
) -> None:
    seen: list[str] = []

    async def fake_review(**kw: Any) -> ReviewedAnswer:
        seen.append(kw["access"])
        return _reviewed()

    monkeypatch.setattr(app_module, "review_answer_parallel", fake_review)
    sess, _ = _session(tmp_path / "one", chat="chat:\n  supervise_access: read-only\n")
    monkeypatch.setattr(sess, "_auto_knowledge", lambda *a, **k: _none())
    await sess.handle_slash("supervise", ["opus"], "opus")
    sess2, _ = _session(tmp_path / "two")
    sess2.meta.permissions = "read-only"
    monkeypatch.setattr(sess2, "_auto_knowledge", lambda *a, **k: _none())
    await sess2.handle_slash("supervise", ["opus"], "opus")
    assert seen == ["read-only", "read-only"]


def test_config_rejects_an_unknown_access_value(tmp_path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG + "chat:\n  supervise_access: everything\n", encoding="utf-8")
    with pytest.raises(ValueError, match="supervise_access"):
        ModelRouter(cfg)


async def test_apply_supervisor_edits_shows_fresh_diff_after_earlier_supervisor(tmp_path) -> None:
    from atlas.isolated_workspace import IsolatedWorkspace

    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "a.py").write_text("a = 0\n", encoding="utf-8")
    (ws / "b.py").write_text("b = 0\n", encoding="utf-8")

    c1 = IsolatedWorkspace.create(ws)
    c2 = IsolatedWorkspace.create(ws)
    (c1.project_copy / "a.py").write_text("a = 1\n", encoding="utf-8")
    # Supervisor 2 made the exact same a.py edit PLUS a new b.py edit.
    (c2.project_copy / "a.py").write_text("a = 1\n", encoding="utf-8")
    (c2.project_copy / "b.py").write_text("b = 2\n", encoding="utf-8")

    ch1 = c1.changes()
    ch2 = c2.changes()
    edits = [
        SupervisorEdit("sonnet", c1, ch1),
        SupervisorEdit("opus", c2, ch2),
    ]

    shown_diffs: list[str] = []

    async def approve(_title: str, diff: str) -> bool:
        shown_diffs.append(diff)
        return True

    notices = await apply_supervisor_edits(edits, permission_mode="ask", approval_cb=approve)
    # Supervisor 2's approval card and notice only show b.py (a.py was already applied identically).
    assert len(shown_diffs) == 2
    assert "a.py" in shown_diffs[0]
    assert "b.py" in shown_diffs[1] and "a.py" not in shown_diffs[1]
    assert any("Applied" in n and "b.py" in n and "a.py" not in n for n in notices)
    assert (ws / "a.py").read_text(encoding="utf-8") == "a = 1\n"
    assert (ws / "b.py").read_text(encoding="utf-8") == "b = 2\n"
