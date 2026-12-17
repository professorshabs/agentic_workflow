"""Requirements -> PLAN.md -> supervisor review -> one revision -> build with a picked model.

No model, `claude` or `agy` is called: the chat model, the supervisors, the model list and the
harness chat driver are all stand-ins.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.harnesses import HarnessInvocationResult
from atlas.router import ModelRouter
from atlas.tui import drivers as drivers_module
from atlas.tui import plan_workflow as plan_workflow_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult
from atlas.tui.models import AGY_FALLBACK_MODELS, CLAUDE_CODE_MODELS
from atlas.tui.plan_review import (
    PlanFinding,
    PlanReviewAdvice,
    PlanReviewerReport,
    PlanVerification,
    VerificationRun,
    merge_plan_reviews,
)
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
    "chat:\n  supervisors: [opus, gemini-4-carbon-high]\n"
)


def _session(tmp_path: Path, cfg: str = CFG) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(cfg, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="openrouter/test-model")
    console = Console(record=True, width=160)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg_path),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    return sess, console


def _chat_model(monkeypatch: pytest.MonkeyPatch, plans: list[str]) -> list[str]:
    """Scripted chat model: planning turns return the next plan, other turns 'Implemented.'"""
    calls: list[str] = []
    queue = list(plans)

    async def fake_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        text = kwargs["user_text"]
        calls.append(text)
        answer = (queue.pop(0) if queue else "## Goal\nx") if text.startswith("PLAN MODE") else (
            "Implemented."
        )
        return DriverTurnResult(text=answer, driver="openrouter", model="test", harness="litellm")

    monkeypatch.setattr(drivers_module.OpenRouterChatDriver, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(drivers_module.OpenRouterChatDriver, "run_turn", fake_run_turn)
    return calls


def _harness_driver(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    async def fake_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        seen.append({"model": self.model, "provider": self.provider, **kwargs})
        return DriverTurnResult(
            text="Built it.", driver=self.driver_name, model=self.model, harness=self.provider
        )

    monkeypatch.setattr(drivers_module.HarnessChatDriver, "run_turn", fake_run_turn)
    return seen


def _answers(
    monkeypatch: pytest.MonkeyPatch,
    sess: AtlasInteractiveSession,
    replies: list[Any],
    confirms: list[bool] | None = None,
) -> list[str]:
    """Script answers on `sess.ui` in order; a callable reply runs first (to simulate an edit)."""
    del monkeypatch
    from atlas.tui.ui_port import ScriptedUI

    ui = ScriptedUI(
        answers=replies,
        confirms=confirms or (),
        interactive=sess._interactive,
        interactive_picker=False,
    )
    sess.ui = ui
    return ui.prompts


def _offline_models(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_discover(**_kwargs: Any) -> list[Any]:
        return [*CLAUDE_CODE_MODELS, *AGY_FALLBACK_MODELS]

    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", fake_discover)


def _usage(model: str, harness: str) -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text="{}", used_model=model, harness=harness, prompt_tokens=100,
        completion_tokens=50, total_tokens=150,
    )


def _review(monkeypatch: pytest.MonkeyPatch, guidance: Any = "default") -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    if guidance == "default":
        guidance = merge_plan_reviews([
            PlanReviewerReport(
                name="opus", model="opus", harness="claude_code",
                advice=PlanReviewAdvice(verdict="needs_revision", findings=[PlanFinding(
                    severity="high",
                    issue="The plan has no step that tests login failures",
                    fix="Add a step: test a wrong password is rejected",
                )]),
                usage=_usage("opus", "claude_code"),
            ),
        ])

    async def fake_review(**kwargs: Any) -> Any:
        seen.append(kwargs)
        if isinstance(guidance, Exception):
            raise guidance
        return guidance

    async def fake_verify(**_kwargs: Any) -> VerificationRun:
        return VerificationRun(verification=PlanVerification(unaddressed=[]))

    monkeypatch.setattr(plan_workflow_module, "review_plan_parallel", fake_review)
    monkeypatch.setattr(plan_workflow_module, "verify_plan_revision", fake_verify)
    return seen


PLAN_V1 = "## Goal\nLogin\n## Steps\n1. Add login form"
PLAN_V2 = "## Goal\nLogin\n## Steps\n1. Add login form\n2. Test a wrong password is rejected"


async def test_supervisors_review_plan_md_and_plan_is_revised_once(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    reviews = _review(monkeypatch)
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["add", "login"], "add login")

    # The supervisors were sent to read PLAN.md, with the active supervisor list.
    assert len(reviews) == 1
    assert reviews[0]["relevant_files"] == ["PLAN.md"]
    assert "PLAN.md" in reviews[0]["question"]
    assert reviews[0]["supervisors"] == ["opus", "gemini-4-carbon-high"]
    assert "add login" in reviews[0]["context_summary"]
    # The second planning turn carried the review; PLAN.md holds the revised plan.
    assert len(calls) == 2
    assert "Supervisor review" in calls[1]
    assert "wrong password is rejected" in calls[1]
    plan_md = (sess.workspace / "PLAN.md").read_text(encoding="utf-8")
    assert plan_md.startswith("# Plan: add login") and "2. Test a wrong password" in plan_md
    from atlas.artifacts import workspace_artifacts_dir

    review_md = workspace_artifacts_dir(sess.real_workspace) / "review.md"
    assert not (sess.workspace / ".atlas").exists()
    assert "no step that tests login failures" in review_md.read_text(encoding="utf-8")
    roles = [c["role"] for c in sess.session_calls]
    assert "chat_supervisor" in roles  # (plan reviews have no consolidator call)
    out = console.export_text()
    assert "Revised the plan using the supervisors' review" in out
    assert "nothing changed" in out


async def test_review_runs_only_once_even_after_user_revisions(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1, PLAN_V2, PLAN_V2 + "\n3. OAuth"])
    reviews = _review(monkeypatch)
    _answers(monkeypatch, sess, ["r", "use OAuth", "c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert len(reviews) == 1
    assert len(calls) == 3 and "Feedback: use OAuth" in calls[2]


async def test_build_uses_the_model_picked_and_switches_to_it(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1])
    harness_calls = _harness_driver(monkeypatch)
    _review(monkeypatch, guidance=None)
    _offline_models(monkeypatch)
    _answers(monkeypatch, sess, ["b", "opus", "f"])  # f: build in this folder (no sandbox)

    await sess.handle_slash("plan", ["login"], "login")

    assert sess.meta.driver == "opus"
    assert len(calls) == 1  # only the planning turn went to the old chat model
    assert len(harness_calls) == 1
    assert harness_calls[0]["provider"] == "claude_code" and harness_calls[0]["model"] == "opus"
    from atlas.artifacts import workspace_artifacts_dir

    approval = json.loads(
        (workspace_artifacts_dir(sess.real_workspace) / "plan.approval.json").read_text()
    )
    assert approval["sha256"] in harness_calls[0]["user_text"]
    assert "PLAN.md" in harness_calls[0]["user_text"]
    # The record names the file the build follows, and Atlas's hashed copy of it.
    assert approval["file"] == "PLAN.md"
    assert approval["copy"] == "artifacts/plan.md"
    assert not (sess.workspace / ".atlas").exists()
    assert "building with Claude Opus 5.5" in console.export_text()  # the label, not the id


async def test_no_model_picked_keeps_the_plan_and_builds_nothing(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1])
    _review(monkeypatch, guidance=None)
    _offline_models(monkeypatch)
    _answers(monkeypatch, sess, ["b", ""])
    await sess.handle_slash("plan", ["login"], "login")
    assert len(calls) == 1
    assert sess.meta.driver == "openrouter/test-model"
    from atlas.artifacts import workspace_artifacts_dir

    assert not (workspace_artifacts_dir(sess.real_workspace) / "plan.approval.json").exists()
    assert "No model picked; plan kept in PLAN.md" in console.export_text()


async def test_approval_binds_to_your_edits_of_plan_md(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    calls = _chat_model(monkeypatch, [PLAN_V1])
    _review(monkeypatch, guidance=None)
    _offline_models(monkeypatch)
    plan_md = sess.workspace / "PLAN.md"
    edited = "# Plan: login\n\nMy own edited plan\n"

    def edit_then_build() -> str:
        plan_md.write_text(edited, encoding="utf-8")
        return "b"

    _answers(monkeypatch, sess, [edit_then_build, "1", "f"])
    await sess.handle_slash("plan", ["login"], "login")

    from atlas.artifacts import workspace_artifacts_dir

    approval = json.loads(
        (workspace_artifacts_dir(sess.real_workspace) / "plan.approval.json").read_text()
    )
    assert approval["sha256"] == hashlib.sha256(edited.encode("utf-8")).hexdigest()
    assert approval["sha256"] in calls[-1]


async def test_existing_plan_md_is_kept_unless_you_say_overwrite(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    mine = "# My own plan\n\nDo not touch\n"
    (sess.workspace / "PLAN.md").write_text(mine, encoding="utf-8")
    _chat_model(monkeypatch, [PLAN_V1])
    _review(monkeypatch, guidance=None)
    asked = _answers(monkeypatch, sess, ["c"], confirms=[False])
    await sess.handle_slash("plan", ["login"], "login")
    assert (sess.workspace / "PLAN.md").read_text(encoding="utf-8") == mine
    assert any("PLAN.md already exists" in q for q in asked)
    from atlas.artifacts import workspace_artifacts_dir

    artifact = workspace_artifacts_dir(sess.real_workspace) / "plan.md"
    assert not (sess.workspace / ".atlas").exists()
    assert "Add login form" in artifact.read_text(encoding="utf-8")
    assert "your PLAN.md is untouched" in " ".join(console.export_text().split())


async def test_saying_yes_overwrites_and_atlas_owned_plan_is_not_asked_about_again(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path)
    (sess.workspace / "PLAN.md").write_text("# old\n", encoding="utf-8")
    _chat_model(monkeypatch, [PLAN_V1, PLAN_V2])
    _review(monkeypatch)  # review -> second save of PLAN.md, now Atlas-owned
    asked = _answers(monkeypatch, sess, ["c"], confirms=[True])
    await sess.handle_slash("plan", ["login"], "login")
    assert sum("already exists" in q for q in asked) == 1
    assert "2. Test a wrong password" in (sess.workspace / "PLAN.md").read_text()


async def test_plan_review_can_be_switched_off_and_failures_do_not_lose_the_plan(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path, CFG + "  plan_review: false\n")
    _chat_model(monkeypatch, [PLAN_V1])
    reviews = _review(monkeypatch)
    _answers(monkeypatch, sess, ["c"])
    await sess.handle_slash("plan", ["login"], "login")
    assert reviews == []

    sess2, console2 = _session(tmp_path / "two")
    calls2 = _chat_model(monkeypatch, [PLAN_V1])
    _review(monkeypatch, guidance=RuntimeError("agy quota"))
    _answers(monkeypatch, sess2, ["c"])
    await sess2.handle_slash("plan", ["login"], "login")
    assert len(calls2) == 1
    assert (sess2.workspace / "PLAN.md").is_file()
    assert "Plan review failed (agy quota)" in console2.export_text()


async def test_requirements_in_an_empty_folder_offer_the_plan_flow_once(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    sess._interactive = True
    calls = _chat_model(monkeypatch, [PLAN_V1])
    _review(monkeypatch, guidance=None)
    asked = _answers(monkeypatch, sess, ["c"], confirms=[True])
    (sess.workspace / ".git").mkdir()  # dot folders don't make a folder "non-empty"

    await sess.handle_chat_turn("A todo app with login and sharing")

    assert any("This folder is empty" in q for q in asked)
    assert calls[0].startswith("PLAN MODE") and "todo app with login" in calls[0]
    assert (sess.workspace / "PLAN.md").is_file()
    # Asked once per session: the next message is ordinary chat.
    await sess.handle_chat_turn("thanks")
    assert sum("This folder is empty" in q for q in asked) == 1
    assert calls[-1] == "thanks"


async def test_empty_folder_offer_declined_answers_as_chat(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    sess._interactive = True
    calls = _chat_model(monkeypatch, [])
    _answers(monkeypatch, sess, [], confirms=[False])
    await sess.handle_chat_turn("what can you do?")
    assert calls == ["what can you do?"]


async def test_no_offer_in_a_folder_with_files_or_without_a_terminal(monkeypatch, tmp_path):
    sess, _ = _session(tmp_path)
    sess._interactive = True
    (sess.workspace / "main.py").write_text("print(1)\n", encoding="utf-8")
    calls = _chat_model(monkeypatch, [])
    asked = _answers(monkeypatch, sess, [], confirms=[True])
    await sess.handle_chat_turn("explain main.py")
    assert asked == [] and calls == ["explain main.py"]

    sess2, _ = _session(tmp_path / "two")  # empty, but not a terminal (e.g. `atlas -p`)
    calls2 = _chat_model(monkeypatch, [])
    asked2 = _answers(monkeypatch, sess2, [], confirms=[True])
    await sess2.handle_chat_turn("hello")
    assert asked2 == [] and calls2 == ["hello"]


def test_plan_review_setting_is_validated(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(CFG + "  plan_review: maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="plan_review"):
        ModelRouter(cfg)


async def test_next_step_after_a_plan_is_a_picker_with_letter_keys(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _chat_model(monkeypatch, [PLAN_V2])
    _review(monkeypatch, guidance=None)
    shown: list[dict[str, Any]] = []

    async def fake_pick(title: str, options: Any, **kwargs: Any) -> Any:
        shown.append({"title": title, "options": list(options), **kwargs})
        return next(o for o in options if o.value == "cancel")

    monkeypatch.setattr(sess, "_pick_option", fake_pick)
    await sess.handle_slash("plan", ["login"], "login")

    card = shown[0]
    assert card["title"] == "PLAN.md is ready (2 steps). What next?"
    assert [o.label for o in card["options"]] == ["Build it", "Revise", "Not now"]
    assert {"b": "build", "r": "revise", "c": "cancel"}.items() <= card["shortcuts"].items()
    assert card["initial_value"] == "build"
    assert card["allow_filter"] is False and card["allow_hotkeys"] is False
    assert "nothing changed" in console.export_text()


async def test_a_revision_that_is_not_a_plan_keeps_the_previous_plan(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    apology = "I apologize for the confusion. I have not performed any file operations yet."
    _chat_model(monkeypatch, [PLAN_V1, apology])
    _review(monkeypatch)  # a review, so the plan is revised once
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["login"], "login")

    plan_md = (sess.workspace / "PLAN.md").read_text(encoding="utf-8")
    assert "1. Add login form" in plan_md and "apologize" not in plan_md
    out = console.export_text()
    assert "didn't come back as a plan" in out
    assert "Revised the plan" not in out


async def test_a_first_draft_that_is_not_a_plan_saves_nothing(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _chat_model(monkeypatch, ["Sure! What would you like me to plan?"])
    _review(monkeypatch, guidance=None)
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["login"], "login")

    assert not (sess.workspace / "PLAN.md").exists()
    assert "didn't write a plan" in console.export_text()


def test_picker_rows_put_the_letter_key_first():
    from atlas.tui.pickers import PickerOption, PickerState, _render_picker_fragments

    options = [
        PickerOption("build", "Build it", "approve this plan"),
        PickerOption("revise", "Revise", "say what to change"),
        PickerOption("cancel", "Not now", "build nothing"),
    ]
    frags = _render_picker_fragments(
        "PLAN.md is ready (2 steps). What next?",
        PickerState(options, initial_value="build"),
        allow_filter=False,
        allow_hotkeys=False,
        shortcuts={"b": "build", "r": "revise", "c": "cancel", "p": "build"},
    )
    text = "".join(t for _s, t in frags)
    assert "▸ b  Build it" in text
    assert "  r  Revise" in text and "  c  Not now" in text
    assert "[b]" not in text


async def test_plan_md_lands_in_the_start_folder_and_says_where(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    _chat_model(monkeypatch, [PLAN_V1])
    _review(monkeypatch, guidance=None)
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash(
        "plan", ['"build a realistic 3D horse in three.js"'],
        '"build a realistic 3D horse in three.js"',
    )

    plan_md = sess._real_workspace / "PLAN.md"
    assert plan_md.read_text(encoding="utf-8").startswith(
        "# Plan: build a realistic 3D horse in three.js"
    )
    assert f"Saved {plan_md}" in console.export_text().replace("\n", "")


async def test_plan_md_goes_to_the_start_folder_in_a_worktree_session_too(monkeypatch, tmp_path):
    import subprocess

    sess, _ = _session(tmp_path)
    ws = sess._real_workspace
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@x"],
                ["git", "config", "user.name", "t"]):
        subprocess.run(cmd, cwd=ws, check=True)
    (ws / "app.js").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=ws, check=True)
    wt = sess.enable_worktree()
    _chat_model(monkeypatch, [PLAN_V1])
    _review(monkeypatch, guidance=None)
    _answers(monkeypatch, sess, ["c"])

    await sess.handle_slash("plan", ["login"], "login")

    assert (ws / "PLAN.md").is_file()  # where Atlas was started
    assert (wt / "PLAN.md").read_text() == (ws / "PLAN.md").read_text()  # the builder's copy


async def test_build_accepts_canonicalized_agy_base_model_pick(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.meta.effort = "high"
    _chat_model(monkeypatch, [PLAN_V1])
    harness_calls = _harness_driver(monkeypatch)
    _review(monkeypatch, guidance=None)
    _offline_models(monkeypatch)
    _answers(monkeypatch, sess, ["b", "neon", "f"])

    await sess.handle_slash("plan", ["login"], "login")

    assert sess.meta.driver == "gemini-4-neon-high"
    assert len(harness_calls) == 1
    assert harness_calls[0]["provider"] == "agy"
    assert harness_calls[0]["model"] == "gemini-4-neon-high"
    assert "Build not started" not in console.export_text()
