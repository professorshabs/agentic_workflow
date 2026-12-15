"""Offline tests for parallel Sonnet || Neon Medium supervision and scratch hand-off."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from atlas.harnesses.base import HarnessError, HarnessInvocationResult
from atlas.router import ModelRouter
from atlas.schemas import WorkspaceBuildResult
from atlas.tui.drivers import HarnessChatDriver
from atlas.tui.handoff import apply_workspace_changes, run_scratch_handoff
from atlas.tui.supervisors import (
    ConflictMergeOutput,
    SupervisorAdvice,
    consult_supervisors_parallel,
    format_guidance_for_gemma,
)


class _FakeClaude:
    def __init__(
        self, advice: SupervisorAdvice | Exception, workspace_summary: str = "fixed"
    ) -> None:
        self.advice = advice
        self.workspace_summary = workspace_summary
        self.structured_calls: list[dict[str, Any]] = []

    async def run_structured(self, **kwargs) -> HarnessInvocationResult:
        self.structured_calls.append(kwargs)
        if isinstance(self.advice, Exception):
            raise self.advice
        return HarnessInvocationResult(
            text=self.advice.model_dump_json(),
            used_model=kwargs["model"],
            harness="claude_code",
            auth_mode="subscription",
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            cost_source="subscription",
            api_cost_usd=0.002,
            usage_reported=True,
        )

    async def run_workspace_task(
        self, **kwargs
    ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
        app_dir: Path = kwargs["app_dir"]
        (app_dir / "main.py").write_text("print('fixed by sonnet')\n", encoding="utf-8")
        return (
            WorkspaceBuildResult(
                summary=self.workspace_summary,
                harness="claude_code",
                model="sonnet",
                app_dir=str(app_dir),
                modified_files=["main.py"],
                files_snapshot=["main.py"],
            ),
            HarnessInvocationResult(
                text=self.workspace_summary,
                used_model="sonnet",
                harness="claude_code",
                auth_mode="subscription",
                cost_source="subscription",
            ),
        )


class _FakeAgy:
    def __init__(
        self,
        advice: SupervisorAdvice | Exception,
        *,
        conflict_merge: ConflictMergeOutput | None = None,
        mutate_ws: bool = False,
    ) -> None:
        self.advice = advice
        self.conflict_merge = conflict_merge
        self.mutate_ws = mutate_ws
        self.calls: list[dict[str, Any]] = []

    async def run_structured(self, **kwargs) -> HarnessInvocationResult:
        self.calls.append(kwargs)
        if kwargs.get("role") == "chat_consolidator":
            assert self.conflict_merge is not None
            return HarnessInvocationResult(
                text=self.conflict_merge.model_dump_json(),
                used_model=kwargs["model"],
                harness="agy",
                auth_mode="cached_login",
                prompt_tokens=80,
                completion_tokens=30,
                total_tokens=110,
                cost_source="unavailable",
                usage_reported=True,
            )
        if isinstance(self.advice, Exception):
            raise self.advice
        if self.mutate_ws and kwargs.get("cwd") is not None:
            (Path(kwargs["cwd"]) / "unexpected.txt").write_text("oops\n", encoding="utf-8")
        return HarnessInvocationResult(
            text=self.advice.model_dump_json(),
            used_model=kwargs["model"],
            harness="agy",
            auth_mode="cached_login",
            prompt_tokens=90,
            completion_tokens=35,
            total_tokens=125,
            cost_source="unavailable",
            usage_reported=True,
        )


async def test_parallel_supervisors_consensus_skips_extra_arbiter_and_uses_plan_mode(tmp_path):
    (tmp_path / "auth.py").write_text("def check(): pass\n", encoding="utf-8")
    adv_s = SupervisorAdvice(
        root_cause="Token saved before expiry check in auth.py",
        recommended_steps=["Validate expiry before persisting token"],
        target_files=["auth.py"],
        commands_to_verify=["pytest tests/test_auth.py"],
        risks=["Refresh race"],
    )
    adv_h = SupervisorAdvice(
        root_cause="Expiry check happens after token write in auth.py",
        recommended_steps=["Check expiry first, then write token"],
        target_files=["auth.py"],
        commands_to_verify=["pytest tests/test_auth.py"],
        risks=["Clock skew"],
    )
    claude = _FakeClaude(adv_s)
    agy = _FakeAgy(adv_h)

    guidance = await consult_supervisors_parallel(
        question="Why does refresh fail?",
        workspace=tmp_path,
        consolidator_mode="on_conflict",
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert guidance is not None
    assert guidance.consolidator == "deterministic_consensus"
    assert len(agy.calls) == 1  # No extra arbiter round-trip on consensus
    assert agy.calls[0]["mode"] is None
    assert agy.calls[0].get("allow_changes") is False
    assert claude.structured_calls[0]["tools"] == ["Read", "Grep", "Glob"]
    md = format_guidance_for_gemma(guidance, max_tokens=2000)
    assert "SUPERVISOR GUIDANCE" in md


async def test_parallel_supervisors_conflict_triggers_blind_ab_arbiter_and_flags_mutation(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")
    adv_s = SupervisorAdvice(
        root_cause="Database pool exhaustion in a.py",
        recommended_steps=["Increase pool size"],
        target_files=["a.py"],
    )
    adv_h = SupervisorAdvice(
        root_cause="Frontend retry loop in b.py",
        recommended_steps=["Add exponential backoff"],
        target_files=["b.py"],
    )
    merged = ConflictMergeOutput(
        diagnosis=(
            "Both frontend retry storm and small DB pool contribute; fix backoff in b.py first."
        ),
        steps=["Add backoff in b.py", "Tune pool in a.py"],
        target_files=["b.py", "a.py"],
        disagreements=["Root location: a.py vs b.py"],
        chosen_approach="Prioritized b.py backoff",
    )
    claude = _FakeClaude(adv_s)
    agy = _FakeAgy(adv_h, conflict_merge=merged, mutate_ws=True)

    guidance = await consult_supervisors_parallel(
        question="Why are requests timing out?",
        workspace=tmp_path,
        consolidator_mode="on_conflict",
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
        rng=random.Random(42),
    )
    assert guidance is not None
    assert guidance.consolidator == "agy/gemini-4-neon-medium"
    assert len(agy.calls) == 2
    assert agy.calls[1]["cwd"] is None
    assert "advisor_a" in json.loads(agy.calls[1]["user"])
    assert "unexpected.txt" in guidance.workspace_mutated_by_neon


async def test_partial_supervisor_failure_uses_surviving_advisor(tmp_path):
    adv_s = SupervisorAdvice(
        root_cause="Missing await on async call",
        recommended_steps=["Add await"],
        target_files=["srv.py"],
    )
    claude = _FakeClaude(adv_s)
    agy = _FakeAgy(HarnessError("429 Individual quota reached"))

    guidance = await consult_supervisors_parallel(
        question="Why coroutine never ran?",
        workspace=tmp_path,
        claude_adapter=claude,  # type: ignore[arg-type]
        agy_adapter=agy,  # type: ignore[arg-type]
    )
    assert guidance is not None
    assert guidance.consolidator == "single_supervisor"
    assert any("429" in n for n in guidance.notices)


async def test_scratch_handoff_respects_ask_approval_and_applies_diff(tmp_path):
    (tmp_path / "main.py").write_text("print('broken')\n", encoding="utf-8")
    claude = _FakeClaude(RuntimeError("unused"), workspace_summary="Fixed main.py")

    async def deny(_title: str, _diff: str) -> bool:
        return False

    res_no = await run_scratch_handoff(
        prompt_text="Fix main.py",
        workspace=tmp_path,
        permission_mode="ask",
        approval_cb=deny,
        claude_adapter=claude,  # type: ignore[arg-type]
    )
    assert res_no.applied is False
    assert "broken" in (tmp_path / "main.py").read_text(encoding="utf-8")
    assert "not applied" in res_no.summary.lower()

    async def approve(_title: str, diff: str) -> bool:
        assert "fixed by sonnet" in diff
        return True

    res_yes = await run_scratch_handoff(
        prompt_text="Fix main.py",
        workspace=tmp_path,
        permission_mode="ask",
        approval_cb=approve,
        claude_adapter=claude,  # type: ignore[arg-type]
    )
    assert res_yes.applied is True
    assert "fixed by sonnet" in (tmp_path / "main.py").read_text(encoding="utf-8")


async def test_handoff_starts_from_dirty_workspace_and_excludes_credentials(tmp_path):
    (tmp_path / "main.py").write_text("user's unsaved main\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("user's unsaved notes\n", encoding="utf-8")
    (tmp_path / "new.md").write_text("untracked user file\n", encoding="utf-8")
    (tmp_path / ".env").write_text("API_KEY=must-not-be-copied\n", encoding="utf-8")
    (tmp_path / "secrets.json").write_text('{"token":"must-not-be-copied"}\n', encoding="utf-8")
    (tmp_path / ".aws").mkdir()
    (tmp_path / ".aws" / "credentials").write_text("secret\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("API_KEY=\n", encoding="utf-8")

    class _InspectingClaude(_FakeClaude):
        saw_secret = False
        saw_safe_example = False

        async def run_workspace_task(self, **kwargs):
            app_dir: Path = kwargs["app_dir"]
            self.saw_secret = any(
                (app_dir / name).exists() for name in (".env", "secrets.json", ".aws")
            )
            self.saw_safe_example = (app_dir / ".env.example").is_file()
            return await super().run_workspace_task(**kwargs)

    claude = _InspectingClaude(RuntimeError("unused"))
    res = await run_scratch_handoff(
        prompt_text="Fix main.py",
        workspace=tmp_path,
        permission_mode="auto-edit",
        claude_adapter=claude,  # type: ignore[arg-type]
    )

    assert res.applied is True
    assert claude.saw_secret is False
    assert claude.saw_safe_example is True
    assert res.created_files == []
    assert res.modified_files == ["main.py"]
    assert res.deleted_files == []
    assert "user's unsaved notes" == (tmp_path / "notes.md").read_text(encoding="utf-8").strip()
    assert "untracked user file" == (tmp_path / "new.md").read_text(encoding="utf-8").strip()
    assert (tmp_path / ".env").is_file()


async def test_handoff_does_not_apply_if_workspace_changes_mid_run_or_approval(tmp_path):
    (tmp_path / "main.py").write_text("original\n", encoding="utf-8")

    class _DisjointMutatingClaude(_FakeClaude):
        async def run_workspace_task(self, **kwargs):
            result = await super().run_workspace_task(**kwargs)
            (workspace / "user-edit.txt").write_text("unrelated user edit\n", encoding="utf-8")
            return result

    class _ConflictingMutatingClaude(_FakeClaude):
        async def run_workspace_task(self, **kwargs):
            result = await super().run_workspace_task(**kwargs)
            (workspace / "main.py").write_text("user edited main\n", encoding="utf-8")
            return result

    workspace = tmp_path
    # Disjoint user edits to another file do not discard the hand-off's changes.
    disjoint = await run_scratch_handoff(
        prompt_text="Fix main.py",
        workspace=workspace,
        permission_mode="auto-edit",
        claude_adapter=_DisjointMutatingClaude(RuntimeError("unused")),  # type: ignore[arg-type]
    )
    assert disjoint.applied is True
    assert (workspace / "user-edit.txt").read_text(encoding="utf-8") == "unrelated user edit\n"

    # Same-file edit mid-run conflicts and is refused.
    (workspace / "main.py").write_text("original\n", encoding="utf-8")
    mid_run = await run_scratch_handoff(
        prompt_text="Fix main.py",
        workspace=workspace,
        permission_mode="auto-edit",
        claude_adapter=_ConflictingMutatingClaude(RuntimeError("unused")),  # type: ignore[arg-type]
    )
    assert mid_run.applied is False
    assert "changed during the hand-off" in mid_run.summary
    assert (workspace / "main.py").read_text(encoding="utf-8") == "user edited main\n"

    # TOCTOU edit to target file while approval card is open is refused inside apply().
    (workspace / "main.py").write_text("original\n", encoding="utf-8")

    async def approve_after_external_edit(_title: str, _diff: str) -> bool:
        (workspace / "main.py").write_text("changed while approving\n", encoding="utf-8")
        return True

    while_approving = await run_scratch_handoff(
        prompt_text="Fix main.py",
        workspace=workspace,
        permission_mode="ask",
        approval_cb=approve_after_external_edit,
        claude_adapter=_FakeClaude(RuntimeError("unused")),  # type: ignore[arg-type]
    )
    assert while_approving.applied is False
    assert "while awaiting approval" in " ".join(while_approving.notices)
    assert "not applied" in while_approving.summary.lower()
    assert (workspace / "main.py").read_text(encoding="utf-8") == "changed while approving\n"


def test_apply_workspace_changes_rejects_symlink_escape(tmp_path):
    workspace = tmp_path / "workspace"
    scratch = tmp_path / "scratch"
    outside = tmp_path / "outside"
    workspace.mkdir()
    scratch.mkdir()
    outside.mkdir()
    (workspace / "escape").symlink_to(outside, target_is_directory=True)
    (scratch / "escape").mkdir()
    (scratch / "escape" / "owned.txt").write_text("bad\n", encoding="utf-8")

    with pytest.raises(ValueError, match="symlink"):
        apply_workspace_changes(
            scratch,
            workspace,
            created=["escape/owned.txt"],
            modified=[],
            deleted=[],
        )
    assert not (outside / "owned.txt").exists()


async def test_harness_chat_runs_in_stable_scratch_and_applies_only_after_approval(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (workspace / ".env").write_text("API_KEY=private\n", encoding="utf-8")
    (workspace / ".git").write_text("gitdir: ../private-git\n", encoding="utf-8")
    config = tmp_path / "harness.yaml"
    config.write_text(
        "roles:\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    router = ModelRouter(config)

    class _ChatClaude:
        def __init__(self) -> None:
            self.cwd_history: list[Path] = []
            self.project = workspace
            self.mutate_project = False

        async def run_chat_turn(self, **kwargs):
            cwd = Path(kwargs["cwd"])
            self.cwd_history.append(cwd)
            assert not (cwd / ".env").exists()
            assert not (cwd / ".git").exists()
            (cwd / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
            if self.mutate_project == "disjoint":
                (self.project / "user-edit.txt").write_text("concurrent edit\n", encoding="utf-8")
            elif self.mutate_project == "conflict":
                (self.project / "app.py").write_text("VALUE = 99\n", encoding="utf-8")
            return (
                "Updated VALUE.",
                "provider-session-1",
                HarnessInvocationResult(
                    text="Updated VALUE.",
                    used_model=kwargs["model"],
                    harness="claude_code",
                    auth_mode="subscription",
                ),
            )

    claude = _ChatClaude()
    driver = HarnessChatDriver(
        driver_name="sonnet", router=router, claude_adapter=claude  # type: ignore[arg-type]
    )
    session_workspace = tmp_path / "sessions" / "session-1" / "harness-workspaces" / "sonnet"
    approved_diffs: list[str] = []

    async def deny(_title: str, diff: str) -> bool:
        approved_diffs.append(diff)
        return False

    denied = await driver.run_turn(
        user_text="Change VALUE",
        workspace=workspace,
        permission_mode="ask",
        session_workspace=session_workspace,
        diff_approval_cb=deny,
    )
    assert denied.harness_session_id == "provider-session-1"
    assert "declined" in denied.text
    assert "VALUE = 1" in (workspace / "app.py").read_text(encoding="utf-8")
    assert "VALUE = 2" in approved_diffs[0]
    assert not (session_workspace / "app.py").exists()

    async def approve(_title: str, _diff: str) -> bool:
        return True

    kept = await driver.run_turn(
        user_text="Change VALUE",
        workspace=workspace,
        permission_mode="ask",
        harness_session_id=denied.harness_session_id,
        session_workspace=session_workspace,
        diff_approval_cb=approve,
    )
    assert claude.cwd_history[0] == claude.cwd_history[1]
    assert "VALUE = 2" in (workspace / "app.py").read_text(encoding="utf-8")
    assert kept.harness_session_id == "provider-session-1"

    (workspace / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    read_only = await driver.run_turn(
        user_text="Change VALUE",
        workspace=workspace,
        permission_mode="read-only",
        session_workspace=session_workspace,
    )
    assert "read-only mode discarded" in read_only.text
    assert "VALUE = 1" in (workspace / "app.py").read_text(encoding="utf-8")

    # Disjoint user edit to another file applies cleanly and keeps user-edit.txt.
    claude.mutate_project = "disjoint"  # type: ignore[assignment]
    disjoint = await driver.run_turn(
        user_text="Change VALUE",
        workspace=workspace,
        permission_mode="auto-edit",
        session_workspace=session_workspace,
    )
    assert "VALUE = 2" in (workspace / "app.py").read_text(encoding="utf-8")
    assert "concurrent edit" in (workspace / "user-edit.txt").read_text(encoding="utf-8")
    assert "not applied" not in disjoint.text

    # Same-file concurrent edit conflicts and leaves the user's version untouched.
    (workspace / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    claude.mutate_project = "conflict"  # type: ignore[assignment]
    raced = await driver.run_turn(
        user_text="Change VALUE",
        workspace=workspace,
        permission_mode="auto-edit",
        session_workspace=session_workspace,
    )
    assert "project changed while the harness was working" in raced.text
    assert "VALUE = 99" in (workspace / "app.py").read_text(encoding="utf-8")

    # Shallow custom session_workspace path also works cleanly (no parents[2] assumption)
    (workspace / "user-edit.txt").unlink()
    (workspace / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    claude.mutate_project = False
    shallow_ws = Path("/private/tmp") / f"atlas-shallow-{tmp_path.name}"
    if not shallow_ws.parent.exists():
        shallow_ws = tmp_path.resolve().parent / f"atlas-shallow-{tmp_path.name}"
    try:
        res_shallow = await driver.run_turn(
            user_text="Change VALUE",
            workspace=workspace,
            permission_mode="auto-edit",
            session_workspace=shallow_ws,
        )
        assert res_shallow.harness_session_id == "provider-session-1"
        assert "VALUE = 2" in (workspace / "app.py").read_text(encoding="utf-8")
    finally:
        import shutil

        shutil.rmtree(shallow_ws, ignore_errors=True)


async def test_copy_prompts_note_omitted_env_dirs_and_salvage_reports_conflicts(tmp_path) -> None:
    from atlas.schemas import WorkspaceBuildResult
    from atlas.tui.supervisors import _REVIEWER_SYSTEM_FULL

    assert ".venv" in _REVIEWER_SYSTEM_FULL and "node_modules" in _REVIEWER_SYSTEM_FULL

    workspace = tmp_path / "proj"
    workspace.mkdir()
    (workspace / "app.py").write_text("v0\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg)

    seen_prompts: list[str] = []

    class _FailingConflictingClaude:
        async def run_chat_turn(self, **kwargs):
            seen_prompts.append(kwargs["prompt_text"])
            cwd = Path(kwargs["cwd"])
            (cwd / "app.py").write_text("agent\n", encoding="utf-8")
            (workspace / "app.py").write_text("user\n", encoding="utf-8")
            raise RuntimeError("boom")

        async def run_workspace_task(self, **kwargs):
            seen_prompts.append(kwargs["prompt_text"])
            return (
                WorkspaceBuildResult(
                    app_dir=str(kwargs["app_dir"]),
                    summary="ok",
                    harness="claude_code",
                    model="sonnet",
                ),
                HarnessInvocationResult(text="ok", used_model="sonnet", harness="claude_code"),
            )

    adapter = _FailingConflictingClaude()
    driver = HarnessChatDriver(
        driver_name="sonnet", router=router, claude_adapter=adapter  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError) as exc_info:
        await driver.run_turn(
            user_text="fix app",
            workspace=workspace,
            permission_mode="auto-edit",
            session_workspace=tmp_path / "s" / "harness-workspaces" / "sonnet",
        )
    assert ".venv" in seen_prompts[0] and "node_modules" in seen_prompts[0]
    assert "conflict" in str(exc_info.value).lower() and "app.py" in str(exc_info.value)
    assert (workspace / "app.py").read_text(encoding="utf-8") == "user\n"

    await run_scratch_handoff(
        prompt_text="fix app",
        workspace=workspace,
        handoff_order=["sonnet"],
        permission_mode="auto-edit",
        claude_adapter=adapter,  # type: ignore[arg-type]
        agy_adapter=adapter,  # type: ignore[arg-type]
    )
    assert ".venv" in seen_prompts[1] and "node_modules" in seen_prompts[1]
