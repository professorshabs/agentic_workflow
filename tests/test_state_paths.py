"""TDD tests for `~/.atlas` state home (`src/atlas/state_paths.py`, Roadmap L47).

Verifies that runtime Atlas state (`usage/ledger.jsonl`, artifacts, plan approvals,
`/learn` lessons, default `/export`, and `/copy` backup) lives under `ATLAS_HOME`
(`~/.atlas` by default) instead of cluttering user repositories, while keeping
read-only fallbacks for legacy in-repo files and full symlink hardening.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console


def test_project_state_dir_deterministic_collision_free_and_0700(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.state_paths import (
        atlas_home,
        default_ledger_path,
        project_artifacts_dir,
        project_exports_dir,
        project_lessons_path,
        project_state_dir,
        project_state_key,
    )

    home = tmp_path / "custom-atlas-home"
    monkeypatch.setenv("ATLAS_HOME", str(home))
    monkeypatch.delenv("ATLAS_LEDGER_FILE", raising=False)

    assert atlas_home() == home
    assert default_ledger_path() == home / "usage" / "ledger.jsonl"

    ws_a = tmp_path / "work" / "api"
    ws_b = tmp_path / "personal" / "api"
    ws_a.mkdir(parents=True)
    ws_b.mkdir(parents=True)

    key_a = project_state_key(ws_a)
    key_b = project_state_key(ws_b)
    assert key_a.startswith("api-")
    assert key_b.startswith("api-")
    assert key_a != key_b

    # Does not create directory on disk when create=False.
    dir_a = project_state_dir(ws_a, create=False)
    assert dir_a == home / "projects" / key_a
    assert not dir_a.exists()

    # Creates 0o700 dir and project.json when create=True.
    created = project_state_dir(ws_a, create=True)
    assert created == dir_a and created.is_dir()
    assert (stat.S_IMODE(created.stat().st_mode) & 0o777) == 0o700
    marker = json.loads((created / "project.json").read_text(encoding="utf-8"))
    assert marker["cwd"] == str(ws_a.resolve())

    # Sub-paths anchor cleanly under project_state_dir.
    assert project_artifacts_dir(ws_a) == dir_a / "artifacts"
    assert project_lessons_path(ws_a) == dir_a / "lessons.json"
    assert project_exports_dir(ws_a) == dir_a / "exports"

    # Explicit ATLAS_LEDGER_FILE overrides default ledger path.
    custom_ledger = tmp_path / "custom-ledger.jsonl"
    monkeypatch.setenv("ATLAS_LEDGER_FILE", str(custom_ledger))
    assert default_ledger_path() == custom_ledger


def test_project_state_dir_refuses_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.state_paths import project_state_dir, project_state_key

    home = tmp_path / "atlas-home"
    monkeypatch.setenv("ATLAS_HOME", str(home))
    ws = tmp_path / "repo"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    # Symlink at <atlas_home>/projects/<key> must be rejected.
    (home / "projects").mkdir(parents=True)
    (home / "projects" / project_state_key(ws)).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|outside"):
        project_state_dir(ws, create=True)

    # Symlink at <atlas_home>/projects itself must also be rejected.
    home2 = tmp_path / "atlas-home-2"
    home2.mkdir()
    (home2 / "projects").symlink_to(outside, target_is_directory=True)
    monkeypatch.setenv("ATLAS_HOME", str(home2))
    with pytest.raises(ValueError, match="symlink|outside"):
        project_state_dir(ws, create=True)


def test_artifacts_and_lessons_write_under_atlas_home_with_legacy_read_fallback(
    tmp_path: Path,
) -> None:
    from atlas.artifacts import ArtifactStore, workspace_artifacts_dir
    from atlas.lessons import LessonSection, LessonStore
    from atlas.state_paths import project_lessons_path, project_state_dir

    ws = tmp_path / "clean-repo"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (ws / "src" / "b.py").write_text("b = 2\n", encoding="utf-8")

    # 1) Writing lessons & artifacts creates ZERO `.atlas/` files in the working folder.
    lstore = LessonStore()
    lstore.upsert(ws, "src/a.py", LessonSection(title="Rule A", explanation="Keep A pure."))
    assert not (ws / ".atlas").exists()
    assert project_lessons_path(ws).is_file()
    assert lstore.load_fresh(ws, "src/a.py") is not None

    art_dir = workspace_artifacts_dir(ws)
    assert art_dir.is_relative_to(project_state_dir(ws))
    astore = ArtifactStore(
        art_dir,
        root=project_state_dir(ws),
        fallback_dir=ws / ".atlas" / "artifacts",
    )
    meta = astore.write_artifact("plan.md", "# Plan\n", summary="Plan")
    rec = astore.record_approval("plan.md", file="PLAN.md")
    assert rec["sha256"] == meta.sha256
    assert not (ws / ".atlas").exists()

    # 2) Legacy in-repo lessons & artifacts remain readable as fallback, with new state winning.
    digest_a = hashlib.sha256((ws / "src" / "a.py").read_bytes()).hexdigest()
    digest_b = hashlib.sha256((ws / "src" / "b.py").read_bytes()).hexdigest()
    legacy_lessons = ws / ".atlas" / "lessons.json"
    legacy_lessons.parent.mkdir(parents=True)
    legacy_lessons.write_text(
        json.dumps(
            {
                "version": 1,
                "files": {
                    "src/a.py": {
                        "content_hash": digest_a,
                        "overview": "",
                        "sections": [{"title": "Legacy A", "explanation": "Old"}],
                    },
                    "src/b.py": {
                        "content_hash": digest_b,
                        "overview": "",
                        "sections": [{"title": "Legacy B", "explanation": "From repo"}],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    all_fresh = lstore.all_fresh(ws)
    assert [s.title for s in all_fresh["src/a.py"].sections] == ["Rule A"]  # new wins
    assert [s.title for s in all_fresh["src/b.py"].sections] == ["Legacy B"]  # legacy readable

    # Legacy artifact fallback: readable when absent from state home, shadowed when present.
    legacy_art_dir = ws / ".atlas" / "artifacts"
    legacy_art_store = ArtifactStore(legacy_art_dir, root=ws)
    legacy_art_store.write_artifact("old.md", "# Legacy\n", summary="Old artifact")
    legacy_art_store.write_artifact("plan.md", "# Stale Legacy Plan\n", summary="Stale")
    assert {m.name for m in astore.list_artifacts()} == {"plan.md", "old.md"}
    _, old_text = astore.read_artifact("old.md")
    assert old_text == "# Legacy\n"
    _, cur_plan = astore.read_artifact("plan.md")
    assert cur_plan == "# Plan\n"


def test_copy_text_writes_backup_under_atlas_home_not_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.state_paths import project_state_dir
    from atlas.tui import clipboard as clip_mod

    monkeypatch.delenv("ATLAS_COPY_FILE", raising=False)
    monkeypatch.setenv("ATLAS_NO_OSC52", "1")
    monkeypatch.setattr(clip_mod, "_native_clipboard_cmd", lambda: None)

    ws = tmp_path / "repo"
    ws.mkdir()
    res = clip_mod.copy_text("secret snippet", workspace=ws)
    assert not (ws / ".atlas").exists()
    assert res.backup_path == project_state_dir(ws) / "last-copy.txt"
    assert res.backup_path.read_text(encoding="utf-8") == "secret snippet"
    assert (os.stat(res.backup_path).st_mode & 0o777) == 0o600


def test_ledger_default_path_workspace_tag_and_tokens_project_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from atlas import cli as cli_mod
    from atlas.schemas import TokenUsageSummary
    from atlas.state_paths import default_ledger_path
    from atlas.telemetry import append_ledger, filter_ledger_by_workspace, ledger_entry, read_ledger

    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    summary_a = TokenUsageSummary(
        total_calls=1,
        prompt_tokens=10,
        completion_tokens=5,
        cached_tokens=0,
        reasoning_tokens=0,
        total_tokens=15,
    )
    summary_b = TokenUsageSummary(
        total_calls=2,
        prompt_tokens=20,
        completion_tokens=10,
        cached_tokens=0,
        reasoning_tokens=0,
        total_tokens=30,
    )
    append_ledger(
        default_ledger_path(),
        ledger_entry(
            run_id="r-a",
            mode="chat",
            spec_path="-",
            status="completed",
            summary=summary_a,
            workspace=str(proj_a.resolve()),
        ),
    )
    append_ledger(
        default_ledger_path(),
        ledger_entry(
            run_id="r-b",
            mode="chat",
            spec_path="-",
            status="completed",
            summary=summary_b,
            workspace=str(proj_b.resolve()),
        ),
    )

    entries = read_ledger(default_ledger_path())
    assert len(entries) == 2
    only_a = filter_ledger_by_workspace(entries, proj_a)
    assert [e["run_id"] for e in only_a] == ["r-a"]

    # CLI: `atlas tokens --all --project <proj_a> --json` reads default_ledger_path and filters.
    monkeypatch.setattr(
        "sys.argv", ["atlas", "tokens", "--all", "--project", str(proj_a), "--json"]
    )
    cli_mod.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["runs"] == 1
    assert payload["total_tokens"] == 15


async def test_session_runtime_writes_leave_workspace_completely_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.router import ModelRouter
    from atlas.state_paths import default_ledger_path, project_exports_dir, project_state_dir
    from atlas.telemetry import read_ledger
    from atlas.tui import app as app_mod
    from atlas.tui import clipboard as clip_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore
    from atlas.tui.ui_port import ScriptedUI

    monkeypatch.delenv("ATLAS_COPY_FILE", raising=False)
    monkeypatch.setenv("ATLAS_NO_OSC52", "1")
    monkeypatch.setattr(clip_mod, "_native_clipboard_cmd", lambda: None)

    ws = tmp_path / "user-project"
    ws.mkdir()
    (ws / "app.py").write_text("print('hi')\n", encoding="utf-8")

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    buf = io.StringIO()
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(file=buf, no_color=True, width=200)),
        ui=ScriptedUI(confirms=[True]),
    )
    sess.history.extend(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    )
    sess.session_calls.append(
        {
            "role": "chat",
            "requested_model": "gemma",
            "used_model": "local/gemma",
            "harness": "local_openai",
            "prompt_tokens": 5,
            "completion_tokens": 5,
            "total_tokens": 10,
            "cost_usd": 0.0,
        }
    )

    # Flush ledger, /learn, /copy, default /export, and write an artifact.
    sess._flush_chat_ledger()
    await sess.ergonomics.learn(["@app.py", "Keep entrypoint tiny"], "@app.py Keep entrypoint tiny")
    await sess.ergonomics.copy([], "")
    await sess.ergonomics.export([], "")
    sess.ergonomics.artifacts.write_artifact("design.md", "# D\n", summary="D")

    # User's working folder must contain ONLY `app.py` — zero `.atlas/` and zero `usage/`.
    assert sorted(p.name for p in ws.iterdir()) == ["app.py"]

    # All runtime state landed under ATLAS_HOME.
    assert (project_exports_dir(ws) / f"{meta.session_id[:12]}.md").is_file()
    assert (project_state_dir(ws) / "last-copy.txt").is_file()
    assert (project_state_dir(ws) / "lessons.json").is_file()
    assert (project_state_dir(ws) / "artifacts" / "design.md").is_file()
    entries = read_ledger(default_ledger_path())
    assert len(entries) == 1
    assert entries[0]["workspace"] == str(ws.resolve())


def test_tokens_all_falls_back_to_legacy_repo_ledger_when_home_ledger_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from atlas import cli as cli_mod
    from atlas.schemas import TokenUsageSummary
    from atlas.telemetry import append_ledger, ledger_entry

    legacy_repo = tmp_path / "legacy-repo"
    legacy_repo.mkdir()
    monkeypatch.chdir(legacy_repo)
    summary = TokenUsageSummary(
        total_calls=1,
        prompt_tokens=12,
        completion_tokens=8,
        cached_tokens=0,
        reasoning_tokens=0,
        total_tokens=20,
    )
    append_ledger(
        legacy_repo / "usage" / "ledger.jsonl",
        ledger_entry(
            run_id="legacy-1",
            mode="chat",
            spec_path="-",
            status="completed",
            summary=summary,
        ),
    )

    monkeypatch.setattr("sys.argv", ["atlas", "tokens", "--all", "--json"])
    cli_mod.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["runs"] == 1
    assert payload["total_tokens"] == 20


async def test_worktree_session_anchors_state_to_real_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from atlas.router import ModelRouter
    from atlas.state_paths import (
        default_ledger_path,
        project_copy_backup_path,
        project_exports_dir,
        project_lessons_path,
        project_state_dir,
    )
    from atlas.telemetry import read_ledger
    from atlas.tui import app as app_mod
    from atlas.tui import clipboard as clip_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore
    from atlas.tui.ui_port import ScriptedUI

    monkeypatch.delenv("ATLAS_COPY_FILE", raising=False)
    monkeypatch.setenv("ATLAS_NO_OSC52", "1")
    monkeypatch.setattr(clip_mod, "_native_clipboard_cmd", lambda: None)

    repo = tmp_path / "git-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=repo,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(
            BrandIdentity(), Console(file=io.StringIO(), no_color=True, width=200)
        ),
        use_worktree=True,
        ui=ScriptedUI(confirms=[True]),
    )
    assert sess.worktree_dir is not None and sess.workspace == sess.worktree_dir
    sess.history.extend(
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    )
    sess.session_calls.append(
        {
            "role": "chat",
            "requested_model": "gemma",
            "used_model": "local/gemma",
            "harness": "local_openai",
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "cost_usd": 0.0,
        }
    )

    sess._flush_chat_ledger()
    await sess.ergonomics.learn(["@app.py", "Keep x=1"], "@app.py Keep x=1")
    await sess.ergonomics.copy([], "")
    await sess.ergonomics.export([], "")
    sess.ergonomics.artifacts.write_artifact("plan.md", "# P\n", summary="P")

    # Everything anchored to `repo` (`real_workspace`), never the temporary worktree directory.
    assert not (repo / ".atlas").exists()
    assert not (sess.worktree_dir / ".atlas").exists()
    assert not project_state_dir(sess.worktree_dir, create=False).exists()
    assert project_lessons_path(repo).is_file()
    assert project_copy_backup_path(repo).is_file()
    assert (project_exports_dir(repo) / f"{meta.session_id[:12]}.md").is_file()
    assert (project_state_dir(repo) / "artifacts" / "plan.md").is_file()
    assert read_ledger(default_ledger_path())[0]["workspace"] == str(repo.resolve())
    sess.disable_worktree(remove=True)


def test_first_write_via_artifact_store_enforces_0700_marker_and_rejects_projects_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.artifacts import ArtifactStore, workspace_artifacts_dir
    from atlas.state_paths import project_state_dir

    # 1) Fresh workspace where write_artifact is the very first state write.
    home = tmp_path / "fresh-home"
    monkeypatch.setenv("ATLAS_HOME", str(home))
    ws = tmp_path / "repo"
    ws.mkdir()
    store = ArtifactStore(
        workspace_artifacts_dir(ws),
        root=project_state_dir(ws),
        ensure_root=lambda: project_state_dir(ws, create=True),
    )
    store.write_artifact("plan.md", "# Plan\n", summary="P")
    assert (stat.S_IMODE((home / "projects").stat().st_mode) & 0o777) == 0o700
    assert (stat.S_IMODE(project_state_dir(ws).stat().st_mode) & 0o777) == 0o700
    assert (project_state_dir(ws) / "project.json").is_file()

    # 2) Symlinked <atlas_home>/projects must be rejected even before any other write occurred.
    home2 = tmp_path / "evil-home"
    home2.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (home2 / "projects").symlink_to(outside, target_is_directory=True)
    monkeypatch.setenv("ATLAS_HOME", str(home2))
    store2 = ArtifactStore(
        workspace_artifacts_dir(ws),
        root=project_state_dir(ws),
        ensure_root=lambda: project_state_dir(ws, create=True),
    )
    with pytest.raises(ValueError, match="symlink|outside"):
        store2.write_artifact("plan.md", "# Evil\n", summary="E")
    assert not any(outside.rglob("*.md"))


def test_artifact_store_allows_symlinked_os_ancestor_above_root_and_hardens_fallback(
    tmp_path: Path,
) -> None:
    from atlas.artifacts import ArtifactStore

    # Symlink above root (models macOS /var -> /private/var) with unresolved dir vs resolved root.
    real_base = tmp_path / "real_base"
    real_base.mkdir()
    alias_base = tmp_path / "alias_base"
    alias_base.symlink_to(real_base, target_is_directory=True)
    store = ArtifactStore(
        alias_base / "proj" / "artifacts",
        root=(real_base / "proj").resolve(),
    )
    meta = store.write_artifact("plan.md", "# Ok\n", summary="Ok")
    assert meta.name == "plan.md"

    # Malicious fallback index with traversal + symlinked file must be ignored; valid fallback
    # artifact gets materialized into primary directory on record_approval().
    ws = tmp_path / "ws"
    fb = ws / ".atlas" / "artifacts"
    fb.mkdir(parents=True)
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET", encoding="utf-8")
    (fb / "linked.md").symlink_to(secret)
    (fb / "legacy.md").write_text("# Legacy\n", encoding="utf-8")
    (fb / "index.json").write_text(
        json.dumps(
            {
                "version": 1,
                "artifacts": [
                    {"name": "../../../secret.txt", "summary": "bad", "sha256": "0"},
                    {"name": "linked.md", "summary": "sym", "sha256": "0"},
                    {"name": "legacy.md", "summary": "leg", "sha256": "0"},
                ],
            }
        ),
        encoding="utf-8",
    )
    primary_root = tmp_path / "state"
    fb_store = ArtifactStore(
        primary_root / "artifacts",
        root=primary_root,
        fallback_dir=fb,
        fallback_root=ws,
    )
    assert [m.name for m in fb_store.list_artifacts()] == ["legacy.md"]
    rec = fb_store.record_approval("legacy.md", file="PLAN.md")
    assert (primary_root / "artifacts" / "legacy.md").is_file()
    assert rec["copy"] == "artifacts/legacy.md"


def test_append_ledger_rejects_symlinks_and_enforces_private_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.state_paths import default_ledger_path
    from atlas.telemetry import append_ledger

    home = tmp_path / "ledger-home"
    monkeypatch.setenv("ATLAS_HOME", str(home))
    monkeypatch.delenv("ATLAS_LEDGER_FILE", raising=False)
    ledger = default_ledger_path()
    append_ledger(ledger, {"run_id": "r1"})
    assert (stat.S_IMODE(ledger.parent.stat().st_mode) & 0o777) == 0o700
    assert (stat.S_IMODE(ledger.stat().st_mode) & 0o777) == 0o600

    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n", encoding="utf-8")
    bad_file = tmp_path / "link.jsonl"
    bad_file.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        append_ledger(bad_file, {"run_id": "r2"})
    assert victim.read_text(encoding="utf-8") == "keep\n"

    bad_dir = tmp_path / "link-dir"
    bad_dir.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        append_ledger(bad_dir / "ledger.jsonl", {"run_id": "r3"})


def test_tokens_all_legacy_fallback_respects_env_project_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from atlas import cli as cli_mod
    from atlas.schemas import TokenUsageSummary
    from atlas.telemetry import append_ledger, ledger_entry

    legacy_repo = tmp_path / "legacy-proj"
    legacy_repo.mkdir()
    summary = TokenUsageSummary(
        total_calls=1,
        prompt_tokens=7,
        completion_tokens=3,
        cached_tokens=0,
        reasoning_tokens=0,
        total_tokens=10,
    )
    append_ledger(
        legacy_repo / "usage" / "ledger.jsonl",
        ledger_entry(
            run_id="leg-p", mode="chat", spec_path="-", status="completed", summary=summary
        ),
    )

    # 1) `--project <legacy_repo>` finds untagged legacy entries from `<legacy_repo>/usage/`.
    monkeypatch.setattr(
        "sys.argv", ["atlas", "tokens", "--all", "--project", str(legacy_repo), "--json"]
    )
    cli_mod.main()
    assert json.loads(capsys.readouterr().out)["runs"] == 1

    # 2) Explicit ATLAS_LEDGER_FILE (even if empty) suppresses legacy fallback.
    monkeypatch.chdir(legacy_repo)
    monkeypatch.setenv("ATLAS_LEDGER_FILE", str(tmp_path / "empty-override.jsonl"))
    monkeypatch.setattr("sys.argv", ["atlas", "tokens", "--all", "--json"])
    cli_mod.main()
    assert json.loads(capsys.readouterr().out)["runs"] == 0


def test_lookup_repo_map_uses_state_workspace_for_worktree_lessons(tmp_path: Path) -> None:
    from atlas.lessons import LessonSection, LessonStore
    from atlas.repo_map import lookup_repo_map

    real = tmp_path / "real"
    copy = tmp_path / "wt-copy"
    for d in (real, copy):
        d.mkdir()
        (d / "auth.py").write_text("def login():\n    return True\n", encoding="utf-8")

    LessonStore().upsert(
        real, "auth.py", LessonSection(title="Token TTL", explanation="Expires in 1h.")
    )
    out = lookup_repo_map(copy, "auth", state_workspace=real)
    assert "Token TTL" in out


async def test_plan_artifact_only_fallback_inlines_plan_text_for_review_and_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.router import ModelRouter
    from atlas.tui import app as app_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.plan_review import (
        PlanFinding,
        PlanReviewAdvice,
        PlanReviewerReport,
        PlanReviewResult,
        PlanVerification,
        VerificationRun,
        merge_plan_reviews,
    )
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore
    from atlas.tui.ui_port import ScriptedUI

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "PLAN.md").write_text("# User's untouched plan\n", encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    buf = io.StringIO()
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="openrouter/test-model", permissions="ask")
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(file=buf, no_color=True, width=200)),
        ui=ScriptedUI(picks=["b", "1", "f"], confirms=[False]),
    )
    seen_review_ctx: list[str] = []
    seen_verify_reqs: list[str] = []
    seen_build_prompts: list[str] = []

    async def fake_chat_turn(text: str, *, knowledge_query: str | None = None) -> None:
        del knowledge_query
        if text.startswith("PLAN MODE"):
            reply = (
                "## Goal\nBuild widget\n"
                "## Steps\n1. Create widget.py\n"
                "## Check\n```sh\npytest -q\n```\n"
            )
        else:
            seen_build_prompts.append(text)
            reply = "Built widget."
        sess.history.extend(
            [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        )

    async def fake_review(**kwargs: Any) -> PlanReviewResult:
        seen_review_ctx.append(str(kwargs.get("context_summary") or ""))
        return merge_plan_reviews(
            [
                PlanReviewerReport(
                    name="sonnet",
                    model="sonnet",
                    harness="claude_code",
                    advice=PlanReviewAdvice(
                        verdict="needs_revision",
                        findings=[
                            PlanFinding(severity="high", issue="Add tests", fix="Add widget test")
                        ],
                    ),
                )
            ]
        )

    async def fake_verify(**kwargs: Any) -> VerificationRun:
        seen_verify_reqs.append(str(kwargs.get("requirements") or ""))
        return VerificationRun(verification=PlanVerification(unaddressed=[]))

    async def no_models(**_kw: Any) -> list[Any]:
        return []

    monkeypatch.setattr(sess, "handle_chat_turn", fake_chat_turn)
    monkeypatch.setattr("atlas.tui.plan_workflow.review_plan_parallel", fake_review)
    monkeypatch.setattr("atlas.tui.plan_workflow.verify_plan_revision", fake_verify)
    monkeypatch.setattr("atlas.tui.app.discover_available_harness_models", no_models)

    await sess.handle_slash("plan", ["widget"], "widget")
    assert (ws / "PLAN.md").read_text(encoding="utf-8") == "# User's untouched plan\n"
    assert seen_review_ctx and "Create widget.py" in seen_review_ctx[0]
    assert seen_verify_reqs and "Create widget.py" in seen_verify_reqs[0]
    assert seen_build_prompts and "Create widget.py" in seen_build_prompts[0], buf.getvalue()
