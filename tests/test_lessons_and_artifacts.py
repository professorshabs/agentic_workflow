"""WP-4B: file-linked lessons (`/learn`) and reviewable artifacts + read-only UI endpoints."""

from __future__ import annotations

import hashlib
import http.client
import json
from pathlib import Path

import pytest

from atlas import events
from atlas.artifacts import ArtifactStore, normalize_artifact_name, run_artifacts_dir
from atlas.events import RunEventBus
from atlas.lessons import (
    LESSONS_REL,
    WORKSPACE_KEY,
    LessonSection,
    LessonStore,
    normalize_rel_path,
)
from atlas.repo_map import lookup_repo_map
from atlas.ui import WorkflowUIServer

# -- LessonStore -----------------------------------------------------------------------------


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "parser.py").write_text("def parse(text):\n    return text.split()\n",
                                          encoding="utf-8")
    return ws


def test_lesson_round_trip_and_invalidation_on_edit(tmp_path):
    ws = _ws(tmp_path)
    store = LessonStore()
    store.upsert(ws, "pkg/parser.py",
                 LessonSection(title="Split on whitespace", explanation="Tabs count too."),
                 overview="Tokenizer")
    fresh = store.load_fresh(ws, "pkg/parser.py")
    assert fresh is not None and fresh.overview == "Tokenizer"
    assert [s.title for s in fresh.sections] == ["Split on whitespace"]
    assert fresh.sections[0].created_at  # stamped on write
    saved = json.loads((ws / LESSONS_REL).read_text(encoding="utf-8"))
    digest = hashlib.sha256((ws / "pkg" / "parser.py").read_bytes()).hexdigest()
    assert saved["files"]["pkg/parser.py"]["content_hash"] == digest

    # Editing the file makes the lesson stale: it is no longer returned.
    (ws / "pkg" / "parser.py").write_text("def parse(text):\n    return [text]\n",
                                          encoding="utf-8")
    assert store.load_fresh(ws, "pkg/parser.py") is None
    assert store.render(ws, "pkg/parser.py") == ""


def test_upsert_after_edit_drops_stale_sections(tmp_path):
    ws = _ws(tmp_path)
    store = LessonStore()
    store.upsert(ws, "pkg/parser.py", LessonSection(title="old", explanation="old fact"))
    (ws / "pkg" / "parser.py").write_text("x = 1\n", encoding="utf-8")
    store.upsert(ws, "pkg/parser.py", LessonSection(title="new", explanation="new fact"))
    fresh = store.load_fresh(ws, "pkg/parser.py")
    assert fresh is not None and [s.title for s in fresh.sections] == ["new"]


def test_same_title_replaces_and_line_range_renders(tmp_path):
    ws = _ws(tmp_path)
    store = LessonStore()
    store.upsert(ws, "pkg/parser.py", LessonSection(title="t", explanation="first"))
    store.upsert(ws, "pkg/parser.py",
                 LessonSection(title="t", line_range=(1, 2), explanation="second"))
    assert store.render(ws, "pkg/parser.py") == "lesson (t L1-2): second"


def test_workspace_rules_never_go_stale(tmp_path):
    ws = _ws(tmp_path)
    store = LessonStore()
    store.upsert(ws, ".", LessonSection(title="Use uv", explanation="Run tools via uv."))
    (ws / "pkg" / "parser.py").write_text("changed\n", encoding="utf-8")
    fresh = store.load_fresh(ws, WORKSPACE_KEY)
    assert fresh is not None and fresh.sections[0].title == "Use uv"
    assert WORKSPACE_KEY in store.all_fresh(ws)


def test_paths_outside_the_workspace_are_refused(tmp_path):
    ws = _ws(tmp_path)
    (tmp_path / "secret.py").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        normalize_rel_path(ws, "../secret.py")
    with pytest.raises(ValueError):
        LessonStore().upsert(ws, "../secret.py", LessonSection(title="t", explanation="e"))
    with pytest.raises(FileNotFoundError):
        LessonStore().upsert(ws, "missing.py", LessonSection(title="t", explanation="e"))
    assert LessonStore().load_fresh(ws, "../secret.py") is None
    assert normalize_rel_path(ws, "@pkg/parser.py") == "pkg/parser.py"


def test_ua_lessons_are_ignored_at_runtime(tmp_path):
    ws = _ws(tmp_path)
    digest = hashlib.sha256((ws / "pkg" / "parser.py").read_bytes()).hexdigest()
    ua = ws / ".ua" / "code-lessons.json"
    ua.parent.mkdir()
    ua_doc = {"pkg/parser.py": {"content_hash": digest, "overview": "From UA",
                                "sections": [{"title": "ua", "explanation": "from ua"}]}}
    ua.write_text(json.dumps(ua_doc), encoding="utf-8")
    store = LessonStore()
    assert store.load_fresh(ws, "pkg/parser.py") is None
    store.upsert(ws, "pkg/parser.py", LessonSection(title="atlas", explanation="from atlas"))
    fresh = store.load_fresh(ws, "pkg/parser.py")
    assert fresh is not None
    assert [s.title for s in fresh.sections] == ["atlas"]


def test_lookup_repo_map_shows_fresh_lessons_only(tmp_path):
    ws = _ws(tmp_path)
    LessonStore().upsert(ws, "pkg/parser.py",
                         LessonSection(title="Gotcha", explanation="Empty input returns []."))
    assert "lesson (Gotcha): Empty input returns []." in lookup_repo_map(ws, "parser")
    (ws / "pkg" / "parser.py").write_text("def parse(text):\n    return None\n",
                                          encoding="utf-8")
    assert "Gotcha" not in lookup_repo_map(ws, "parser")


# -- ArtifactStore ---------------------------------------------------------------------------


def test_write_list_read_and_hash(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    text = "# Plan\n\n1. Do it\n"
    meta = store.write_artifact("plan", text, summary="Plan:  the   thing",
                                request_feedback=True)
    assert meta.name == "plan.md" and meta.summary == "Plan: the thing"
    assert meta.sha256 == hashlib.sha256(text.encode()).hexdigest()
    assert meta.request_feedback and meta.user_facing and meta.size == len(text)
    store.write_artifact("design.md", "# D\n", summary="Design")
    assert {m.name for m in store.list_artifacts()} == {"plan.md", "design.md"}
    read_meta, read_text = store.read_artifact("plan.md")
    assert read_text == text and read_meta.sha256 == meta.sha256
    assert store.get("plan") is not None and store.get("../x") is None


def test_edited_artifact_reports_new_hash(tmp_path):
    store = ArtifactStore(tmp_path)
    store.write_artifact("plan.md", "v1\n", summary="Plan")
    (tmp_path / "plan.md").write_text("v2\n", encoding="utf-8")
    meta, _ = store.read_artifact("plan.md")
    assert meta.sha256 == hashlib.sha256(b"v2\n").hexdigest()
    assert "edited since written" in meta.summary


def test_record_approval_binds_the_current_hash(tmp_path):
    store = ArtifactStore(tmp_path)
    meta = store.write_artifact("plan.md", "# P\n", summary="Plan")
    record = store.record_approval("plan.md")
    assert record["sha256"] == meta.sha256
    saved = json.loads((tmp_path / "plan.approval.json").read_text(encoding="utf-8"))
    assert saved["artifact"] == "plan.md" and saved["sha256"] == meta.sha256


@pytest.mark.parametrize(
    "name", ["../x.md", "a/b.md", "..md", ".hidden.md", "", "x" * 90, "pl an.md", "C:\\x.md"]
)
def test_unsafe_artifact_names_are_refused(tmp_path, name):
    with pytest.raises(ValueError):
        normalize_artifact_name(name)
    with pytest.raises(ValueError):
        ArtifactStore(tmp_path).write_artifact(name, "x", summary="s")


def test_symlinked_artifact_outside_the_folder_is_refused(tmp_path):
    folder = tmp_path / "artifacts"
    folder.mkdir()
    (tmp_path / "outside.md").write_text("secret", encoding="utf-8")
    (folder / "plan.md").symlink_to(tmp_path / "outside.md")
    with pytest.raises(ValueError):
        ArtifactStore(folder).read_artifact("plan.md")


def test_writing_an_artifact_publishes_an_event(tmp_path):
    bus = RunEventBus(persist=False)
    events.attach(bus)
    try:
        ArtifactStore(tmp_path).write_artifact("review.md", "# R\n", summary="Review")
    finally:
        events.detach(bus)
    created = [e for e in bus.events_after(0) if e["kind"] == "artifact_created"]
    assert created and created[0]["data"]["name"] == "review.md"


# -- UI endpoints ----------------------------------------------------------------------------


def _get(server: WorkflowUIServer, path: str) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, body


@pytest.fixture
def run_server(tmp_path):
    out = tmp_path / "runs" / "r1"
    out.mkdir(parents=True)
    (out / "report.md").write_text("# Report\n", encoding="utf-8")
    store = ArtifactStore(run_artifacts_dir(out))
    store.write_artifact("plan.md", "# Plan\nkey sk-or-v1-abcdefghijklmno123456\n",
                         summary="Plan")
    (tmp_path / "runs" / "secret.md").write_text("nope", encoding="utf-8")
    bus = RunEventBus(persist=False)
    bus.add("run", "run", "running", "", {"run_id": "r1", "out_dir": str(out)})
    bus.add("run", "run", "passed", "", {"result": "verified"})
    srv = WorkflowUIServer(bus, mode="replay")
    srv.start()
    yield srv
    srv.stop()
    bus.close()


def test_api_artifacts_lists_and_serves_redacted(run_server):
    status, body = _get(run_server, "/api/artifacts")
    assert status == 200
    names = [a["name"] for a in json.loads(body)["artifacts"]]
    assert names == ["plan.md"]
    status, body = _get(run_server, "/api/artifacts/plan.md")
    assert status == 200
    payload = json.loads(body)
    assert payload["artifact"]["name"] == "plan.md"
    assert "[redacted]" in payload["content"] and "sk-or-" not in payload["content"]


@pytest.mark.parametrize(
    "path",
    ["/api/artifacts/..%2Fsecret.md", "/api/artifacts/../../secret.md",
     "/api/artifacts/index.json", "/api/artifacts/missing.md", "/api/artifacts/%2Fetc%2Fpasswd"],
)
def test_api_artifacts_refuses_traversal_and_unknown(run_server, path):
    status, _ = _get(run_server, path)
    assert status == 404


def test_singular_artifact_endpoint_still_works(run_server):
    status, body = _get(run_server, "/api/artifact/report.md")
    assert status == 200 and body.startswith(b"# Report")
