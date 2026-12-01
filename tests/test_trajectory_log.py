"""Branching trajectory log, status machine, headless events.jsonl and session DAG (B1)."""

from __future__ import annotations

import json
import os
import stat

import pytest

from atlas.engine.trajectory import (
    ExecutionStatus,
    IllegalStateTransitionError,
    TrajectoryLog,
)
from atlas.events import RunEventBus, attach, detach, ensure_persistent_bus, publish
from atlas.tui.session import SessionStore, active_branch


def test_append_navigate_and_branch_keeps_the_old_branch(tmp_path):
    path = tmp_path / "t.jsonl"
    log = TrajectoryLog(path)
    a = log.append("user", {"content": "hi"})
    b = log.append("assistant", {"content": "hello"})
    c = log.append("user", {"content": "do X"})
    assert [e.event_id for e in log.rebuild_view()] == [a.event_id, b.event_id, c.event_id]
    assert c.parent_id == b.event_id

    view = log.navigate_to(b.event_id)
    assert [e.event_id for e in view] == [a.event_id, b.event_id]
    d = log.append("user", {"content": "do Y instead"})
    assert d.parent_id == b.event_id
    assert [e.event_id for e in log.rebuild_view()] == [a.event_id, b.event_id, d.event_id]

    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert {x["event_id"] for x in lines} == {a.event_id, b.event_id, c.event_id, d.event_id}
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    meta = json.loads(log.meta_path.read_text(encoding="utf-8"))
    assert meta["leaf_event_id"] == d.event_id

    reloaded = TrajectoryLog(path)
    assert reloaded.leaf_event_id == d.event_id
    assert len(reloaded) == 4
    with pytest.raises(KeyError):
        log.navigate_to("nope")


def test_fork_copies_only_the_chain(tmp_path):
    log = TrajectoryLog(tmp_path / "main.jsonl")
    a = log.append("user", {"content": "1"})
    b = log.append("assistant", {"content": "2"})
    log.append("user", {"content": "3"})
    child = log.fork(at_event_id=b.event_id, new_path=tmp_path / "fork.jsonl")
    assert [e.event_id for e in child.rebuild_view()] == [a.event_id, b.event_id]
    child.append("user", {"content": "fork turn"})
    assert len(log) == 3 and len(child) == 3
    assert len((tmp_path / "fork.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_status_machine_rejects_illegal_transitions(tmp_path):
    log = TrajectoryLog(tmp_path / "s.jsonl")
    assert log.status is ExecutionStatus.IDLE
    log.transition(ExecutionStatus.RUNNING)
    log.transition(ExecutionStatus.WAITING_FOR_CONFIRMATION)
    log.transition(ExecutionStatus.RUNNING)
    log.transition(ExecutionStatus.STUCK, reason="loop")
    log.transition(ExecutionStatus.RUNNING)
    log.transition(ExecutionStatus.FINISHED)
    with pytest.raises(IllegalStateTransitionError):
        log.transition(ExecutionStatus.PAUSED)
    log.transition(ExecutionStatus.FINISHED)  # same state is a no-op
    statuses = [e.payload["to"] for e in log.rebuild_view() if e.kind == "status"]
    assert statuses == ["running", "waiting_for_confirmation", "running", "stuck", "running",
                        "finished"]


def test_disabled_log_never_touches_disk(tmp_path):
    path = tmp_path / "off" / "t.jsonl"
    log = TrajectoryLog(path, enabled=False)
    log.append("user", {"content": "secret"})
    log.transition(ExecutionStatus.RUNNING)
    log.fork(new_path=tmp_path / "off" / "f.jsonl")
    assert not (tmp_path / "off").exists()
    assert len(log) == 2


def test_torn_last_line_is_skipped(tmp_path):
    path = tmp_path / "t.jsonl"
    log = TrajectoryLog(path)
    log.append("user", {"content": "ok"})
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"event_id": "half')
    assert len(TrajectoryLog(path)) == 1


def test_resume_transcript_keeps_the_newest_part(tmp_path):
    log = TrajectoryLog(None)
    for i in range(50):
        log.append("user", {"content": f"message {i} " + "x" * 50})
        log.append("tool_call", {"name": "read_file", "arguments": '{"path":"a"}'})
        log.append("tool_result", {"name": "read_file", "content": "data"})
    log.append("condensation", {"summary": "earlier work"})
    text = log.render_resume_transcript(max_chars=500)
    assert len(text) <= 500 and text.startswith("[... earlier events omitted ...]")
    assert text.endswith("[summary] earlier work")


def test_headless_runs_get_a_persistent_bus_and_ui_runs_reuse_theirs(tmp_path):
    out = tmp_path / "runs" / "r1"
    out.mkdir(parents=True)
    with ensure_persistent_bus() as bus:
        assert bus is not None
        publish("run", "run", "running", run_id="r1", out_dir=str(out))
        publish("stage", "parse", "passed")
    lines = (out / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["kind"] for x in lines] == ["run", "stage"]

    ui_bus = RunEventBus(persist=True)
    attach(ui_bus)
    try:
        with ensure_persistent_bus() as inner:
            assert inner is None  # the UI's bus already persists: no second writer
    finally:
        detach(ui_bus)
        ui_bus.close()


def test_events_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("ATLAS_EVENTS", "0")
    with ensure_persistent_bus() as bus:
        assert bus is None


def test_session_transcript_records_form_a_dag(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    meta = store.create_session(cwd=tmp_path)
    sid = meta.session_id
    first = store.append_event(sid, "user", text="one")
    second = store.append_event(sid, "assistant", text="two")
    store.save_metadata(meta)
    records = store.read_transcript(sid)
    assert records[1]["parent_id"] == first == records[0]["event_id"]
    reloaded, transcript = SessionStore(tmp_path / "sessions").load_session(sid)
    assert reloaded.leaf_event_id == second
    assert [r["text"] for r in transcript] == ["one", "two"]

    branched = [
        {"event_id": "a", "parent_id": None},
        {"event_id": "b", "parent_id": "a"},
        {"event_id": "c", "parent_id": "b"},
        {"event_id": "d", "parent_id": "a"},
        {"legacy": True},
    ]
    assert [r.get("event_id") for r in active_branch(branched, "d")] == ["a", "d", None]

    traj = store.trajectory(sid)
    traj.append("tool_call", {"name": "read_file"})
    assert (store.session_dir(sid) / "trajectory.jsonl").is_file()


def test_session_history_off_writes_nothing(tmp_path):
    store = SessionStore(tmp_path / "sessions", history_enabled=False)
    meta = store.create_session(cwd=tmp_path)
    assert store.append_event(meta.session_id, "user", text="x") is None
    store.trajectory(meta.session_id).append("user", {"content": "x"})
    assert not (tmp_path / "sessions").exists()


def test_crash_before_meta_keeps_newer_jsonl_tail_while_navigate_to_persists(tmp_path):
    from datetime import UTC, datetime

    from atlas.engine.trajectory import TrajectoryEvent

    path = tmp_path / "traj.jsonl"
    log = TrajectoryLog(path)
    e1 = log.append("user", {"content": "one"})
    e2 = log.append("assistant", {"content": "two"})
    # Simulate a process crash after appending e3 to JSONL before updating .meta.json.
    e3 = TrajectoryEvent(
        event_id="crashed000000003",
        parent_id=e2.event_id,
        timestamp=datetime.now(UTC).isoformat(),
        kind="user",
        payload={"content": "three"},
    )
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(e3.model_dump_json() + "\n")
    assert TrajectoryLog(path).leaf_event_id == e3.event_id

    # Whereas an explicit navigate_to keeps `.meta.json` up to date and must win on reload.
    reopened = TrajectoryLog(path)
    reopened.navigate_to(e1.event_id)
    assert TrajectoryLog(path).leaf_event_id == e1.event_id


def test_loading_legacy_trajectory_log_redacts_secrets(tmp_path):
    import os
    import stat
    from datetime import UTC, datetime

    from atlas.engine.secrets import REDACTED, SecretRegistry
    from atlas.engine.trajectory import TrajectoryEvent

    path = tmp_path / "legacy.jsonl"
    raw_ant = "sk-ant-api03-1234567890abcdef123456"
    raw_gh = "ghp_1234567890abcdefghij123456"
    raw_custom = "SUPER_CUSTOM_TOKEN_98765"
    reg = SecretRegistry()
    reg.register("CUSTOM_SECRET", raw_custom)

    events = [
        TrajectoryEvent(
            event_id="leg1",
            parent_id=None,
            timestamp=datetime.now(UTC).isoformat(),
            kind="user",
            payload={
                "content": f"use {raw_ant} and {raw_custom}",
                "headers": {"Authorization": "Bearer secret-header-val"},
            },
        ),
        TrajectoryEvent(
            event_id="leg2",
            parent_id="leg1",
            timestamp=datetime.now(UTC).isoformat(),
            kind="tool_result",
            payload={
                "name": "fetch",
                "content": (
                    "url https://user:pass123@example.com/api?api_key=mysecretkey99 "
                    f"{raw_gh}"
                ),
            },
        ),
    ]
    path.write_text("\n".join(e.model_dump_json() for e in events) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)

    log = TrajectoryLog(path, secrets=reg)
    all_ev = log.all_events()
    assert len(all_ev) == 2
    for ev in (log.get("leg1"), log.get("leg2"), *log.rebuild_view(), *all_ev):
        dumped = ev.model_dump_json()
        for leak in (raw_ant, raw_gh, raw_custom, "secret-header-val", "pass123", "mysecretkey99"):
            assert leak not in dumped
        assert REDACTED in dumped

    # Original file on disk must also be rewritten without secrets while keeping 0600 permissions.
    disk_text = path.read_text(encoding="utf-8")
    for leak in (raw_ant, raw_gh, raw_custom, "secret-header-val", "pass123", "mysecretkey99"):
        assert leak not in disk_text
    assert REDACTED in disk_text
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    transcript = log.render_resume_transcript()
    for leak in (raw_ant, raw_gh, raw_custom, "secret-header-val", "pass123", "mysecretkey99"):
        assert leak not in transcript
    assert REDACTED in transcript

    fork_path = tmp_path / "forked.jsonl"
    log.fork(new_path=fork_path)
    fork_text = fork_path.read_text(encoding="utf-8")
    for leak in (raw_ant, raw_gh, raw_custom, "secret-header-val", "pass123", "mysecretkey99"):
        assert leak not in fork_text
    assert REDACTED in fork_text
