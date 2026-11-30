"""Offline tests for CLI chat dispatch, `--resume`/`-c`, SessionStore, and config validation."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from atlas import cli
from atlas.local_bootstrap import RuntimeState, save_runtime_state
from atlas.router import ModelRouter, resolve_chat_config
from atlas.tui.app import _validate_session_workspace
from atlas.tui.branding import BrandIdentity
from atlas.tui.session import SessionStore, record_usage_on_session


def test_session_store_create_resume_redact_and_history_off(tmp_path):
    store = SessionStore(root=tmp_path / "sessions")
    ws = tmp_path / "proj"
    ws.mkdir()

    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    store.append_event(meta.session_id, "user", text="key sk-ant-secret1234567890abcd")
    record_usage_on_session(meta, prompt_tokens=100, completion_tokens=25, total_tokens=125)
    store.save_metadata(meta)

    loaded_meta, transcript = store.load_session(meta.session_id[:8])
    assert loaded_meta.session_id == meta.session_id
    assert loaded_meta.total_tokens == 125
    assert "[redacted]" in transcript[0]["text"]
    assert "sk-ant-" not in transcript[0]["text"]

    latest = store.latest_for_cwd(ws)
    assert latest is not None and latest.session_id == meta.session_id

    # /history off leaves nothing on disk
    ephemeral_store = SessionStore(root=tmp_path / "eph", history_enabled=False)
    eph = ephemeral_store.create_session(cwd=ws)
    ephemeral_store.append_event(eph.session_id, "user", text="secret")
    assert not (tmp_path / "eph").exists()


def test_disabling_history_deletes_existing_transcript(tmp_path):
    store = SessionStore(root=tmp_path / "sessions")
    ws = tmp_path / "proj"
    ws.mkdir()
    meta = store.create_session(cwd=ws)
    store.append_event(meta.session_id, "user", text="private conversation")
    session_dir = store.session_dir(meta.session_id)
    assert (session_dir / "transcript.jsonl").is_file()

    store.disable_history(meta.session_id)
    store.append_event(meta.session_id, "user", text="ephemeral continuation")

    assert store.history_enabled is False
    assert not session_dir.exists()


def test_resume_rejects_session_from_another_workspace(tmp_path):
    store = SessionStore(root=tmp_path / "sessions")
    original = tmp_path / "original"
    other = tmp_path / "other"
    original.mkdir()
    other.mkdir()
    meta = store.create_session(cwd=original)

    with pytest.raises(ValueError, match="belongs to"):
        _validate_session_workspace(meta, other)


async def test_in_chat_resume_slash_validates_workspace_and_filters_picker(tmp_path):
    import asyncio

    from rich.console import Console

    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.renderer import TUIRenderer

    ws_a = tmp_path / "proj_a"
    ws_b = tmp_path / "proj_b"
    ws_a.mkdir()
    ws_b.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta_a = store.create_session(cwd=ws_a, driver="gemma")
    meta_b = store.create_session(cwd=ws_b, driver="sonnet")
    store.append_event(meta_b.session_id, "user", text="secret from proj_b")

    console = Console(record=True, width=100)
    renderer = TUIRenderer(BrandIdentity(), console)
    sess = AtlasInteractiveSession(
        workspace=ws_a,
        router=ModelRouter(cfg),
        store=store,
        meta=meta_a,
        brand=BrandIdentity(),
        renderer=renderer,
    )

    # Explicit /resume <other-project-id> is rejected without switching session
    action = await sess.handle_slash("resume", [meta_b.session_id], meta_b.session_id)
    assert action == "continue"
    assert sess.meta.session_id == meta_a.session_id
    assert "belongs to" in console.export_text()

    # Interactive /resume picker only lists ws_a sessions (not ws_b)
    console2 = Console(record=True, width=100)
    sess.renderer = TUIRenderer(BrandIdentity(), console2)
    sess._prompt_line = lambda *_a, **_kw: ""  # type: ignore[method-assign]
    await asyncio.sleep(0)
    await sess.handle_slash("resume", [], "")
    listed = console2.export_text()
    assert meta_a.session_id[:8] in listed
    assert meta_b.session_id[:8] not in listed


def test_resolve_chat_config_prefers_harness_yaml(monkeypatch, tmp_path):
    monkeypatch.delenv("ATLAS_CONFIG", raising=False)
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    minimal = (
        "roles:\n  parser: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
    )
    (cfg_dir / "models.yaml").write_text(minimal, encoding="utf-8")
    (cfg_dir / "harness.yaml").write_text(minimal, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert resolve_chat_config().name == "harness.yaml"


def test_chat_config_validation_rejects_bad_values(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "roles:\n  parser: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  permissions: invalid_mode\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chat.permissions"):
        ModelRouter(bad)


def test_branding_fallback_no_color(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    brand = BrandIdentity()
    assert brand.supports_unicode_color() is False
    assert brand.logo_rows() == brand.logo_ascii_rows
    assert any("LUNGISI" in row for row in brand.logo_ascii_rows)


def test_lungisi_branding_logo_and_asset(tmp_path):
    from pathlib import Path

    from rich.console import Console

    from atlas.tui.renderer import TUIRenderer

    asset = Path(__file__).resolve().parents[1] / "docs" / "assets" / "lungisi-logo.png"
    assert asset.is_file()
    assert asset.read_bytes()[:4] == b"\x89PNG"

    brand = BrandIdentity()
    rich_rows = brand.logo_rows(unicode_color=True)
    assert len(rich_rows) == 5

    console = Console(record=True, width=100, force_terminal=True)
    renderer = TUIRenderer(brand, console)
    renderer.render_banner(
        driver_label="Gemma 4 12B",
        config_path="config/harness.yaml",
        cwd=tmp_path,
        permissions="ask",
        supervisors_label="Sonnet || Neon Medium (read-only)",
        session_id="sess-123",
    )
    rendered = console.export_text()
    assert "Lungisi" in rendered


def test_cli_non_tty_bare_exits_2_and_chat_flags_dispatch(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)

    monkeypatch.setattr(sys, "argv", ["atlas"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2

    seen: dict[str, Any] = {}
    import atlas.tui as tui_mod

    monkeypatch.setattr(
        tui_mod,
        "run_tui",
        lambda **kwargs: seen.update(kwargs) or 0,
    )
    monkeypatch.setattr(
        tui_mod,
        "run_headless_prompt",
        lambda prompt, **kwargs: seen.update(prompt=prompt, **kwargs) or 0,
    )

    monkeypatch.setattr(sys, "argv", ["atlas", "--resume", "abc-123", "--no-local-start"])
    with pytest.raises(SystemExit) as exc2:
        cli.main()
    assert exc2.value.code == 0
    assert seen["resume_id"] == "abc-123"
    assert seen["no_local_start"] is True

    seen.clear()
    monkeypatch.setattr(sys, "argv", ["atlas", "--conversation=conv-9", "-c"])
    with pytest.raises(SystemExit) as exc3:
        cli.main()
    assert exc3.value.code == 0
    assert seen["resume_id"] == "conv-9"
    assert seen["continue_last"] is True

    seen.clear()
    monkeypatch.setattr(sys, "argv", ["atlas", "chat", "-p", "check status", "--model", "sonnet"])
    with pytest.raises(SystemExit) as exc4:
        cli.main()
    assert exc4.value.code == 0
    assert seen["prompt"] == "check status"
    assert seen["driver"] == "sonnet"


def test_cli_stop_local_and_tokens_session(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("ATLAS_HOME", str(tmp_path / ".atlas"))

    save_runtime_state(
        RuntimeState(
            provider="lm_studio",
            started_by_atlas=False,
            base_url="http://localhost:1234/v1",
            started_at="2026-11-27T00:00:00Z",
        )
    )
    monkeypatch.setattr(sys, "argv", ["atlas", "stop-local"])
    cli.main()
    out, _ = capsys.readouterr()
    assert "untouched" in out.lower()

    store = SessionStore()
    meta = store.create_session(cwd=tmp_path, driver="gemma")
    record_usage_on_session(meta, prompt_tokens=50, completion_tokens=10, total_tokens=60)
    store.save_metadata(meta)
    monkeypatch.setattr(sys, "argv", ["atlas", "tokens", "--session", meta.session_id, "--json"])
    cli.main()
    out2, _ = capsys.readouterr()
    assert f'"session_id": "{meta.session_id}"' in out2
