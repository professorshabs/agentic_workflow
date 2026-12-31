"""Tests for Milestone 5: /copy, /export, /theme, TUITheme, and atlas doctor terminal."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

from rich.console import Console

from atlas.harnesses import detect_terminal_diagnostics, run_doctor
from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession, build_prompt_spec
from atlas.tui.branding import (
    BrandIdentity,
    detect_os_appearance,
    resolve_theme,
)
from atlas.tui.clipboard import copy_text, detect_clipboard_route
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)


def _session(tmp_path: Path, *, width: int = 100) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    console = Console(
        record=True, width=width, height=40, force_terminal=True, color_system="truecolor"
    )
    renderer = TUIRenderer(BrandIdentity(), console)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=renderer,
    )
    return sess, console


def test_copy_text_writes_0600_backup_native_clipboard_and_osc52_gating(monkeypatch, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    sent: list[tuple[list[str], bytes]] = []

    monkeypatch.setattr("atlas.tui.clipboard.sys.platform", "darwin")
    monkeypatch.setattr(
        "atlas.tui.clipboard.shutil.which",
        lambda name: "/usr/bin/pbcopy" if name == "pbcopy" else None,
    )

    def fake_run(
        argv: list[str], *, input: bytes, check: bool = False, timeout: float = 5.0
    ) -> Any:
        del check, timeout
        sent.append((argv, input))

        class _R:
            returncode = 0

        return _R()

    monkeypatch.setattr("atlas.tui.clipboard.subprocess.run", fake_run)
    monkeypatch.setenv("SSH_TTY", "/dev/pts/1")
    monkeypatch.delenv("ATLAS_NO_OSC52", raising=False)
    osc_buf = io.StringIO()

    from atlas.state_paths import project_copy_backup_path

    res = copy_text("hello secret", workspace=ws, osc_stream=osc_buf)
    assert res.route == "pbcopy+osc52"
    assert sent[0][0] == ["/usr/bin/pbcopy"]
    assert sent[0][1] == b"hello secret"
    assert not (ws / ".atlas").exists()
    backup = project_copy_backup_path(ws)
    assert backup.read_text(encoding="utf-8") == "hello secret"
    assert (os.stat(backup).st_mode & 0o777) == 0o600
    b64 = base64.b64encode(b"hello secret").decode("ascii")
    assert f"\x1b]52;c;{b64}\x07" in osc_buf.getvalue()

    # Respect ATLAS_NO_OSC52=1
    monkeypatch.setenv("ATLAS_NO_OSC52", "1")
    osc_buf2 = io.StringIO()
    res2 = copy_text("second", workspace=ws, osc_stream=osc_buf2)
    assert res2.route == "pbcopy"
    assert osc_buf2.getvalue() == ""


async def test_slash_copy_and_export_mask_secrets_and_reject_traversal(monkeypatch, tmp_path):
    sess, console = _session(tmp_path)
    sess.secret_registry.register("TOK", "top-secret-999")
    sess.history = [
        {"role": "user", "content": "first q"},
        {"role": "assistant", "content": "reply one with top-secret-999"},
        {"role": "user", "content": "second q"},
        {"role": "assistant", "content": "reply two clean"},
    ]
    sess.store.append_event(sess.meta.session_id, "user", text="first q")
    sess.store.append_event(sess.meta.session_id, "assistant", text="reply one with top-secret-999")
    sess.store.append_event(sess.meta.session_id, "user", text="second q")
    sess.store.append_event(sess.meta.session_id, "assistant", text="reply two clean")

    copied: list[str] = []
    monkeypatch.setattr(
        "atlas.tui.ergonomics.copy_text",
        lambda text, *, workspace, **_kw: _fake_copy_result(text, workspace, copied),
    )

    await sess.handle_slash("copy", ["2"], "2")
    assert copied[-1] == "reply one with [REDACTED:TOK]"

    # Writing `/copy` to file inside workspace works; escaping workspace fails.
    await sess.handle_slash("copy", ["1", "notes/out.md"], "1 notes/out.md")
    assert (sess.workspace / "notes" / "out.md").read_text(encoding="utf-8") == "reply two clean"

    await sess.handle_slash("copy", ["../evil.md"], "../evil.md")
    assert "escapes" in console.export_text().lower() or "outside" in console.export_text().lower()
    assert not (tmp_path / "evil.md").exists()

    # /export masks secrets and enforces 0600 under ~/.atlas/projects/<key>/exports/
    from atlas.state_paths import project_exports_dir

    await sess.handle_slash("export", [], "")
    export_file = project_exports_dir(sess.real_workspace) / f"{sess.meta.session_id[:12]}.md"
    assert export_file.is_file()
    assert not (sess.workspace / ".atlas" / "exports").exists()
    txt = export_file.read_text(encoding="utf-8")
    assert "first q" in txt and "reply two clean" in txt
    assert "[REDACTED:TOK]" in txt and "top-secret-999" not in txt
    assert (os.stat(export_file).st_mode & 0o777) == 0o600


def _fake_copy_result(text: str, workspace: Path, copied: list[str]):
    from atlas.tui.clipboard import CopyResult

    copied.append(text)
    backup = workspace / ".atlas" / "last-copy.txt"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text(text, encoding="utf-8")
    return CopyResult(route="pbcopy", backup_path=backup)


def test_themes_aliases_os_detection_and_renderer_apply(monkeypatch):
    assert resolve_theme("dark").name == "lungisi-dark"
    assert resolve_theme("light").name == "lungisi-light"
    term = resolve_theme("transparent")
    assert term.name == "terminal" and term.code_theme == "ansi_dark"

    monkeypatch.setattr("atlas.tui.branding.sys.platform", "darwin")
    monkeypatch.setattr(
        "atlas.tui.branding.subprocess.run",
        lambda *_a, **_kw: type("_R", (), {"returncode": 0, "stdout": ""})(),
    )
    monkeypatch.setenv("COLORFGBG", "0;15")
    assert detect_os_appearance() == "light"
    assert resolve_theme("auto").name == "lungisi-light"

    monkeypatch.setenv("COLORFGBG", "15;0")
    assert detect_os_appearance() == "dark"
    assert resolve_theme("auto").name == "lungisi-dark"

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    con = Console(record=True, width=80, force_terminal=True, color_system="truecolor")
    ren = TUIRenderer(BrandIdentity(), con)
    assert ren.theme.name == "lungisi-dark"
    ren.apply_theme("lungisi-light")
    assert ren.theme.name == "lungisi-light"
    assert ren.theme.code_theme == "ansi_light"
    _, st = build_prompt_spec(BrandIdentity(), interactive_color=True, theme=ren.theme)
    assert st is not None


async def test_slash_theme_and_doctor_terminal_diagnostics(monkeypatch, tmp_path):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("TERM_PROGRAM", "Ghostty")
    monkeypatch.setenv("COLORTERM", "truecolor")
    sess, console = _session(tmp_path)

    await sess.handle_slash("theme", ["terminal"], "terminal")
    assert sess.renderer.theme_name == "terminal"
    assert "terminal" in console.export_text().lower()

    diag = detect_terminal_diagnostics()
    assert diag["term_program"] == "Ghostty"
    assert diag["color_depth"] == "truecolor"
    assert "clipboard" in diag and "editor" in diag
    assert isinstance(detect_clipboard_route(), str)

    report = await run_doctor(sess.router, live=False)
    assert "terminal" in report
    assert report["terminal"]["color_depth"] == "truecolor"
