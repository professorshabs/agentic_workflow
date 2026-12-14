"""Interface-level temp-dir tests for `atlas.engine.workspace_tools`."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.engine.edit import FileHistoryManager
from atlas.engine.workspace_tools import (
    edit_file_in_workspace,
    list_files_in_workspace,
    read_file_in_workspace,
    resolve_workspace_path,
    run_command_in_workspace,
    write_file_in_workspace,
)


def test_path_jail_blocks_escape_and_agents_writes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (ws / "link.txt").symlink_to(outside)

    with pytest.raises(ValueError, match="escapes"):
        resolve_workspace_path(ws, "../outside.txt")
    with pytest.raises(ValueError, match="outside"):
        resolve_workspace_path(ws, "link.txt")
    with pytest.raises(ValueError, match=r"\.agents/"):
        resolve_workspace_path(ws, ".agents/skills/x/SKILL.md", for_write=True)


def test_list_read_write_and_edit_with_history(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    history = FileHistoryManager(tmp_path / "history")

    res = write_file_in_workspace(ws, "app.py", "def hi():\n    return 1\n", history=history)
    assert "Wrote app.py" in res
    assert "app.py" in list_files_in_workspace(ws)
    assert "1: def hi():" in read_file_in_workspace(ws, "app.py")

    edit_res = edit_file_in_workspace(ws, "app.py", "return 1", "return 2", history=history)
    assert "Edited app.py" in edit_res
    assert (ws / "app.py").read_text(encoding="utf-8") == "def hi():\n    return 2\n"
    assert history.undo(ws / "app.py") == "def hi():\n    return 1\n"


async def test_run_command_in_workspace_scrubs_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-value")
    out = await run_command_in_workspace(tmp_path, "echo ok:$OPENROUTER_API_KEY")
    assert "exit_code=0" in out
    assert "ok:" in out
    assert "sk-secret-value" not in out
