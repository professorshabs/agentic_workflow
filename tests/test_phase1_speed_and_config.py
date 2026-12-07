"""Phase 1 tests: lazy litellm/CLI imports, ~/.atlas config/.env resolution, and pruned walks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from atlas.harnesses.base import snapshot_file_hashes
from atlas.router import ModelRouter, resolve_chat_config
from atlas.verify import _iter_source_files

_MINIMAL_YAML = """
roles:
  parser: [model-a]
limits:
  max_parallel_calls: 2
  max_tokens: 100
  timeout_seconds: 10
  attempts_per_model: 1
"""


def test_importing_atlas_cli_does_not_import_litellm():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, atlas.cli; "
            "assert 'litellm' not in sys.modules, 'litellm eagerly imported'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_loads_global_dot_atlas_env_when_outside_repo(tmp_path, monkeypatch):
    atlas_home = tmp_path / ".atlas"
    atlas_home.mkdir()
    (atlas_home / ".env").write_text("ATLAS_PHASE1_ENV_TEST=from_home\n", encoding="utf-8")
    work = tmp_path / "other"
    work.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ATLAS_PHASE1_ENV_TEST", raising=False)
    monkeypatch.chdir(work)

    # Run atlas --version via cli.main() and verify global env is loaded cleanly
    monkeypatch.setattr(sys, "argv", ["atlas", "--version"])
    from atlas import cli

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert os.environ.get("ATLAS_PHASE1_ENV_TEST") == "from_home"


def test_resolve_chat_config_checks_user_atlas_config_before_defaults(tmp_path, monkeypatch):
    atlas_home = tmp_path / ".atlas"
    atlas_home.mkdir()
    user_cfg = atlas_home / "config.yaml"
    user_cfg.write_text(_MINIMAL_YAML, encoding="utf-8")

    empty_cwd = tmp_path / "project"
    empty_cwd.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ATLAS_CONFIG", raising=False)
    monkeypatch.chdir(empty_cwd)

    assert resolve_chat_config() == user_cfg


def test_status_line_command_allowed_only_in_user_atlas_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    atlas_home = tmp_path / ".atlas"
    atlas_home.mkdir()
    user_cfg = atlas_home / "config.yaml"
    cfg_body = _MINIMAL_YAML + "\nchat:\n  status_line_command: 'echo ok'\n"
    user_cfg.write_text(cfg_body, encoding="utf-8")

    router = ModelRouter(user_cfg)
    assert router.chat_config()["status_line_command"] == "echo ok"

    ws_cfg = tmp_path / "project_models.yaml"
    ws_cfg.write_text(cfg_body, encoding="utf-8")
    with pytest.raises(ValueError, match="status_line_command"):
        ModelRouter(ws_cfg)


def test_snapshot_file_hashes_and_verify_prune_ignored_dirs_without_entering_them(
    tmp_path, monkeypatch
):
    (tmp_path / "app.py").write_text("print('ok')\n", encoding="utf-8")
    ignored_venv = tmp_path / ".venv" / "lib"
    ignored_venv.mkdir(parents=True)
    (ignored_venv / "junk.py").write_text("x = 1\n", encoding="utf-8")
    ignored_nm = tmp_path / "node_modules" / "pkg"
    ignored_nm.mkdir(parents=True)
    (ignored_nm / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")

    # Verify rglob is not called by either snapshot_file_hashes or _iter_source_files
    def _forbid_rglob(self, pattern):
        raise AssertionError(f"Unpruned rglob({pattern!r}) called on {self}")

    monkeypatch.setattr(Path, "rglob", _forbid_rglob)

    hashes = snapshot_file_hashes(tmp_path)
    assert list(hashes.keys()) == ["app.py"]

    all_hashes = snapshot_file_hashes(tmp_path, include_ignored=True)
    assert ".venv/lib/junk.py" in all_hashes
    assert "node_modules/pkg/index.js" in all_hashes

    src_files = _iter_source_files(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in src_files] == ["app.py"]


def test_snapshot_file_hashes_symlink_escape_guard(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "ok.py").write_text("pass\n", encoding="utf-8")
    (ws / "escape.txt").symlink_to(outside)

    with pytest.raises(ValueError, match="Symlink escapes workspace"):
        snapshot_file_hashes(ws)

    skipped = snapshot_file_hashes(ws, skip_escaping_symlinks=True)
    assert list(skipped.keys()) == ["ok.py"]


def test_partial_user_atlas_config_merges_over_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ATLAS_CONFIG", raising=False)
    empty_cwd = tmp_path / "project"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    atlas_home = tmp_path / ".atlas"
    atlas_home.mkdir()
    user_cfg = atlas_home / "config.yaml"
    user_cfg.write_text("chat:\n  status_line_command: 'echo ok'\n", encoding="utf-8")

    resolved = resolve_chat_config()
    assert resolved == user_cfg
    router = ModelRouter(resolved)
    assert "roles" in router.cfg and router.cfg["roles"]
    assert router.chat_config()["status_line_command"] == "echo ok"


def test_checkout_dotenv_overrides_global_dot_atlas_env(tmp_path, monkeypatch):
    atlas_home = tmp_path / ".atlas"
    atlas_home.mkdir()
    (atlas_home / ".env").write_text(
        "ATLAS_PRECEDENCE_KEY=from_global\nATLAS_GLOBAL_ONLY=only_global\n",
        encoding="utf-8",
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".env").write_text("ATLAS_PRECEDENCE_KEY=from_project\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("ATLAS_PRECEDENCE_KEY", "ATLAS_GLOBAL_ONLY"):
        monkeypatch.setenv(name, "placeholder")  # restored (unset) after the test
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["atlas", "--version"])
    from atlas import cli

    # `proj` stands in for the Atlas source checkout (the folder Atlas runs in is ignored).
    monkeypatch.setattr(cli, "_checkout_dotenv_path", lambda: proj / ".env")

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert os.environ.get("ATLAS_PRECEDENCE_KEY") == "from_project"
    assert os.environ.get("ATLAS_GLOBAL_ONLY") == "only_global"
