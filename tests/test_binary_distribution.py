"""Tests for standalone binary distribution, packaged defaults, and lifecycle commands."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import http.server
import importlib.resources
import json
import os
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import pytest

from atlas import installer, router, verify
from atlas.harnesses.approval_bridge import ApprovalBridge, _approval_mcp_command
from atlas.skill_gen.resolve import detect_atlas_install_root


def _build_synthetic_wheel(dest_dir: Path, *, version: str = "0.2.0") -> Path:
    whl_path = dest_dir / f"atlas-{version}-py3-none-any.whl"
    dist_info = f"atlas-{version}.dist-info"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr(
            "atlas/__init__.py",
            f'__version__ = "{version}"\n',
        )
        zf.writestr(
            "atlas/cli.py",
            (
                "import sys\n"
                "from atlas import __version__\n"
                "def main():\n"
                "    if '--version' in sys.argv:\n"
                "        print(f'atlas {__version__}')\n"
                "        raise SystemExit(0)\n"
                "    print('atlas ok')\n"
            ),
        )
        zf.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: atlas\nVersion: {version}\n",
        )
        zf.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        zf.writestr(
            f"{dist_info}/entry_points.txt",
            "[console_scripts]\natlas = atlas.cli:main\nlungisi = atlas.cli:main\n",
        )
        zf.writestr(f"{dist_info}/RECORD", "")
    return whl_path


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _serve_dir(root: Path):
    handler = functools.partial(_QuietHandler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def test_packaged_defaults_exist_validate_and_have_no_personal_paths():
    defaults_pkg = importlib.resources.files("atlas.defaults")
    harness_path = Path(str(defaults_pkg.joinpath("harness.yaml")))
    models_path = Path(str(defaults_pkg.joinpath("models.yaml")))
    assert harness_path.is_file()
    assert models_path.is_file()

    for path in (harness_path, models_path):
        raw_text = path.read_text(encoding="utf-8")
        assert "~/Documents" not in raw_text
        rtr = router.ModelRouter(path)
        for name, bcfg in (rtr.cfg.get("backends") or {}).items():
            if isinstance(bcfg, dict) and bcfg.get("type") == "harness":
                assert bcfg.get("fallback") == "router", f"{path.name}:{name} missing router fb"


def test_packaged_harness_defaults_cover_portable_chat_and_knowledge_keys():
    defaults_pkg = importlib.resources.files("atlas.defaults")
    pkg_cfg = router.ModelRouter(Path(str(defaults_pkg.joinpath("harness.yaml")))).cfg
    repo_cfg = router.ModelRouter(Path("config/harness.yaml")).cfg

    for section in ("chat", "knowledge"):
        repo_keys = set((repo_cfg.get(section) or {}).keys())
        pkg_keys = set((pkg_cfg.get(section) or {}).keys())
        missing = repo_keys - pkg_keys
        assert not missing, f"atlas/defaults/harness.yaml missing {section} keys: {sorted(missing)}"

    assert pkg_cfg["knowledge"]["playbook_collections"] == []



def test_resolve_configs_fall_back_to_packaged_defaults_outside_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ATLAS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(router, "DEFAULT_CONFIG", tmp_path / "missing" / "models.yaml")

    chat_cfg = router.resolve_chat_config()
    def_cfg = router.resolve_default_config()
    assert chat_cfg.name == "harness.yaml" and chat_cfg.is_file()
    assert def_cfg.name == "models.yaml" and def_cfg.is_file()


async def test_approval_bridge_uses_hidden_subcommand_when_frozen(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    cmd, args = _approval_mcp_command()
    assert cmd == sys.executable
    assert args == ["_approval-mcp"]

    async def _deny(_req):  # pragma: no cover
        raise AssertionError("not called")

    bridge = ApprovalBridge(_deny)
    async with bridge:
        assert bridge.config_path is not None
        cfg = json.loads(bridge.config_path.read_text(encoding="utf-8"))
        srv = cfg["mcpServers"]["atlas"]
        assert srv["command"] == sys.executable
        assert srv["args"] == ["_approval-mcp"]


async def test_hidden_approval_mcp_subcommand_answers_initialize_and_tools_list():
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "atlas.cli",
        "_approval-mcp",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    payload = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}},
            }
        )
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        + "\n"
    ).encode("utf-8")
    out, err = await asyncio.wait_for(proc.communicate(payload), timeout=15.0)
    assert proc.returncode == 0, err.decode()
    replies = [json.loads(line) for line in out.decode().splitlines() if line.strip()]
    assert [r["id"] for r in replies] == [0, 1]
    assert [t["name"] for t in replies[1]["result"]["tools"]] == ["approve"]


def test_verify_discovers_project_venv_and_system_python_when_frozen(tmp_path, monkeypatch):
    app_dir = tmp_path / "proj"
    bin_dir = app_dir / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    proj_py = bin_dir / "python"
    proj_py.write_text("#!/bin/sh\n", encoding="utf-8")
    proj_py.chmod(0o755)
    assert verify._discover_target_python(app_dir) == str(proj_py)

    empty_app = tmp_path / "empty_proj"
    empty_app.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        verify.shutil,
        "which",
        lambda name: "/usr/bin/python3" if name == "python3" else None,
    )
    assert verify._discover_target_python(empty_app) == "/usr/bin/python3"


def test_detect_atlas_install_root_distinguishes_checkout_from_wheel(tmp_path):
    # Editable checkout path
    checkout_root = detect_atlas_install_root()
    assert (checkout_root / "pyproject.toml").is_file()
    assert (checkout_root / "src" / "atlas").is_dir()

    # Simulated wheel install inside site-packages
    fake_file = (
        tmp_path
        / ".local"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "atlas"
        / "skill_gen"
        / "resolve.py"
    )
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("", encoding="utf-8")
    detected = detect_atlas_install_root(fake_file)
    assert detected == fake_file.parents[1].resolve()
    assert detected != tmp_path.resolve()


def test_sha256_parsing_verification_and_uninstall(tmp_path):
    atlas_home = tmp_path / ".atlas"
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    rt_bin = atlas_home / "runtime" / "versions" / "v0.2.0" / "venv" / "bin"
    rt_bin.mkdir(parents=True)
    for name in ("atlas", "lungisi"):
        target = rt_bin / name
        target.write_text("#!/bin/sh\n", encoding="utf-8")
        (bin_dir / name).symlink_to(target)

    (atlas_home / "sessions").mkdir(parents=True)
    (atlas_home / "sessions" / "keep.txt").write_text("session", encoding="utf-8")
    (atlas_home / "config.yaml").write_text("roles: {}\n", encoding="utf-8")
    (atlas_home / "install.json").write_text('{"version": "v0.2.0"}', encoding="utf-8")

    sample = tmp_path / "a.whl"
    sample.write_bytes(b"hello-wheel")
    digest = hashlib.sha256(b"hello-wheel").hexdigest()
    parsed = installer.parse_sha256sums(f"{digest}  a.whl\n")
    assert parsed == {"a.whl": digest}
    assert installer.verify_sha256(sample, digest) is True
    assert installer.verify_sha256(sample, "0" * 64) is False

    installer.uninstall_atlas(atlas_home=atlas_home, bin_dir=bin_dir, purge=False)
    assert not (bin_dir / "atlas").exists()
    assert not (bin_dir / "lungisi").exists()
    assert not (atlas_home / "runtime").exists()
    assert not (atlas_home / "install.json").exists()
    assert (atlas_home / "sessions" / "keep.txt").is_file()
    assert (atlas_home / "config.yaml").is_file()

    installer.uninstall_atlas(atlas_home=atlas_home, bin_dir=bin_dir, purge=True)
    assert not atlas_home.exists()


def test_uninstall_preserves_dev_symlinks_and_rejects_unsafe_purge(tmp_path):
    atlas_home = tmp_path / ".atlas"
    (atlas_home / "runtime" / "versions").mkdir(parents=True)
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)

    dev_target = tmp_path / "repo" / ".venv" / "bin" / "atlas"
    dev_target.parent.mkdir(parents=True)
    dev_target.write_text("#!/bin/sh\n", encoding="utf-8")
    (bin_dir / "atlas").symlink_to(dev_target)

    removed = installer.uninstall_atlas(atlas_home=atlas_home, bin_dir=bin_dir, purge=False)
    assert (bin_dir / "atlas").is_symlink()
    assert (bin_dir / "atlas") not in removed

    non_atlas = tmp_path / "important_user_dir"
    non_atlas.mkdir()
    (non_atlas / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="does not look like an Atlas"):
        installer.uninstall_atlas(atlas_home=non_atlas, bin_dir=bin_dir, purge=True)
    assert (non_atlas / "keep.txt").is_file()


def test_verify_python_without_pytest_in_proj_venv_detected_cleanly(tmp_path):
    assert verify._python_has_pytest(sys.executable) is True
    fake_py = tmp_path / "fake_py"
    fake_py.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_py.chmod(0o755)
    assert verify._python_has_pytest(str(fake_py)) is False


def test_installer_channel_nightly_tag_validation_and_lockfile(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    with pytest.raises(ValueError, match="Invalid release tag"):
        installer.update_atlas(
            version="../../evil",
            atlas_home=tmp_path / ".atlas",
            bin_dir=tmp_path / ".local" / "bin",
        )

    srv_dir = tmp_path / "srv"
    ver_dir = srv_dir / "releases" / "download" / "v0.3.0-nightly.1"
    ver_dir.mkdir(parents=True)
    whl = _build_synthetic_wheel(ver_dir, version="0.3.0")
    lock_file = ver_dir / "requirements.lock.txt"
    lock_file.write_text("# locked deps\n", encoding="utf-8")
    whl_sha = hashlib.sha256(whl.read_bytes()).hexdigest()
    lock_sha = hashlib.sha256(lock_file.read_bytes()).hexdigest()
    (ver_dir / "SHA256SUMS.txt").write_text(
        f"{whl_sha}  {whl.name}\n{lock_sha}  requirements.lock.txt\n",
        encoding="utf-8",
    )
    (srv_dir / "nightly.json").write_text(
        json.dumps({"tag_name": "v0.3.0-nightly.1"}), encoding="utf-8"
    )

    httpd = _serve_dir(srv_dir)
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        manifest = installer.update_atlas(
            channel="nightly",
            atlas_home=tmp_path / ".atlas",
            bin_dir=tmp_path / ".local" / "bin",
            release_base_url=base_url,
        )
        assert manifest["version"] == "v0.3.0-nightly.1"
        assert manifest["channel"] == "nightly"
    finally:
        httpd.shutdown()


def test_install_sh_rejects_bad_tag_without_mutating_home(tmp_path):
    script = Path("scripts/install.sh")
    sentinel = tmp_path / ".atlas" / "runtime" / "versions" / "keep"
    sentinel.mkdir(parents=True)
    res = subprocess.run(
        ["sh", str(script)],
        env={
            **os.environ,
            "ATLAS_HOME": str(tmp_path / ".atlas"),
            "ATLAS_BIN_DIR": str(tmp_path / ".local" / "bin"),
            "ATLAS_VERSION": "../../bad",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert "Invalid release tag" in res.stderr
    assert sentinel.is_dir()


def test_update_atlas_rejects_bad_checksum_and_installs_verified_wheel(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    srv_dir = tmp_path / "srv"
    ver_dir = srv_dir / "releases" / "download" / "v0.2.1"
    ver_dir.mkdir(parents=True)
    whl = _build_synthetic_wheel(ver_dir, version="0.2.1")
    digest = hashlib.sha256(whl.read_bytes()).hexdigest()
    (ver_dir / "SHA256SUMS.txt").write_text(f"{digest}  {whl.name}\n", encoding="utf-8")
    (srv_dir / "latest.json").write_text(json.dumps({"tag_name": "v0.2.1"}), encoding="utf-8")

    httpd = _serve_dir(srv_dir)
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        atlas_home = tmp_path / ".atlas"
        bin_dir = tmp_path / ".local" / "bin"
        # First test bad checksum rejection
        (ver_dir / "SHA256SUMS.txt").write_text(f"{'0' * 64}  {whl.name}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="SHA-256"):
            installer.update_atlas(
                version="v0.2.1",
                atlas_home=atlas_home,
                bin_dir=bin_dir,
                release_base_url=base_url,
            )
        assert not (bin_dir / "atlas").exists()

        # Restore good checksum and verify full update
        (ver_dir / "SHA256SUMS.txt").write_text(f"{digest}  {whl.name}\n", encoding="utf-8")
        manifest = installer.update_atlas(
            atlas_home=atlas_home,
            bin_dir=bin_dir,
            release_base_url=base_url,
        )
        assert manifest["version"] == "v0.2.1"
        assert (bin_dir / "atlas").is_symlink()
        assert (bin_dir / "lungisi").is_symlink()
        out = subprocess.run(
            [str(bin_dir / "lungisi"), "--version"], capture_output=True, text=True, check=True
        )
        assert "0.2.1" in out.stdout
    finally:
        httpd.shutdown()


def test_install_sh_syntax_and_end_to_end_mock_server(tmp_path):
    script = Path("scripts/install.sh")
    assert script.is_file()
    syntax = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    srv_dir = tmp_path / "srv"
    ver_dir = srv_dir / "releases" / "download" / "v0.2.2"
    ver_dir.mkdir(parents=True)
    whl = _build_synthetic_wheel(ver_dir, version="0.2.2")
    digest = hashlib.sha256(whl.read_bytes()).hexdigest()
    (ver_dir / "SHA256SUMS.txt").write_text(f"{digest}  {whl.name}\n", encoding="utf-8")
    (srv_dir / "latest.json").write_text(json.dumps({"tag_name": "v0.2.2"}), encoding="utf-8")

    httpd = _serve_dir(srv_dir)
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        env = {
            **os.environ,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "ATLAS_HOME": str(tmp_path / ".atlas"),
            "ATLAS_BIN_DIR": str(tmp_path / ".local" / "bin"),
            "ATLAS_RELEASE_BASE_URL": base_url,
            "ATLAS_PYTHON": sys.executable,
            "ATLAS_USE_PYTHON3": "1",
            "ATLAS_NO_MODIFY_PATH": "1",
        }

        # 404 returns exit code 44
        missing = subprocess.run(
            ["sh", str(script)],
            env={**env, "ATLAS_VERSION": "v9.9.9"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing.returncode == 44, missing.stderr

        # Bad checksum fails before installing
        (ver_dir / "SHA256SUMS.txt").write_text(f"{'f' * 64}  {whl.name}\n", encoding="utf-8")
        bad_sum = subprocess.run(
            ["sh", str(script)],
            env={**env, "ATLAS_VERSION": "v0.2.2"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_sum.returncode != 0
        assert not (tmp_path / ".local" / "bin" / "atlas").exists()

        # Valid install succeeds
        (ver_dir / "SHA256SUMS.txt").write_text(f"{digest}  {whl.name}\n", encoding="utf-8")
        ok = subprocess.run(
            ["sh", str(script)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok.returncode == 0, ok.stderr + ok.stdout
        assert (tmp_path / ".local" / "bin" / "atlas").is_symlink()
        assert (tmp_path / ".local" / "bin" / "lungisi").is_symlink()
        manifest = json.loads((tmp_path / ".atlas" / "install.json").read_text(encoding="utf-8"))
        assert manifest["version"] == "v0.2.2"
        assert manifest["wheel_sha256"] == digest
    finally:
        httpd.shutdown()
