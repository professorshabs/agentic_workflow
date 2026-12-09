"""Self-update, checksum verification, and uninstall lifecycle for standalone Atlas installs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

DEFAULT_REPO = "professorshabs/agentic_workflow"
KEEP_VERSIONS = 2
_ALLOWED_CHANNELS = frozenset({"stable", "nightly"})
_TAG_RE = re.compile(r"^v?\d+\.\d+\.\d+(?:[._+-][A-Za-z0-9._+-]+)?$")


def default_atlas_home() -> Path:
    env_home = os.environ.get("ATLAS_HOME", "").strip()
    return Path(env_home).expanduser() if env_home else (Path.home() / ".atlas")


def default_bin_dir() -> Path:
    env_bin = os.environ.get("ATLAS_BIN_DIR", "").strip()
    return Path(env_bin).expanduser() if env_bin else (Path.home() / ".local" / "bin")


def install_manifest_path(atlas_home: Path | None = None) -> Path:
    return (atlas_home or default_atlas_home()) / "install.json"


def read_install_manifest(atlas_home: Path | None = None) -> dict[str, Any]:
    path = install_manifest_path(atlas_home)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard `sha256sum` / `shasum -a 256` output into `{filename: hex_digest}`."""
    sums: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest = parts[0].lower()
        filename = parts[-1].lstrip("*")
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            sums[Path(filename).name] = digest
    return sums


def verify_sha256(file_path: Path, expected_hex: str) -> bool:
    """Return True iff `file_path`'s SHA-256 digest matches `expected_hex`."""
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_hex.strip().lower()


def _atomic_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.with_name(f".{link_path.name}.tmp-{os.getpid()}")
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    tmp_link.symlink_to(target)
    os.replace(tmp_link, link_path)


def _find_uv(atlas_home: Path) -> str | None:
    local_uv = atlas_home / "bin" / "uv"
    if local_uv.is_file() and os.access(local_uv, os.X_OK):
        return str(local_uv)
    return shutil.which("uv")


def _prune_old_versions(
    versions_dir: Path, *, keep_tag: str, keep_count: int = KEEP_VERSIONS
) -> None:
    if not versions_dir.is_dir():
        return
    dirs = [d for d in versions_dir.iterdir() if d.is_dir()]
    dirs.sort(key=lambda d: (d.name == keep_tag, d.stat().st_mtime), reverse=True)
    for stale in dirs[keep_count:]:
        if stale.name != keep_tag:
            shutil.rmtree(stale, ignore_errors=True)


def _validate_tag(tag: str) -> str:
    cleaned = tag.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or not _TAG_RE.match(cleaned)
    ):
        raise ValueError(f"Invalid release tag: {tag!r} (expected semver like v0.2.0)")
    return cleaned


def _resolve_latest_tag(
    client: httpx.Client,
    *,
    repo: str,
    channel: str,
    release_base_url: str | None,
) -> str:
    if channel == "nightly":
        url = (
            f"{release_base_url.rstrip('/')}/nightly.json"
            if release_base_url
            else f"https://api.github.com/repos/{repo}/releases?per_page=10"
        )
    else:
        url = (
            f"{release_base_url.rstrip('/')}/latest.json"
            if release_base_url
            else f"https://api.github.com/repos/{repo}/releases/latest"
        )
    resp = client.get(url)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, list) and payload:
        payload = payload[0]
    tag = payload.get("tag_name") if isinstance(payload, dict) else None
    if not isinstance(tag, str) or not tag.strip():
        raise RuntimeError(f"Release metadata at {url} missing 'tag_name'")
    return _validate_tag(tag)


def _is_managed_symlink(link: Path, atlas_home: Path) -> bool:
    runtime_root = (atlas_home / "runtime").resolve()
    try:
        target = Path(os.path.realpath(link)).resolve()
    except OSError:
        return False
    return target == runtime_root or runtime_root in target.parents


def _assert_safe_purge_dir(home: Path) -> None:
    resolved = home.resolve()
    user_home = Path.home().resolve()
    if (
        resolved == Path(resolved.anchor)
        or resolved == user_home
        or len(resolved.parts) <= 2
    ):
        raise ValueError(f"Refusing to purge unsafe path: {resolved}")
    if (
        (resolved / ".git").exists()
        or (resolved / "pyproject.toml").is_file()
        or (resolved / "src" / "atlas").is_dir()
    ):
        raise ValueError(
            f"Refusing to purge '{resolved}': appears to be a source repository."
        )
    looks_like_atlas = (
        (resolved / "install.json").is_file()
        or (resolved / "runtime").is_dir()
        or (resolved / "sessions").is_dir()
    )
    if not looks_like_atlas:
        raise ValueError(
            f"Refusing to purge '{resolved}': does not look like an Atlas home directory."
        )


def _base_python(venv_dir: Path) -> str:
    """The interpreter to build `venv_dir` from: the running one, unless it lives inside
    `venv_dir` (Atlas's own runtime), which is deleted first; then its base interpreter."""
    running = Path(sys.executable).absolute()
    if venv_dir.absolute() not in running.parents:
        return sys.executable
    base = getattr(sys, "_base_executable", None)
    if base and Path(base).exists() and venv_dir.absolute() not in Path(base).parents:
        return str(base)
    raise RuntimeError(
        f"Can't rebuild {venv_dir} from the Python inside it; reinstall with scripts/install.sh."
    )


def _venv_python(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts" if os.name == "nt" else "bin") / (
        "python.exe" if os.name == "nt" else "python"
    )


def _unchanged(manifest: dict[str, Any], home: Path, tag: str) -> dict[str, Any] | None:
    """The manifest, marked `unchanged`, when `tag` is already installed and intact."""
    venv_py = _venv_python(home / "runtime" / "versions" / tag / "venv")
    if manifest.get("version") == tag and (venv_py.exists() or venv_py.is_symlink()):
        return {**manifest, "unchanged": True}
    return None


def update_atlas(
    *,
    version: str | None = None,
    channel: str | None = None,
    repo: str | None = None,
    atlas_home: Path | None = None,
    bin_dir: Path | None = None,
    release_base_url: str | None = None,
) -> dict[str, Any]:
    """Download, SHA-256 verify, and atomically install an Atlas release wheel."""
    home = (atlas_home or default_atlas_home()).expanduser()
    dest_bin = (bin_dir or default_bin_dir()).expanduser()
    manifest = read_install_manifest(home)
    eff_channel = (
        channel
        or os.environ.get("ATLAS_CHANNEL", "").strip()
        or str(manifest.get("channel") or "").strip()
        or "stable"
    ).lower()
    if eff_channel not in _ALLOWED_CHANNELS:
        raise ValueError(
            f"Unsupported release channel '{eff_channel}' (expected 'stable' or 'nightly')"
        )
    eff_repo = (
        repo
        or os.environ.get("ATLAS_REPO", "").strip()
        or str(manifest.get("repo") or "").strip()
        or DEFAULT_REPO
    )
    eff_base = release_base_url or os.environ.get("ATLAS_RELEASE_BASE_URL", "").strip() or None
    if version and (same := _unchanged(manifest, home, _validate_tag(version))) is not None:
        return same  # never delete the runtime Atlas is running from

    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            tag = (
                _validate_tag(version)
                if version
                else _resolve_latest_tag(
                    client,
                    repo=eff_repo,
                    channel=eff_channel,
                    release_base_url=eff_base,
                )
            )
            if (same := _unchanged(manifest, home, tag)) is not None:
                return same
            dl_base = (
                f"{eff_base.rstrip('/')}/releases/download/{tag}"
                if eff_base
                else f"https://github.com/{eff_repo}/releases/download/{tag}"
            )
            sums_resp = client.get(f"{dl_base}/SHA256SUMS.txt")
            sums_resp.raise_for_status()
            sums = parse_sha256sums(sums_resp.text)
            wheels = sorted(name for name in sums if name.endswith(".whl"))
            if not wheels:
                raise ValueError(f"No .whl entry found in {dl_base}/SHA256SUMS.txt")
            wheel_name = wheels[0]
            expected_sha = sums[wheel_name]

            with tempfile.TemporaryDirectory(prefix="atlas-update-") as tmpdir:
                wheel_path = Path(tmpdir) / wheel_name
                whl_resp = client.get(f"{dl_base}/{wheel_name}")
                whl_resp.raise_for_status()
                wheel_path.write_bytes(whl_resp.content)
                if not verify_sha256(wheel_path, expected_sha):
                    raise ValueError(
                        f"SHA-256 checksum mismatch for {wheel_name} (expected {expected_sha})"
                    )

                constraint_args: list[str] = []
                if "requirements.lock.txt" in sums:
                    lock_path = Path(tmpdir) / "requirements.lock.txt"
                    lock_resp = client.get(f"{dl_base}/requirements.lock.txt")
                    lock_resp.raise_for_status()
                    lock_path.write_bytes(lock_resp.content)
                    if not verify_sha256(lock_path, sums["requirements.lock.txt"]):
                        raise ValueError("SHA-256 checksum mismatch for requirements.lock.txt")
                    constraint_args = ["-c", str(lock_path)]

                versions_dir = home / "runtime" / "versions"
                version_dir = versions_dir / tag
                venv_dir = version_dir / "venv"
                build_python = _base_python(venv_dir)  # before the old venv is removed
                if venv_dir.exists():
                    shutil.rmtree(venv_dir)
                version_dir.mkdir(parents=True, exist_ok=True)

                uv_exe = _find_uv(home)
                if uv_exe:
                    subprocess.run(
                        [uv_exe, "venv", "--python", build_python, str(venv_dir)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    venv_bin = venv_dir / ("Scripts" if os.name == "nt" else "bin")
                    venv_py = venv_bin / ("python.exe" if os.name == "nt" else "python")
                    subprocess.run(
                        [
                            uv_exe,
                            "pip",
                            "install",
                            "--python",
                            str(venv_py),
                            *constraint_args,
                            str(wheel_path),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                else:
                    subprocess.run(
                        [build_python, "-m", "venv", str(venv_dir)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    venv_bin = venv_dir / ("Scripts" if os.name == "nt" else "bin")
                    venv_py = venv_bin / ("python.exe" if os.name == "nt" else "python")
                    subprocess.run(
                        [
                            str(venv_py),
                            "-m",
                            "pip",
                            "install",
                            *constraint_args,
                            str(wheel_path),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )

                for cmd_name in ("atlas", "lungisi"):
                    candidate = venv_bin / cmd_name
                    if candidate.exists():
                        _atomic_symlink(candidate, dest_bin / cmd_name)

                new_manifest: dict[str, Any] = {
                    "version": tag,
                    "channel": eff_channel,
                    "method": "uv-venv" if uv_exe else "python-venv",
                    "repo": eff_repo,
                    "wheel": wheel_name,
                    "wheel_sha256": expected_sha,
                    "bin_dir": str(dest_bin),
                    "installed_at": datetime.now(UTC).isoformat(),
                }
                home.mkdir(parents=True, exist_ok=True)
                install_manifest_path(home).write_text(
                    json.dumps(new_manifest, indent=2) + "\n", encoding="utf-8"
                )
                _prune_old_versions(versions_dir, keep_tag=tag)
                return new_manifest
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Release download failed: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"Failed installing runtime: {detail}") from exc
    except OSError as exc:
        raise RuntimeError(f"Filesystem error during update: {exc}") from exc


def uninstall_atlas(
    *,
    atlas_home: Path | None = None,
    bin_dir: Path | None = None,
    purge: bool = False,
) -> list[Path]:
    """Remove standalone Atlas symlinks and runtime; preserve dev links & user data."""
    home = (atlas_home or default_atlas_home()).expanduser()
    dest_bin = (bin_dir or default_bin_dir()).expanduser()
    if purge and home.exists():
        _assert_safe_purge_dir(home)

    removed: list[Path] = []
    for cmd_name in ("atlas", "lungisi"):
        link = dest_bin / cmd_name
        if link.is_symlink() and _is_managed_symlink(link, home):
            link.unlink()
            removed.append(link)

    runtime_dir = home / "runtime"
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir, ignore_errors=True)
        removed.append(runtime_dir)

    manifest_file = install_manifest_path(home)
    if manifest_file.is_file():
        manifest_file.unlink()
        removed.append(manifest_file)

    if purge and home.exists():
        shutil.rmtree(home, ignore_errors=True)
        removed.append(home)

    return removed
