"""Portable version-pinned skill packs (install, sync, update, remove, export)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atlas.engine.policy import is_sensitive_relative_path
from atlas.skills import _read_plugin_meta, discover_skills
from atlas.state_paths import atlas_home, skills_dir, skills_manifest_path

_PACK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_SHORTHAND_RE = re.compile(r"^([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+?)(?:@([^@]+))?$")
_IGNORED_NAMES = frozenset({".git", ".DS_Store", ".mypy_cache", "__pycache__"})
_EXPORT_SKIP_DIRS = frozenset({".git", ".mypy_cache", "__pycache__", "usage"})
_EXTERNAL_PLUGIN_MARKERS = ("/.gemini/config/plugins/", "/.claude/plugins/")


def _validate_pack_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or ".." in cleaned or not _PACK_NAME_RE.match(cleaned):
        raise ValueError(f"Invalid pack name: {name!r}")
    return cleaned


def _validate_ref(ref: str) -> str:
    cleaned = ref.strip()
    if not cleaned or ".." in cleaned or cleaned.startswith("-") or not _REF_RE.match(cleaned):
        raise ValueError(f"Invalid git ref: {ref!r}")
    return cleaned


def parse_pack_source(
    source: str,
    *,
    ref: str | None = None,
    name: str | None = None,
) -> tuple[str, str, str | None]:
    """Normalize `(source, ref, name)` into `(clone_url_or_path, pack_name, validated_ref)`."""
    raw = source.strip()
    if not raw:
        raise ValueError("Skill pack source must be non-empty.")

    parsed_ref = _validate_ref(ref) if ref is not None and ref.strip() else None
    derived_name: str | None = None
    url = raw

    local_path = Path(raw).expanduser()
    if local_path.exists():
        resolved_local = local_path.resolve()
        url = str(resolved_local)
        derived_name = resolved_local.name.removesuffix(".git")
    elif raw.startswith(("https://", "http://", "git@", "ssh://", "file://")):
        tail = raw.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
        derived_name = tail.removesuffix(".git")
    else:
        match = _SHORTHAND_RE.match(raw)
        if not match:
            raise ValueError(
                f"Unsupported skill pack source {source!r} "
                "(use owner/repo[@ref], git URL, or local path)."
            )
        owner, repo, at_ref = match.group(1), match.group(2), match.group(3)
        repo_clean = repo.removesuffix(".git")
        _validate_pack_name(owner)
        _validate_pack_name(repo_clean)
        url = f"https://github.com/{owner}/{repo_clean}.git"
        derived_name = repo_clean
        if at_ref:
            validated_at = _validate_ref(at_ref)
            if parsed_ref is not None and parsed_ref != validated_at:
                raise ValueError(
                    f"Conflicting refs: source specifies @{validated_at} and ref={parsed_ref}."
                )
            parsed_ref = validated_at

    pack_name = _validate_pack_name(name if name is not None else (derived_name or ""))
    return url, pack_name, parsed_ref


def read_packs_manifest() -> dict[str, dict[str, Any]]:
    """Read `<atlas_home>/skills/manifest.json` (returns `{}` when absent)."""
    path = skills_manifest_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def write_packs_manifest(data: Mapping[str, Mapping[str, Any]]) -> Path:
    """Atomically write `<atlas_home>/skills/manifest.json` with mode `0o600`."""
    root = skills_dir(create=True)
    target = root / "manifest.json"
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            with contextlib.suppress(OSError):
                os.fchmod(fh.fileno(), 0o600)
            json.dump(dict(data), fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return target


def _copy_tree_no_escape(
    src: Path,
    dst: Path,
    *,
    dereference_internal: bool = False,
    skip_sensitive: bool = False,
    skipped_sensitive: list[str] | None = None,
    _root: Path | None = None,
    _rel_prefix: Path = Path("."),
    _ancestors: frozenset[Path] = frozenset(),
) -> None:
    """Copy `src` to `dst`, ignoring junk and rejecting escaping, broken, or cyclic symlinks.

    When `skip_sensitive=True`, files/directories (and internal symlinks targeting them) that
    match `is_sensitive_relative_path` are excluded and recorded in `skipped_sensitive`.
    """
    resolved_src = src.resolve()
    root = _root if _root is not None else resolved_src
    if resolved_src in _ancestors:
        raise ValueError(f"Symlink cycle detected in skill pack: {src}")
    ancestors = _ancestors | {resolved_src}
    dst.mkdir(parents=True, exist_ok=True, mode=0o700)
    for dirpath, dirnames, filenames in os.walk(resolved_src, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(resolved_src)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in _IGNORED_NAMES:
                continue
            rel_entry = (_rel_prefix / rel_dir / dname).as_posix()
            if skip_sensitive and is_sensitive_relative_path(rel_entry):
                if skipped_sensitive is not None:
                    skipped_sensitive.append(rel_entry)
                continue
            dpath = current / dname
            if dpath.is_symlink():
                if not dpath.exists():
                    raise ValueError(f"Broken symlink in skill pack: {dpath}")
                real = dpath.resolve()
                if real != root and root not in real.parents:
                    raise ValueError(f"Refusing escaping symlink in skill pack: {dpath} -> {real}")
                if real in ancestors:
                    raise ValueError(f"Symlink cycle detected in skill pack: {dpath} -> {real}")
                real_rel = real.relative_to(root).as_posix()
                if skip_sensitive and real_rel != "." and is_sensitive_relative_path(real_rel):
                    if skipped_sensitive is not None:
                        skipped_sensitive.append(rel_entry)
                    continue
                if dereference_internal and real.is_dir():
                    _copy_tree_no_escape(
                        real,
                        dst / rel_dir / dname,
                        dereference_internal=True,
                        skip_sensitive=skip_sensitive,
                        skipped_sensitive=skipped_sensitive,
                        _root=root,
                        _rel_prefix=_rel_prefix / rel_dir / dname,
                        _ancestors=ancestors,
                    )
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        target_dir = dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for fname in sorted(filenames):
            if fname in _IGNORED_NAMES:
                continue
            rel_entry = (_rel_prefix / rel_dir / fname).as_posix()
            if skip_sensitive and is_sensitive_relative_path(rel_entry):
                if skipped_sensitive is not None:
                    skipped_sensitive.append(rel_entry)
                continue
            fpath = current / fname
            if fpath.is_symlink():
                if not fpath.exists():
                    raise ValueError(f"Broken symlink in skill pack: {fpath}")
                real = fpath.resolve()
                if real != root and root not in real.parents:
                    raise ValueError(f"Refusing escaping symlink in skill pack: {fpath} -> {real}")
                real_rel = real.relative_to(root).as_posix()
                if skip_sensitive and real_rel != "." and is_sensitive_relative_path(real_rel):
                    if skipped_sensitive is not None:
                        skipped_sensitive.append(rel_entry)
                    continue
                if dereference_internal and real.is_file():
                    shutil.copy2(real, target_dir / fname)
                continue
            if fpath.is_file():
                shutil.copy2(fpath, target_dir / fname)


def _is_git_source(source: str) -> bool:
    p = Path(source)
    if not p.exists():
        return True
    if (p / ".git").exists():
        return True
    # Bare git repository
    return (p / "HEAD").is_file() and (p / "objects").is_dir()


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _run_git(*args: str, cwd: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=_git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"git {' '.join(args[:2])} failed: {msg}")
    return proc.stdout.strip()


def _swap_into_place(staged: Path, target: Path, *, backup_dir: Path) -> None:
    backup: Path | None = None
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked pack path: {target}")
    if target.exists():
        backup = backup_dir / "previous"
        target.rename(backup)
    try:
        staged.rename(target)
    except BaseException:
        if backup is not None and backup.exists():
            backup.rename(target)
        raise


def install_skill_pack(
    source: str,
    *,
    ref: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Install (or replace) a managed skill pack under `<atlas_home>/skills/<name>/`."""
    url, pack_name, parsed_ref = parse_pack_source(source, ref=ref, name=name)
    root = skills_dir(create=True)
    target = root / pack_name
    stage_parent = Path(tempfile.mkdtemp(prefix=f".stage-{pack_name}-", dir=root))
    try:
        stage_clean = stage_parent / "clean"
        commit: str | None = None
        if _is_git_source(url):
            stage_git = stage_parent / "git"
            _run_git("clone", "--no-checkout", "--", url, str(stage_git))
            checkout_ref = parsed_ref or "HEAD"
            if checkout_ref.startswith("-"):
                raise ValueError(f"Invalid git ref: {checkout_ref!r}")
            _run_git("-C", str(stage_git), "checkout", "--detach", checkout_ref)
            commit = _run_git("-C", str(stage_git), "rev-parse", "HEAD")
            _copy_tree_no_escape(stage_git, stage_clean)
        else:
            if parsed_ref is not None:
                raise ValueError(
                    f"Cannot pin ref {parsed_ref!r} on non-git local directory {source!r}."
                )
            _copy_tree_no_escape(Path(url), stage_clean)

        found = discover_skills([stage_clean])
        if not found:
            raise ValueError(f"No SKILL.md skills found in pack {source!r}.")

        plugin_name, plugin_version = _read_plugin_meta(stage_clean)
        _swap_into_place(stage_clean, target, backup_dir=stage_parent)
    finally:
        shutil.rmtree(stage_parent, ignore_errors=True)

    record: dict[str, Any] = {
        "name": pack_name,
        "plugin_name": plugin_name or pack_name,
        "source": url,
        "ref": parsed_ref,
        "commit": commit,
        "version": plugin_version,
        "installed_at": datetime.now(UTC).isoformat(),
        "skills": sorted(found.keys()),
    }
    manifest = read_packs_manifest()
    manifest[pack_name] = record
    write_packs_manifest(manifest)
    return record


def update_skill_pack(
    name: str,
    *,
    ref: str | None = None,
    latest: bool = False,
) -> dict[str, Any]:
    """Atomically update an installed skill pack to a pinned ref (or default branch if `latest`)."""
    pack_name = _validate_pack_name(name)
    manifest = read_packs_manifest()
    existing = manifest.get(pack_name)
    if existing is None:
        raise ValueError(f"Skill pack {pack_name!r} is not installed.")
    if ref is not None and latest:
        raise ValueError("Pass either --ref or --latest, not both.")
    if ref is None and not latest:
        raise ValueError(
            "Pass --ref <tag-or-sha> to pin an update, or --latest to track the default branch."
        )
    stored_src = str(existing["source"])
    if stored_src.startswith("/") and not Path(stored_src).exists():
        raise FileNotFoundError(f"Source directory not found: {stored_src}")
    target_ref = None if latest else ref
    return install_skill_pack(stored_src, ref=target_ref, name=pack_name)


def remove_skill_pack(name: str) -> bool:
    """Remove a managed skill pack directory and its manifest entry."""
    pack_name = _validate_pack_name(name)
    home = atlas_home()
    root = skills_dir()
    if home.is_symlink() or root.is_symlink():
        raise ValueError(f"Refusing to remove pack through symlinked directory: {root}")
    manifest = read_packs_manifest()
    target = root / pack_name
    existed = pack_name in manifest or target.exists() or target.is_symlink()
    if target.is_symlink():
        raise ValueError(f"Refusing to remove symlinked pack path: {target}")
    if target.is_file():
        raise ValueError(f"Refusing to remove unexpected file at pack path: {target}")
    if target.is_dir():
        real_root = root.resolve()
        real_target = target.resolve()
        if real_target == real_root or real_root not in real_target.parents:
            raise ValueError(f"Refusing to remove path outside skills dir: {target}")
        shutil.rmtree(target)
    if pack_name in manifest:
        manifest.pop(pack_name)
        write_packs_manifest(manifest)
    return existed


def sync_skill_packs(packs_cfg: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every pack declared in `skills.packs` is installed at its declared ref."""
    manifest = read_packs_manifest()
    root = skills_dir()
    results: list[dict[str, Any]] = []
    for entry in packs_cfg:
        raw_source = str(entry.get("source") or entry.get("repo") or "").strip()
        raw_name = str(entry["name"]).strip() if entry.get("name") else None
        raw_ref = str(entry["ref"]).strip() if entry.get("ref") else None
        url, pack_name, parsed_ref = parse_pack_source(raw_source, ref=raw_ref, name=raw_name)
        current = manifest.get(pack_name)
        installed_dir = root / pack_name
        if (
            current is not None
            and installed_dir.is_dir()
            and current.get("source") == url
            and current.get("ref") == parsed_ref
        ):
            results.append({"name": pack_name, "status": "up_to_date", **current})
            continue
        status = "updated" if current is not None else "installed"
        rec = install_skill_pack(url, ref=parsed_ref, name=pack_name)
        manifest[pack_name] = rec
        results.append({"name": pack_name, "status": status, **rec})
    return results


def pack_sync_status(packs_cfg: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare configured `skills.packs` against installed manifest without mutating disk."""
    manifest = read_packs_manifest()
    root = skills_dir()
    rows: list[dict[str, Any]] = []
    for entry in packs_cfg:
        raw_source = str(entry.get("source") or entry.get("repo") or "").strip()
        raw_name = str(entry["name"]).strip() if entry.get("name") else None
        raw_ref = str(entry["ref"]).strip() if entry.get("ref") else None
        try:
            url, pack_name, parsed_ref = parse_pack_source(raw_source, ref=raw_ref, name=raw_name)
        except ValueError as exc:
            rows.append({"name": raw_name or raw_source, "status": "invalid", "detail": str(exc)})
            continue
        current = manifest.get(pack_name)
        if current is None or not (root / pack_name).is_dir():
            rows.append({"name": pack_name, "status": "missing", "ref": parsed_ref})
        elif current.get("source") != url or current.get("ref") != parsed_ref:
            rows.append(
                {
                    "name": pack_name,
                    "status": "drifted",
                    "installed_ref": current.get("ref"),
                    "expected_ref": parsed_ref,
                }
            )
        else:
            rows.append(
                {
                    "name": pack_name,
                    "status": "synced",
                    "ref": current.get("ref"),
                    "commit": current.get("commit"),
                }
            )
    return rows


def _is_external_plugin_symlink(entry: Path) -> bool:
    if not entry.is_symlink():
        return False
    try:
        resolved = entry.resolve().as_posix()
    except OSError:
        return False
    return any(marker in resolved for marker in _EXTERNAL_PLUGIN_MARKERS)


def export_skill_pack(
    src_dir: Path,
    out_dir: Path,
    *,
    name: str = "atlas-skills",
    version: str = "0.1.0",
    include_external: bool = False,
) -> dict[str, Any]:
    """Export a skills folder into a clean, self-contained plugin repository layout."""
    pack_name = _validate_pack_name(name)
    src = Path(src_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source skills directory not found: {src}")
    if out == src or src in out.parents:
        raise ValueError("Output directory must be outside the source skills directory.")

    skills_out = out / "skills"
    skills_out.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []
    skipped_external: list[str] = []
    skipped_sensitive: list[str] = []

    for entry in sorted(src.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name in _EXPORT_SKIP_DIRS:
            continue
        if entry.is_symlink() and not entry.exists():
            continue
        if not entry.is_dir():
            continue
        if not (entry / "SKILL.md").is_file():
            continue
        if _is_external_plugin_symlink(entry) and not include_external:
            skipped_external.append(entry.name)
            continue
        target = skills_out / entry.name
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        skill_skipped: list[str] = []
        _copy_tree_no_escape(
            entry.resolve(),
            target,
            dereference_internal=True,
            skip_sensitive=True,
            skipped_sensitive=skill_skipped,
        )
        skipped_sensitive.extend(f"{entry.name}/{rel}" for rel in skill_skipped)
        exported.append(entry.name)

    plugin_meta = {
        "name": pack_name,
        "version": version,
        "description": f"Portable Atlas / Claude Code / agy skills pack ({pack_name}).",
        "skills": "./skills",
    }
    meta_text = json.dumps(plugin_meta, indent=2) + "\n"
    (out / "plugin.json").write_text(meta_text, encoding="utf-8")
    claude_meta_dir = out / ".claude-plugin"
    claude_meta_dir.mkdir(parents=True, exist_ok=True)
    (claude_meta_dir / "plugin.json").write_text(meta_text, encoding="utf-8")

    return {
        "out_dir": str(out),
        "name": pack_name,
        "version": version,
        "exported": exported,
        "skipped_external": skipped_external,
        "skipped_sensitive": skipped_sensitive,
        "publish_hint": (
            f"cd {out} && git init && git add . && git commit -m 'init {pack_name} v{version}' "
            f"&& gh repo create {pack_name} --private --source=. --push"
        ),
    }


__all__ = [
    "export_skill_pack",
    "install_skill_pack",
    "pack_sync_status",
    "parse_pack_source",
    "read_packs_manifest",
    "remove_skill_pack",
    "sync_skill_packs",
    "update_skill_pack",
    "write_packs_manifest",
]
