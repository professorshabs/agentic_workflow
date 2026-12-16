"""Clipboard & OSC 52 helpers with restrictive backup file permissions."""

from __future__ import annotations

import base64
import contextlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from atlas.state_paths import project_state_dir


@dataclass(frozen=True)
class CopyResult:
    """Result of copying text via native clipboard, OSC 52, and backup file."""

    route: str
    backup_path: Path


# Terminals cap OSC 52 payloads (tmux and xterm at about 100 KB); larger ones are dropped
# silently, so Atlas doesn't claim a copy it can't make.
MAX_OSC52_BYTES = 100_000


def write_private_text(
    path: Path, text: str, *, root: Path | None = None, force_private: bool = True
) -> None:
    """Write `text` to `path` without following a symlink there.

    - With `root`, the folder that really holds the file must be inside `root`, so a cloned
      repo's `.atlas -> ~/` link can't redirect the write.
    - New files are created `0600`. An existing file keeps its mode unless `force_private`.
    """
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    real_parent = parent.resolve()
    if root is not None and not real_parent.is_relative_to(root.resolve()):
        raise ValueError(f"Refusing to write {path}: its folder resolves outside {root}.")
    target = real_parent / path.name
    existed = os.path.lexists(target)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target, flags, 0o600)
    except OSError as exc:
        if target.is_symlink():
            raise ValueError(f"Refusing to write {path}: it is a symlink.") from exc
        raise
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        if force_private or not existed:
            with contextlib.suppress(OSError):
                os.fchmod(fh.fileno(), 0o600)
        fh.write(text)


def _write_0600(path: Path, text: str) -> None:
    """Backwards-compatible name: a private, no-follow write."""
    write_private_text(path, text)


def _native_clipboard_cmd() -> tuple[str, list[str]] | None:
    if sys.platform == "darwin":
        exe = shutil.which("pbcopy")
        if exe:
            return ("pbcopy", [exe])
    for name, argv in (
        ("wl-copy", ["wl-copy"]),
        ("xclip", ["xclip", "-selection", "clipboard"]),
        ("xsel", ["xsel", "--clipboard", "--input"]),
    ):
        exe = shutil.which(name)
        if exe:
            return (name, [exe, *argv[1:]])
    return None


def detect_clipboard_route() -> str:
    """Return human-readable summary of available clipboard routes."""
    routes: list[str] = []
    native = _native_clipboard_cmd()
    if native is not None:
        routes.append(native[0])
    if os.environ.get("ATLAS_NO_OSC52") != "1":
        routes.append("osc52")
    return "+".join(routes) if routes else "file-only"


def copy_text(
    text: str,
    *,
    workspace: Path,
    osc_stream: TextIO | None = None,
) -> CopyResult:
    """Copy `text` via native clipboard + gated OSC 52, always writing a `0600` backup."""
    env_backup = os.environ.get("ATLAS_COPY_FILE", "").strip()
    if env_backup:
        backup_path = Path(env_backup).expanduser()
        write_private_text(backup_path, text, root=None)
    else:
        state_dir = project_state_dir(workspace, create=True)
        backup_path = state_dir / "last-copy.txt"
        write_private_text(backup_path, text, root=state_dir)

    routes: list[str] = []
    native = _native_clipboard_cmd()
    if native is not None:
        route_name, argv = native
        try:
            proc = subprocess.run(
                argv,
                input=text.encode("utf-8"),
                check=False,
                timeout=5.0,
            )
            if proc.returncode == 0:
                routes.append(route_name)
        except Exception:
            pass

    osc_disabled = os.environ.get("ATLAS_NO_OSC52") == "1"
    want_osc = osc_stream is not None or (
        not routes
        or bool(
            os.environ.get("SSH_TTY")
            or os.environ.get("SSH_CONNECTION")
            or os.environ.get("TMUX")
        )
    )
    if not osc_disabled and want_osc:
        stream = (
            osc_stream
            if osc_stream is not None
            else (sys.stdout if sys.stdout.isatty() else None)
        )
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        if stream is not None and len(encoded) > MAX_OSC52_BYTES:
            routes.append("osc52-skipped(too large)")
        elif stream is not None:
            with contextlib.suppress(Exception):
                stream.write(f"\x1b]52;c;{encoded}\x07")
                stream.flush()
                routes.append("osc52")

    copied = [r for r in routes if not r.startswith("osc52-skipped")]
    route_label = "+".join(routes) if copied else "backup-only" + (
        f" ({routes[0]})" if routes else ""
    )
    return CopyResult(route=route_label, backup_path=backup_path)
