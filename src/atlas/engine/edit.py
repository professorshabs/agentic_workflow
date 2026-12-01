"""Safe file edits: unique-match cascade, atomic writes and undo (ADR 0002 A1).

`resolve_unique_edit` never guesses. Each stage of the cascade must find exactly one
match before anything is replaced, and an ambiguous `old_text` is an error that names
how many places it matched:

1. `exact`: the literal substring;
2. `trimmed_trailing`: line by line, ignoring trailing whitespace;
3. `indent_normalized`: line by line, ignoring indentation; `new_text` is re-indented to
   the indentation found in the file;
4. `whitespace_collapsed`: line by line, treating any run of spaces/tabs as one space.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from atlas.engine.base import EngineModel


class EditMatchStage(StrEnum):
    EXACT = "exact"
    TRIMMED_TRAILING = "trimmed_trailing"
    INDENT_NORMALIZED = "indent_normalized"
    WHITESPACE_COLLAPSED = "whitespace_collapsed"


class EditResolution(EngineModel):
    new_content: str
    stage: EditMatchStage
    matched_line_start: int
    matched_line_end: int


class EditError(ValueError):
    """`old_text` matched nothing, or more than one place, or the edit is invalid."""


_LEADING_WS = re.compile(r"^[ \t]*")
_INNER_WS = re.compile(r"[ \t]+")

_LINE_NORMALIZERS: list[tuple[EditMatchStage, Callable[[str], str]]] = [
    (EditMatchStage.TRIMMED_TRAILING, lambda line: line.rstrip()),
    (EditMatchStage.INDENT_NORMALIZED, lambda line: line.strip()),
    (EditMatchStage.WHITESPACE_COLLAPSED, lambda line: _INNER_WS.sub(" ", line.strip())),
]


def _indent(line: str) -> str:
    match = _LEADING_WS.match(line)
    return match.group(0) if match else ""


def _first_nonblank(lines: list[str]) -> str | None:
    return next((ln for ln in lines if ln.strip()), None)


def _reindent(new_lines: list[str], given_indent: str, file_indent: str) -> list[str]:
    if given_indent == file_indent:
        return new_lines
    out = []
    for line in new_lines:
        if not line.strip():
            out.append(line)
        elif line.startswith(given_indent):
            out.append(file_indent + line[len(given_indent) :])
        else:
            out.append(line)
    return out


def _closest_hint(original: str, old_text: str) -> str:
    first = _first_nonblank(old_text.splitlines()) or old_text
    lines = original.splitlines()
    stripped = [ln.strip() for ln in lines]
    best = difflib.get_close_matches(first.strip(), stripped, n=1, cutoff=0.6)
    if not best:
        return "Read the file again and copy the exact text you want to replace."
    line_no = stripped.index(best[0]) + 1
    return f"Closest line is {line_no}: {lines[line_no - 1].strip()[:120]!r}."


def _line_windows(
    orig_lines: list[str], old_lines: list[str], norm: Callable[[str], str]
) -> list[int]:
    width = len(old_lines)
    if width == 0 or width > len(orig_lines):
        return []
    target = [norm(ln) for ln in old_lines]
    normalized = [norm(ln.rstrip("\r\n")) for ln in orig_lines]
    return [i for i in range(len(orig_lines) - width + 1) if normalized[i : i + width] == target]


def resolve_unique_edit(
    original: str, old_text: str, new_text: str, *, allow_fuzzy: bool = True
) -> EditResolution:
    """Replace exactly one occurrence of `old_text`, or raise `EditError`."""
    if not isinstance(old_text, str) or not old_text:
        raise EditError("'old_text' must be a non-empty string.")
    if not isinstance(new_text, str):
        raise EditError("'new_text' must be a string.")

    count = original.count(old_text)
    if count == 1:
        idx = original.index(old_text)
        start = original[:idx].count("\n") + 1
        return EditResolution(
            new_content=original.replace(old_text, new_text, 1),
            stage=EditMatchStage.EXACT,
            matched_line_start=start,
            matched_line_end=start + old_text.count("\n"),
        )
    if count > 1:
        raise EditError(
            f"old_text matches {count} places; include more surrounding lines so it is unique."
        )
    if not allow_fuzzy:
        raise EditError(f"old_text not found. {_closest_hint(original, old_text)}")

    orig_lines = original.splitlines(keepends=True)
    old_lines = old_text.strip("\r\n").splitlines()
    for stage, norm in _LINE_NORMALIZERS:
        hits = _line_windows(orig_lines, old_lines, norm)
        if len(hits) > 1:
            raise EditError(
                f"old_text matches {len(hits)} places (ignoring whitespace); include more "
                "surrounding lines so it is unique."
            )
        if not hits:
            continue
        i = hits[0]
        matched = orig_lines[i : i + len(old_lines)]
        new_lines = new_text.strip("\r\n").splitlines() if new_text.strip("\r\n") else []
        if stage is not EditMatchStage.TRIMMED_TRAILING:
            given = _first_nonblank(old_lines)
            found = _first_nonblank([ln.rstrip("\r\n") for ln in matched])
            if given is not None and found is not None:
                new_lines = _reindent(new_lines, _indent(given), _indent(found))
        newline = "\r\n" if matched[-1].endswith("\r\n") else "\n"
        block = newline.join(new_lines)
        if matched[-1].endswith(("\n", "\r\n")) and new_lines:
            block += newline
        new_content = "".join(orig_lines[:i]) + block + "".join(orig_lines[i + len(matched) :])
        return EditResolution(
            new_content=new_content,
            stage=stage,
            matched_line_start=i + 1,
            matched_line_end=i + len(matched),
        )
    raise EditError(f"old_text not found. {_closest_hint(original, old_text)}")


def is_decodable_text(raw: bytes) -> bool:
    """True for text in UTF-8, UTF-16 (with BOM) or mostly-printable Latin-1; False for binary."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            raw.decode("utf-16")
            return True
        except UnicodeDecodeError:
            return False
    sample = raw[:8192]
    if b"\x00" in sample:
        return False
    controls = sum(1 for b in sample if b < 0x20 and b not in (8, 9, 10, 12, 13, 27))
    if controls / max(1, len(sample)) >= 0.05:
        return False
    # Few control bytes and no NUL: UTF-8, or Latin-1 (which decodes any byte).
    return True


def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    """Write via a sibling temp file and `os.replace`, keeping the file's permissions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    mode = path.stat().st_mode & 0o7777 if path.exists() else None
    try:
        with open(tmp, "w", encoding=encoding, newline="") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class FileHistoryManager:
    """Disk-backed snapshots before each edit, so `undo_edit` can step back."""

    def __init__(self, history_dir: Path, *, max_history_per_file: int = 5) -> None:
        self.history_dir = Path(history_dir)
        self.max_history_per_file = max(1, int(max_history_per_file))

    def _key_dir(self, path: Path) -> Path:
        key = hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:24]
        return self.history_dir / key

    def _snapshots(self, path: Path) -> list[Path]:
        key_dir = self._key_dir(path)
        if not key_dir.is_dir():
            return []
        return sorted(key_dir.glob("*.snap"))

    def record(self, path: Path, content: str) -> None:
        key_dir = self._key_dir(path)
        key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        (key_dir / "path.json").write_text(
            json.dumps({"path": str(Path(path).resolve())}), encoding="utf-8"
        )
        snap = key_dir / f"{time.time_ns():020d}.snap"
        snap.write_text(content, encoding="utf-8", newline="")
        for old in self._snapshots(path)[: -self.max_history_per_file]:
            old.unlink(missing_ok=True)

    def depth(self, path: Path) -> int:
        return len(self._snapshots(path))

    def undo(self, path: Path) -> str:
        """Pop and return the newest snapshot of `path`. Raises `EditError` when none."""
        snaps = self._snapshots(path)
        if not snaps:
            raise EditError(f"No earlier version of {Path(path).name} to restore.")
        latest = snaps[-1]
        with open(latest, encoding="utf-8", newline="") as fh:
            content = fh.read()
        latest.unlink()
        return content


__all__ = [
    "EditError",
    "EditMatchStage",
    "EditResolution",
    "FileHistoryManager",
    "atomic_write_text",
    "is_decodable_text",
    "resolve_unique_edit",
]
