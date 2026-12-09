"""Trusted folders (docs/FOLDER_TRUST_DESIGN.md).

In a trusted folder, Claude Code and agy chat turns work in the folder itself, with the
session's rights, instead of in a per-turn copy. The list lives in
`~/.atlas/trusted-folders.json` (`ATLAS_TRUST_FILE` overrides the path); a folder is trusted
when it or one of its parents is listed.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from atlas.local_bootstrap import atlas_home


def default_trust_path() -> Path:
    override = os.environ.get("ATLAS_TRUST_FILE", "").strip()
    return Path(override).expanduser() if override else atlas_home() / "trusted-folders.json"


class TrustStore:
    """Read and change the trusted-folder list."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else default_trust_path()

    def folders(self) -> list[Path]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        items = raw.get("trusted") if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return []
        resolved: list[Path] = []
        for p in items:
            if not isinstance(p, str) or not p.strip():
                continue
            try:
                resolved.append(Path(p.strip()).expanduser().resolve())
            except (OSError, RuntimeError):
                continue
        return resolved

    def trusted_root(self, folder: Path) -> Path | None:
        """The listed folder that makes `folder` trusted, or None."""
        target = folder.expanduser().resolve()
        for root in self.folders():
            if target == root or root in target.parents:
                return root
        return None

    def is_trusted(self, folder: Path) -> bool:
        return self.trusted_root(folder) is not None

    def trust(self, folder: Path) -> Path:
        target = folder.expanduser().resolve()
        if target == Path(target.anchor) or target == Path.home().resolve():
            raise ValueError(
                f"Won't trust {target}: trust a project folder, not the whole disk or home folder."
            )
        current = self.folders()
        if target not in current:
            self._save([*current, target])
        return target

    def untrust(self, folder: Path) -> bool:
        """Remove `folder` (and any listed folder inside it); True if something was removed."""
        target = folder.expanduser().resolve()
        current = self.folders()
        kept = [p for p in current if not (p == target or target in p.parents)]
        if len(kept) == len(current):
            return False
        self._save(kept)
        return True

    def _save(self, folders: list[Path]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = json.dumps({"trusted": [str(p) for p in folders]}, indent=2) + "\n"
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".trust-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


__all__ = ["TrustStore", "default_trust_path"]
