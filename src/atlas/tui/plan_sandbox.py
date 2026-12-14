"""Sandbox builds for `/plan` (docs/PLAN_SANDBOX_DESIGN.md).

A copy of the folder Atlas was started in, kept under the session until its build passes the
plan's check and is applied (or is discarded). `plan-sandbox.json` beside it records the check
command and the start folder's file hashes when the copy was made, so a resumed session can
reattach it and an edit you made in the folder meanwhile is never overwritten silently.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from atlas.engine.edit import atomic_write_text
from atlas.harnesses.process_group import IdleTimeoutError, run_streaming_lines
from atlas.isolated_workspace import FolderChange, IsolatedWorkspace
from atlas.verify import credential_free_env, verify_app

SANDBOX_DIR = "plan-sandbox"
SANDBOX_META = "plan-sandbox.json"
# Atlas's own data in the folder (plans, approvals, lessons): never part of the build.
_ATLAS_DATA_PREFIXES = (".atlas/",)
_MAX_DIFF_CHARS = 60_000
_MAX_OUTPUT_CHARS = 6_000


@dataclass
class SandboxChanges:
    created: list[str]
    modified: list[str]
    deleted: list[str]
    conflicts: list[str]  # also changed in the start folder since the sandbox was made
    diff: str
    # Per changed file: (hash in the start folder, hash in the sandbox), None when absent.
    # The diff is cut at `_MAX_DIFF_CHARS`; this is what says nothing changed since.
    state: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)

    @property
    def files(self) -> list[str]:
        return sorted({*self.created, *self.modified, *self.deleted})


@dataclass
class CheckOutcome:
    passed: bool
    output: str  # the end of the command's output (or Atlas's checks' report)
    ran: bool = True  # False: there was nothing to check


@dataclass
class PlanSandbox:
    root: Path
    real: Path
    check: str | None
    base: dict[str, str]
    created_at: str

    @property
    def meta_path(self) -> Path:
        return self.root.parent / SANDBOX_META

    def _isolated(self) -> IsolatedWorkspace:
        return IsolatedWorkspace.attach(
            self.real, self.root, base=self.base, exclude_prefixes=_ATLAS_DATA_PREFIXES
        )

    @classmethod
    def create(cls, session_dir: Path, real: Path, check: str | None) -> PlanSandbox:
        root = session_dir / SANDBOX_DIR
        if root.is_symlink():
            root.unlink()
        # A plain copy: nothing is linked back into the real folder (a sandbox `npm install`
        # must not write into your `node_modules`).
        isolated = IsolatedWorkspace.create(
            real,
            project_copy=root,
            link_env_dirs=False,
            exclude_prefixes=_ATLAS_DATA_PREFIXES,
        )
        sandbox = cls(
            root=isolated.project_copy,
            real=isolated.project_real,
            check=check,
            base=dict(isolated.base[isolated.project_real]),
            created_at=datetime.now(UTC).isoformat(),
        )
        sandbox.save()
        return sandbox

    def save(self) -> None:
        payload = {
            "real": str(self.real),
            "check": self.check,
            "base": self.base,
            "created_at": self.created_at,
        }
        atomic_write_text(self.meta_path, json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, session_dir: Path) -> PlanSandbox | None:
        meta = session_dir / SANDBOX_META
        root = session_dir / SANDBOX_DIR
        if not meta.is_file() or not root.is_dir() or root.is_symlink():
            return None
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict) or not isinstance(raw.get("real"), str):
            return None
        base = raw.get("base")
        check = raw.get("check")
        return cls(
            root=root.resolve(),
            real=Path(raw["real"]),
            check=check if isinstance(check, str) and check.strip() else None,
            base={str(k): str(v) for k, v in base.items()} if isinstance(base, dict) else {},
            created_at=str(raw.get("created_at") or ""),
        )

    def changes(self) -> SandboxChanges:
        """What the build changed (against the folder as it was when the sandbox was made)."""
        found = self._isolated().changes(max_diff_chars=_MAX_DIFF_CHARS, against_base=True)
        if not found:
            return SandboxChanges([], [], [], [], "", {})
        ch = found[0]
        return SandboxChanges(
            created=ch.created,
            modified=ch.modified,
            deleted=ch.deleted,
            conflicts=ch.conflicts,
            diff=ch.diff_text,
            state=ch.state,
        )

    def apply(self, changes: SandboxChanges) -> str:
        """Copy the build into the start folder; returns a note about moved folders."""
        folder_change = FolderChange(
            real=self.real.resolve(),
            copy=self.root.resolve(),
            diff_text=changes.diff,
            created=changes.created,
            modified=changes.modified,
            deleted=changes.deleted,
            conflicts=changes.conflicts,
            state=changes.state,
        )
        return self._isolated().apply([folder_change], move_generated=True)

    def discard(self) -> None:
        self._isolated().cleanup()
        self.meta_path.unlink(missing_ok=True)


async def run_check(
    command: str | None, folder: Path, *, timeout_seconds: float = 1200.0
) -> CheckOutcome:
    """Run the plan's check command in `folder` (Atlas's own checks when there is none)."""
    if command is None:
        _stack, results = await verify_app(folder, timeout_seconds=min(timeout_seconds, 600.0))
        real = [r for r in results if r.name != "stack-detection"]
        if not real:
            return CheckOutcome(False, "Atlas found no tests or build to run here.", ran=False)
        failed = [r for r in real if not r.passed]
        report = "\n".join(
            f"{'PASS' if r.passed else 'FAIL'} {r.name}: {r.command}"
            + ("" if r.passed else f"\n{(r.stdout + r.stderr)[-1500:]}")
            for r in real
        )
        return CheckOutcome(not failed, report[-_MAX_OUTPUT_CHARS:])
    try:
        # No `.pyc` files: a fix turn can rewrite a module within the same second, at the same
        # size, and Python would then run the stale bytecode.
        env = {**credential_free_env(), "PYTHONDONTWRITEBYTECODE": "1"}
        rc, out, err = await run_streaming_lines(
            ["/bin/sh", "-c", command],
            env=env,
            cwd=folder,
            timeout_seconds=timeout_seconds,
            idle_timeout_seconds=min(timeout_seconds, 600.0),
        )
    except IdleTimeoutError:
        return CheckOutcome(False, "The check printed nothing for 10 minutes and was stopped.")
    except TimeoutError:
        return CheckOutcome(False, f"The check took over {timeout_seconds / 60:.0f} minutes.")
    except OSError as exc:
        return CheckOutcome(False, f"The check couldn't start: {exc}")
    output = (out + ("\n" + err if err.strip() else "")).strip()
    tail = output[-_MAX_OUTPUT_CHARS:]
    return CheckOutcome(rc == 0, f"exit code {rc}\n{tail}" if rc else tail)


__all__ = ["CheckOutcome", "PlanSandbox", "SandboxChanges", "run_check"]
