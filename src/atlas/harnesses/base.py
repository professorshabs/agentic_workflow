"""Shared harness adapter interfaces, credential scoping, and workspace diffing."""

from __future__ import annotations

import hashlib
import os
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from atlas.schemas import (
    AuthMode,
    CostSource,
    StrictModel,
    WorkspaceBuildResult,
    _validate_relative_app_path,
)
from atlas.verify import detect_stack

_WORKSPACE_IGNORED_DIRS = {
    ".agents",
    ".git",
    ".github",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
}
_SAFE_BASE_ENV_KEYS = {
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "TMPDIR",
    "TEMP",
    "TMP",
    "TERM",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
}
_SAFE_BASE_ENV_PREFIXES = ("LC_", "XDG_")

_SNAPSHOT_SECRET_DIRS = {
    ".aws",
    ".ssh",
    "certs",
    "certificates",
    "credentials",
    "private",
    "secrets",
}
_SNAPSHOT_SECRET_NAMES = {
    ".env",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "aws_credentials",
    "credentials",
    "credentials.json",
    "id_ed25519",
    "id_rsa",
    "secrets.json",
}
_SNAPSHOT_SAFE_ENV_EXAMPLES = {".env.example", ".env.sample", ".env.template", ".env.dist"}
_SNAPSHOT_SECRET_SUFFIXES = (
    ".cer",
    ".crt",
    ".der",
    ".jks",
    ".key",
    ".keystore",
    ".p12",
    ".pfx",
    ".pem",
    ".tfstate",
    ".token",
)


def _is_sensitive_snapshot_path(rel: Path) -> bool:
    """Avoid copying common credential/config files into model prompts."""
    parts = {part.casefold() for part in rel.parts}
    name = rel.name.casefold()
    if parts & _SNAPSHOT_SECRET_DIRS:
        return True
    if name in _SNAPSHOT_SAFE_ENV_EXAMPLES:
        return False
    if name in _SNAPSHOT_SECRET_NAMES or name.startswith(".env."):
        return True
    return name.endswith(_SNAPSHOT_SECRET_SUFFIXES)


class HarnessError(RuntimeError):
    """Base error raised by harness adapters.

    ``usage`` carries whatever token/cost telemetry the harness reported before it failed
    (e.g. a Claude Code run that hit ``--max-budget-usd`` was still billed), so callers can
    record the spend instead of logging the failed call as free.
    """

    def __init__(self, message: str = "", *, usage: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.usage: dict[str, Any] = dict(usage or {})


class HarnessAuthError(HarnessError):
    """Raised when a harness CLI/SDK is installed but missing valid authentication."""


class HarnessUnavailableError(HarnessError):
    """Raised when a required CLI binary, local daemon, or SDK is unavailable."""


class AuthStatus(StrictModel):
    """Pre-flight binary/SDK and live authentication status for a harness."""

    provider: str
    available: bool
    authenticated: bool
    auth_mode: AuthMode | None = None
    binary_path: str | None = None
    version: str | None = None
    details: str = ""
    login_hint: str = ""
    # Where the credential actually comes from, masked (`whoami`), e.g.
    # "subscription (claude auth login)" or "env:GEMINI_API_KEY (AIza…wxyz)".
    auth_source: str | None = None
    # Set when an environment variable silently takes precedence over the login the
    # config asks for (for example a paid API key shadowing a subscription).
    env_override_warning: str | None = None


def mask_secret(value: str | None) -> str:
    """Show only enough of a credential to recognise it: a short prefix and the last 4.

    Values shorter than 12 characters are fully masked, so a short token never leaks.
    """
    text = str(value or "").strip()
    if not text:
        return "(empty)"
    if len(text) < 12:
        return "****"
    prefix = text[:4]
    return f"{prefix}…{text[-4:]}"


def env_credential_source(name: str, environ: Mapping[str, str] | None = None) -> str | None:
    """`env:NAME (masked)` when `NAME` is set to a non-blank value, else None."""
    env = os.environ if environ is None else environ
    value = str(env.get(name) or "").strip()
    return f"env:{name} ({mask_secret(value)})" if value else None


class HarnessInvocationResult(StrictModel):
    """Normalized output and honest telemetry from a harness execution."""

    text: str
    used_model: str
    harness: str
    harness_version: str | None = None
    auth_mode: AuthMode | None = None
    elapsed_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    cost_source: CostSource = "unavailable"
    # The harness's own API-price figure when the call was not billed per token
    # (Claude Code reports `total_cost_usd` even on a subscription).
    api_cost_usd: float | None = None
    usage_reported: bool = False
    exit_code: int = 0
    resumed_fresh: bool = False


def scoped_subprocess_env(
    allowed_prefixes: tuple[str, ...] = (),
    allowed_names: set[str] | None = None,
    *,
    drop_names: set[str] | None = None,
) -> dict[str, str]:
    """Build a subprocess env exposing only baseline OS vars and one provider's credentials."""
    extra_names = allowed_names or set()
    blocked = drop_names or set()
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key in blocked:
            continue
        if (
            key in _SAFE_BASE_ENV_KEYS
            or key.startswith(_SAFE_BASE_ENV_PREFIXES)
            or key in extra_names
            or (allowed_prefixes and key.startswith(allowed_prefixes))
        ):
            env[key] = value
    return env


def _find_git_root(path: Path) -> Path | None:
    """Nearest enclosing repository, skipping product histories Atlas created itself.

    Products keep their own git history (`pipeline/fixloop.py`); the escape guard must still
    watch the repository around them, or a builder could write outside its folder unseen.
    """
    cur = path.resolve()
    for candidate in (cur, *cur.parents):
        git_dir = candidate / ".git"
        if git_dir.exists():
            if (git_dir / "atlas-product-repo").is_file():
                continue
            return candidate
    return None


def snapshot_git_status(path: Path) -> tuple[Path, set[str]] | None:
    """Capture `git status --porcelain` lines for the enclosing git repo, if inside one."""
    root = _find_git_root(path)
    if root is None:
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return root, {line for line in proc.stdout.splitlines() if len(line) > 3}
    except Exception:
        return None


_IGNORED_OUTSIDE_APP_PATHS: frozenset[str] = frozenset({"usage/ledger.jsonl"})


def find_git_changes_outside_app(app_dir: Path, before: tuple[Path, set[str]] | None) -> list[str]:
    """Return newly dirty git status paths outside `app_dir` after a workspace run."""
    if before is None:
        return []
    root, prev_lines = before
    after = snapshot_git_status(root)
    if after is None:
        return []
    _, after_lines = after
    new_lines = sorted(after_lines - prev_lines)
    if not new_lines:
        return []

    app_resolved = app_dir.resolve()
    escaped: list[str] = []
    for line in new_lines:
        raw_path = line[3:].strip()
        if " -> " in raw_path:
            raw_path = raw_path.split(" -> ", 1)[1].strip()
        cleaned = raw_path.strip('"').replace("\\", "/")
        if cleaned in _IGNORED_OUTSIDE_APP_PATHS:
            continue
        candidate = (root / cleaned).resolve()
        if candidate != app_resolved and app_resolved not in candidate.parents:
            escaped.append(raw_path)
    return escaped


def snapshot_file_hashes(
    app_dir: Path, *, skip_escaping_symlinks: bool = False, include_ignored: bool = False
) -> dict[str, str]:
    """Return `{rel_path: sha256}` for files inside `app_dir`.

    A symlink that points outside `app_dir` raises (a builder must not escape its app folder)
    unless `skip_escaping_symlinks` is set: interactive chat works in the user's own folders,
    where links to data elsewhere are normal, so it skips them instead. `include_ignored` is
    reserved for complete read-only snapshots; it includes caches and VCS metadata too.
    """
    if not app_dir.is_dir():
        return {}
    root = app_dir.resolve()
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if not include_ignored and dname in _WORKSPACE_IGNORED_DIRS:
                continue
            full_dir = cur_dir / dname
            if full_dir.is_symlink():
                target = full_dir.resolve()
                if root not in target.parents and not skip_escaping_symlinks:
                    raise ValueError(f"Symlink escapes workspace directory: {full_dir}")
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if not include_ignored and (fname == ".gitkeep" or fname in _WORKSPACE_IGNORED_DIRS):
                continue
            path = cur_dir / fname
            if path.is_symlink():
                target = path.resolve()
                if root not in target.parents and not skip_escaping_symlinks:
                    raise ValueError(f"Symlink escapes workspace directory: {path}")
                continue
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            rel_str = (
                rel.as_posix()
                if include_ignored
                else _validate_relative_app_path(rel.as_posix())
            )
            hashes[rel_str] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def workspace_signature(app_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Cheap `(path, size, mtime_ns)` fingerprint of the workspace, used to spot a stalled agent.

    Skips the same dependency/cache folders as the file hash snapshot, so installing packages
    does not count as progress.
    """
    if not app_dir.is_dir():
        return ()
    root = app_dir.resolve()
    entries: list[tuple[str, int, int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _WORKSPACE_IGNORED_DIRS]
        for fname in filenames:
            full = Path(dirpath) / fname
            try:
                st = full.stat()
            except OSError:
                continue
            entries.append((full.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns))
    return tuple(sorted(entries))


def capture_workspace_build_result(
    app_dir: Path,
    before_hashes: dict[str, str],
    *,
    summary: str,
    harness: str,
    harness_version: str | None,
    model: str,
    exit_code: int = 0,
) -> WorkspaceBuildResult:
    """Compute a path-validated file diff & snapshot after a workspace harness finishes."""
    after_hashes = snapshot_file_hashes(app_dir)
    before_keys = set(before_hashes)
    after_keys = set(after_hashes)

    created = sorted(after_keys - before_keys)
    deleted = sorted(before_keys - after_keys)
    modified = sorted(k for k in (before_keys & after_keys) if before_hashes[k] != after_hashes[k])
    snapshot = sorted(after_keys)
    stack = detect_stack(app_dir) if app_dir.is_dir() else "other"

    return WorkspaceBuildResult(
        summary=summary.strip() or f"Built application with {harness} ({model})",
        harness=harness,
        harness_version=harness_version,
        model=model,
        app_dir=str(app_dir),
        stack=stack,
        created_files=created,
        modified_files=modified,
        deleted_files=deleted,
        files_snapshot=snapshot,
        exit_code=exit_code,
    )


class HarnessAdapter(ABC):
    """Interface implemented by CLI/SDK agent harnesses."""

    provider: str

    @abstractmethod
    async def check_auth(self, auth: str | None = None) -> AuthStatus:
        """Check binary/SDK availability and live authentication status."""

    @abstractmethod
    async def run_structured(
        self,
        *,
        role: str,
        model: str,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float = 180.0,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        tools: list[str] | None = None,
        cwd: Path | None = None,
        effort: str | None = None,
    ) -> HarnessInvocationResult:
        """Execute a structured, non-mutating call returning JSON or plain text."""

    @abstractmethod
    async def run_workspace_task(
        self,
        *,
        role: str,
        model: str,
        prompt_text: str,
        app_dir: Path,
        timeout_seconds: float = 600.0,
        sandbox: bool = True,
        skill_dirs: list[Path] | None = None,
        auth: str | None = None,
        max_budget_usd: float | None = None,
        effort: str | None = None,
    ) -> tuple[WorkspaceBuildResult, HarnessInvocationResult]:
        """Execute a workspace build/edit task confined inside `app_dir`."""
