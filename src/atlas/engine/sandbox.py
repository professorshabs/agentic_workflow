"""macOS Seatbelt sandbox for model-run shell commands (ADR 0002 B3).

On macOS, `run_command` runs under `/usr/bin/sandbox-exec` with a generated profile:

- reads are allowed except credential folders under the home directory;
- writes are allowed only inside the workspace, a per-command temp folder and `/dev/null`;
- network is denied (localhost can be allowed with `allow_localhost_network`).

Seatbelt matches canonical paths (`/tmp` is `/private/tmp`, `/var` is `/private/var`),
so every path is resolved before it goes into the profile. Elsewhere (Linux CI), commands
run with the credential-free environment and the `PolicyRail` checks only.

The profile is smoke-tested once per process (`/usr/bin/true` must run under it); if
Seatbelt refuses it, Atlas logs a warning and falls back the same way.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import Field

from atlas.engine.base import EngineModel

logger = logging.getLogger("atlas.engine.sandbox")

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_SMOKE_RESULT: dict[str, bool] = {}

_SYSTEM_READ_SUBPATHS: tuple[str, ...] = (
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/Library",
    "/opt/homebrew",
    "/opt/local",
    "/etc",
    "/private/etc",
    "/dev",
    "/Applications",
    "/private/var/db",
)


class SeatbeltConfig(EngineModel):
    workspace_root: Path
    extra_read_paths: list[Path] = Field(default_factory=list)
    extra_read_files: list[Path] = Field(default_factory=list)
    auth_read_files: list[Path] = Field(default_factory=list)
    extra_write_paths: list[Path] = Field(default_factory=list)
    allow_localhost_network: bool = False
    allow_network: bool = False
    allow_workspace_write: bool = True
    restrict_reads: bool = False
    denied_read_subpaths: list[str] = Field(
        default_factory=lambda: [
            ".ssh",
            ".aws",
            ".gnupg",
            ".claude",
            ".codex",
            ".atlas",
            ".config/gcloud",
            ".kube",
            ".netrc",
            "Documents/brain/personal",
            "Library/Keychains",
        ]
    )
    home: Path | None = None


def seatbelt_available() -> bool:
    return sys.platform == "darwin" and Path(SANDBOX_EXEC).exists()


def _sb_string(path: Path | str) -> str:
    """A Seatbelt string literal (backslashes and quotes escaped)."""
    text = str(path).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _canonical(path: Path) -> Path:
    try:
        return path.expanduser().resolve()
    except OSError:
        return path.expanduser().absolute()


def build_seatbelt_profile(cfg: SeatbeltConfig, *, temp_dir: Path) -> str:
    """Render the `.sb` profile for one command."""
    home = _canonical(cfg.home or Path.home())
    workspace = _canonical(cfg.workspace_root)
    temp = _canonical(temp_dir)
    writable = [
        *([workspace] if cfg.allow_workspace_write else []),
        temp,
        *(_canonical(p) for p in cfg.extra_write_paths),
    ]
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process-exec*)",
        "(allow process-fork)",
        "(allow process-info*)",
        "(allow signal (target same-sandbox))",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow ipc-posix-shm*)",
        "(allow ipc-posix-sem)",
        "(allow pseudo-tty)",
        "(allow file-ioctl)",
        "(allow iokit-open)",
        "(allow user-preference-read)",
    ]
    denied = [home / sub for sub in cfg.denied_read_subpaths]
    if cfg.restrict_reads:
        # Stat/lstat metadata traversal is needed by dynamic linkers & runtime path resolution;
        # actual file contents & directory listings are allowlisted strictly below.
        lines.append("(allow file-read-metadata)")
        allow_items = [
            '(literal "/")',
            *(f"(subpath {_sb_string(p)})" for p in _SYSTEM_READ_SUBPATHS),
            f"(subpath {_sb_string(workspace)})",
            f"(subpath {_sb_string(temp)})",
            *(f"(subpath {_sb_string(_canonical(p))})" for p in cfg.extra_read_paths),
            *(f"(literal {_sb_string(_canonical(p))})" for p in cfg.extra_read_files),
        ]
        lines.append(f"(allow file-read* {' '.join(allow_items)})")
        if denied:
            rules = " ".join(f"(subpath {_sb_string(p)})" for p in denied)
            lines.append(f"(deny file-read* file-write* {rules})")
    else:
        lines.append("(allow file-read*)")
        if denied:
            rules = " ".join(f"(subpath {_sb_string(p)})" for p in denied)
            lines.append(f"(deny file-read* file-write* {rules})")
        if cfg.extra_read_paths or cfg.extra_read_files:
            extra_items = [
                *(f"(subpath {_sb_string(_canonical(p))})" for p in cfg.extra_read_paths),
                *(f"(literal {_sb_string(_canonical(p))})" for p in cfg.extra_read_files),
            ]
            lines.append(f"(allow file-read* {' '.join(extra_items)})")
    # Credential roots remain denied. Only these explicit files are reopened, after the
    # subtree deny, so an ACP process cannot enumerate the rest of ~/.claude or ~/.codex.
    if cfg.auth_read_files:
        auth_files = " ".join(
            f"(literal {_sb_string(_canonical(p))})" for p in cfg.auth_read_files
        )
        lines.append(f"(allow file-read* {auth_files})")
    write_rules = " ".join(f"(subpath {_sb_string(p)})" for p in writable)
    lines.append(
        f"(allow file-write* {write_rules} (literal \"/dev/null\") (literal \"/dev/tty\") "
        '(literal "/dev/dtracehelper") (regex #"^/dev/fd/"))'
    )
    if cfg.allow_network:
        lines.append("(allow network*)")
    elif cfg.allow_localhost_network:
        lines.append('(allow network* (remote ip "localhost:*") (local ip "localhost:*"))')
        lines.append('(allow network* (remote unix-socket) (local unix-socket))')
    else:
        # Seatbelt applies the last matching rule, so this deny must not follow the
        # localhost allow above.
        lines.append("(deny network*)")
    return "\n".join(line for line in lines if line) + "\n"


def _sandbox_env(env: dict[str, str], temp_dir: Path) -> dict[str, str]:
    out = dict(env)
    out["TMPDIR"] = str(temp_dir)
    out["UV_CACHE_DIR"] = str(temp_dir / "uv-cache")
    out["NPM_CONFIG_CACHE"] = str(temp_dir / "npm-cache")
    out["PIP_CACHE_DIR"] = str(temp_dir / "pip-cache")
    out["XDG_CACHE_HOME"] = str(temp_dir / "cache")
    return out


def _smoke_key(
    allow_localhost: bool,
    allow_network: bool = False,
    allow_workspace_write: bool = True,
    restrict_reads: bool = False,
) -> str:
    if not allow_network and allow_workspace_write and not restrict_reads:
        return f"smoke:{int(allow_localhost)}"
    return (
        f"smoke:{int(allow_localhost)}:{int(allow_network)}:"
        f"{int(allow_workspace_write)}:{int(restrict_reads)}"
    )


def _seatbelt_works(
    profile_path: Path, *, allow_localhost: bool = False, key: str | None = None
) -> bool:
    cache_key = key or _smoke_key(allow_localhost)
    if cache_key not in _SMOKE_RESULT:
        try:
            proc = subprocess.run(
                [SANDBOX_EXEC, "-f", str(profile_path), "/usr/bin/true"],
                capture_output=True,
                timeout=15,
            )
            _SMOKE_RESULT[cache_key] = proc.returncode == 0
            if proc.returncode != 0:
                logger.warning(
                    "Seatbelt refused Atlas's profile (%s); commands run with PolicyRail "
                    "checks and a credential-free environment only.",
                    proc.stderr.decode("utf-8", errors="replace")[:200],
                )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Seatbelt smoke test failed: %s", exc)
            _SMOKE_RESULT[cache_key] = False
    return _SMOKE_RESULT[cache_key]


def seatbelt_active(cfg: SeatbeltConfig | None = None) -> bool:
    """True when Seatbelt is available and passes its smoke check for `cfg`.

    With a `cfg`, the smoke check runs now (once per profile shape) if it has not run
    yet, so a caller never reports "sandboxed" for commands that will in fact fall back
    to an unsandboxed shell.
    """
    if not seatbelt_available():
        return False
    if cfg is not None:
        key = _smoke_key(
            cfg.allow_localhost_network,
            cfg.allow_network,
            cfg.allow_workspace_write,
            cfg.restrict_reads,
        )
    else:
        key = _smoke_key(False)
    if key not in _SMOKE_RESULT and cfg is not None:
        temp_dir = Path(tempfile.mkdtemp(prefix="atlas-sbx-")).resolve()
        try:
            profile = temp_dir / "profile.sb"
            profile.write_text(build_seatbelt_profile(cfg, temp_dir=temp_dir), encoding="utf-8")
            if cfg.allow_network or not cfg.allow_workspace_write or cfg.restrict_reads:
                _seatbelt_works(profile, allow_localhost=cfg.allow_localhost_network, key=key)
            else:
                _seatbelt_works(profile, allow_localhost=cfg.allow_localhost_network)
        finally:
            cleanup_sandbox_temp(temp_dir)
    return bool(_SMOKE_RESULT.get(key, cfg is None))


def wrap_argv_with_sandbox(
    argv: list[str], *, cfg: SeatbeltConfig, env: dict[str, str]
) -> tuple[list[str], dict[str, str], Path, bool]:
    """`(argv, env, temp_dir, sandboxed)` for running an arbitrary executable under Seatbelt."""
    temp_dir = Path(tempfile.mkdtemp(prefix="atlas-sbx-")).resolve()
    run_env = _sandbox_env(env, temp_dir)
    if seatbelt_available():
        profile = temp_dir / "profile.sb"
        profile.write_text(build_seatbelt_profile(cfg, temp_dir=temp_dir), encoding="utf-8")
        if cfg.allow_network or not cfg.allow_workspace_write or cfg.restrict_reads:
            key = _smoke_key(
                cfg.allow_localhost_network,
                cfg.allow_network,
                cfg.allow_workspace_write,
                cfg.restrict_reads,
            )
            ok = _seatbelt_works(profile, allow_localhost=cfg.allow_localhost_network, key=key)
        else:
            ok = _seatbelt_works(profile, allow_localhost=cfg.allow_localhost_network)
        if ok:
            return [SANDBOX_EXEC, "-f", str(profile), *argv], run_env, temp_dir, True
    return list(argv), run_env, temp_dir, False


def wrap_command_with_sandbox(
    cmd: str, *, cfg: SeatbeltConfig, env: dict[str, str]
) -> tuple[list[str], dict[str, str], Path]:
    """`(argv, env, temp_dir)` for running `cmd`; the caller removes `temp_dir` afterwards."""
    argv, run_env, temp_dir, _ = wrap_argv_with_sandbox(
        ["/bin/sh", "-c", cmd], cfg=cfg, env=env
    )
    return argv, run_env, temp_dir


def cleanup_sandbox_temp(temp_dir: Path) -> None:
    if temp_dir.name.startswith("atlas-sbx-"):
        shutil.rmtree(temp_dir, ignore_errors=True)


def sandbox_mode_label(*, allow_localhost: bool = False) -> str:
    key = _smoke_key(allow_localhost)
    if seatbelt_available() and _SMOKE_RESULT.get(key, True):
        return "seatbelt"
    return "policy-only"


__all__ = [
    "SANDBOX_EXEC",
    "SeatbeltConfig",
    "build_seatbelt_profile",
    "cleanup_sandbox_temp",
    "sandbox_mode_label",
    "seatbelt_active",
    "seatbelt_available",
    "wrap_argv_with_sandbox",
    "wrap_command_with_sandbox",
]
