"""`atlas deploy-check`: is a built product safe to containerize and publish?

Run these checks locally on your machine (and reuse them in a generated product's own
CI/CD workflow) before publishing a container image (plan §3.9):

1. Dockerfile hygiene: a Dockerfile exists, base images are pinned (a tag other than
   `latest`, or a digest), the final stage runs as a non-root user, final-stage services
   (`EXPOSE`) have a `HEALTHCHECK`, and a `.dockerignore` keeps `.env*` and `.git` out
   of the build context.
2. Secret scan of the build context: key files and credential-looking strings that would be
   copied into the image (streaming across chunks and failing closed on unreadable or
   oversized files).
3. Optional `--build`: build the image and run it once (`--network=none`, `--help` by
   default; services must answer on `/health` or `/` within 15 s). A crash fails the check.
"""

from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache",
              ".mypy_cache", ".ruff_cache"}
_SECRET_NAMES = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*",
    "credentials.json", "service-account*.json", ".npmrc", ".pypirc", ".netrc",
)
_SAFE_NAMES = (".env.example", ".env.sample", ".env.template", "*.example", "*.sample")
_SECRET_DIRS = {".aws", ".ssh", ".gnupg", ".docker"}
_SECRET_PATTERNS = (
    ("private key", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|github_pat_\w{40,}")),
    ("Anthropic/OpenRouter/OpenAI key", re.compile(r"\bsk-(?:ant|or|proj)-[A-Za-z0-9_\-]{20,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
)
_CHUNK_BYTES = 256 * 1024
_CHUNK_OVERLAP = 512
_HARD_SCAN_LIMIT_BYTES = 50 * 1024 * 1024


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _dockerignore_patterns(root: Path) -> list[str] | None:
    path = root / ".dockerignore"
    if not path.is_file():
        return None
    patterns = []
    for raw in _read(path).splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            negated = line.startswith("!")
            body = (line[1:] if negated else line).lstrip("/")
            patterns.append(f"!{body}" if negated else body)
    return patterns


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    """Docker/Go path matching: `*` and `?` stay inside one path segment, `**` crosses them."""
    out = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out + r"\Z")


def _matches(rel: str, pattern: str) -> bool:
    """True when `rel` or one of its parent folders matches the .dockerignore `pattern`."""
    regex = _pattern_regex(pattern.rstrip("/"))
    parts = rel.split("/")
    return any(regex.match("/".join(parts[: i + 1])) for i in range(len(parts)))


def _ignored(rel: str, patterns: Sequence[str]) -> bool:
    """Approximate Docker's .dockerignore rules (last matching pattern wins; `!` re-includes)."""
    ignored = False
    for pattern in patterns:
        if pattern.startswith("!"):
            if _matches(rel, pattern[1:]):
                ignored = False
        elif _matches(rel, pattern):
            ignored = True
    return ignored


def _dockerfile(root: Path) -> Path | None:
    path = root / "Dockerfile"
    return path if path.is_file() else None


def _instructions(text: str) -> list[tuple[str, str]]:
    """(INSTRUCTION, argument) pairs, with line continuations joined."""
    joined = re.sub(r"\\\s*\n", " ", text)
    out: list[tuple[str, str]] = []
    for raw in joined.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        word, _, rest = line.partition(" ")
        out.append((word.upper(), rest.strip()))
    return out


def _parse_stages(instructions: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    """Parse Dockerfile instructions into per-stage state, inheriting `FROM <alias>` stages."""
    stages: list[dict[str, Any]] = []
    by_alias: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None

    for word, arg in instructions:
        if word == "FROM":
            rest = [t for t in arg.split() if not t.startswith("--")]
            image = rest[0] if rest else ""
            alias = rest[2].lower() if len(rest) >= 3 and rest[1].lower() == "as" else None
            parent = by_alias.get(image.lower())
            if parent is not None:
                current = {
                    "base": image,
                    "from_alias": True,
                    "user": parent["user"],
                    "has_healthcheck": parent["has_healthcheck"],
                    "exposes": list(parent["exposes"]),
                    "has_cmd_or_entrypoint": parent["has_cmd_or_entrypoint"],
                }
            else:
                current = {
                    "base": image,
                    "from_alias": False,
                    "user": None,
                    "has_healthcheck": False,
                    "exposes": [],
                    "has_cmd_or_entrypoint": False,
                }
            stages.append(current)
            if alias:
                by_alias[alias] = current
            continue
        if current is None:
            continue
        if word == "USER" and arg.split():
            current["user"] = arg.split()[0]
        elif word == "HEALTHCHECK":
            current["has_healthcheck"] = arg.strip().upper() != "NONE"
        elif word == "EXPOSE" and arg:
            current["exposes"].append(arg)
        elif word in ("CMD", "ENTRYPOINT"):
            current["has_cmd_or_entrypoint"] = True
    return stages


def _scan_file_for_secrets(path: Path) -> str | None:
    """Stream `path` for secret patterns; fail closed if unreadable or over the hard cap."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        return f"could not inspect file ({exc})"
    if size > _HARD_SCAN_LIMIT_BYTES:
        limit_mb = max(1, _HARD_SCAN_LIMIT_BYTES // (1024 * 1024))
        return (
            f"file exceeds {limit_mb} MB secret-scan limit; exclude via .dockerignore or split it"
        )
    try:
        with path.open("rb") as fh:
            tail = b""
            while True:
                chunk = fh.read(_CHUNK_BYTES)
                if not chunk:
                    break
                window = tail + chunk
                text = window.decode("utf-8", errors="ignore")
                for label, pattern in _SECRET_PATTERNS:
                    if pattern.search(text):
                        return f"looks like a {label}"
                tail = window[-_CHUNK_OVERLAP:]
    except OSError as exc:
        return f"could not read file ({exc})"
    return None


def static_deploy_checks(root: Path) -> tuple[list[str], list[str]]:
    """Problems that block publishing, and warnings, for the product at `root`."""
    problems: list[str] = []
    warnings: list[str] = []
    dockerfile = _dockerfile(root)
    if dockerfile is None:
        problems.append("No Dockerfile at the product root: nothing safe to publish.")
        return problems, warnings
    instructions = _instructions(_read(dockerfile))
    stages = _parse_stages(instructions)
    for stage in stages:
        image = stage["base"]
        if stage["from_alias"] or image.lower() == "scratch" or "$" in image:
            continue
        if "@sha256:" in image:
            continue
        name_tag = image.rsplit("/", 1)[-1]
        tag = name_tag.split(":", 1)[1] if ":" in name_tag else ""
        if not tag or tag == "latest":
            problems.append(
                f"Base image `{image}` is not pinned: use an explicit tag such as "
                "`python:3.12-slim` (not `latest`) or a digest."
            )
    if not stages:
        problems.append("Dockerfile has no FROM instruction.")
    else:
        final = stages[-1]
        user = final["user"]
        if not user or user.split(":")[0].lower() in {"root", "0"}:
            problems.append(
                "The image runs as root: add a non-root user and `USER <name>` before the "
                "entrypoint (for example `RUN useradd --create-home appuser` + `USER appuser`)."
            )
        if final["exposes"] and not final["has_healthcheck"]:
            problems.append(
                "The image exposes a port but has no HEALTHCHECK: add one that calls the "
                "service's health endpoint."
            )
        if not final["has_cmd_or_entrypoint"]:
            warnings.append("No CMD or ENTRYPOINT: the image has nothing to run by default.")
    patterns = _dockerignore_patterns(root)
    if patterns is None:
        problems.append(
            "No .dockerignore: add one that excludes at least `.git`, `.env*` and local "
            "virtualenvs/node_modules so they never reach the image."
        )
    else:
        for required, probe in ((".env*", ".env.local"), (".git", ".git")):
            if not _ignored(probe, patterns):
                problems.append(f".dockerignore does not exclude `{required}`.")
    return problems, warnings


def context_secret_scan(root: Path) -> list[str]:
    """Files in the Docker build context that look like keys or contain credentials."""
    patterns = _dockerignore_patterns(root) or []
    found: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(p in _SKIP_DIRS for p in parts[:-1]) or path.name in _SKIP_DIRS:
            continue
        if not path.is_file() or _ignored(rel, patterns):
            continue
        if any(p in _SECRET_DIRS for p in parts[:-1]):
            found.append(f"{rel}: credentials folder in the build context")
            continue
        name = path.name
        if any(fnmatch.fnmatch(name, pat) for pat in _SECRET_NAMES) and not any(
            fnmatch.fnmatch(name, safe) for safe in _SAFE_NAMES
        ):
            found.append(f"{rel}: key or credentials file in the build context")
            continue
        issue = _scan_file_for_secrets(path)
        if issue is not None:
            found.append(f"{rel}: {issue}")
    return found


def _exposed_port(root: Path) -> int | None:
    dockerfile = _dockerfile(root)
    if dockerfile is None:
        return None
    stages = _parse_stages(_instructions(_read(dockerfile)))
    if not stages:
        return None
    for arg in stages[-1]["exposes"]:
        if arg:
            match = re.match(r"(\d+)", arg.split()[0])
            if match:
                return int(match.group(1))
    return None


def _http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310 - loopback only
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def docker_build_and_smoke(
    root: Path,
    image: str,
    *,
    docker: str | None = None,
    smoke_args: Sequence[str] = ("--help",),
    timeout_seconds: float = 900.0,
    health_wait_seconds: float = 15.0,
) -> list[str]:
    """Build `image` from `root` and run it once; returns problems (empty when it works)."""
    docker = docker or shutil.which("docker")
    if not docker:
        return ["docker is not installed, so the image could not be built and smoke-tested."]
    build = subprocess.run(
        [docker, "build", "-t", image, str(root)],
        capture_output=True, text=True, timeout=timeout_seconds, check=False,
    )
    if build.returncode != 0:
        return [f"docker build failed (exit {build.returncode}): {build.stderr.strip()[-800:]}"]
    port = _exposed_port(root)
    if port is None:
        run = subprocess.run(
            [docker, "run", "--rm", "--network=none", image, *smoke_args],
            capture_output=True, text=True, timeout=120, check=False,
        )
        if run.returncode != 0:
            detail = (run.stderr or run.stdout).strip()[-800:]
            return [
                f"Smoke run `{' '.join(smoke_args)}` exited {run.returncode}: {detail}"
            ]
        return []
    started = subprocess.run(
        [docker, "run", "-d", "--rm", "-p", f"127.0.0.1::{port}", image],
        capture_output=True, text=True, timeout=120, check=False,
    )
    if started.returncode != 0:
        return [f"The service container did not start: {started.stderr.strip()[-800:]}"]
    container = started.stdout.strip()
    try:
        mapped = subprocess.run(
            [docker, "port", container, str(port)],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout.strip().splitlines()
        host_port = mapped[0].rsplit(":", 1)[-1] if mapped else ""
        deadline = time.monotonic() + health_wait_seconds
        while host_port and time.monotonic() < deadline:
            for path in ("/health", "/"):
                if _http_ok(f"http://127.0.0.1:{host_port}{path}"):
                    return []
            time.sleep(1.0)
        return [
            f"The service did not answer 2xx on /health or / within "
            f"{health_wait_seconds:.0f}s (port {port})."
        ]
    finally:
        subprocess.run([docker, "stop", container], capture_output=True, timeout=60, check=False)


def run_deploy_check(
    root: Path,
    *,
    build: bool = False,
    image: str | None = None,
    smoke_args: Sequence[str] = ("--help",),
) -> dict[str, Any]:
    """Run every check and return a JSON-friendly report (`passed`, `problems`, ...)."""
    root = root.resolve()
    problems, warnings = static_deploy_checks(root)
    secrets = context_secret_scan(root)
    build_problems: list[str] | None = None
    if build:
        if problems or secrets:
            build_problems = ["Skipped: fix the problems above before building the image."]
        else:
            build_problems = docker_build_and_smoke(
                root, image or f"atlas-deploy-check/{root.name.lower()}:local",
                smoke_args=smoke_args,
            )
    passed = not problems and not secrets and not (build_problems or [])
    return {
        "product_dir": str(root),
        "passed": passed,
        "problems": problems,
        "secrets": secrets,
        "warnings": warnings,
        "build": build_problems,
        "image": image if build else None,
    }
