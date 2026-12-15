"""Deterministic tool-call safety: `PolicyRail` analysis and confirmation presets (B3, B8).

`PolicyRailSecurityAnalyzer` reads shell commands the way a shell would (pipes, `&&`, `;`,
`$(...)`, `env`/`sudo`/`command`/`exec` prefixes) and marks a small set of actions as
`hard_deny`: piping a download into an interpreter, raw-disk writes, deleting `/`, `~` or a
parent folder, and touching credential folders. `hard_deny` is a floor: no preset (not
even `turbo`) and no "never confirm" policy can allow it.
"""

from __future__ import annotations

import collections
import difflib
import json
import os
import re
import shlex
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import Field

from atlas.engine.base import EngineModel

if TYPE_CHECKING:
    from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalHandler, ApprovalRequest


class SecurityRisk(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


_RISK_RANK = {SecurityRisk.LOW: 0, SecurityRisk.MEDIUM: 1, SecurityRisk.UNKNOWN: 2,
              SecurityRisk.HIGH: 3}


class PolicyAssessment(EngineModel):
    risk: SecurityRisk
    hard_deny: bool = False  # non-overridable floor surviving auto/turbo
    reasons: list[str] = Field(default_factory=list)
    rule_id: str | None = None


READ_ONLY_TOOLS = frozenset(
    {
        "list_files", "read_file", "glob_files", "grep_search", "search_qdrant",
        "search_brain", "read_brain_note", "lookup_repo_map", "consult_supervisors", "think",
        "task_tracker", "update_steps", "update_focus",
    }
)
WRITE_TOOLS = frozenset({"write_file", "edit_file", "undo_edit"})
SHELL_TOOLS = frozenset({"run_command"})

_PREFIX_WRAPPERS = frozenset({"env", "sudo", "command", "builtin", "exec", "nohup", "time",
                              "nice", "doas", "stdbuf", "timeout"})
_WRAPPER_ARG_FLAGS: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-T", "-U"}),
    "doas": frozenset({"-u"}),
    "env": frozenset({"-C", "-u", "-S", "--chdir", "--unset", "--split-string"}),
    "timeout": frozenset({"-k", "-s", "--kill-after", "--signal"}),
    "nice": frozenset({"-n"}),
    "stdbuf": frozenset({"-i", "-o", "-e"}),
    "exec": frozenset({"-a"}),
}
_SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_FETCHERS = frozenset({"curl", "wget", "fetch", "http", "aria2c"})
_INTERPRETERS = frozenset(
    {"sh", "bash", "zsh", "dash", "ksh", "fish", "python", "python3", "perl", "ruby", "node",
     "php", "pwsh", "osascript", "source", ".", "eval"}
)
_NETWORK = frozenset({"curl", "wget", "ssh", "scp", "sftp", "rsync", "nc", "ncat", "telnet",
                      "ftp"})
SENSITIVE_HOME_SUBPATHS: tuple[str, ...] = (
    ".ssh", ".aws", ".gnupg", ".claude", ".codex", ".atlas", ".config/gcloud", ".kube",
    ".docker/config.json", ".netrc", "Library/Keychains", "Documents/brain/personal",
)
SENSITIVE_ABSOLUTE_PATHS: tuple[str, ...] = ("/etc/shadow", "/etc/sudoers", "/etc/master.passwd")
_SENSITIVE_SUBPATHS = SENSITIVE_HOME_SUBPATHS
_SENSITIVE_ABSOLUTE = SENSITIVE_ABSOLUTE_PATHS

# Single source of truth for workspace-relative sensitive/credential paths, shared by
# isolated workspace copies, tool guards, `/goal` scope checks, and Claude `--disallowedTools`.
SENSITIVE_DIR_NAMES = frozenset(
    {
        ".aws",
        ".ssh",
        "certs",
        "certificates",
        "credentials",
        "private",
        "secrets",
    }
)
SENSITIVE_FILE_NAMES = frozenset(
    {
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
)
SAFE_ENV_EXAMPLE_NAMES = frozenset(
    {".env.example", ".env.sample", ".env.template", ".env.dist"}
)
SENSITIVE_FILE_SUFFIXES = (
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

def _build_claude_sensitive_read_rules() -> tuple[str, ...]:
    """Derive Claude Code `--disallowedTools` Read rules from the single sensitive-path sets."""
    rules: list[str] = ["Read(**/.env.*)"]
    rules.extend(f"Read(**/{name})" for name in sorted(SENSITIVE_FILE_NAMES))
    rules.extend(f"Read(**/*{suffix})" for suffix in sorted(SENSITIVE_FILE_SUFFIXES))
    rules.extend(f"Read(**/{dirname}/**)" for dirname in sorted(SENSITIVE_DIR_NAMES))
    return tuple(dict.fromkeys(rules))


# Claude Code permission rules for a trusted folder: derived directly from the single
# source of truth above so `is_sensitive_relative_path` and `--disallowedTools` never drift.
CLAUDE_SENSITIVE_READ_RULES: tuple[str, ...] = _build_claude_sensitive_read_rules()


def is_sensitive_relative_path(rel: Path | str) -> bool:
    """True when a workspace-relative path names a common credential/secret file or folder."""
    path = rel if isinstance(rel, Path) else Path(rel)
    parts = {part.casefold() for part in path.parts}
    name = path.name.casefold()
    if parts & SENSITIVE_DIR_NAMES:
        return True
    if name in SAFE_ENV_EXAMPLE_NAMES:
        return False
    if name in SENSITIVE_FILE_NAMES or name.startswith(".env."):
        return True
    return name.endswith(SENSITIVE_FILE_SUFFIXES)
_DURATION_RE = re.compile(r"^\d+(?:\.\d+)?[smhd]?$", re.IGNORECASE)
_SUBST_RE = re.compile(r"\$\(([^()]*(?:\([^()]*\)[^()]*)*)\)|`([^`]*)`|<\(([^()]*)\)")
_RAW_DISK_RE = re.compile(r"(?:^|\s)of=/dev/(?:r?disk|sd|nvme|hd|mmcblk)", re.IGNORECASE)
_DEV_REDIRECT_RE = re.compile(r">\s*/dev/(?:r?disk|sd[a-z]|nvme|hd[a-z])")
_GIT_DANGER_RE = re.compile(r"\bgit\s+(?:push\b.*(?:--force|-f\b)|reset\s+--hard|clean\s+-[a-z]*f)")


def _unwrap(tokens: list[str]) -> list[str]:
    """Strip `env VAR=1`, `sudo -u x`, `command`, `exec` and similar prefixes."""
    out = list(tokens)
    while out:
        head = Path(out[0]).name
        if head in _PREFIX_WRAPPERS:
            arg_flags = _WRAPPER_ARG_FLAGS.get(head, frozenset())
            out = out[1:]
            while out:
                tok = out[0]
                if tok == "--":
                    out = out[1:]
                    break
                if tok.startswith("-") and tok != "-":
                    out = out[1:]
                    if tok in arg_flags and out:
                        out = out[1:]
                    continue
                if head == "env" and "=" in tok and not tok.startswith("="):
                    out = out[1:]
                    continue
                if head == "timeout" and _DURATION_RE.match(tok):
                    out = out[1:]
                    break
                break
            continue
        if "=" in out[0] and not out[0].startswith("="):  # VAR=value cmd
            out = out[1:]
            continue
        break
    return out


def _split_shell_segments(command: str) -> list[str]:
    """Split a shell command on unquoted `;`, `|`, `||`, `&&`, `&`, and newlines."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escape = False
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if escape:
            buf.append(ch)
            escape = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escape = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if command.startswith(("||", "&&"), i):
                parts.append("".join(buf))
                buf.clear()
                i += 2
                continue
            if ch in ("|", ";", "\n"):
                parts.append("".join(buf))
                buf.clear()
                i += 1
                continue
            if ch == "&":
                prev = command[i - 1] if i > 0 else ""
                nxt = command[i + 1] if i + 1 < n else ""
                if prev not in (">", "<") and nxt != ">":
                    parts.append("".join(buf))
                    buf.clear()
                    i += 1
                    continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _segments(command: str) -> tuple[list[list[str]], list[str], bool]:
    """(token lists per segment, inner substitution commands, parse_ok)."""
    inner = [next(g for g in m.groups() if g is not None) for m in _SUBST_RE.finditer(command)]
    flat = _SUBST_RE.sub(" SUBST ", command)
    segs: list[list[str]] = []
    ok = True
    for part in _split_shell_segments(flat):
        part = part.strip()
        if not part:
            continue
        try:
            tokens = shlex.split(part, posix=True)
        except ValueError:
            ok = False
            tokens = part.split()
        tokens = _unwrap(tokens)
        if tokens:
            segs.append(tokens)
    return segs, inner, ok


def _expand_home(raw: str, home: Path) -> str:
    home_s = str(home).rstrip("/")
    text = raw.strip().strip("'\"")
    if text == "~":
        return home_s
    if text.startswith("~/") or text.startswith("~//"):
        text = home_s + "/" + text[2:].lstrip("/")
    return text.replace("${HOME}", home_s).replace("$HOME", home_s)


def is_protected_system_path(
    raw: str | Path,
    *,
    home: Path | None = None,
    workspace_root: Path | None = None,
    match_subpath_anywhere: bool = False,
) -> bool:
    """True when `raw` (or its resolved target) points to a protected system or home path.

    Shared by `PolicyRailSecurityAnalyzer` and `skill_gen.resolve.is_protected_path`.
    When `match_subpath_anywhere=True`, paths containing `/<sub>/` or ending with `/<sub>`
    anywhere are also flagged (used by source-library resolution outside `$HOME`).
    """
    resolved_home_arg = (home or Path.home()).expanduser()
    text = _expand_home(str(raw), resolved_home_arg)
    if not text:
        return False
    candidates: list[str] = []
    if Path(text).is_absolute():
        candidates.append(os.path.normpath(text))
    elif workspace_root is not None:
        candidates.append(os.path.normpath(str(workspace_root / text)))
    else:
        candidates.append(os.path.normpath(text))
    if Path(text).is_absolute() or workspace_root is not None:
        p = Path(text) if Path(text).is_absolute() else (workspace_root / text)  # type: ignore[operator]
        try:
            candidates.append(str(p.resolve()))
        except OSError:
            pass
    elif match_subpath_anywhere:
        try:
            candidates.append(str(Path(text).resolve()))
        except OSError:
            pass
    homes = [str(resolved_home_arg).rstrip("/")]
    try:
        resolved_home = str(resolved_home_arg.resolve()).rstrip("/")
        if resolved_home not in homes:
            homes.append(resolved_home)
    except OSError:
        pass
    workspaces: list[str] = []
    if workspace_root is not None:
        workspaces.append(os.path.normpath(str(workspace_root)))
        try:
            resolved_ws = str(workspace_root.resolve())
            if resolved_ws not in workspaces:
                workspaces.append(resolved_ws)
        except OSError:
            pass

    def inside(path: str, root: str) -> bool:
        return path == root or path.startswith(root.rstrip("/") + "/")

    for cand in candidates:
        if any(inside(cand, p) for p in SENSITIVE_ABSOLUTE_PATHS):
            return True
        in_workspace = any(inside(cand, ws) for ws in workspaces)
        posix = cand.replace("\\", "/")
        for home_s in homes:
            for sub in SENSITIVE_HOME_SUBPATHS:
                target = os.path.normpath(f"{home_s}/{sub}")
                matched = inside(cand, target) or (
                    match_subpath_anywhere
                    and (
                        posix == sub
                        or posix.startswith(f"{sub}/")
                        or f"/{sub}/" in posix
                        or posix.endswith(f"/{sub}")
                    )
                )
                if not matched:
                    continue
                # Claude Code's copy of the folder and session worktrees live under
                # ~/.atlas/sessions/: inside such a workspace, paths (and bare words such as
                # `npm`, resolved against it) are project files, not credentials.
                if in_workspace and any(inside(ws, target) for ws in workspaces):
                    continue
                return True
    return False


def _is_sensitive(raw: str, home: Path, *, workspace_root: Path | None = None) -> bool:
    return is_protected_system_path(raw, home=home, workspace_root=workspace_root)


def _workspace_relative_for_check(raw: str, workspace_root: Path, home: Path) -> Path:
    text = _expand_home(raw, home)
    cand = Path(text)
    ws_resolved = workspace_root.resolve()
    target = cand if cand.is_absolute() else (ws_resolved / cand)
    try:
        return target.resolve().relative_to(ws_resolved)
    except (OSError, ValueError):
        return Path(os.path.normpath(text)) if not cand.is_absolute() else Path(cand.name)


def _outside(raw: str, workspace_root: Path, home: Path) -> bool:
    text = _expand_home(raw, home)
    candidate = Path(text) if Path(text).is_absolute() else workspace_root / text
    try:
        resolved = Path(
            str(candidate.resolve()) if candidate.exists() else _normpath(candidate)
        )
        resolved.relative_to(workspace_root.resolve())
        return False
    except ValueError:
        return True


def _normpath(path: Path) -> str:
    return os.path.normpath(str(path))


def _subshell_scripts(seg: list[str]) -> list[str]:
    """Return inline script strings passed to `sh -c '...'` / `bash -lc '...'`."""
    head = Path(seg[0]).name
    if head not in _SHELL_INTERPRETERS:
        return []
    scripts: list[str] = []
    i = 1
    while i < len(seg):
        tok = seg[i]
        is_c = tok == "-c" or (tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:])
        if is_c and i + 1 < len(seg):
            scripts.append(seg[i + 1])
            i += 2
            continue
        i += 1
    return scripts


class PolicyRailSecurityAnalyzer:
    """Rule-based analysis of one tool call. Pure Python, no model call."""

    def __init__(self, *, home: Path | None = None) -> None:
        self.home = (home or Path.home()).expanduser()

    def analyze(
        self, tool_name: str, args: dict[str, Any], *, workspace_root: Path
    ) -> PolicyAssessment:
        if tool_name in SHELL_TOOLS:
            return self._analyze_command(str(args.get("command") or ""), workspace_root)
        if tool_name in WRITE_TOOLS:
            path = str(args.get("path") or "")
            if path and _is_sensitive(path, self.home, workspace_root=workspace_root):
                return PolicyAssessment(
                    risk=SecurityRisk.HIGH, hard_deny=True, rule_id="sensitive-path",
                    reasons=[f"writes to a credential location: {path}"],
                )
            if path and _outside(path, workspace_root, self.home):
                return PolicyAssessment(
                    risk=SecurityRisk.HIGH, hard_deny=True, rule_id="path-escape",
                    reasons=[f"writes outside the workspace: {path}"],
                )
            if path and is_sensitive_relative_path(
                _workspace_relative_for_check(path, workspace_root, self.home)
            ):
                return PolicyAssessment(
                    risk=SecurityRisk.HIGH, rule_id="secret-file",
                    reasons=[f"writes a secrets file: {path}"],
                )
            return PolicyAssessment(risk=SecurityRisk.LOW, reasons=["workspace edit"])
        if tool_name in READ_ONLY_TOOLS:
            path = str(args.get("path") or "")
            if path and _is_sensitive(path, self.home, workspace_root=workspace_root):
                return PolicyAssessment(
                    risk=SecurityRisk.HIGH, hard_deny=True, rule_id="sensitive-path",
                    reasons=[f"reads a credential location: {path}"],
                )
            return PolicyAssessment(risk=SecurityRisk.LOW, reasons=["read-only tool"])
        return PolicyAssessment(risk=SecurityRisk.UNKNOWN, reasons=[f"unknown tool {tool_name}"])

    def _analyze_command(
        self, command: str, workspace_root: Path, *, _depth: int = 0
    ) -> PolicyAssessment:
        if not command.strip():
            return PolicyAssessment(risk=SecurityRisk.LOW, reasons=["empty command"])
        segs, inner, parsed = _segments(command)
        heads = [Path(s[0]).name for s in segs]
        inner_text = " ".join(inner)
        inner_heads = {Path(t).name for t in inner_text.split()}
        low = command.lower()

        def deny(rule: str, reason: str) -> PolicyAssessment:
            return PolicyAssessment(
                risk=SecurityRisk.HIGH, hard_deny=True, rule_id=rule, reasons=[reason]
            )

        # fetch-to-exec: `curl … | sh`, `bash -c "$(curl …)"`, `sh <(wget …)`, `eval $(curl)`
        for i, head in enumerate(heads):
            if head in _FETCHERS and any(h in _INTERPRETERS for h in heads[i + 1 :]):
                return deny("fetch-to-exec", "pipes a download into an interpreter")
        if inner_heads & _FETCHERS and set(heads) & _INTERPRETERS:
            return deny("fetch-to-exec", "runs downloaded code via command substitution")
        # raw-disk-op
        if _RAW_DISK_RE.search(command) or _DEV_REDIRECT_RE.search(command):
            return deny("raw-disk-op", "writes directly to a disk device")
        for seg in segs:
            head = Path(seg[0]).name
            if head.startswith("mkfs") or head in ("newfs", "fdisk", "gdisk", "parted", "wipefs"):
                return deny("raw-disk-op", f"disk formatting command `{head}`")
            if head == "diskutil" and len(seg) > 1 and re.match(
                r"(erase|zero|random|secure|partition|reformat)", seg[1], re.IGNORECASE
            ):
                return deny("raw-disk-op", "diskutil erase/partition")
        # catastrophic-delete
        home_s = str(self.home).rstrip("/")
        ws_resolved = workspace_root.resolve()
        for seg in segs:
            if Path(seg[0]).name != "rm":
                continue
            flags = "".join(t for t in seg[1:] if t.startswith("-") and not t.startswith("--"))
            recursive = "r" in flags.lower() or "--recursive" in seg
            targets = [t for t in seg[1:] if not t.startswith("-")]
            for target in targets:
                norm = target.rstrip("/") or "/"
                expanded = _expand_home(target, self.home)
                norm_exp = os.path.normpath(expanded) if expanded else norm
                if norm in ("/", "/*", "~", "~/*", "$HOME", "${HOME}", "..", "../..") or (
                    norm_exp in ("/", home_s)
                ) or (norm.startswith("..") and recursive):
                    return deny("catastrophic-delete", f"rm targets {target}")
                if recursive and norm not in ("*", ".", "./*"):
                    cand = (
                        Path(norm_exp)
                        if Path(norm_exp).is_absolute()
                        else Path(os.path.normpath(str(ws_resolved / norm_exp)))
                    )
                    cand_s = str(cand)
                    if cand_s in ("/", home_s) or (
                        cand != ws_resolved and ws_resolved.is_relative_to(cand)
                    ):
                        return deny("catastrophic-delete", f"rm targets {target}")
                if recursive and norm in ("*", ".", "./*"):
                    return PolicyAssessment(
                        risk=SecurityRisk.HIGH, rule_id="delete-all",
                        reasons=["recursive delete of the whole workspace"],
                    )
                if recursive and _outside(target, workspace_root, self.home):
                    return PolicyAssessment(
                        risk=SecurityRisk.HIGH, rule_id="delete-outside",
                        reasons=[f"recursive delete outside the workspace: {target}"],
                    )
        # sensitive paths anywhere in the command (including redirections like `cat</etc/shadow`)
        tokens = [t for seg in segs for t in seg] + inner_text.split()
        for token in tokens:
            for piece in re.split(r"[=:,<>]+", token):
                if piece and _is_sensitive(piece, self.home, workspace_root=workspace_root):
                    return deny("sensitive-path", f"touches a credential location: {piece}")
        # Inline subshell scripts (`sh -c '...'`, `bash -lc '...'`, etc.)
        subshell_best: PolicyAssessment | None = None
        if _depth < 4:
            for seg in segs:
                for script in _subshell_scripts(seg):
                    sub = self._analyze_command(script, workspace_root, _depth=_depth + 1)
                    if sub.hard_deny:
                        return sub
                    if (
                        subshell_best is None
                        or _RISK_RANK[sub.risk] > _RISK_RANK[subshell_best.risk]
                    ):
                        subshell_best = sub
        if not parsed:
            dangerous = set(heads) & (
                _FETCHERS | _SHELL_INTERPRETERS | {"rm", "dd", "sudo", "chmod", "chown"}
            )
            if dangerous:
                return deny("unparseable", "cannot parse a command that uses " +
                            ", ".join(sorted(dangerous)))
            return PolicyAssessment(
                risk=SecurityRisk.HIGH, rule_id="unparseable", reasons=["could not parse"]
            )
        if "sudo" in low.split() or "doas" in low.split():
            base = PolicyAssessment(
                risk=SecurityRisk.HIGH, rule_id="privilege", reasons=["uses sudo"]
            )
            return base
        if _GIT_DANGER_RE.search(command):
            return PolicyAssessment(
                risk=SecurityRisk.HIGH, rule_id="git-destructive",
                reasons=["force push / hard reset / clean"],
            )
        if (
            subshell_best is not None
            and _RISK_RANK[subshell_best.risk] >= _RISK_RANK[SecurityRisk.MEDIUM]
        ):
            return subshell_best
        if set(heads) & _NETWORK or inner_heads & _NETWORK:
            return PolicyAssessment(
                risk=SecurityRisk.MEDIUM, rule_id="network", reasons=["network access"]
            )
        if re.search(r"\b(pip3?|npm|pnpm|yarn|brew|apt(-get)?|uv)\s+(install|add|i)\b", low):
            return PolicyAssessment(
                risk=SecurityRisk.MEDIUM, rule_id="install", reasons=["installs packages"]
            )
        if any(Path(s[0]).name == "rm" for s in segs):
            return PolicyAssessment(
                risk=SecurityRisk.MEDIUM, rule_id="delete", reasons=["deletes files"]
            )
        return subshell_best if subshell_best is not None else PolicyAssessment(
            risk=SecurityRisk.LOW, reasons=["no risky pattern"]
        )


class SecurityAnalyzer(Protocol):
    def analyze(
        self, tool_name: str, args: dict[str, Any], *, workspace_root: Path
    ) -> PolicyAssessment: ...


class EnsembleSecurityAnalyzer:
    """Worst-case risk across analyzers; `hard_deny` if any analyzer says so."""

    def __init__(self, analyzers: list[SecurityAnalyzer] | None = None) -> None:
        self.analyzers: list[SecurityAnalyzer] = analyzers or [PolicyRailSecurityAnalyzer()]

    def analyze(
        self, tool_name: str, args: dict[str, Any], *, workspace_root: Path
    ) -> PolicyAssessment:
        results = [a.analyze(tool_name, args, workspace_root=workspace_root)
                   for a in self.analyzers]
        worst = max(results, key=lambda r: (_RISK_RANK[r.risk], r.hard_deny))
        return PolicyAssessment(
            risk=worst.risk,
            hard_deny=any(r.hard_deny for r in results),
            reasons=[reason for r in results for reason in r.reasons],
            rule_id=next((r.rule_id for r in results if r.hard_deny), worst.rule_id),
        )


Decision = Literal["allow", "ask", "deny"]


class ConfirmationPolicy(Protocol):
    def decision(
        self,
        tool_name: str,
        args: dict[str, Any],
        assessment: PolicyAssessment,
        *,
        in_sandbox: bool,
    ) -> Decision: ...


def _floor(assessment: PolicyAssessment) -> Decision | None:
    return "deny" if assessment.hard_deny else None


class NeverConfirm:
    """Allow everything except the `hard_deny` floor."""

    def decision(
        self,
        tool_name: str,
        args: dict[str, Any],
        assessment: PolicyAssessment,
        *,
        in_sandbox: bool,
    ) -> Decision:
        return _floor(assessment) or "allow"


_RULE_RE = re.compile(r"^(?:(allow|ask|deny):)?command\((regex:)?(.+)\)$")
PermissionMode = Literal["ask", "auto-edit", "read-only"]

# High-risk commands that "all commands" never covers. Headless `agy` can't ask, so for agy they
# become deny rules (agy matches a rule as a command prefix).
AGY_HIGH_RISK_PREFIXES: tuple[str, ...] = (
    "sudo",
    "doas",
    "rm -rf",
    "rm -fr",
    "rm -r",
    "git push --force",
    "git push -f",
    "git reset --hard",
    "git clean",
)

# Commands that only look (list, read, search, versions), allowed for `agy` without a session
# approval, like Claude Code's read-only commands. Left out on purpose: anything that can write
# files or run another program through a flag (`git log --output=F`, `tree -o F`, `file -C`).
AGY_READ_ONLY_COMMANDS: tuple[str, ...] = (
    "ls",
    "pwd",
    "cat",
    "head",
    "tail",
    "wc",
    "stat",
    "which",
    "du",
    "grep",
    "git status",
    "node --version",
    "npm --version",
    "python3 --version",
    "python --version",
)

# Claude Code's file-changing tools. They reach the approval tool only when not pre-allowed:
# in a trusted folder in `ask` mode (docs/FOLDER_TRUST_DESIGN.md).
HARNESS_EDIT_TOOLS = frozenset({"Edit", "MultiEdit", "Write"})


_AGY_SENSITIVE_WALK_PRUNE: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".tox",
        ".nox",
    }
)


def _is_sensitive_external_target(resolved: Path) -> bool:
    """True when an out-of-workspace symlink target is a protected or sensitive path."""
    if is_protected_system_path(resolved, match_subpath_anywhere=True):
        return True
    parts = [p for p in resolved.parts if p and p != os.sep]
    # On macOS, `/tmp` and `/var` resolve under `/private/{tmp,var}`; strip that OS prefix so
    # harmless temp files are not flagged as a user `private/` directory.
    if len(parts) >= 2 and parts[0] == "private" and parts[1] in ("var", "tmp"):
        parts = parts[1:]
    if not parts:
        return False
    return is_sensitive_relative_path("/".join(parts))


def _symlink_target_status(cand: Path, root: Path) -> tuple[bool, Path | None]:
    """Return `(deny_cand, dir_target_to_scan)` for a symlink `cand` under `root`.

    Fails closed (`deny_cand=True`) on symlink loops (`RuntimeError` on Python 3.11/3.12) or
    unresolvable `OSError`s. When a non-sensitive symlink points to a directory, returns that
    directory so its sensitive descendants are also denied under the symlink's logical path.
    """
    try:
        resolved = cand.resolve()
    except (OSError, RuntimeError):
        return True, None
    try:
        target_rel = resolved.relative_to(root).as_posix()
        if is_sensitive_relative_path(target_rel):
            return True, None
    except ValueError:
        if _is_sensitive_external_target(resolved):
            return True, None
    try:
        if resolved.is_dir():
            return False, resolved
    except OSError:
        return True, None
    return False, None


def agy_sensitive_read_deny_rules(
    workspace: Path | None,
    *,
    max_rules: int = 200,
) -> list[str]:
    """Return concrete `read_file(<abs_path>)` deny rules for sensitive files/dirs in `workspace`.

    Antigravity CLI `permissions.deny` rules match exact file/directory paths recursively rather
    than shell filename globs (`**/.env`, `*.pem`). Uses a breadth-first scan skipping heavy
    ignored directories so shallow secrets are always covered before deep fixtures hit
    `max_rules`, while safely handling file/directory symlinks and symlink loops.
    """
    if workspace is None or max_rules <= 0:
        return []
    try:
        root = workspace.resolve()
        if not root.is_dir():
            return []
    except (OSError, RuntimeError):
        return []

    rules: list[str] = []
    seen_rules: set[str] = set()

    def _add_rule(path: Path) -> bool:
        rule = f"read_file({path})"
        if rule not in seen_rules:
            seen_rules.add(rule)
            rules.append(rule)
        return len(rules) >= max_rules

    # Queue entries: (logical_dir_under_root, real_dir_on_disk, ancestor_real_dirs)
    queue: collections.deque[tuple[Path, Path, frozenset[Path]]] = collections.deque(
        [(root, root, frozenset({root}))]
    )
    while queue:
        logical_dir, real_dir, ancestors = queue.popleft()
        try:
            entries = sorted(os.scandir(real_dir), key=lambda e: e.name)
        except OSError:
            continue

        dirs_to_visit: list[tuple[Path, Path, frozenset[Path]]] = []
        for entry in entries:
            name = entry.name
            cand = logical_dir / name
            rel = cand.relative_to(root).as_posix()
            try:
                is_link = entry.is_symlink()
                is_dir = False if is_link else entry.is_dir(follow_symlinks=False)
            except OSError:
                if _add_rule(cand):
                    return rules
                continue

            if not is_link and is_dir:
                if name in _AGY_SENSITIVE_WALK_PRUNE:
                    continue
                if is_sensitive_relative_path(rel):
                    if _add_rule(cand):
                        return rules
                    continue
                real_sub = real_dir / name
                if real_sub not in ancestors:
                    dirs_to_visit.append((cand, real_sub, ancestors | {real_sub}))
                continue

            if is_link:
                if is_sensitive_relative_path(rel):
                    if _add_rule(cand):
                        return rules
                    continue
                deny_link, dir_target = _symlink_target_status(cand, root)
                if deny_link:
                    if _add_rule(cand):
                        return rules
                elif dir_target is not None and dir_target not in ancestors:
                    dirs_to_visit.append((cand, dir_target, ancestors | {dir_target}))
                continue

            if is_sensitive_relative_path(rel):
                if _add_rule(cand):
                    return rules

        queue.extend(dirs_to_visit)
    return rules


def agy_readonly_settings(*, workspace: Path | None = None) -> dict[str, Any]:
    """Read-only `agy --settings` payload blocking writes, commands, URLs, MCP, and secrets.

    Uses `toolPermission: "request-review"` (not `"strict"`, which auto-denies `ReadFile` in
    headless `agy 1.5.15` even with an allow rule) plus an explicit `read_file(<workspace>)`
    allow rule when `workspace` is set. Because `agy` evaluates `Deny > Ask > Allow`, concrete
    `read_file(<sensitive_path>)` entries in `deny` still block credential files while
    `allowNonWorkspaceAccess: False` keeps reads inside `cwd`.
    """
    allow: list[str] = []
    if workspace is not None:
        try:
            root = workspace.resolve()
            if root.is_dir():
                allow.append(f"read_file({root})")
        except (OSError, RuntimeError):
            pass
    deny = [
        "command(*)",
        "write_file(*)",
        "read_url(*)",
        "execute_url(*)",
        "download_url(*)",
        "mcp(*)",
        *agy_sensitive_read_deny_rules(workspace),
    ]
    perms: dict[str, Any] = {"deny": deny}
    if allow:
        perms["allow"] = allow
    return {
        "agentMode": "",
        "toolPermission": "request-review",
        "allowNonWorkspaceAccess": False,
        "disableSlashCommands": True,
        "permissions": perms,
    }


def agy_permission_settings(
    *,
    allowed_commands: Iterable[str],
    auto_run_commands: bool,
    allow_web: bool,
    always_allowed: Iterable[str] = (),
    read_only: bool = False,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """The session approvals as an `agy --settings` file (`permissions.allow` / `deny`)."""
    deny = [f"command({prefix})" for prefix in AGY_HIGH_RISK_PREFIXES]
    if read_only:
        deny.append("write_file(*)")
    if workspace is not None:
        deny.extend(agy_sensitive_read_deny_rules(workspace))
    if auto_run_commands and not read_only:
        allow = ["command(*)"]
    else:
        keys = dict.fromkeys(
            AGY_READ_ONLY_COMMANDS
            if read_only
            else [*AGY_READ_ONLY_COMMANDS, *always_allowed, *allowed_commands]
        )
        allow = [f"command({key})" for key in keys]
    if allow_web:
        allow.append("read_url(*)")
    return {"permissions": {"allow": allow, "deny": deny}}


@dataclass(frozen=True)
class ClaudeTurnPolicy:
    """Concrete Claude Code CLI permission flags projected from `SessionPolicy`."""

    in_folder: bool
    tools: list[str]
    allowed_tools: list[str] | None
    permission_mode: str
    disallowed_tools: list[str]


def _parse_command_rules(command_rules: Sequence[str]) -> list[tuple[Decision, bool, str]]:
    parsed: list[tuple[Decision, bool, str]] = []
    for raw in command_rules:
        match = _RULE_RE.match(raw.strip())
        if not match:
            raise ValueError(
                f"Bad command rule {raw!r}: use command(prefix) or "
                "command(regex:pattern), optionally prefixed allow:/ask:/deny:"
            )
        action = match.group(1) or "ask"
        parsed.append((action, bool(match.group(2)), match.group(3)))  # type: ignore[arg-type]
    return parsed


@dataclass
class SessionPolicy:
    """Single in-process source of truth for session permissions and harness projections.

    Implements `ConfirmationPolicy` for `GuardedToolExecutor` while projecting identical
    invariants onto Claude Code flags/live approvals and `agy --settings`.
    """

    permission_mode: PermissionMode = "ask"
    allowed_commands: list[str] = field(default_factory=list)
    auto_run_commands: bool = False
    allow_web: bool = False
    always_allowed_agy_commands: tuple[str, ...] = ()
    command_rules: list[str] = field(default_factory=list)
    workspace_root: Path | None = None
    _parsed_rules: list[tuple[Decision, bool, str]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        normalized = (self.permission_mode or "ask").strip().lower()
        if normalized not in ("ask", "auto-edit", "read-only"):
            raise ValueError(f"Unknown permission mode {self.permission_mode!r}")
        self.permission_mode = normalized  # type: ignore[assignment]
        self._parsed_rules = _parse_command_rules(self.command_rules)

    def _rule_for(self, command: str) -> Decision | None:
        stripped = command.strip()
        for action, is_regex, pattern in self._parsed_rules:
            if (is_regex and re.search(pattern, stripped)) or (
                not is_regex and (stripped == pattern or stripped.startswith(pattern + " "))
            ):
                return action
        return None

    def decision(
        self,
        tool_name: str,
        args: dict[str, Any],
        assessment: PolicyAssessment,
        *,
        in_sandbox: bool,
    ) -> Decision:
        if assessment.hard_deny:
            return "deny"
        if self.permission_mode == "read-only":
            if tool_name in READ_ONLY_TOOLS:
                return "allow"
            if tool_name == "web_fetch":
                return "allow" if self.allow_web else "ask"
            return "deny"
        if tool_name in SHELL_TOOLS:
            cmd = str(args.get("command") or "")
            ruled = self._rule_for(cmd)
            if ruled is not None:
                return ruled
            if (
                self.workspace_root is not None
                and session_allows_command(
                    cmd,
                    allowed=self.allowed_commands,
                    allow_all=self.auto_run_commands,
                    workspace_root=self.workspace_root,
                )
            ):
                return "allow"
            return "ask"
        if tool_name in READ_ONLY_TOOLS:
            return "allow"
        if tool_name in WRITE_TOOLS and self.permission_mode == "auto-edit":
            return "allow" if assessment.risk is SecurityRisk.LOW else "ask"
        return "ask"

    def record_approval_choice(
        self,
        action: str,
        choice: str,
        *,
        session_keys: Sequence[str] | None = None,
    ) -> tuple[str, bool]:
        """Apply a user's approval choice to session policy state.

        Returns `(normalized_decision, state_changed)` with zero UI side effects.
        """
        low = choice.strip().lower()
        is_edit = action in ("write_file", "edit_file")
        is_command = action == "run_command"
        is_web = action == "web_fetch"
        if low in ("a", "auto", "always") and is_edit:
            changed = self.permission_mode != "auto-edit"
            self.permission_mode = "auto-edit"
            return "auto", changed
        if low in ("s", "session") and is_command and session_keys:
            added = False
            for key in session_keys:
                if key not in self.allowed_commands:
                    self.allowed_commands.append(key)
                    added = True
            return "session", added
        if low in ("a", "all") and is_command:
            changed = not self.auto_run_commands
            self.auto_run_commands = True
            return "all", changed
        if low in ("w", "web") and is_web:
            changed = not self.allow_web
            self.allow_web = True
            return "web", changed
        if low in ("y", "yes"):
            return "yes", False
        return "no", False

    def claude_turn_policy(self, *, direct: bool, has_approver: bool) -> ClaudeTurnPolicy:
        """Project this session policy onto Claude Code CLI flags."""
        read_only = self.permission_mode == "read-only"
        in_folder = direct and (has_approver or self.permission_mode != "ask")
        allowed: list[str] | None = None
        if has_approver:
            edits_ask = in_folder and self.permission_mode == "ask"
            allowed = ["Read", "Grep", "Glob"] + (
                [] if read_only or edits_ask else ["Edit", "Write"]
            )
            tools = (
                ["Read", "Grep", "Glob"]
                + ([] if read_only else ["Edit", "Write", "Bash"])
                + ["WebFetch", "WebSearch"]
            )
            perm = "default"
        else:
            tools = (
                ["Read", "Grep", "Glob"]
                if read_only
                else ["Read", "Grep", "Glob", "Edit", "Write"]
            )
            perm = "plan" if read_only else "acceptEdits"
        disallowed = list(CLAUDE_SENSITIVE_READ_RULES) if in_folder else []
        return ClaudeTurnPolicy(
            in_folder=in_folder,
            tools=tools,
            allowed_tools=allowed,
            permission_mode=perm,
            disallowed_tools=disallowed,
        )

    def agy_turn_policy(self, *, direct: bool) -> tuple[bool, str]:
        """Return `(in_folder, agy_mode)` for an `agy` chat turn."""
        in_folder = direct and self.permission_mode == "auto-edit"
        mode = "plan" if self.permission_mode == "read-only" else "accept-edits"
        return in_folder, mode

    def turn_works_in_folder(
        self, provider: str, *, direct: bool, has_approver: bool = False
    ) -> bool:
        """Whether a chat turn on `provider` edits the user's folder directly."""
        if provider == "claude_code":
            return self.claude_turn_policy(direct=direct, has_approver=has_approver).in_folder
        if provider in ("agy", "antigravity"):
            in_folder, _ = self.agy_turn_policy(direct=direct)
            return in_folder
        return False

    def agy_settings(self, *, in_folder: bool = False) -> dict[str, Any]:
        """Project session command/web approvals onto an `agy --settings` payload."""
        return agy_permission_settings(
            allowed_commands=self.allowed_commands,
            auto_run_commands=self.auto_run_commands,
            allow_web=self.allow_web,
            always_allowed=self.always_allowed_agy_commands,
            read_only=(self.permission_mode == "read-only"),
            workspace=self.workspace_root if in_folder else None,
        )


class ApprovalTarget(Protocol):
    """Narrow public seam `make_harness_approver` uses (implemented by `WorkspaceToolkit`)."""

    permission_mode: str
    workspace: Path
    commands_run: list[str]

    def resolve_edit_target(self, raw_path: str) -> tuple[Path, Path, str]: ...
    async def confirm_action(self, action: str, title: str, preview: str) -> bool: ...
    async def confirm_command(self, cmd: str, *, title: str | None = None) -> bool: ...
    async def confirm_web(self, title: str, target: str) -> bool: ...
    def record_mutation(self, label: str) -> None: ...


def _proposed_edit_content(tool: str, data: dict[str, Any], current: str) -> str | None:
    """The file after a Claude `Edit` / `MultiEdit` / `Write`, or None when unresolvable."""
    if tool == "Write":
        content = data.get("content")
        return content if isinstance(content, str) else None
    edits = data.get("edits") if tool == "MultiEdit" else [data]
    if not isinstance(edits, list):
        return None
    text = current
    for edit in edits:
        if not isinstance(edit, dict):
            return None
        old = edit.get("old_string")
        new = edit.get("new_string")
        if not isinstance(old, str) or not old or not isinstance(new, str) or old not in text:
            return None
        text = text.replace(old, new) if edit.get("replace_all") else text.replace(old, new, 1)
    return text


def _edit_diff_preview(label: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            n=3,
        )
    )


async def _approve_harness_edit(
    target_host: ApprovalTarget, who: str, tool: str, data: dict[str, Any]
) -> ApprovalDecision:
    from atlas.harnesses.approval_bridge import ApprovalDecision

    raw = str(data.get("file_path") or "").strip()
    if not raw:
        return ApprovalDecision(False, f"{tool} needs a file_path.")
    if target_host.permission_mode == "read-only":
        return ApprovalDecision(False, "The user's session is read-only: edits are off.")
    try:
        root, target, label = target_host.resolve_edit_target(raw)
    except ValueError as exc:
        return ApprovalDecision(False, f"Atlas only allows edits inside the folder ({exc}).")
    verdict = PolicyRailSecurityAnalyzer().analyze(
        "write_file", {"path": str(target)}, workspace_root=root
    )
    if verdict.hard_deny:
        reason = "; ".join(verdict.reasons) or verdict.rule_id or "policy rail"
        return ApprovalDecision(False, f"Atlas never allows this edit ({reason}).")
    current = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
    proposed = _proposed_edit_content(tool, data, current)
    preview = (
        _edit_diff_preview(label, current, proposed)
        if proposed is not None
        else f"{tool} {label}\n{json.dumps(data, ensure_ascii=False)[:4000]}"
    )
    verb = "write" if tool == "Write" else "edit"
    action = "write_file" if tool == "Write" else "edit_file"
    if await target_host.confirm_action(action, f"{who} wants to {verb} {label}", preview):
        target_host.record_mutation(label)
        return ApprovalDecision(True)
    return ApprovalDecision(False, f"The user declined the {verb} to {label}.")


def make_harness_approver(toolkit: ApprovalTarget, *, who: str) -> ApprovalHandler:
    """Answer a Claude Code tool use with Atlas's approvals via the public `ApprovalTarget` seam."""
    from atlas.harnesses.approval_bridge import ApprovalDecision

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        tool = request.tool_name
        data = request.input
        if tool in HARNESS_EDIT_TOOLS:
            return await _approve_harness_edit(toolkit, who, tool, data)
        if tool == "Bash":
            cmd = str(data.get("command") or "").strip()
            if not cmd:
                return ApprovalDecision(False, "Empty command.")
            if toolkit.permission_mode == "read-only":
                return ApprovalDecision(
                    False, "The user's session is read-only: commands are off."
                )
            verdict = PolicyRailSecurityAnalyzer().analyze(
                "run_command", {"command": cmd}, workspace_root=toolkit.workspace
            )
            if verdict.hard_deny:
                reason = "; ".join(verdict.reasons) or verdict.rule_id or "policy rail"
                return ApprovalDecision(False, f"Atlas never runs this command ({reason}).")
            ok = await toolkit.confirm_command(
                cmd, title=f"{who} wants to run a command in its copy of the folder"
            )
            if ok:
                toolkit.commands_run.append(cmd)
                return ApprovalDecision(True)
            return ApprovalDecision(False, f"The user declined the command `{cmd}`.")
        if tool in ("WebFetch", "WebSearch"):
            if tool == "WebFetch":
                target = str(data.get("url") or "")
                title = f"{who} wants to read a web page"
            else:
                target = f"search: {data.get('query') or ''}"
                title = f"{who} wants to search the web"
            if await toolkit.confirm_web(title, target):
                return ApprovalDecision(True)
            return ApprovalDecision(False, "The user declined web access for this.")
        return ApprovalDecision(False, f"Atlas does not allow the {tool or 'unknown'} tool here.")

    return approve


# --- Session approvals for shell commands (docs/SESSION_COMMAND_APPROVALS.md) -------------

# Programs that never get a per-program session rule: they run other code or other programs.
_NO_SESSION_RULE = frozenset(
    {*_SHELL_INTERPRETERS, "eval", "source", ".", "exec", "xargs", "sudo", "doas", "su"}
)
_PRIVILEGE_PREFIXES = frozenset({"sudo", "doas", "su"})
# Tools whose first word picks what they do: the rule covers that subcommand only.
_SUBCOMMAND_TOOLS = frozenset(
    {"git", "npm", "pnpm", "yarn", "bun", "npx", "uv", "uvx", "pip", "pip3", "poetry",
     "cargo", "go", "gh", "docker", "kubectl", "brew", "make"}
)
# Interpreters: the rule covers one script or `-m module`, never inline code.
_SCRIPT_INTERPRETERS = frozenset(_INTERPRETERS - _NO_SESSION_RULE)
_FIND_ACTIONS = frozenset({"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fls"})


def _has_unquoted(command: str, chars: str) -> bool:
    """True when any of `chars` appears outside single or double quotes."""
    in_single = in_double = escape = False
    for ch in command:
        if escape:
            escape = False
            continue
        if ch == "\\" and not in_single:
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if not in_single and not in_double and ch in chars:
            return True
    return False


def _session_key(tokens: list[str]) -> str | None:
    head = tokens[0]
    prog = Path(head).name
    base = head if "/" in head else prog
    if prog in _NO_SESSION_RULE:
        return None
    if prog == "find" and any(
        t in _FIND_ACTIONS or t.startswith("-fprint") for t in tokens[1:]
    ):
        return None
    if prog in _SCRIPT_INTERPRETERS:
        if len(tokens) < 2:
            return None
        if tokens[1] == "-m" and len(tokens) > 2 and not tokens[2].startswith("-"):
            return f"{base} -m {tokens[2]}"
        if tokens[1].startswith("-"):
            return None
        return f"{base} {tokens[1]}"
    if prog in _SUBCOMMAND_TOOLS:
        if len(tokens) < 2 or tokens[1].startswith("-"):
            return None
        return f"{base} {tokens[1]}"
    return base


def session_command_keys(command: str) -> list[str] | None:
    """Rule keys for "allow for this session" (`ls`, `git status`, `python -m pytest`).

    `None` when the command is too complex to approve by program: redirects or here-docs,
    `$(...)`/backticks/`<(...)`, unparseable quoting, a shell or `eval`/`xargs`/`sudo`, `find`
    with an action that runs or deletes, or inline interpreter code.
    """
    if not command.strip():
        return None
    if _SUBST_RE.search(command) or "`" in command or _has_unquoted(command, "<>"):
        return None
    keys: list[str] = []
    for part in _split_shell_segments(command):
        part = part.strip()
        if not part:
            continue
        try:
            raw = shlex.split(part, posix=True)
        except ValueError:
            return None
        tokens = _unwrap(raw)
        if not tokens:
            return None
        prefix = raw[: len(raw) - len(tokens)]
        if any(Path(t).name in _PRIVILEGE_PREFIXES for t in prefix):
            return None
        key = _session_key(tokens)
        if key is None:
            return None
        if key not in keys:
            keys.append(key)
    return keys or None


def session_rule_offer(
    command: str, *, workspace_root: Path, home: Path | None = None
) -> list[str] | None:
    """Keys to offer as "Allow ... this session": only for simple, low-risk commands."""
    keys = session_command_keys(command)
    if keys is None:
        return None
    verdict = PolicyRailSecurityAnalyzer(home=home).analyze(
        "run_command", {"command": command}, workspace_root=workspace_root
    )
    if verdict.hard_deny or verdict.risk is not SecurityRisk.LOW:
        return None
    return keys


def session_allows_command(
    command: str,
    *,
    allowed: Collection[str],
    allow_all: bool,
    workspace_root: Path,
    home: Path | None = None,
) -> bool:
    """Whether a session approval lets `command` run without asking.

    High-risk, unknown and hard-denied commands always ask. "All commands" covers the rest;
    per-program rules cover low-risk commands whose every program was allowed.
    """
    if not allow_all and not allowed:
        return False
    verdict = PolicyRailSecurityAnalyzer(home=home).analyze(
        "run_command", {"command": command}, workspace_root=workspace_root
    )
    if verdict.hard_deny or verdict.risk in (SecurityRisk.HIGH, SecurityRisk.UNKNOWN):
        return False
    if allow_all:
        return True
    if verdict.risk is not SecurityRisk.LOW:
        return False
    keys = session_command_keys(command)
    return keys is not None and all(key in allowed for key in keys)


__all__ = [
    "AGY_HIGH_RISK_PREFIXES",
    "AGY_READ_ONLY_COMMANDS",
    "CLAUDE_SENSITIVE_READ_RULES",
    "HARNESS_EDIT_TOOLS",
    "READ_ONLY_TOOLS",
    "SAFE_ENV_EXAMPLE_NAMES",
    "SENSITIVE_ABSOLUTE_PATHS",
    "SENSITIVE_DIR_NAMES",
    "SENSITIVE_FILE_NAMES",
    "SENSITIVE_FILE_SUFFIXES",
    "SENSITIVE_HOME_SUBPATHS",
    "ApprovalTarget",
    "ClaudeTurnPolicy",
    "ConfirmationPolicy",
    "EnsembleSecurityAnalyzer",
    "NeverConfirm",
    "PermissionMode",
    "PolicyAssessment",
    "PolicyRailSecurityAnalyzer",
    "SecurityAnalyzer",
    "SecurityRisk",
    "SessionPolicy",
    "agy_permission_settings",
    "agy_readonly_settings",
    "agy_sensitive_read_deny_rules",
    "is_protected_system_path",
    "is_sensitive_relative_path",
    "make_harness_approver",
    "session_allows_command",
    "session_command_keys",
    "session_rule_offer",
]
