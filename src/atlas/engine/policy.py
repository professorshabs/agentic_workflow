"""Deterministic tool-call safety: `PolicyRail` analysis and confirmation presets (B3, B8).

`PolicyRailSecurityAnalyzer` reads shell commands the way a shell would (pipes, `&&`, `;`,
`$(...)`, `env`/`sudo`/`command`/`exec` prefixes) and marks a small set of actions as
`hard_deny`: piping a download into an interpreter, raw-disk writes, deleting `/`, `~` or a
parent folder, and touching credential folders. `hard_deny` is a floor: no preset (not
even `turbo`) and no "never confirm" policy can allow it.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Collection
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import Field

from atlas.engine.base import EngineModel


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
_SENSITIVE_SUBPATHS = (
    ".ssh", ".aws", ".gnupg", ".claude", ".codex", ".atlas", ".config/gcloud", ".kube",
    ".docker/config.json", ".netrc", "Library/Keychains", "Documents/brain/personal",
)
_SENSITIVE_ABSOLUTE = ("/etc/shadow", "/etc/sudoers", "/etc/master.passwd")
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


def _is_sensitive(raw: str, home: Path, *, workspace_root: Path | None = None) -> bool:
    text = _expand_home(raw, home)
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
    homes = [str(home).rstrip("/")]
    try:
        resolved_home = str(home.resolve()).rstrip("/")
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
        if any(inside(cand, p) for p in _SENSITIVE_ABSOLUTE):
            return True
        in_workspace = any(inside(cand, ws) for ws in workspaces)
        for home_s in homes:
            for sub in _SENSITIVE_SUBPATHS:
                target = os.path.normpath(f"{home_s}/{sub}")
                if not inside(cand, target):
                    continue
                # Claude Code's copy of the folder and session worktrees live under
                # ~/.atlas/sessions/: inside such a workspace, paths (and bare words such as
                # `npm`, resolved against it) are project files, not credentials.
                if in_workspace and any(inside(ws, target) for ws in workspaces):
                    continue
                return True
    return False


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
            if Path(path).name in (".env", "id_rsa", "id_ed25519", "credentials.json"):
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


class AlwaysConfirm:
    def decision(
        self,
        tool_name: str,
        args: dict[str, Any],
        assessment: PolicyAssessment,
        *,
        in_sandbox: bool,
    ) -> Decision:
        return _floor(assessment) or ("allow" if tool_name in READ_ONLY_TOOLS else "ask")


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


class ConfirmRisky:
    def __init__(self, threshold: SecurityRisk = SecurityRisk.MEDIUM) -> None:
        self.threshold = threshold

    def decision(
        self,
        tool_name: str,
        args: dict[str, Any],
        assessment: PolicyAssessment,
        *,
        in_sandbox: bool,
    ) -> Decision:
        if _floor(assessment):
            return "deny"
        return "ask" if _RISK_RANK[assessment.risk] >= _RISK_RANK[self.threshold] else "allow"


_RULE_RE = re.compile(r"^(?:(allow|ask|deny):)?command\((regex:)?(.+)\)$")


class PresetPolicy:
    """agy-style presets plus per-command rules such as `deny:command(git push)`.

    - `request-review`: ask before every write and command (reads are free);
    - `default`: inside the sandbox, edits and low-risk commands run; otherwise ask;
    - `auto`: low/medium risk runs, high/unknown asks;
    - `turbo`: everything runs except the `hard_deny` floor.
    """

    PRESETS = ("request-review", "default", "auto", "turbo")

    def __init__(self, preset: str = "request-review", command_rules: list[str] | None = None):
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown confirmation preset {preset!r}")
        self.preset = preset
        self.rules: list[tuple[Decision, bool, str]] = []
        for raw in command_rules or []:
            match = _RULE_RE.match(raw.strip())
            if not match:
                raise ValueError(f"Bad command rule {raw!r}: use command(prefix) or "
                                 "command(regex:pattern), optionally prefixed allow:/ask:/deny:")
            action = (match.group(1) or "ask")
            self.rules.append((action, bool(match.group(2)), match.group(3)))  # type: ignore[arg-type]

    def _rule_for(self, command: str) -> Decision | None:
        stripped = command.strip()
        for action, is_regex, pattern in self.rules:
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
        if tool_name in SHELL_TOOLS:
            ruled = self._rule_for(str(args.get("command") or ""))
            if ruled is not None:
                return ruled
        if tool_name in READ_ONLY_TOOLS:
            return "allow"
        rank = _RISK_RANK[assessment.risk]
        if self.preset == "turbo":
            return "allow"
        if self.preset == "auto":
            return "allow" if rank <= _RISK_RANK[SecurityRisk.MEDIUM] else "ask"
        if self.preset == "default":
            if in_sandbox and rank == _RISK_RANK[SecurityRisk.LOW]:
                return "allow"
            return "ask"
        return "ask"


def policy_for_permission_mode(mode: str, command_rules: list[str] | None = None) -> PresetPolicy:
    """Map Atlas's `/permissions` modes (and the agy preset names) onto a policy."""
    normalized = (mode or "ask").strip().lower()
    mapping = {
        "ask": "request-review",
        "request-review": "request-review",
        "auto-edit": "default",
        "default": "default",
        "auto": "auto",
        "turbo": "turbo",
    }
    if normalized == "read-only":
        return _ReadOnlyPolicy()
    return PresetPolicy(mapping.get(normalized, "request-review"), command_rules)


class _ReadOnlyPolicy(PresetPolicy):
    def __init__(self) -> None:
        super().__init__("request-review")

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
        return "allow" if tool_name in READ_ONLY_TOOLS else "deny"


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
    "READ_ONLY_TOOLS",
    "AlwaysConfirm",
    "ConfirmRisky",
    "ConfirmationPolicy",
    "EnsembleSecurityAnalyzer",
    "NeverConfirm",
    "PolicyAssessment",
    "PolicyRailSecurityAnalyzer",
    "PresetPolicy",
    "SecurityAnalyzer",
    "SecurityRisk",
    "policy_for_permission_mode",
    "session_allows_command",
    "session_command_keys",
    "session_rule_offer",
]
