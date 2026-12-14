"""Workspace DIY tools and interactive approval gate for Atlas chat."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import fnmatch
import json
import os
import re
import shutil
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

import httpx

from atlas.engine.agent_tools import AgentToolState, agent_tool_schemas, select_agent_tools
from atlas.engine.capabilities import ModelCapabilities
from atlas.engine.edit import EditError, FileHistoryManager, atomic_write_text, resolve_unique_edit
from atlas.engine.escape_filter import strip_pty_queries
from atlas.engine.middleware import is_verify_command
from atlas.engine.policy import (
    PolicyRailSecurityAnalyzer,
    SecurityRisk,
    session_allows_command,
    session_rule_offer,
)
from atlas.engine.tools import coerce_and_normalize_args
from atlas.engine.truncate import maybe_truncate, wrap_untrusted_tool_result
from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalHandler, ApprovalRequest
from atlas.harnesses.base import _WORKSPACE_IGNORED_DIRS, _is_sensitive_snapshot_path
from atlas.harnesses.local_openai import (
    _list_files_tool,
    _read_file_tool,
    _resolve_workspace_path,
    _run_command_tool,
    _write_file_tool,
)
from atlas.knowledge import (
    KnowledgeConfig,
    format_brain_results,
    format_qdrant_results,
    read_brain_note,
    search_brain,
    search_qdrant,
    wrap_untrusted_knowledge,
)
from atlas.skills import readable_skill_dirs
from atlas.verify import credential_free_env
from atlas.webfetch import WebFetchError, fetch_web_text

ApprovalCallback = Callable[[str, str, str], Awaitable[str]]
RUN_COMMAND_PREVIEW_PREFIX = "$ "


def command_from_preview(preview: str) -> str:
    """The shell command in a `run_command` approval preview (`$ <command>`)."""
    if preview.startswith(RUN_COMMAND_PREVIEW_PREFIX):
        return preview[len(RUN_COMMAND_PREVIEW_PREFIX) :]
    return preview
# Returns: "yes" | "no" | "auto" (switch session to auto-edit)

_MAX_SEARCH_CHARS = 8_000
_MAX_SKILL_FILE_BYTES = 256 * 1024


def _unified_diff(path_label: str, old_text: str, new_text: str) -> str:
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{path_label}",
            tofile=f"b/{path_label}",
            n=3,
        )
    )
    text = "".join(lines)
    if len(text) > 6000:
        return text[:6000] + "\n... [diff truncated]"
    return text


def glob_files_in_workspace(workspace: Path, pattern: str = "*", max_results: int = 200) -> str:
    """List files inside `workspace` matching `pattern`, skipping ignored directories."""
    root = workspace.resolve()
    pat = (pattern or "*").strip()
    matches: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _WORKSPACE_IGNORED_DIRS)
        for fname in sorted(filenames):
            rel = (Path(dirpath) / fname).relative_to(root).as_posix()
            if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(fname, pat):
                matches.append(rel)
                if len(matches) >= max_results:
                    return "\n".join(matches) + f"\n... (truncated at {max_results} results)"
    return "\n".join(matches) if matches else f"(no files matched '{pat}')"


async def grep_search_workspace(
    workspace: Path,
    pattern: str,
    *,
    path: str = ".",
    max_matches: int = 80,
) -> str:
    """Search files inside `workspace` via `rg` when installed, else Python regex."""
    if not pattern.strip():
        return "Error: search pattern must not be empty."
    target, rel_posix = _resolve_workspace_path(workspace.resolve(), path or ".")
    if not target.exists():
        return f"Path not found: {rel_posix}"

    root = workspace.resolve()
    try:
        target_rel = target.relative_to(root)
    except ValueError:
        return "Error: search target escapes workspace directory."
    if _is_sensitive_snapshot_path(target_rel):
        return "(no matches: sensitive files are excluded)"

    rg_bin = shutil.which("rg")
    if rg_bin:
        args = [
            rg_bin,
            "--json",
            "--max-count",
            "10",
            "--max-filesize",
            "512K",
            "--",
            pattern,
            str(target),
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=str(workspace.resolve()),
                env=credential_free_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=15.0)
            out = out_b.decode("utf-8", errors="replace").strip()
            if proc.returncode == 0 and out:
                lines: list[str] = []
                for raw_line in out.splitlines():
                    try:
                        event = json.loads(raw_line)
                    except json.JSONDecodeError:
                        lines = []
                        break
                    if event.get("type") != "match":
                        continue
                    data = event.get("data") or {}
                    raw_match_path = (data.get("path") or {}).get("text")
                    if not raw_match_path:
                        continue
                    match_path = Path(raw_match_path)
                    if not match_path.is_absolute():
                        match_path = root / match_path
                    try:
                        real_path = match_path.resolve()
                        match_rel = real_path.relative_to(root)
                    except (OSError, ValueError):
                        continue
                    if _is_sensitive_snapshot_path(match_rel):
                        continue
                    text = (data.get("lines") or {}).get("text", "").rstrip("\r\n")
                    lines.append(
                        f"{match_rel.as_posix()}:{data.get('line_number', 0)}: {text}"
                    )
                    if len(lines) >= max_matches:
                        break
                result = "\n".join(lines)
                if not result:
                    return f"(no matches for '{pattern}')"
                return (
                    result[:_MAX_SEARCH_CHARS] + "\n... [truncated]"
                    if len(result) > _MAX_SEARCH_CHARS
                    else result
                )
            if proc.returncode == 1:
                return f"(no matches for '{pattern}')"
            err = err_b.decode("utf-8", errors="replace").strip()
            if proc.returncode == 2 and err:
                return f"Search error: {err}"
        except Exception:
            pass

    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"Invalid regex '{pattern}': {exc}"

    hits: list[str] = []
    scan_root = target
    files: list[Path]
    if scan_root.is_file():
        files = [scan_root]
    else:
        files = []
        for dp, dns, fns in os.walk(scan_root):
            dns[:] = sorted(d for d in dns if d not in _WORKSPACE_IGNORED_DIRS)
            for fn in sorted(fns):
                files.append(Path(dp) / fn)
    for fpath in files:
        if fpath.is_symlink():
            continue
        try:
            rel = fpath.resolve().relative_to(root)
        except (OSError, ValueError):
            continue
        if _is_sensitive_snapshot_path(rel):
            continue
        try:
            if fpath.stat().st_size > 512_000:
                continue
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                hits.append(f"{rel.as_posix()}:{lineno}: {line[:200]}")
                if len(hits) >= max_matches:
                    out_txt = "\n".join(hits)
                    return out_txt[:_MAX_SEARCH_CHARS] + "\n... [truncated]"
    return "\n".join(hits) if hits else f"(no matches for '{pattern}')"


# Tools that read the user's knowledge (Qdrant, the Obsidian brain).
KNOWLEDGE_TOOL_NAMES: frozenset[str] = frozenset(
    {"search_qdrant", "search_brain", "read_brain_note"}
)


WEB_FETCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_fetch",
        "description": (
            "Read a public web page by URL (http or https) and return its text. The user "
            "approves each page (or all pages this session). There is no web search: you need "
            "the URL."
        ),
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Full http(s) URL."}},
            "required": ["url"],
        },
    },
}


def chat_tool_schemas(
    *,
    allow_shell: bool = True,
    include_consult: bool = True,
    include_undo: bool = False,
    include_web: bool = False,
) -> list[dict[str, Any]]:
    """OpenAI-compatible tool definitions exposed to DIY chat drivers."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files inside the workspace directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative directory path."}
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "glob_files",
                "description": "Find files matching a glob pattern (e.g. '*.py', 'src/**/*.py').",
                "parameters": {
                    "type": "object",
                    "properties": {"pattern": {"type": "string", "description": "Glob pattern."}},
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace files with a regex or substring pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regex or literal text."},
                        "path": {
                            "type": "string",
                            "description": "Relative subpath (default '.').",
                        },
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": (
                    "Read line ranges from a UTF-8 file inside the workspace, or from an active "
                    "read-only chat skill via `skill:<name>/<rel_path>`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": (
                    "Replace the first exact occurrence of old_text with new_text in a file."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
    ]
    if allow_shell:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": (
                        "Run a shell command inside the workspace "
                        "(environment credentials stripped)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout_seconds": {"type": "integer"},
                        },
                        "required": ["command"],
                    },
                },
            }
        )
    if include_web:
        tools.append(WEB_FETCH_TOOL)
    if include_consult:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "consult_supervisors",
                    "description": (
                        "Ask read-only parallel supervisors (Sonnet || Neon Medium) for "
                        "architectural or debugging guidance on a hard problem."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "relevant_files": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "current_hypothesis": {"type": "string"},
                        },
                        "required": ["question"],
                    },
                },
            }
        )
    tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "search_qdrant",
                    "description": (
                        "Search the local Qdrant vector database (e.g. `knowledge_base` or "
                        "`ee_playbooks__active`) for client docs, architecture notes, and "
                        "engineering playbooks."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query text."},
                            "collection": {
                                "type": "string",
                                "description": (
                                    "Optional collection/alias (`knowledge_base`, "
                                    "`ee_playbooks__active`)."
                                ),
                            },
                            "doc_type": {"type": "string"},
                            "client_name": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_brain",
                    "description": (
                        "Search the shared Obsidian brain & wiki (`open_brain`) read-only for "
                        "past decisions, project findings, wiki articles, and workflows."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query text."},
                            "scope": {
                                "type": "string",
                                "enum": ["all", "wiki", "machine", "human"],
                                "description": "Folder scope inside open_brain (default 'all').",
                            },
                            "limit": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_brain_note",
                    "description": (
                        "Read a line range from a Markdown note in Obsidian `open_brain` "
                        "(e.g. `machine/MEMORY.md` or `machine/wiki/...`)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "rel_path": {"type": "string"},
                            "start_line": {"type": "integer"},
                            "end_line": {"type": "integer"},
                        },
                        "required": ["rel_path"],
                    },
                },
            },
        ]
    )
    if include_undo:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "undo_edit",
                    "description": "Restore a file to its content before the last edit or write.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        )
    return tools


class WorkspaceToolkit:
    """Permission-gated workspace tool dispatcher for DIY chat."""

    def __init__(
        self,
        workspace: Path,
        *,
        permission_mode: str = "ask",
        allow_shell: bool = True,
        approval_cb: ApprovalCallback | None = None,
        consult_cb: Callable[[str, list[str], str], Awaitable[str]] | None = None,
        knowledge_cfg: KnowledgeConfig | None = None,
        skills_cfg: dict[str, Any] | None = None,
        apply_arg_aliases: bool = True,
        output_max_chars: int = 12_000,
        agent_state: AgentToolState | None = None,
        history_dir: Path | None = None,
        include_undo: bool = False,
        session_command_rules: Iterable[str] | None = None,
        auto_run_commands: bool = False,
        allow_web: bool = False,
        extra_roots: Iterable[Path | str] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        # Folders added with `/add-dir`: reached by absolute path, same approvals as the
        # workspace (docs/SUPERVISE_SESSION_DESIGN.md, Phase 2).
        self.extra_roots: list[Path] = [Path(p).expanduser().resolve() for p in extra_roots or ()]
        self.skills_cfg: dict[str, Any] = dict(skills_cfg) if skills_cfg else {}
        # Live plan tools (`update_steps`, `update_focus`, `task_tracker`, `think`).
        self.agent_state = agent_state
        # Display hooks (the TUI's live tool label and tool blocks); never affect results.
        self.on_tool_start: Callable[[str, dict[str, Any]], None] | None = None
        self.on_tool_end: Callable[[str, dict[str, Any], str, float], None] | None = None
        # The last test/lint command the model ran, for `/goal`'s critics.
        self.last_verify_command: str | None = None
        self.last_verify_exit_code: int | None = None
        self.last_verify_output: str = ""
        # Disk-backed undo snapshots before write/edit, when history_dir is configured.
        self.history_manager: FileHistoryManager | None = (
            FileHistoryManager(history_dir) if history_dir is not None else None
        )
        self.include_undo = include_undo
        # Repair small-model argument slips (`"42"`, `file_path`); off for cloud models.
        self.apply_arg_aliases = apply_arg_aliases
        self.output_max_chars = output_max_chars
        self._schemas = {
            t["function"]["name"]: t["function"].get("parameters") or {}
            for t in chat_tool_schemas(
                allow_shell=True, include_consult=True, include_undo=True, include_web=True
            )
        }
        # Set by a successful write/edit to code, cleared by a passing test/lint command.
        self.mutated_since_last_verify = False
        self.permission_mode = permission_mode
        self.allow_shell = allow_shell
        self.approval_cb = approval_cb
        # Session approvals for shell commands (docs/SESSION_COMMAND_APPROVALS.md).
        self.session_command_rules: set[str] = set(session_command_rules or ())
        self.auto_run_commands = auto_run_commands
        # Session approval for web pages (`web_fetch`, Claude's WebFetch / WebSearch).
        self.allow_web = allow_web
        self.consult_cb = consult_cb
        self.knowledge_cfg = knowledge_cfg or KnowledgeConfig.from_dict(None)
        self.tool_error_streak = 0
        self.command_failures: dict[str, int] = {}
        self.last_error: str | None = None
        self.files_touched: list[str] = []
        # What the Qdrant / Obsidian tools returned this turn (`/supervise` passes it on).
        self.knowledge_results: list[str] = []
        # Shell commands that ran this turn (a command may change files Atlas can't see).
        self.commands_run: list[str] = []
        # Declines (by the user or the permission mode) are not model failures.
        self.declined_count = 0
        # Time spent waiting on the user or on supervisors, excluded from Gemma's time limit.
        self.waiting_seconds = 0.0
        self._waiting_since: float | None = None

    def _root_for(self, raw_path: str) -> tuple[Path, str]:
        """The folder a tool path belongs to: an added folder for an absolute path inside one,
        else the workspace. Paths are checked against that folder by the tools themselves."""
        text = (raw_path or "").strip()
        if text.startswith("~"):
            text = str(Path(text).expanduser())
        if text and os.path.isabs(text):
            logical = Path(os.path.normpath(text))
            for root in self.extra_roots:
                if logical == root or root in logical.parents:
                    return root, text
        return self.workspace, raw_path

    def _label(self, root: Path, rel_posix: str) -> str:
        return rel_posix if root == self.workspace else str(root / rel_posix)

    def _read_skill_file(
        self,
        raw_path: str,
        *,
        start_line: int = 1,
        end_line: int = 500,
    ) -> str:
        spec = raw_path[6:].strip() if raw_path.lower().startswith("skill:") else ""
        if not spec or "\\" in spec or spec.startswith("/") or "/" not in spec:
            return f"Error: expected 'skill:<name>/<rel_path>', got '{raw_path}'."
        if len(spec) >= 2 and spec[1] == ":":
            return "Error: skill read target escapes skill directory."
        skill_name, rel_raw = spec.split("/", 1)
        skill_name = skill_name.strip()
        rel_raw = rel_raw.strip()
        if not skill_name or skill_name in (".", "..") or not rel_raw:
            return f"Error: expected 'skill:<name>/<rel_path>', got '{raw_path}'."
        if len(rel_raw) >= 2 and rel_raw[1] == ":":
            return "Error: skill read target escapes skill directory."
        parts = rel_raw.split("/")
        if any(seg in ("", ".", "..") for seg in parts):
            return "Error: skill read target escapes skill directory."

        allowed_dirs = readable_skill_dirs("chat", self.skills_cfg)
        if skill_name not in allowed_dirs:
            return f"Error: skill '{skill_name}' is not allowed for chat."

        skill_root = allowed_dirs[skill_name].resolve()
        cursor = skill_root
        for seg in parts:
            cursor = cursor / seg
            if cursor.is_symlink():
                try:
                    cursor.resolve().relative_to(skill_root)
                except (OSError, ValueError):
                    return "Error: skill read target escapes skill directory."
        try:
            target = cursor.resolve()
            rel_posix = target.relative_to(skill_root).as_posix()
        except (OSError, ValueError):
            return "Error: skill read target escapes skill directory."

        if not target.is_file():
            return f"Error: skill file not found: {raw_path}"
        if target.stat().st_size > _MAX_SKILL_FILE_BYTES:
            return "Error: skill file exceeds maximum allowed size (256 KB)."
        data = target.read_bytes()
        if b"\x00" in data:
            return "Error: skill file appears to be binary."
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return "Error: skill file is not valid UTF-8 text."

        lines = text.splitlines()
        total = len(lines)
        source_label = f"skill:{skill_name}/{rel_posix}"
        if total == 0:
            return wrap_untrusted_tool_result(
                f"{source_label} is empty (0 lines).", source=source_label
            )
        start = max(1, int(start_line or 1))
        end = max(start, int(end_line or (start + 499)))
        if start > total:
            return wrap_untrusted_tool_result(
                f"{source_label} has only {total} lines (requested start_line={start}).",
                source=source_label,
            )
        slice_end = min(end, total)
        selected = lines[start - 1 : slice_end]
        body = "\n".join(f"{idx}: {line}" for idx, line in enumerate(selected, start=start))
        if slice_end < total:
            body += (
                f"\n... [lines {start}-{slice_end} of {total}; next start_line={slice_end + 1}]"
            )
        clipped = maybe_truncate(body, max_chars=self.output_max_chars)
        return wrap_untrusted_tool_result(clipped, source=source_label)

    async def _wait_outside_model(self, awaitable: Awaitable[Any]) -> Any:
        started = time.monotonic()
        self._waiting_since = started
        try:
            return await awaitable
        finally:
            self.waiting_seconds += time.monotonic() - started
            self._waiting_since = None

    def active_seconds(self, since: float) -> float:
        """Seconds since `since` that were not spent waiting for the user or supervisors."""
        now = time.monotonic()
        current_wait = now - self._waiting_since if self._waiting_since is not None else 0.0
        return now - since - self.waiting_seconds - current_wait

    def _note_mutation(self, rel_posix: str) -> None:
        if rel_posix not in self.files_touched:
            self.files_touched.append(rel_posix)
        if not rel_posix.lower().endswith((".md", ".markdown", ".txt", ".rst", ".adoc")):
            self.mutated_since_last_verify = True

    async def _confirm(self, action: str, title: str, preview: str) -> bool:
        if self.permission_mode == "read-only":
            return False
        if self.permission_mode == "auto-edit" and action in ("write_file", "edit_file"):
            return True
        if self.approval_cb is None:
            return False
        decision = str(
            await self._wait_outside_model(self.approval_cb(action, title, preview))
        ).strip().lower()
        if decision == "auto":
            if action in ("write_file", "edit_file"):
                self.permission_mode = "auto-edit"
            return True
        return decision in ("y", "yes")

    async def confirm_web(self, title: str, target: str) -> bool:
        """Approve reading a web page or a web search: the session approval, then the user.

        The user may answer `web` to allow web access for the rest of the session. Reading
        the web changes nothing, so this works in every permission mode.
        """
        if self.allow_web:
            return True
        if self.approval_cb is None:
            return False
        decision = str(
            await self._wait_outside_model(self.approval_cb("web_fetch", title, target))
        ).strip().lower()
        if decision == "web":
            self.allow_web = True
            return True
        return decision in ("y", "yes")

    async def _confirm_command(self, cmd: str, *, title: str | None = None) -> bool:
        """Approve a shell command: session approvals first, then the user.

        The user may answer `session` (allow this command's programs for the session) or
        `all` (allow every command that isn't high-risk). See
        docs/SESSION_COMMAND_APPROVALS.md.
        """
        if self.permission_mode == "read-only":
            return False
        if session_allows_command(
            cmd,
            allowed=self.session_command_rules,
            allow_all=self.auto_run_commands,
            workspace_root=self.workspace,
        ):
            return True
        if self.approval_cb is None:
            return False
        title = title or f"Run command in {self.workspace}"
        verdict = PolicyRailSecurityAnalyzer().analyze(
            "run_command", {"command": cmd}, workspace_root=self.workspace
        )
        if verdict.hard_deny or verdict.risk is SecurityRisk.HIGH:
            reason = "; ".join(verdict.reasons) or verdict.rule_id or "policy rail"
            title += f" (high risk: {reason})"
        decision = str(
            await self._wait_outside_model(
                self.approval_cb("run_command", title, f"{RUN_COMMAND_PREVIEW_PREFIX}{cmd}")
            )
        ).strip().lower()
        if decision == "all":
            self.auto_run_commands = True
            return True
        if decision == "session":
            keys = session_rule_offer(cmd, workspace_root=self.workspace)
            if keys:
                self.session_command_rules.update(keys)
            return True
        return decision in ("y", "yes", "auto")

    def agent_tool_schemas(
        self, *, caps: ModelCapabilities, base_count: int
    ) -> list[dict[str, Any]]:
        """Agent tools that fit the model's tool budget (none without an agent state)."""
        if self.agent_state is None:
            return []
        return agent_tool_schemas(select_agent_tools(caps=caps, base_count=base_count))

    async def dispatch(self, name: str, args_raw: str) -> str:
        try:
            args = json.loads(args_raw) if args_raw.strip() else {}
        except Exception as exc:
            self.tool_error_streak += 1
            self.last_error = f"Invalid JSON arguments for {name}: {exc}"
            return self.last_error
        if not isinstance(args, dict):
            self.tool_error_streak += 1
            self.last_error = f"Arguments for '{name}' must be a JSON object."
            return self.last_error
        schema = self._schemas.get(name)
        if schema:
            args = coerce_and_normalize_args(
                name, args, schema, apply_aliases=self.apply_arg_aliases
            )

        if self.on_tool_start is not None:
            with contextlib.suppress(Exception):
                self.on_tool_start(name, args)
        started = time.monotonic()
        try:
            out = await self._execute(name, args)
        except Exception as exc:
            self.tool_error_streak += 1
            self.last_error = f"Error executing '{name}': {exc}"
            out = self.last_error
            self._notify_tool_end(name, args, out, started)
            return out
        self._notify_tool_end(name, args, out, started)

        if out.startswith("Error:"):
            self.tool_error_streak += 1
            self.last_error = out
        elif out.startswith("Denied:"):
            # The user (or the session's permission mode) said no. That is not the model
            # failing, so it must not push the task to supervisors or a hand-off.
            self.declined_count += 1
        else:
            self.tool_error_streak = 0
            if name in KNOWLEDGE_TOOL_NAMES:
                self.knowledge_results.append(out)
        return out

    def _notify_tool_end(
        self, name: str, args: dict[str, Any], out: str, started: float
    ) -> None:
        if self.on_tool_end is None:
            return
        with contextlib.suppress(Exception):
            self.on_tool_end(name, args, out, (time.monotonic() - started) * 1000)

    async def _execute(self, name: str, args: dict[str, Any]) -> str:
        if self.agent_state is not None and self.agent_state.handles(name):
            return await self.agent_state.dispatch(name, args)
        if name == "list_files":
            root, path_arg = self._root_for(str(args.get("path") or "."))
            return _list_files_tool(root, path_arg)
        if name == "glob_files":
            return maybe_truncate(
                glob_files_in_workspace(self.workspace, str(args.get("pattern") or "*")),
                max_chars=self.output_max_chars,
            )
        if name == "grep_search":
            grep_root, grep_path = self._root_for(str(args.get("path") or "."))
            return maybe_truncate(
                await grep_search_workspace(
                    grep_root, str(args.get("pattern") or ""), path=grep_path
                ),
                max_chars=self.output_max_chars,
            )
        if name == "read_file":
            raw_path = str(args.get("path") or "")
            if raw_path.strip().lower().startswith("skill:"):
                return self._read_skill_file(
                    raw_path.strip(),
                    start_line=int(args.get("start_line") or 1),
                    end_line=int(args.get("end_line") or 500),
                )
            root, raw_path = self._root_for(raw_path)
            target, rel_posix = _resolve_workspace_path(root, raw_path)
            try:
                sensitive_rel = target.resolve().relative_to(root)
            except ValueError:
                return "Error: read target escapes workspace directory."
            if _is_sensitive_snapshot_path(sensitive_rel):
                if not await self._confirm(
                    "read_sensitive",
                    f"Read sensitive file {sensitive_rel.as_posix()}?",
                    f"{target}",
                ):
                    return (
                        f"Denied: reading sensitive/credential file '{sensitive_rel.as_posix()}' "
                        "is blocked by default."
                    )
            return _read_file_tool(
                root,
                raw_path,
                start_line=int(args.get("start_line") or 1),
                end_line=int(args.get("end_line") or 500),
            )
        if name == "write_file":
            raw_path = str(args.get("path") or "")
            if raw_path.strip().lower().startswith("skill:"):
                return "Denied: skill files are read-only and cannot be modified."
            if self.permission_mode == "read-only":
                return "Denied: session is in read-only permission mode."
            content = args.get("content", "")
            if not isinstance(content, str):
                return "Error: 'content' must be a string."
            root, raw_path = self._root_for(raw_path)
            target, rel_posix = _resolve_workspace_path(root, raw_path, for_write=True)
            label = self._label(root, rel_posix)
            old_text = (
                target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            )
            diff = _unified_diff(label, old_text, content)
            if not await self._confirm("write_file", f"Write {label}", diff):
                return f"Denied: user declined write to '{label}'."
            if self.history_manager is not None and target.is_file():
                with contextlib.suppress(OSError):
                    self.history_manager.record(target, old_text)
            res = _write_file_tool(root, raw_path, content)
            self._note_mutation(label)
            return res
        if name == "edit_file":
            raw_path = str(args.get("path") or "")
            if raw_path.strip().lower().startswith("skill:"):
                return "Denied: skill files are read-only and cannot be modified."
            if self.permission_mode == "read-only":
                return "Denied: session is in read-only permission mode."
            old_text = args.get("old_text", "")
            new_text = args.get("new_text", "")
            if not isinstance(old_text, str) or not old_text or not isinstance(new_text, str):
                return "Error: 'old_text' must be non-empty string and 'new_text' a string."
            root, raw_path = self._root_for(raw_path)
            target, rel_posix = _resolve_workspace_path(root, raw_path, for_write=True)
            label = self._label(root, rel_posix)
            if not target.is_file():
                return f"Error: file not found: {label}"
            original = target.read_text(encoding="utf-8", errors="replace")
            try:
                resolution = resolve_unique_edit(original, old_text, new_text)
            except EditError as exc:
                return f"Error: {exc} (in {label}). Read the file to verify the exact text."
            # The preview and the write use the same resolved content, so what the user
            # approves is exactly what lands on disk.
            diff = _unified_diff(label, original, resolution.new_content)
            if not await self._confirm("edit_file", f"Edit {label}", diff):
                return f"Denied: user declined edit to '{label}'."
            if self.history_manager is not None:
                with contextlib.suppress(OSError):
                    self.history_manager.record(target, original)
            atomic_write_text(target, resolution.new_content)
            self._note_mutation(label)
            size = len(resolution.new_content.encode("utf-8"))
            stage = resolution.stage.value
            fuzzy = "" if stage == "exact" else f", matched {stage}"
            return f"Edited {label} ({size} bytes{fuzzy})."
        if name == "undo_edit":
            if self.permission_mode == "read-only":
                return "Denied: session is in read-only permission mode."
            if self.history_manager is None:
                return "Error: undo_edit is not enabled in this session."
            root, raw_path = self._root_for(str(args.get("path") or ""))
            target, rel_posix = _resolve_workspace_path(root, raw_path, for_write=True)
            rel_posix = self._label(root, rel_posix)
            try:
                prev = self.history_manager.undo(target)
            except EditError as exc:
                return f"Error: {exc}"
            current = (
                target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            )
            diff = _unified_diff(rel_posix, current, prev)
            if not await self._confirm("edit_file", f"Undo edit to {rel_posix}", diff):
                with contextlib.suppress(OSError):
                    self.history_manager.record(target, prev)
                return f"Denied: user declined undo for '{rel_posix}'."
            atomic_write_text(target, prev)
            self._note_mutation(rel_posix)
            return f"Restored {rel_posix} ({len(prev.encode('utf-8'))} bytes)."
        if name == "run_command":
            if not self.allow_shell or self.permission_mode == "read-only":
                return "Denied: shell commands are disabled in this session."
            cmd = str(args.get("command") or "")
            if not cmd.strip():
                return "Error: 'command' is required (the shell command to run)."
            timeout = int(args.get("timeout_seconds") or 60)
            if not await self._confirm_command(cmd):
                return f"Denied: user declined command `{cmd}`."
            out = strip_pty_queries(
                await _run_command_tool(self.workspace, cmd, timeout_seconds=timeout)
            )
            self.commands_run.append(cmd)
            with contextlib.suppress(Exception):
                first = out.splitlines()[0]
                if first.startswith("exit_code=") and first != "exit_code=0":
                    self.command_failures[cmd] = self.command_failures.get(cmd, 0) + 1
                elif first == "exit_code=0" and is_verify_command(cmd):
                    self.mutated_since_last_verify = False
                if is_verify_command(cmd) and first.startswith("exit_code="):
                    code = int(first.split("=", 1)[1].split()[0])
                    self.last_verify_command, self.last_verify_exit_code = cmd, code
                    self.last_verify_output = out
            # Command output can contain anything (including text that looks like
            # instructions), so it is clipped and marked as untrusted data.
            return wrap_untrusted_tool_result(
                maybe_truncate(out, max_chars=self.output_max_chars), source="run_command"
            )
        if name == "web_fetch":
            url = str(args.get("url") or "").strip()
            if not url:
                return "Error: 'url' is required (a full http or https URL)."
            if not await self.confirm_web("Read a web page", url):
                return f"Denied: user declined web access to {url}."
            try:
                page = await fetch_web_text(url)
            except (WebFetchError, httpx.HTTPError) as exc:
                return f"Error: could not read {url}: {exc}"
            # Pages can contain anything, including text that looks like instructions.
            return wrap_untrusted_tool_result(
                maybe_truncate(page, max_chars=self.output_max_chars), source="web_fetch"
            )
        if name == "consult_supervisors":
            if self.consult_cb is None:
                return "Supervisors are not configured in this session."
            question = str(args.get("question") or "")
            files = [str(x) for x in (args.get("relevant_files") or []) if isinstance(x, str)]
            hyp = str(args.get("current_hypothesis") or "")
            return str(await self._wait_outside_model(self.consult_cb(question, files, hyp)))
        if name == "search_qdrant":
            query = str(args.get("query") or "").strip()
            if not query:
                return "Error: 'query' must not be empty."
            collection = str(args.get("collection") or "").strip() or None
            doc_type = str(args.get("doc_type") or "").strip() or None
            client_name = str(args.get("client_name") or "").strip() or None
            limit = int(args["limit"]) if args.get("limit") is not None else None
            try:
                res = await self._wait_outside_model(
                    search_qdrant(
                        query,
                        self.knowledge_cfg,
                        collection=collection,
                        limit=limit,
                        doc_type=doc_type,
                        client_name=client_name,
                    )
                )
            except Exception as exc:
                return f"Error: Qdrant search failed: {exc}"
            return wrap_untrusted_knowledge(format_qdrant_results(res))
        if name == "search_brain":
            query = str(args.get("query") or "").strip()
            if not query:
                return "Error: 'query' must not be empty."
            scope = str(args.get("scope") or "all").strip() or "all"
            limit = int(args["limit"]) if args.get("limit") is not None else None
            try:
                bres = await asyncio.to_thread(
                    search_brain, query, self.knowledge_cfg, scope=scope, limit=limit
                )
            except ValueError as exc:
                return f"Error: {exc}"
            return wrap_untrusted_knowledge(format_brain_results(bres))
        if name == "read_brain_note":
            rel_path = str(args.get("rel_path") or "").strip()
            start_line = int(args.get("start_line") or 1)
            end_line = int(args.get("end_line") or 200)
            try:
                note = await asyncio.to_thread(
                    read_brain_note,
                    rel_path,
                    self.knowledge_cfg,
                    start_line=start_line,
                    end_line=end_line,
                )
                return wrap_untrusted_knowledge(note)
            except ValueError as exc:
                return f"Error: {exc}"
        return f"Error: unknown tool '{name}'."


# Claude Code's file-changing tools. They reach the approval tool only when not pre-allowed:
# in a trusted folder in `ask` mode (docs/FOLDER_TRUST_DESIGN.md).
HARNESS_EDIT_TOOLS = frozenset({"Edit", "MultiEdit", "Write"})


def _proposed_content(tool: str, data: dict[str, Any], current: str) -> str | None:
    """The file after a Claude `Edit` / `MultiEdit` / `Write`, or None if it can't be worked
    out (the text to replace isn't there)."""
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


async def _approve_harness_edit(
    toolkit: WorkspaceToolkit, who: str, tool: str, data: dict[str, Any]
) -> ApprovalDecision:
    raw = str(data.get("file_path") or "").strip()
    if not raw:
        return ApprovalDecision(False, f"{tool} needs a file_path.")
    if toolkit.permission_mode == "read-only":
        return ApprovalDecision(False, "The user's session is read-only: edits are off.")
    root, raw_path = toolkit._root_for(raw)
    try:
        target, rel_posix = _resolve_workspace_path(root, raw_path, for_write=True)
    except ValueError as exc:
        return ApprovalDecision(False, f"Atlas only allows edits inside the folder ({exc}).")
    verdict = PolicyRailSecurityAnalyzer().analyze(
        "write_file", {"path": str(target)}, workspace_root=root
    )
    if verdict.hard_deny:
        reason = "; ".join(verdict.reasons) or verdict.rule_id or "policy rail"
        return ApprovalDecision(False, f"Atlas never allows this edit ({reason}).")
    label = toolkit._label(root, rel_posix)
    current = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
    proposed = _proposed_content(tool, data, current)
    preview = (
        _unified_diff(label, current, proposed)
        if proposed is not None
        else f"{tool} {label}\n{json.dumps(data, ensure_ascii=False)[:4000]}"
    )
    verb = "write" if tool == "Write" else "edit"
    action = "write_file" if tool == "Write" else "edit_file"
    if await toolkit._confirm(action, f"{who} wants to {verb} {label}", preview):
        toolkit._note_mutation(label)
        return ApprovalDecision(True)
    return ApprovalDecision(False, f"The user declined the {verb} to {label}.")


def make_harness_approver(toolkit: WorkspaceToolkit, *, who: str) -> ApprovalHandler:
    """Answer a Claude Code tool use with Atlas's approvals (docs/SUPERVISE_SESSION_DESIGN.md).

    `toolkit.workspace` is where Claude works: its copy of the folder, or the folder itself
    when it is trusted (docs/FOLDER_TRUST_DESIGN.md). Commands follow the permission mode, the
    policy rail and the session approvals; web pages follow the session's web approval; file
    edits (asked only in a trusted folder in `ask` mode) show their diff and follow the
    permission mode. Anything else is refused.
    """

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
            ok = await toolkit._confirm_command(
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


# High-risk commands that "all commands" never covers. Headless `agy` can't ask, so for agy they
# become deny rules (agy matches a rule as a command prefix).
AGY_HIGH_RISK_PREFIXES = (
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
# approval, like Claude Code's read-only commands: headless agy can't ask, so without a rule
# even `ls` is skipped. agy matches a rule as a token prefix (`ls` covers `ls -la src`), and
# `$(...)` or backticks need an exact rule. Left out on purpose: anything that can change files
# or run another program (`find -exec`, `rg --pre`, `git diff` with an external diff tool,
# `sed -i`, bare `node` / `npm` / `python`), including through an option, since a prefix rule
# also allows every option: `git log --output=F`, `tree -o F` and `file -C` write files.
AGY_READ_ONLY_COMMANDS = (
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


def agy_permission_settings(
    *,
    allowed_commands: Iterable[str],
    auto_run_commands: bool,
    allow_web: bool,
    always_allowed: Iterable[str] = (),
) -> dict[str, Any]:
    """The session approvals as an `agy --settings` file (`permissions.allow` / `deny`).

    Headless `agy` can't ask while it runs, so what the user allowed for the session is
    allowed up front and everything else is skipped. Read-only commands
    (`AGY_READ_ONLY_COMMANDS`) are always allowed and high-risk ones always denied (deny
    wins over allow in agy, so `ls && rm -rf x` stays blocked). `always_allowed` adds the
    commands in `chat.agy_allow_commands` (e.g. `brain context`).
    """
    deny = [f"command({prefix})" for prefix in AGY_HIGH_RISK_PREFIXES]
    if auto_run_commands:
        allow = ["command(*)"]
    else:
        keys = dict.fromkeys([*AGY_READ_ONLY_COMMANDS, *always_allowed, *allowed_commands])
        allow = [f"command({key})" for key in keys]
    if allow_web:
        allow.append("read_url(*)")
    return {"permissions": {"allow": allow, "deny": deny}}
