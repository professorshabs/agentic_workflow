"""prompt_toolkit completion for `/` slash commands and `@` workspace/spec paths."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document

from atlas.harnesses.base import _WORKSPACE_IGNORED_DIRS
from atlas.state_paths import safe_existing_project_state_dir

from .models import (
    harness_completion_choices,
    model_completion_choices,
    supervisor_completion_choices,
)

SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/model", "Switch chat driver (gemma, any Claude Code or AGY model, or openrouter)"),
    ("/supervise", "Supervisors review your last question + answer and write a better one "
                   "(/supervise opus; --whole-session reviews every answer; off stops)"),
    ("/review", "One cheap reviewer (Haiku, no tools) checks your last question, the answer "
                "and its diff (/review [MODEL] [FOCUS])"),
    ("/supervisors", "Select active supervisor models (all Claude Code & AGY models)"),
    ("/handoff", "Hand off current task to any Claude Code or AGY model in a scratch copy"),
    ("/qdrant", "Search local Qdrant vector DB (/qdrant --collections or /qdrant <query>)"),
    ("/brain", "Search Obsidian shared brain/wiki (/brain [--wiki|--machine|--human] <query>)"),
    ("/permissions", "Approval mode (ask, auto-edit, read-only); allow PROGRAM|all|web ahead"),
    ("/add-dir", "Let every model reach another folder (/add-dir PATH; --remove PATH)"),
    ("/local", "Inspect, restart, or stop the active local brain (LM Studio / Ollama)"),
    ("/tokens", "Show session token and API-equivalent cost summary"),
    ("/usage", "Show session tokens, cache hit %, and provider quota bars"),
    ("/compact", "Summarize older conversation turns to free context"),
    ("/clear", "Start a fresh conversation UUID"),
    ("/resume", "Switch to another saved session"),
    ("/history", "Toggle transcript persistence (/history off)"),
    ("/verify", "Run Atlas verification on workspace or given folder"),
    ("/doctor", "Run Atlas environment & harness diagnostics"),
    ("/generate-skill", "Generate an Agent Skill from a PDF, docs folder, or library name"),
    ("/plan", "Requirements -> PLAN.md -> supervisor review -> build with a picked model"),
    ("/context", "Show what fills the model's context window (system, history, tools...)"),
    ("/rewind", "Step conversation back n turns (/rewind 2 [--files] to restore workspace)"),
    ("/worktree", "Run session in an isolated git worktree (/worktree [status|on|diff|apply|off])"),
    ("/trust", "Let Claude Code and agy work in this folder itself (/trust [status|on|off])"),
    ("/sandbox", "A /plan build waiting in its sandbox (/sandbox [status|diff|apply|discard])"),
    ("/effort", "Chat model effort (/effort [low|medium|high|xhigh|max]; default medium)"),
    ("/undo", "Alias of /rewind 1"),
    ("/fork", "Copy this conversation into a new session and switch to it"),
    ("/grill-me", "One-question-at-a-time design interview -> design.md"),
    ("/goal", "Work on an objective until checks pass (/goal --check 'pytest -q' <goal>)"),
    ("/learn", "Save a lesson about a file after you confirm (/learn @path note)"),
    ("/btw", "Side question about the current context; not added to the conversation"),
    ("/diff", "Show the workspace's uncommitted changes (git) or files touched"),
    ("/artifact", "List saved plans/designs or show one (/artifact plan.md)"),
    ("/copy", "Copy latest assistant markdown reply to clipboard (/copy [n] [path])"),
    ("/export", "Export active conversation branch to Markdown (/export [path])"),
    ("/theme", "Switch color theme (lungisi-dark, lungisi-light, terminal, auto)"),
    ("/expand", "Expand a stored detail panel (/expand [n])"),
    ("/edit-prompt", "Edit a draft prompt in $VISUAL / $EDITOR / vi"),
    ("/multiline", "Toggle multiline input mode (/ml)"),
    ("/jobs", "Inspect or kill background !cmd jobs (/jobs [list|show N|kill N])"),
    ("/stream", "Toggle progressive Markdown streaming (/stream on|off|status)"),
    ("/help", "Show available commands and shortcuts"),
    ("/exit", "Save and exit interactive session"),
)

_HARNESS_MODEL_CHOICES: tuple[tuple[str, str, str], ...] = harness_completion_choices()
_MODEL_CHOICES: tuple[tuple[str, str, str], ...] = model_completion_choices()

# Supervisors take their effort level from their name, so they list every level.
_SUPERVISOR_CHOICES: tuple[tuple[str, str, str], ...] = supervisor_completion_choices()

_SUPERVISOR_MODEL_CHOICES: tuple[tuple[str, str], ...] = tuple(
    (arg, display) for arg, display, _ in _SUPERVISOR_CHOICES
)
_HANDOFF_MODEL_CHOICES: tuple[tuple[str, str], ...] = tuple(
    (arg, display) for arg, display, _ in _HARNESS_MODEL_CHOICES
)

# Model arguments shown by their names (`display`) with the harness as `meta`, per command.
_MODEL_DISPLAY_META: dict[str, dict[str, tuple[str, str]]] = {
    "/model": {arg: (display, meta) for arg, display, meta in _MODEL_CHOICES},
    "/handoff": {arg: (display, meta) for arg, display, meta in _HARNESS_MODEL_CHOICES},
    "/supervise": {arg: (display, meta) for arg, display, meta in _SUPERVISOR_CHOICES},
    "/supervisors": {arg: (display, meta) for arg, display, meta in _SUPERVISOR_CHOICES},
}

# Fixed argument choices offered after `/<command> `.
ARGUMENT_CHOICES: dict[str, tuple[tuple[str, str], ...]] = {
    "/permissions": (("ask", "approve each edit/command"), ("auto-edit", "edits auto, shell asks"),
                     ("read-only", "no edits or shell"),
                     ("allow", "allow a program, all commands or web for this session")),
    "/model": tuple((arg, display) for arg, display, _ in _MODEL_CHOICES),
    "/supervise": (
        *_SUPERVISOR_MODEL_CHOICES,
        ("--select", "pick supervisor models interactively"),
        ("--models", "comma-separated supervisor models for this call"),
        ("--merge-by", "model that merges the reviews (default chat.review_merger)"),
        ("--raw", "also show each supervisor's own review"),
        ("--whole-session", "review every answer this session (/supervise off stops)"),
        ("off", "stop session supervision"),
    ),
    "/review": _SUPERVISOR_MODEL_CHOICES,
    "/supervisors": (
        ("reset", "restore config/harness.yaml default supervisors"),
        *_SUPERVISOR_MODEL_CHOICES,
    ),
    "/local": (("status", "show the local brain"), ("restart", "restart it"), ("stop", "stop it")),
    "/history": (("on", "save transcripts"), ("off", "ephemeral session")),
    "/handoff": (("--select", "pick handoff target interactively"), *_HANDOFF_MODEL_CHOICES),
    "/goal": (("--check", "command Atlas runs to verify each step"),
              ("--max", "maximum iterations (default 4)"),
              ("--scope", "allowed file/glob scope for edits"),
              ("--no-changes", "the goal needs no file edits")),
    "/rewind": (("1", "last turn"), ("2", "last two turns"), ("--files", "restore workspace too")),
    "/effort": (
        ("low", "fastest, least thinking"),
        ("medium", "default"),
        ("high", "more thinking"),
        ("xhigh", "Claude Code / agy models that offer it"),
        ("max", "Claude Code: no limit"),
    ),
    "/sandbox": (
        ("status", "where it is, its check, what changed"),
        ("diff", "the build against your folder"),
        ("apply", "run the check, then apply to your folder"),
        ("discard", "drop the sandbox build"),
    ),
    "/trust": (
        ("status", "is this folder trusted?"),
        ("on", "Claude Code and agy work in this folder"),
        ("off", "back to a copy per turn"),
    ),
    "/worktree": (
        ("status", "show active worktree state"),
        ("on", "create isolated git worktree"),
        ("diff", "show diff against base snapshot"),
        ("apply", "apply worktree changes to real folder"),
        ("off", "return to real folder"),
    ),
    "/diff": (("--stat", "summary only"),),
    "/theme": (
        ("lungisi-dark", "Lungisi green/gold dark theme (default)"),
        ("lungisi-light", "High-contrast light terminal theme"),
        ("terminal", "Native 16-color terminal ANSI theme"),
        ("auto", "Follow OS light/dark appearance"),
    ),
    "/jobs": (
        ("list", "list background jobs"),
        ("show", "show job output"),
        ("kill", "terminate job"),
    ),
    "/stream": (("on", "enable progressive Markdown streaming"), ("off", "buffered Markdown"),
                ("status", "show current setting")),
    "/copy": (("1", "latest reply"), ("2", "second-latest reply")),
    "/expand": (("1", "detail #1"), ("2", "detail #2")),
    "/generate-skill": (
        ("--dry-run", "preview extraction, structure, and cost without calling models"),
        ("--name", "override generated skill slug"),
        ("--out", "override output directory"),
        ("--pages", "PDF page range(s), e.g. 120-340"),
        ("--sections", "1-based unit numbers from preview, e.g. 2,4-6"),
        ("--from-run", "resume from a prior runs/<run-id> directory"),
        ("--yes", "skip interactive confirmation before model stages"),
    ),
}


class AtlasCompleter(Completer):
    """Completes `/commands` at line start and `@path` mentions anywhere."""

    def __init__(self, workspace: Path, *, state_workspace: Path | None = None) -> None:
        self.workspace = workspace.resolve()
        self.state_workspace = (state_workspace or workspace).resolve()

    def _workspace_files(self, limit: int = 400) -> list[str]:
        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.workspace):
            dirnames[:] = sorted(d for d in dirnames if d not in _WORKSPACE_IGNORED_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                try:
                    rel = full.relative_to(self.workspace).as_posix()
                except ValueError:
                    continue
                files.append(rel)
                if len(files) >= limit:
                    return files
        return files

    def _artifact_completions(self, partial: str) -> Iterable[Completion]:
        candidates: list[Path] = []
        state_dir = safe_existing_project_state_dir(self.state_workspace)
        if state_dir is not None:
            art = state_dir / "artifacts"
            if not art.is_symlink() and art.is_dir():
                candidates.append(art)
        legacy_parent = self.state_workspace / ".atlas"
        legacy_art = legacy_parent / "artifacts"
        if (
            not legacy_parent.is_symlink()
            and not legacy_art.is_symlink()
            and legacy_art.is_dir()
        ):
            try:
                if legacy_art.resolve().is_relative_to(self.state_workspace):
                    candidates.append(legacy_art)
            except OSError:
                pass
        names: set[str] = set()
        for folder in candidates:
            for path in folder.glob("*.md"):
                if not path.is_symlink() and path.is_file() and path.name.startswith(partial):
                    names.add(path.name)
        for name in sorted(names):
            yield Completion(name, start_position=-len(partial), display_meta="artifact")

    def get_completions(
        self, document: Document, complete_event: object
    ) -> Iterable[Completion]:
        del complete_event
        text = document.text_before_cursor
        if text.startswith("/") and " " not in text:
            prefix = text.lower()
            for cmd, desc in SLASH_COMMANDS:
                if cmd.startswith(prefix):
                    yield Completion(cmd, start_position=-len(text), display_meta=desc)
            return

        if text.startswith("/") and text.count(" ") == 1:
            cmd, _, partial = text.partition(" ")
            cmd = cmd.lower()
            if cmd == "/artifact":
                yield from self._artifact_completions(partial)
                return
            query = partial.lower()
            model_meta = _MODEL_DISPLAY_META.get(cmd, {})
            for choice, meta in ARGUMENT_CHOICES.get(cmd, ()):
                if choice in model_meta:
                    display, meta_desc = model_meta[choice]
                    if not query or choice.startswith(query) or query in display.lower():
                        yield Completion(
                            choice,
                            start_position=-len(partial),
                            display=display,
                            display_meta=meta_desc,
                        )
                elif choice.startswith(query):
                    yield Completion(choice, start_position=-len(partial), display_meta=meta)
            if cmd in ARGUMENT_CHOICES:
                return

        at_idx = text.rfind("@")
        if at_idx != -1 and (at_idx == 0 or text[at_idx - 1].isspace()):
            query = text[at_idx + 1 :].lower()
            for rel in self._workspace_files():
                if not query or query in rel.lower():
                    yield Completion(
                        rel, start_position=-len(text[at_idx + 1 :]), display_meta="file"
                    )
