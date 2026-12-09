"""prompt_toolkit completion for `/` slash commands and `@` workspace/spec paths."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document

from atlas.harnesses.base import _WORKSPACE_IGNORED_DIRS

SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/model", "Switch chat driver (gemma, any Claude Code or AGY model, or openrouter)"),
    ("/supervise", "Supervisors review your last question + answer and write a better one "
                   "(/supervise opus; --whole-session reviews every answer; off stops)"),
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

_SUPERVISOR_MODEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("sonnet", "Claude Sonnet"),
    ("opus", "Claude Opus"),
    ("haiku", "Claude Haiku"),
    ("fable", "Claude Fable"),
    ("neon-medium", "Gemini 4 Neon (Medium)"),
    ("neon-high", "Gemini 4 Neon (High)"),
    ("neon-xhigh", "Gemini 4 Neon (XHigh)"),
    ("carbon-medium", "Gemini 4 Carbon (Medium)"),
    ("carbon-high", "Gemini 4 Carbon (High)"),
    ("hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),
    ("hydrogen-high", "Gemini 4 Hydrogen (High)"),
    ("gemini-pro-orchestrator-neon", "Orchestrator (Neon)"),
    ("gemini-pro-orchestrator", "Orchestrator (Carbon)"),
    ("claude-opus-5-5-high", "Claude Opus 5.5 (High) via agy"),
    ("claude-sonnet-5-5-high", "Claude Sonnet 5.5 (High) via agy"),
)

# Fixed argument choices offered after `/<command> `.
ARGUMENT_CHOICES: dict[str, tuple[tuple[str, str], ...]] = {
    "/permissions": (("ask", "approve each edit/command"), ("auto-edit", "edits auto, shell asks"),
                     ("read-only", "no edits or shell"),
                     ("allow", "allow a program, all commands or web for this session")),
    "/model": (
        ("gemma", "local Gemma 4"),
        *_SUPERVISOR_MODEL_CHOICES,
        ("openrouter/", "OpenRouter model id"),
    ),
    "/supervise": (
        *_SUPERVISOR_MODEL_CHOICES,
        ("--select", "pick supervisor models interactively"),
        ("--models", "comma-separated supervisor models for this call"),
        ("--merge-by", "model that merges the reviews (default chat.review_merger)"),
        ("--raw", "also show each supervisor's own review"),
        ("--whole-session", "review every answer this session (/supervise off stops)"),
        ("off", "stop session supervision"),
    ),
    "/supervisors": (
        ("reset", "restore config/harness.yaml default supervisors"),
        *_SUPERVISOR_MODEL_CHOICES,
    ),
    "/local": (("status", "show the local brain"), ("restart", "restart it"), ("stop", "stop it")),
    "/history": (("on", "save transcripts"), ("off", "ephemeral session")),
    "/handoff": (("--select", "pick handoff target interactively"), *_SUPERVISOR_MODEL_CHOICES),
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

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()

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
        folder = self.workspace / ".atlas" / "artifacts"
        if not folder.is_dir():
            return
        for path in sorted(folder.glob("*.md")):
            if path.name.startswith(partial):
                yield Completion(path.name, start_position=-len(partial), display_meta="artifact")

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
            for choice, meta in ARGUMENT_CHOICES.get(cmd, ()):
                if choice.startswith(partial.lower()):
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
