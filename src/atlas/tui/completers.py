"""prompt_toolkit completion for `/` slash commands and `@` workspace/spec paths."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document

from atlas.harnesses.base import _WORKSPACE_IGNORED_DIRS

SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/build", "Build an app from @specs/file.md or chat description"),
    ("/spec", "Have Sonnet draft and save specs/<slug>.md without building"),
    ("/model", "Switch chat driver (gemma, sonnet, opus, neon-medium, neon-high, openrouter)"),
    ("/supervise", "Consult Sonnet || Neon Medium in parallel (--raw for unmerged)"),
    ("/handoff", "Hand off current task to Sonnet or Neon Medium in a scratch copy"),
    ("/qdrant", "Search local Qdrant vector DB (/qdrant --collections or /qdrant <query>)"),
    ("/brain", "Search Obsidian shared brain/wiki (/brain [--wiki|--machine|--human] <query>)"),
    ("/permissions", "Set tool approval mode (ask, auto-edit, read-only)"),
    ("/local", "Inspect, restart, or stop the active local brain (LM Studio / Ollama)"),
    ("/tokens", "Show session token and API-equivalent cost summary"),
    ("/compact", "Summarize older conversation turns to free context"),
    ("/clear", "Start a fresh conversation UUID"),
    ("/resume", "Switch to another saved session"),
    ("/history", "Toggle transcript persistence (/history off)"),
    ("/verify", "Run Atlas verification on app/<slug>"),
    ("/doctor", "Run Atlas environment & harness diagnostics"),
    ("/generate-skill", "Generate an Agent Skill from a PDF, docs folder, or library name"),
    ("/plan", "Read-only exploration -> reviewable plan.md -> proceed / revise / cancel"),
    ("/context", "Show what fills the model's context window (system, history, tools...)"),
    ("/rewind", "Step the conversation back n turns (/rewind 2); files are not reverted"),
    ("/undo", "Alias of /rewind 1"),
    ("/fork", "Copy this conversation into a new session and switch to it"),
    ("/grill-me", "One-question-at-a-time design interview -> design.md -> optional spec"),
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

# Fixed argument choices offered after `/<command> `.
ARGUMENT_CHOICES: dict[str, tuple[tuple[str, str], ...]] = {
    "/permissions": (("ask", "approve each edit/command"), ("auto-edit", "edits auto, shell asks"),
                     ("read-only", "no edits or shell")),
    "/model": (("gemma", "local Gemma 4"), ("sonnet", "Claude Sonnet"), ("opus", "Claude Opus"),
               ("neon-medium", "Gemini via agy"), ("neon-high", "Gemini via agy (high)"),
               ("openrouter/", "OpenRouter model id")),
    "/local": (("status", "show the local brain"), ("restart", "restart it"), ("stop", "stop it")),
    "/history": (("on", "save transcripts"), ("off", "ephemeral session")),
    "/handoff": (("sonnet", ""), ("opus", ""), ("neon-medium", ""), ("neon-high", "")),
    "/goal": (("--check", "command Atlas runs to verify each step"),
              ("--max", "maximum iterations (default 4)"),
              ("--scope", "allowed file/glob scope for edits"),
              ("--no-changes", "the goal needs no file edits")),
    "/rewind": (("1", "last turn"), ("2", "last two turns")),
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
    """Completes `/commands` at line start and `@specs/...` or `@path` mentions anywhere."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()

    def _workspace_files(self, limit: int = 400) -> list[str]:
        specs: list[str] = []
        others: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.workspace):
            dirnames[:] = sorted(d for d in dirnames if d not in _WORKSPACE_IGNORED_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                try:
                    rel = full.relative_to(self.workspace).as_posix()
                except ValueError:
                    continue
                if rel.startswith("specs/"):
                    specs.append(rel)
                else:
                    others.append(rel)
                if len(specs) + len(others) >= limit:
                    return [*specs, *others]
        return [*specs, *others]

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
                    meta = "spec" if rel.startswith("specs/") else "file"
                    yield Completion(
                        rel, start_position=-len(text[at_idx + 1 :]), display_meta=meta
                    )
