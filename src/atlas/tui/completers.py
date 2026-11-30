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
    ("/help", "Show available commands and shortcuts"),
    ("/exit", "Save and exit interactive session"),
)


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

        at_idx = text.rfind("@")
        if at_idx != -1 and (at_idx == 0 or text[at_idx - 1].isspace()):
            query = text[at_idx + 1 :].lower()
            for rel in self._workspace_files():
                if not query or query in rel.lower():
                    meta = "spec" if rel.startswith("specs/") else "file"
                    yield Completion(
                        rel, start_position=-len(text[at_idx + 1 :]), display_meta=meta
                    )
