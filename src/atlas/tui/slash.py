"""Slash-command parser and natural-language build intent detector for Atlas chat."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

# Alternative spellings mapped to the command that handles them.
COMMAND_ALIASES: dict[str, str] = {
    "undo": "rewind",
    "quit": "exit",
    "grillme": "grill-me",
    "ml": "multiline",
    "t": "theme",
    "generate_skill": "generate-skill",
}

# Arguments an alias implies when it is typed bare: `/undo` is "rewind one turn" (bare
# `/rewind` opens the turn picker instead).
ALIAS_DEFAULT_ARGS: dict[str, tuple[str, ...]] = {"undo": ("1",)}

# Commands handled by the interactive session (aliases resolve to these first).
KNOWN_COMMANDS: frozenset[str] = frozenset(
    {
        "model", "supervise", "supervisors", "handoff", "qdrant", "brain", "permissions",
        "local", "tokens", "usage", "compact", "clear", "resume", "history", "verify", "doctor",
        "generate-skill", "help", "exit",
        # Wave 4 (ADR 0002 D3/D4/B9/C7)
        "plan", "context", "rewind", "fork", "grill-me", "goal", "learn", "btw", "diff",
        "artifact",
        # Tier 1 TUI upgrades
        "edit-prompt", "multiline", "expand", "copy", "export", "theme", "jobs", "stream",
        # Phase 2 access (docs/SUPERVISE_SESSION_DESIGN.md)
        "add-dir",
        # Phase 3 isolated chat worktree
        "worktree",
        # Trusted folders (docs/FOLDER_TRUST_DESIGN.md)
        "trust",
        # /plan sandbox builds (docs/PLAN_SANDBOX_DESIGN.md)
        "sandbox",
        # Chat model effort (tui/effort.py)
        "effort",
    }
)


def canonical_command(name: str) -> str:
    """Lower-case command name with aliases resolved (`undo` -> `rewind`)."""
    low = name.strip().lower()
    return COMMAND_ALIASES.get(low, low)


@dataclass(frozen=True)
class ParsedCommand:
    """Parsed slash command, `!` shell escape, `?` shortcuts query, or plain chat message."""

    kind: str  # "slash" | "shell" | "shortcuts" | "chat"
    name: str = ""
    args: list[str] = field(default_factory=list)
    raw_arg: str = ""


def parse_user_input(raw: str) -> ParsedCommand:
    """Parse `/command ...` or ordinary chat input."""
    text = raw.strip()
    if not text:
        return ParsedCommand(kind="chat", raw_arg="")
    if text == "?":
        return ParsedCommand(kind="shortcuts", name="?", raw_arg="")
    if text.startswith("!"):
        return ParsedCommand(kind="shell", name="!", raw_arg=text[1:].strip())
    if text.startswith("/"):
        body = text[1:].strip()
        if not body:
            return ParsedCommand(kind="slash", name="help")
        parts = body.split(None, 1)
        cmd_name = canonical_command(parts[0])
        rest = parts[1].strip() if len(parts) > 1 else ""
        if not rest and parts[0].lower() in ALIAS_DEFAULT_ARGS:
            rest = " ".join(ALIAS_DEFAULT_ARGS[parts[0].lower()])
        try:
            tokens = shlex.split(rest) if rest else []
        except ValueError:
            tokens = rest.split() if rest else []
        return ParsedCommand(kind="slash", name=cmd_name, args=tokens, raw_arg=rest)
    return ParsedCommand(kind="chat", raw_arg=text)


_NL_SKILL_GEN_RE = re.compile(
    r"^(?:please\s+)?generate\s+(?:a\s+)?skill\s+(?:from\s+)?(?P<ref>.+?)\s*[.!]?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SkillIntent:
    """A chat message that looks like a request to run `atlas generate-skill`."""

    target: str
    confirm: bool = True


def classify_skill_intent(raw: str) -> SkillIntent | None:
    """Recognise clear `generate skill <ref>` requests while leaving questions as chat."""
    cleaned = raw.strip()
    if not cleaned or cleaned.endswith("?"):
        return None
    match = _NL_SKILL_GEN_RE.match(cleaned)
    if not match:
        return None
    ref = match.group("ref").strip().strip("\"'")
    if not ref:
        return None
    return SkillIntent(target=ref, confirm=True)
