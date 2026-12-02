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
        "build", "spec", "model", "supervise", "handoff", "qdrant", "brain", "permissions",
        "local", "tokens", "compact", "clear", "resume", "history", "verify", "doctor",
        "generate-skill", "help", "exit",
        # Wave 4 (ADR 0002 D3/D4/B9/C7)
        "plan", "context", "rewind", "fork", "grill-me", "goal", "learn", "btw", "diff",
        "artifact",
        # Tier 1 TUI upgrades
        "edit-prompt", "multiline", "expand", "copy", "export", "theme", "jobs", "stream",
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


# Natural-language build requests. Only clear cases are recognised, so everyday DIY messages
# that merely start with "build" ("build fails on CI ...", "build the docker image ...") stay chat.
_NL_SPEC_REF_RE = re.compile(
    r"^(?:please\s+)?build\s+(?P<ref>@?specs/\S+\.md)\s*[.!]?$", flags=re.IGNORECASE
)
_NL_BUILD_THIS_RE = re.compile(
    r"^(?:please\s+)?build\s+(?:this|it|this\s+spec|the\s+spec)\s*[.!]?$", flags=re.IGNORECASE
)
_NL_APP_REQUEST_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+)?build\s+(?:me\s+)?an?\s+"
    r"(?P<desc>.*\b(?:app|application|website|web\s+site|web\s+service|service|api|"
    r"dashboard|tool|game|bot|product)s?\b.*?)\s*[.!?]?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class BuildIntent:
    """A chat message that looks like a request to run the Atlas spec-to-app build."""

    target: str  # spec reference, app description, or "" (draft from the conversation)
    confirm: bool  # True: ask the user before writing a spec / building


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


def classify_build_intent(raw: str) -> BuildIntent | None:
    """Recognise clear build requests; everything else is ordinary chat for the driver.

    - `build @specs/foo.md` -> that spec (the build flow still previews it and asks).
    - `build this` / `build it` / `build the spec` -> spec from the conversation, after asking.
    - `build (me) a/an <...app/website/api/tool...>` -> spec from the description, after asking.
    """
    cleaned = raw.strip()
    ref = _NL_SPEC_REF_RE.match(cleaned)
    if ref:
        return BuildIntent(target=ref.group("ref"), confirm=False)
    if _NL_BUILD_THIS_RE.match(cleaned):
        return BuildIntent(target="", confirm=True)
    app = _NL_APP_REQUEST_RE.match(cleaned)
    if app:
        return BuildIntent(target=cleaned, confirm=True)
    return None


def detect_natural_build_intent(raw: str) -> str | None:
    """Back-compat wrapper: the build target for a clear build request, else None."""
    intent = classify_build_intent(raw)
    return intent.target if intent is not None else None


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
