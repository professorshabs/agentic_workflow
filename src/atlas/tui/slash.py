"""Slash-command parser and natural-language build intent detector for Atlas chat."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParsedCommand:
    """Parsed slash command or plain chat message."""

    kind: str  # "slash" | "chat"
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
    if text.startswith("/"):
        body = text[1:].strip()
        if not body:
            return ParsedCommand(kind="slash", name="help")
        parts = body.split(None, 1)
        cmd_name = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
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
