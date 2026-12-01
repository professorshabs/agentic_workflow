"""WP-4C: the extended slash-command parser and completers (ADR 0002 D4)."""

from __future__ import annotations

from pathlib import Path

import pytest
from prompt_toolkit.document import Document

from atlas.tui.completers import ARGUMENT_CHOICES, SLASH_COMMANDS, AtlasCompleter
from atlas.tui.ergonomics import ERGONOMIC_COMMANDS
from atlas.tui.slash import (
    COMMAND_ALIASES,
    KNOWN_COMMANDS,
    canonical_command,
    classify_build_intent,
    parse_user_input,
)

NEW_COMMANDS = ("plan", "context", "rewind", "fork", "grill-me", "goal", "learn", "btw", "diff",
                "artifact")
OLD_COMMANDS = ("build", "spec", "model", "supervise", "handoff", "qdrant", "brain",
                "permissions", "local", "tokens", "compact", "clear", "resume", "history",
                "verify", "doctor", "help", "exit")


@pytest.mark.parametrize("name", NEW_COMMANDS)
def test_new_commands_parse_with_their_arguments(name):
    parsed = parse_user_input(f"/{name} some topic here")
    assert parsed.kind == "slash" and parsed.name == name
    assert parsed.args == ["some", "topic", "here"] and parsed.raw_arg == "some topic here"


@pytest.mark.parametrize("name", OLD_COMMANDS)
def test_existing_commands_are_unchanged(name):
    assert parse_user_input(f"/{name}").name == name
    assert name in KNOWN_COMMANDS


def test_undo_is_an_alias_of_rewind():
    parsed = parse_user_input("/UNDO 2")
    assert (parsed.name, parsed.args) == ("rewind", ["2"])
    assert canonical_command("quit") == "exit" and canonical_command("GrillMe") == "grill-me"
    assert set(COMMAND_ALIASES.values()) <= KNOWN_COMMANDS


def test_goal_check_command_keeps_quoted_argument():
    parsed = parse_user_input("/goal --check 'pytest -q tests/test_x.py' fix the parser")
    assert parsed.args[:2] == ["--check", "pytest -q tests/test_x.py"]
    assert parsed.raw_arg.endswith("fix the parser")


def test_unbalanced_quotes_fall_back_to_whitespace_split():
    parsed = parse_user_input("/btw what's the difference?")
    assert parsed.name == "btw" and parsed.raw_arg == "what's the difference?"
    assert parsed.args == ["what's", "the", "difference?"]


def test_chat_and_build_intent_classification_unchanged():
    assert parse_user_input("plan the refactor please").kind == "chat"
    assert parse_user_input("/").name == "help"
    assert classify_build_intent("build @specs/todo.md") is not None
    assert classify_build_intent("build fails on CI after the plan change") is None
    assert classify_build_intent("/plan build me a todo app") is None


def test_every_known_command_has_help_and_a_handler():
    listed = {cmd.lstrip("/") for cmd, _ in SLASH_COMMANDS}
    assert KNOWN_COMMANDS <= listed
    assert set(NEW_COMMANDS) == ERGONOMIC_COMMANDS
    for _cmd, desc in SLASH_COMMANDS:
        assert desc.strip()


def _complete(completer: AtlasCompleter, text: str) -> list[str]:
    doc = Document(text, len(text))
    return [c.text for c in completer.get_completions(doc, None)]


def test_command_completion_includes_new_commands(tmp_path):
    comp = AtlasCompleter(tmp_path)
    assert {"/rewind", "/resume"} <= set(_complete(comp, "/re"))
    assert _complete(comp, "/gr") == ["/grill-me"]
    assert "/goal" in _complete(comp, "/go")


def test_argument_completion(tmp_path):
    comp = AtlasCompleter(tmp_path)
    assert _complete(comp, "/permissions a") == ["ask", "auto-edit"]
    assert _complete(comp, "/goal --") == ["--check", "--max", "--scope", "--no-changes"]
    assert "neon-medium" in _complete(comp, "/model ne")
    assert all(cmd in {c for c, _ in SLASH_COMMANDS} for cmd in ARGUMENT_CHOICES)


def test_artifact_completion_lists_saved_artifacts(tmp_path: Path):
    folder = tmp_path / ".atlas" / "artifacts"
    folder.mkdir(parents=True)
    (folder / "plan.md").write_text("x", encoding="utf-8")
    (folder / "design.md").write_text("x", encoding="utf-8")
    (folder / "index.json").write_text("{}", encoding="utf-8")
    comp = AtlasCompleter(tmp_path)
    assert _complete(comp, "/artifact ") == ["design.md", "plan.md"]
    assert _complete(comp, "/artifact pl") == ["plan.md"]


def test_shell_escape_and_shortcuts_parsing():
    shell = parse_user_input("!ls -la")
    assert shell.kind == "shell" and shell.name == "!" and shell.raw_arg == "ls -la"
    empty_shell = parse_user_input("!")
    assert empty_shell.kind == "shell" and empty_shell.raw_arg == ""
    shortcuts = parse_user_input(" ? ")
    assert shortcuts.kind == "shortcuts" and shortcuts.name == "?"


def test_at_mentions_still_complete_after_a_command(tmp_path: Path):
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs" / "todo.md").write_text("x", encoding="utf-8")
    comp = AtlasCompleter(tmp_path)
    assert "specs/todo.md" in _complete(comp, "/learn @spe")
