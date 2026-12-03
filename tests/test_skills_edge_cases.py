"""Skill discovery / injection edge cases (frontmatter parsing, precedence)."""

from __future__ import annotations

import logging
from pathlib import Path

from atlas.skills import (
    discover_skills,
    load_role_skill_prompt,
    parse_skill_markdown,
    resolve_role_skills,
)


def _skill(root: Path, folder: str, text: str) -> Path:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(text, encoding="utf-8")
    return d


def test_frontmatter_variants(tmp_path):
    plain = _skill(tmp_path, "plain", "# Just markdown\n") / "SKILL.md"
    assert parse_skill_markdown(plain) == ({}, "# Just markdown")
    open_ended = _skill(tmp_path, "open", "---\nname: x\n# never closed\n") / "SKILL.md"
    assert parse_skill_markdown(open_ended)[0] == {}
    listy = _skill(tmp_path, "listy", "---\n- a\n- b\n---\nBody\n") / "SKILL.md"
    assert parse_skill_markdown(listy) == ({}, "Body")


def test_discovery_precedence_metadata_and_noise(tmp_path):
    first, second = tmp_path / "project", tmp_path / "user"
    _skill(
        first,
        "clean",
        "---\nname: clean\nmetadata:\n  priority: high\n  "
        "mcpmarket-version: 3\n---\nProject copy\n",
    )
    _skill(second, "clean", "---\nname: clean\n---\nUser copy\n")
    _skill(second, "other", "---\nname: other\n---\nOther\n")
    (second / "notes.txt").write_text("not a skill", encoding="utf-8")
    (second / "empty-dir").mkdir()

    found = discover_skills([first, second, tmp_path / "missing"])

    assert set(found) == {"clean", "other"}
    assert found["clean"].source_root == str(first.resolve())  # earlier source wins
    assert found["clean"].priority == "high" and found["clean"].version == "3"


def test_allowlist_matches_frontmatter_name_when_folder_differs(tmp_path):
    _skill(tmp_path, "folder-name", "---\nname: real-name\n---\nBody\n")
    found = discover_skills([tmp_path], allowlist=["real-name"])
    assert list(found) == ["real-name"]


def test_role_resolution_skips_unknown_and_non_allowlisted(tmp_path, caplog):
    _skill(tmp_path, "clean", "---\nname: clean\ndescription: Clean code\n---\nSmall functions\n")
    _skill(tmp_path, "blank", "---\nname: blank\n---\n")
    cfg = {
        "sources": [str(tmp_path)],
        "allowlist": ["clean", "blank", "ghost"],
        "by_role": {"chat": ["clean", "blank", "ghost"]},
    }

    assert resolve_role_skills("chat", {"by_role": {"chat": ["clean"]}}) == []
    assert resolve_role_skills("judge", cfg) == []
    with caplog.at_level(logging.WARNING, logger="atlas.skills"):
        names = [m.name for m in resolve_role_skills("chat", cfg, extra_skills=["secret"])]
    assert names == ["clean", "blank"]
    assert "non-allowlisted skill 'secret'" in caplog.text
    assert "'ghost' was not found" in caplog.text

    prompt = load_role_skill_prompt("chat", cfg)
    assert "### Skill: clean" in prompt and "> Clean code" in prompt
    assert "Skill: blank" not in prompt  # empty bodies are not injected
    assert load_role_skill_prompt("judge", cfg) == ""
