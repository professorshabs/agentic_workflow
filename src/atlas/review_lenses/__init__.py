"""Specialist review lenses for `/plan`'s plan review (docs/PLAN_REVIEW_UPGRADE_DESIGN.md).

Each `<name>.md` is a role or platform lens (an Agent Skills `SKILL.md`), vendored unchanged
from the owner's Lungisi project (`agent-system/skills/<name>/SKILL.md`, MIT). The reviewers
get each selected lens's `## Review checklist` and `## Anti-patterns` sections: the rest of
the file (scope notes, Lungisi's output format) stays out of both prompts.

The planner gets each selected lens's `## Design heuristics` (`lenses_heuristics_block`), so
the first draft already follows them (Lungisi puts its lenses into the draft prompt too).

Selection: a lens is triggered when one of its `metadata.triggers` appears in the
requirements (whole words, plurals allowed). Long requirements (a system, not a small change)
also get the always-include lenses (analyst, system-architect, test-engineer). Platform
lenses come first, then roles by number of trigger hits; a lens that conflicts with one
already picked is skipped; at most `cap` lenses, and a cap too small for everything keeps
the platform lenses and drops roles from the end.

Some platform triggers are ordinary words (`workflows`, `shortcuts`, `composer`, `snapshot`):
alone they say nothing about the platform ("fix our GitHub workflows"), so one of them alone
does not pick its platform lens, and neither do several of them together. They count next to
a distinctive trigger of the lens ("Databricks workflows") or in a qualified form
("Vertex AI"). The lens files stay as vendored; this rule
lives here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

import yaml

LARGE_REQUIREMENTS_WORDS = 150
"""Requirements at least this long describe a system: always-include lenses join, and the
plan needs a `## Design` section (`atlas.tui.ergonomics`)."""

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class ReviewLens:
    """One vendored lens: what selects it and the parts the reviewers read."""

    name: str
    title: str
    kind: str  # "role" | "platform"
    always_include: bool
    triggers: tuple[str, ...]
    conflicts_with: tuple[str, ...]
    checklist: str
    anti_patterns: str
    heuristics: str
    license: str


def _sections(body: str) -> dict[str, str]:
    """`{heading: text}` for the `## ` sections of a lens body."""
    out: dict[str, str] = {}
    matches = list(_SECTION_RE.finditer(body))
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        out[match.group(1).strip().lower()] = body[match.end() : end].strip()
    return out


def _split_list(value: Any) -> tuple[str, ...]:
    return tuple(p.strip().lower() for p in str(value or "").split(",") if p.strip())


def parse_lens(text: str) -> ReviewLens:
    """Parse one lens file (YAML frontmatter + Markdown sections)."""
    if not text.startswith("---"):
        raise ValueError("lens has no frontmatter")
    _, front, body = text.split("---", 2)
    meta = yaml.safe_load(front) or {}
    extra = meta.get("metadata") or {}
    sections = _sections(body)
    return ReviewLens(
        name=str(meta["name"]),
        title=str(extra.get("title") or meta["name"]),
        kind=str(extra.get("kind") or "role"),
        always_include=str(extra.get("always_include", "false")).lower() == "true",
        triggers=_split_list(extra.get("triggers")),
        conflicts_with=_split_list(extra.get("conflicts_with")),
        checklist=sections.get("review checklist", ""),
        anti_patterns=sections.get("anti-patterns", ""),
        heuristics=sections.get("design heuristics", ""),
        license=str(meta.get("license") or ""),
    )


@lru_cache(maxsize=1)
def load_lenses() -> tuple[ReviewLens, ...]:
    """All vendored lenses, sorted by name."""
    root = resources.files(__name__)
    lenses = [
        parse_lens(entry.read_text(encoding="utf-8"))
        for entry in root.iterdir()
        if entry.name.endswith(".md")
    ]
    return tuple(sorted(lenses, key=lambda lens: lens.name))


COMMON_WORD_TRIGGERS = frozenset({
    # databricks-platform
    "workflows", "photon", "dab",
    # microsoft-fabric-platform
    "shortcuts", "mirroring", "f2", "f64", "semantic model", "capacity unit",
    # gcp-platform
    "composer", "vertex", "cloud storage", "pub/sub", "pubsub",
    # snowflake-platform
    "time travel", "fail-safe", "data sharing", "search optimization",
    # dbt-analytics-engineer
    "snapshot", "exposures", "semantic layer",
})
"""Platform triggers that are also ordinary words ("keyboard shortcuts", "GitHub workflows",
"a vertex shader"). Ordinary words alone, however many, don't pick a platform lens; they
count next to a distinctive trigger of the same lens, or in a qualified form
(`QUALIFIED_FORMS`)."""

QUALIFIED_FORMS: dict[str, tuple[str, ...]] = {
    "vertex": ("vertex ai",),
    "composer": ("cloud composer",),
    "workflows": ("databricks workflows", "lakeflow jobs"),
}


def _mentions(phrase: str, text: str) -> bool:
    pattern = r"(?<![\w-])" + re.escape(phrase) + r"(?:s|es)?(?![\w-])"
    return re.search(pattern, text) is not None


def _trigger_hits(lens: ReviewLens, text: str) -> int:
    hits = [trigger for trigger in lens.triggers if _mentions(trigger, text)]
    if lens.kind == "platform" and all(hit in COMMON_WORD_TRIGGERS for hit in hits):
        qualified = any(
            _mentions(form, text) for hit in hits for form in QUALIFIED_FORMS.get(hit, ())
        )
        if not qualified:
            return 0
    return len(hits)


def select_lenses(
    requirements: str, *, cap: int, lenses: tuple[ReviewLens, ...] | None = None
) -> list[ReviewLens]:
    """The lenses that fit these requirements (see the module docstring)."""
    if cap <= 0:
        return []
    pool = lenses if lenses is not None else load_lenses()
    text = " ".join(requirements.lower().split())
    large = len(text.split()) >= LARGE_REQUIREMENTS_WORDS
    picked: list[ReviewLens] = []
    if large:
        picked = [lens for lens in pool if lens.always_include]
    scored = [
        (lens, _trigger_hits(lens, text))
        for lens in pool
        if not lens.always_include or not large
    ]
    triggered = [(lens, hits) for lens, hits in scored if hits > 0]
    triggered.sort(key=lambda item: (item[0].kind != "platform", -item[1], item[0].name))
    for lens, _hits in triggered:
        names = {p.name for p in picked}
        clashes = set(lens.conflicts_with) & names or {
            p.name for p in picked if lens.name in p.conflicts_with
        }
        if lens.name in names or clashes:
            continue
        picked.append(lens)
    if len(picked) <= cap:
        return picked
    # Too many: keep the platform lenses, then fill with roles in their order.
    platform_count = sum(1 for lens in picked if lens.kind == "platform")
    role_slots = max(cap - platform_count, 0)
    kept: list[ReviewLens] = []
    for lens in picked:
        if lens.kind == "platform" or role_slots > 0:
            if lens.kind != "platform":
                role_slots -= 1
            kept.append(lens)
    return kept[:cap]


def lenses_prompt_block(lenses: list[ReviewLens]) -> str:
    """The checklists and anti-patterns of `lenses`, for the reviewers' prompt."""
    parts: list[str] = []
    for lens in lenses:
        parts.append(
            f"## {lens.title} lens\n### Review checklist\n{lens.checklist}\n\n"
            f"### Anti-patterns\n{lens.anti_patterns}"
        )
    return "\n\n".join(parts)


def lenses_heuristics_block(lenses: list[ReviewLens]) -> str:
    """The design heuristics of `lenses`, for the planner's prompt ("" when none)."""
    parts = [f"### {lens.title}\n{lens.heuristics}" for lens in lenses if lens.heuristics]
    return "\n\n".join(parts)


def lenses_by_name(names: list[str]) -> list[ReviewLens]:
    """The vendored lenses with these names, in that order (unknown names are skipped)."""
    index = {lens.name: lens for lens in load_lenses()}
    return [index[n] for n in names if n in index]
