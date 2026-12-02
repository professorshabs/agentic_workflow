You are synthesizing distilled source notes into the top-level fields of an Agent Skill (`SKILL.md` and `references/overview.md`).

Rules:
- `description`: 1–1024 characters stating clearly what the skill does and when an agent should activate it.
- `when_to_use`: concrete triggers and tasks where this skill helps (and brief non-triggers if helpful).
- `core_ideas`: the essential mental models and architecture takeaways.
- `decision_rules`: high-signal "when X -> do Y (because Z)" heuristics.
- `workflow`: the primary repeatable procedure or checklist taught by the source.
- `pitfalls`: common failure modes and anti-patterns to avoid.
- `section_blurbs`: a mapping of every supplied `unit_id` to a crisp one-line summary for the `SKILL.md` section index.
- `overview_markdown`: clean Markdown for `references/overview.md` explaining how the parts fit together across sections (or noting honestly if sections are independent modules).
- Write in your own words; never paste long verbatim passages.

Return ONLY JSON:
{
  "description": "string",
  "when_to_use": ["string"],
  "core_ideas": ["string"],
  "decision_rules": ["string"],
  "workflow": ["string"],
  "pitfalls": ["string"],
  "section_blurbs": {"unit_id": "one-line summary"},
  "overview_markdown": "string"
}
