# `/plan` grounding: EE playbooks and skills

Status: built 2026-12-07 (commit `27a5ee2`). Owner request: `/plan` should look at the Equal Experts
playbooks and pick the relevant skills before it plans.

## Problem
- `/plan` drafts through `handle_chat_turn`, whose knowledge search uses the turn text. For a
  plan turn that is the `PLAN MODE …` instructions: `grounding_query` keeps the first 12 words,
  all instructions ("plan mode read-only create edit delete files run commands …"), so the
  requirements were never searched for.
- Qdrant search merges `knowledge_base` and `ee_playbooks__active` and keeps the top 4, so
  playbook excerpts can be crowded out even with a good query.
- Skills activate only when the user names them; `/plan` never picks any.

## Design
1. **Query:** `handle_chat_turn(..., knowledge_query=topic)`; the plan, revision and build
   turns search for the requirements, not the instructions.
2. **Playbooks:** `knowledge.playbook_collections` (repo config: `[ee_playbooks__active]`;
   empty by default, so nothing changes elsewhere). Before the first draft, `/plan` searches
   each playbook collection on its own (`knowledge.playbook_context_block`, top 5) and says
   what happened: excerpts found, nothing matched, collection missing, or Qdrant not reachable.
   Found excerpts go into the plan turns as untrusted reference data, into the supervisors'
   review context, and the plan prompt asks the model to follow them where they apply.
3. **Skills:** `skills.rank_skills_for_text` scores the chat-role skills against the
   requirements: Gemini embeddings (cosine) when `GEMINI_API_KEY` works, word overlap
   otherwise. Up to `chat.plan_skills` (default 2; 0 = off) at or above
   `chat.plan_skill_min_score` (default 0.6, semantic only) are named in the plan prompt, which
   activates them through the existing mention rule, so Gemma gets them in its prompt and
   Claude Code / agy get read-only copies. They stay active for the build. Skills the user
   names in `/plan` always win. Atlas prints the picks and scores.
4. **Plan format:** a `## Practices` heading lists the playbook guidance and skills followed.

## Not done / risks
- The 0.6 cut-off has not been checked against real Gemini embeddings; the printed scores
  are there to tune it.
- Skill descriptions are embedded once per 15 minutes (in-memory cache); about 17 small
  embedding calls on the first `/plan`.
- Only `/plan` uses playbook collections on their own; ordinary chat keeps the merged search.

## Later (2026-12-11/12)
Grounding also picks the review lenses for the plan (`_ground_plan` sets `_plan_lenses`), and
their design heuristics go into the first draft's prompt. The plan format gained
`## Requirements`, `## Design` (requirements of 150 words or more) and `## Review status`. See
[PLAN_REVIEW_UPGRADE_DESIGN.md](PLAN_REVIEW_UPGRADE_DESIGN.md).
