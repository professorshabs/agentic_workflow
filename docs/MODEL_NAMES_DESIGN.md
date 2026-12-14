# Model names without effort, nearest effort, supervisor levels (as built, 2026-12-10)

Status: built and committed in `7d6f1eb` ("change model name") on 2026-12-10, after three
review rounds that day. This note was written afterwards (2026-12-14), because the 2026-12-14
code review found the change had no design note (AGENTS.md, "Design before build"). It records
what the code does and the owner's decisions, so later changes have something to check against.

## Why
Model lists showed effort levels inside model names ("Neon Medium", "Carbon High"), so one
model appeared several times, and switching model quietly reset the effort the user had picked
with `/effort`. The owner asked for real model names (Claude Opus 5.5, Claude Sonnet 5.5,
Gemini 4 Neon, Gemma 4), with effort changed only through `/effort`.

## Decisions (owner, 2026-12-10)
1. **Names carry no effort.** `neon-medium`, `carbon-high` and `gemini-4-carbon-high` all show
   the family name. `strip_effort_from_label` also strips a bare trailing level word. One row
   per model family in `/model`, with effort shown beside it in the toolbar
   ("Claude Sonnet 5.5 · medium").
2. **Versions:** Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.2. They are hard-coded
   (`CLAUDE_CODE_MODELS`). Reading the real version from Claude Code's `modelUsage` is an open
   follow-up.
3. **Switching model keeps the session's effort.** The `/model` picker returns effort-free ids
   (`neon`), and the effort card pre-selects the current level. When the new model lacks that
   level, `effort.nearest_effort` picks the closest one along `low … max`, ties going to the
   lower level: Opus `max` → Neon gives `xhigh`, Neon `xhigh` → Carbon gives `high`. With
   nothing offered it keeps the level (fixed 2026-12-14; it used to raise `IndexError`). An
   explicit level in the name (`carbon-low`) still wins.
4. **One name, one harness.**
   - agy-run Claude models are "Claude Opus 5.5 (agy)" / "Claude Sonnet 5.5 (agy)", with ids
     `agy:claude-opus-5-5` / `agy:claude-sonnet-5-5`; the `agy:` prefix fills in the
     `-medium` variant when the bare id isn't an agy model.
   - Bare `claude-opus-5-5` / `claude-sonnet-5-5` and other plain `claude-*` names stay on
     Claude Code. The exception is the level ids agy lists for its Claude models
     (`claude-opus-5-5-high`), which resolve to agy as they did before.
   - `models.harness_qualified_name` (2026-12-14) turns a reply's bare name back into an id
     for the same harness, so a check that asks "the reviewer that answered" again can't
     switch harness.
5. **One source of names.** The completer's choices come from
   `models.harness_completion_choices()`. `GEMMA_LABEL` is the only spelling of "Gemma 4".
   `/effort` messages use `bar_model_label`.
6. **Supervisor names show their level** (owner's decision, same day). Supervisors don't
   follow `/effort`.
   - `format_supervisor_display` shows agy supervisors as "Gemini 4 Neon (medium)" and
     "Claude Opus 5.5 (agy, high)".
   - Claude Code supervisors get no `--effort` from Atlas and show no level.
   - `/supervise` and `/supervisors` completion lists every level; `/model` and `/handoff`
     stay effort-free.

## Where
- `tui/models.py`: `base_model_specs`, `strip_effort_from_label`, `resolve_harness_model`,
  `harness_qualified_name`, `format_supervisor_display`, `harness_completion_choices`,
  `supervisor_completion_choices`.
- `tui/effort.py`: `explicit_agy_level`, `bar_model_label`, `nearest_effort`.
- `tui/completers.py`, the `/model` and `/effort` handlers in `tui/app.py`, and the build
  picker in `tui/ergonomics.py`.

## Tests
- `tests/test_model_display_names.py`: no effort in names, picker keeps effort, nearest level,
  no duplicate labels. It has stubbed `agy models` since 2026-12-14.
- `tests/test_supervisor_effort_names.py`.
- `tests/test_effort_and_turn_time.py`, `tests/test_tui_model_catalog.py` and
  `tests/test_model_name_validation.py`.
- `tests/test_code_review_fixes.py`: routing of plain `claude-*` versus agy level ids,
  `nearest_effort` with no levels.

## Open
- Show the real Claude version from `modelUsage` instead of hard-coded versions.
- Per-supervisor effort for Claude Code supervisors: Atlas would have to send `--effort`,
  which changes behaviour and needs the owner's decision.
- The concept is still spread over several modules (effort levels defined in `effort.py`,
  `router.py` and `harnesses/claude_code.py`; `resolve_harness_model` returns a positional
  tuple read at 23 call sites). It is candidate 5, "chat model identity and selection", in the
  2026-12-14 architecture review (see `HARNESS_FULL_POWER_PLAN.md` §9).
