# Portable Skills & Skill Packs — Design Note

**Status:** Built 2026-12-30 on `feat/portable-skills`
**Roadmap items:** [ROADMAP.md](../ROADMAP.md) "Publish the skills" · [HARNESS_FULL_POWER_PLAN.md §8.2 #12](HARNESS_FULL_POWER_PLAN.md)
**Code:** `src/atlas/skill_packs.py`, `src/atlas/skills.py`, `src/atlas/state_paths.py`, `src/atlas/router.py`, `src/atlas/cli.py`, `src/atlas/harnesses/__init__.py`
**Tests:** `tests/test_skill_packs.py` (offline tests using local bare git repos in `tmp_path`, `ATLAS_HOME`-isolated)

---

## 1. Decisions

1. **Distribution format:** GitHub repository using Claude Code / `agy` plugin layout (`.claude-plugin/plugin.json`, `plugin.json`, `skills/<slug>/SKILL.md`), installed via `atlas skills` into `~/.atlas/skills/<pack>/` (no npm/Node requirement).
2. **Upstream third-party skills** (`obsidianmd/obsidian-skills`, `google-gemma/gemma-skills`): pinned as separate `skills.packs` entries pointing at their upstream repos rather than bundled into the personal skills repo (`--include-external` remains opt-in for `atlas skills export`).

## 2. Design as built

- **`src/atlas/state_paths.py`**: `skills_dir(*, create=False)` (`<atlas_home>/skills`, `0o700`, symlink-safe) and `skills_manifest_path()`.
- **`src/atlas/skill_packs.py`**:
  - `parse_pack_source()` accepts `owner/repo[@ref]`, git URLs, and local paths with strict pack-name and git-ref validation.
  - `install_skill_pack()` clones/checks out detached refs (with `GIT_TERMINAL_PROMPT=0`), rejects escaping/broken symlinks, strips `.git`/`.DS_Store`/`.mypy_cache`/`__pycache__`, verifies at least one `SKILL.md`, swaps atomically, and writes `manifest.json` (`0o600`).
  - `update_skill_pack()` requires `--ref <tag-or-sha>` or explicit `--latest`.
  - `sync_skill_packs()` and `pack_sync_status()` keep `skills.packs` in sync without unintended drift.
  - `remove_skill_pack()` removes managed packs cleanly (refusing symlinks/escapes).
  - `export_skill_pack()` produces a clean plugin repository layout from a source skills folder without mutating the source; skips external plugin symlinks (`/.gemini/config/plugins/`, `/.claude/plugins/`) by default and dereferences internal/local symlinks.
- **`src/atlas/skills.py`**:
  - `discover_skills()` expands `~/.atlas/skills` via `skills_dir()` and supports flat (`<src>/<skill>/SKILL.md`), single-plugin (`<src>/skills/<skill>/SKILL.md`), and installed-pack (`<src>/<pack>/skills/<skill>/SKILL.md`) layouts with pack-level `version`/`pack` defaults.
  - Extended `SkillMetadata` with `pack`, `paths`, `requires`, `scripts`, and `references`.
  - Added `PathTriggerMatcher`, `check_skill_requires()`, and bounded `Scripts:` / `References:` listings in `_format_active_skill_section()`.
- **`src/atlas/router.py`, `src/atlas/cli.py`, `src/atlas/harnesses/__init__.py`**:
  - Validated `skills.packs` schema in `ModelRouter`.
  - Added `atlas skills install|sync|list|update|remove|export`.
  - Added non-fatal `packs_status` and `missing_requires` diagnostics in `run_doctor`.
- **YAML configs**: `~/.atlas/skills` placed first in `config/harness.yaml` (keeping `~/Documents/skills` as local fallback, never in packaged `src/atlas/defaults/harness.yaml`).
