# Atlas Document-to-Skill Generator Plan

> **Note (2026-12-03).** `pipeline/util.py` mentioned below is now `src/atlas/llm_utils.py`; `atlas ui` and chat `/build` were removed with the spec-to-app pipeline.

> **Status:** Approved — §10 and §10.1 decisions signed off on 2026-12-01 (rounds 1–4 complete);
> ready for M1.
> The owner signs off before implementation (AGENTS.md, "Design before build").
> **References:** [book-to-skill](https://github.com/virgiliojr94/book-to-skill),
> [ResearchPilot-Skills](https://github.com/JosephElvisMaman1/ResearchPilot-Skills),
> [Agent Skills specification](https://agentskills.io/specification).
> **Atlas context:** [ARCHITECTURE.md](../ARCHITECTURE.md), [skills.py](../src/atlas/skills.py),
> [router.py](../src/atlas/router.py), [pipeline/util.py](../src/atlas/pipeline/util.py),
> [cli.py](../src/atlas/cli.py), [tui/slash.py](../src/atlas/tui/slash.py),
> [tui/drivers.py](../src/atlas/tui/drivers.py), [tui/tools.py](../src/atlas/tui/tools.py).

## 1. Why, goal and non-goals

**Why.** Pasting a book or a documentation set into a prompt costs a lot of tokens and loses
the structure. A skill gives an agent a short entry point and lets it read only the chapter
it needs.

**Goal.** One Atlas function that turns a local PDF or a folder of Markdown documentation
into an Agent Skill that Atlas, and any other agent that reads `SKILL.md`, can use:

```text
atlas generate-skill ./docs/fastapi          # folder of Markdown docs
atlas generate_skill ~/books/ddia.pdf        # underscore alias
atlas generate-skill ddia                    # short name found in configured library folders
```

Inside Atlas chat:

```text
/generate-skill ~/books/ddia.pdf
/generate-skill ddia
generate skill ddia                          # natural-language form; always previewed first
```

The result is a working skill, not a book summary: when to use it, the main ideas, decision
rules, procedures, pitfalls, and an index of per-section reference files. Every item points
back to PDF pages or to a Markdown file and heading.

**Non-goals for v1:** EPUB, DOCX, HTML, OCR, web sources, multi-skill suites, generated
scripts, updating an existing skill, silent config edits, links into other agents' folders.

## 2. Approaches considered and decision

| Approach | How it works | Assessment |
| --- | --- | --- |
| **A. Port book-to-skill as an agent skill** | `atlas generate-skill` gives a write-enabled harness (Claude Code) generator instructions and lets it extract and write files itself. | Least code, but output and spend are hard to bound or test. Atlas's router also refuses a write-enabled `claude_code` backend outside the builder (`claude_code backend is strictly read-only`). Every run would be a long, open-ended agent session. |
| **B. Call book-to-skill's extractor** | Run its Python extractor as a subprocess; do generation in Atlas. | Adds an unpinned external tool and its optional dependencies. Its chapter detection isn't documented, and its licence must be checked before any code is vendored. |
| **C. Native typed pipeline (chosen)** | Plain Python for extraction, structure, chunking, rendering and validation. Models only fill small Pydantic schemas through `complete_json_model`. | Fits ADR 0001 (plain async Python, strict schemas). Reuses router budgets, telemetry, harness-first routing and repair retries. Testable offline. |

**Decision: C.** Borrow book-to-skill's ideas, not its code: progressive disclosure,
per-chapter files, a glossary, "structure, not a summary", and no raw passages.
ResearchPilot-Skills is a hand-written suite of skills with shared schemas and fallbacks, not
a generator. It informs a possible later "suite" output only.

## 3. Review log

**Round 1 (first draft → previous version):** v1 cut to PDF and Markdown; the unsafe
`U+200B..U+2064` sanitizer removed (it deleted visible punctuation); reference projects
described accurately; routing kept native; writes previewed, staged and collision-safe; PDF
limits defined (no OCR).

**Round 2 (2026-12-01, checked against the code):**

| # | Severity | Finding | Change in this plan |
| --- | --- | --- | --- |
| 1 | Critical | Atlas chat cannot read a generated skill's `references/`. Chat tools resolve every path inside the workspace (`_resolve_workspace_path`), and `load_chat_skill_prompt` injects only the `SKILL.md` body, with no folder path. Using "generate skill <book>" in Atlas chat would only ever reach the entry file. | §6.4: the chat injection names the skill folder; a read-only `read_skill_file` chat tool scoped to allowlisted skill folders; `--add-dir` for harness chat drivers. The builder already works through `.agents/skills` symlinks (`allow_skill_symlink`). |
| 2 | Critical | The model stages had no role names. `ModelRouter.models_for` raises `Unknown model role`, and `test_every_harness_stage_falls_back_to_openrouter` requires each harness backend to have `fallback: router` and an `openrouter/` first model. | §6.2 and §7: three named roles (`skill_outline`, `skill_distill`, `skill_synth`) with `roles`, `role_fallbacks`, `backends` and per-role limits in both configs. |
| 3 | Critical | Synthesis did not scale. One call that "combines section outputs" overflows on a long book or a large docs folder. | §6.1–6.2: map, then a reduce step only when needed, then synthesis within a token budget. Code renders section files from the distilled JSON, so the model writes only the `SKILL.md` fields and the overview. |
| 4 | Important | Structure was left to a model "outline" call, although PDFs usually have bookmarks and Markdown has headings and often a nav file. | §6.1: structure comes from code first (PDF outline, Markdown headings, `mkdocs.yml` nav, `SUMMARY.md`). The outline call is only a fallback. |
| 5 | Important | Chunks had no byte limit. `agy -p` passes the whole prompt as one argv entry (`antigravity.py` notes Linux's 128 KiB per-argument cap; macOS allows about 1 MiB for all arguments together). | §6.1: chunks capped by tokens and by bytes (`chunk_max_bytes`). |
| 6 | Important | `limits.max_cost_usd: 2.0` counts billed `cost_usd` only. If harnesses fall back to OpenRouter on a big book, the cap can stop the run partway, and with resume deferred the finished distillation was lost. | §8: each chunk's result is saved under `runs/<run-id>/`; `--from-run` resumes (same flag as `atlas build`); the preview shows an API-equivalent estimate and the cap that applies. |
| 7 | Important | Validation ran on free-form model output. | §6.3: the model returns structured fields; the renderer writes frontmatter, links and provenance, so they are valid by construction. The validator applies the Agent Skills rules (§8). `book_name` becomes `book-name` (underscores aren't allowed in skill names). |
| 8 | Important | No guard against copying source text. Books are usually copyrighted, and book-to-skill forbids raw passages too. | §8: a verbatim-overlap check on generated prose; short code samples allowed. |
| 9 | Important | The design note had no approaches or decision (AGENTS.md asks for both), and the M5 evaluation was subjective. | §2 added; M5 in §9 has measurable checks. |
| 10 | Minor | Prompts planned under `src/atlas/prompts/skill_gen/` would be missing from a built wheel: package-data is `prompts/*.md` only. | §7: flat prompt files (`prompts/skill_outline.md` and so on). |
| 11 | Minor | Reporting is spec-centred: `ledger_entry` has `spec_path` and `fix_rounds`, and the workflow UI draws the spec pipeline. | §7: ledger `mode: "generate-skill"` with the source path in `spec_path`; stderr progress only in v1 (events are still written). |
| 12 | Minor | Default output: `.agents/skills` doesn't exist in this repo, and book-derived content written inside the repo could get committed. | §4: default `skill_gen.output_dir: ~/Documents/skills`; never inside the Atlas repo. |
| 13 | Minor | Existing helpers weren't reused. | §7: `complete_json_model`, `wrap_untrusted_tool_result` / `defang_markup`, `atomic_write_text`, plus `tiktoken` and `markdown-it-py` (already installed through `litellm` and `rich`). |

**Round 3 (2026-12-01, after the §10 sign-off; checked against the code and a `pypdf` 7.2.0
scan of the 31 PDFs in `human/raw`):**

| # | Severity | Finding | Change in this plan |
| --- | --- | --- | --- |
| 1 | Important | `agy` calls are not tool-free. `AntigravityAdapter.run_structured` discards `tools` (`del max_budget_usd, tools`); the only guards are the prompt's "Do NOT call any tools" line, `--sandbox` and an empty temporary working folder. Book text is untrusted, so an instruction hidden in a chunk could make `agy` read files or use the network. §8 said model calls get no tools; that held only for Claude (`--tools ""`). | §8 corrected. M2 gate: an `agy` setting that turns tools off (Atlas already passes `--settings` when the CLI lists it) plus a conformance probe with an injected instruction. If there is no such switch, §10.1 item 1 applies. |
| 2 | Important | Library lookup wouldn't find the owner's books. `human/raw` keeps them one level down in topic folders (`data-engineering/`, `physics/`, ...) with names such as `Ralph_Kimball_Margy_Ross-The_Data_Warehouse_Toolkit-EN (1).pdf` and `309700726-Classical-Mechanics-Taylor-pdf.pdf`. Exact top-level matching only sees the topic folders, and `physics` would resolve to a folder of PDFs, which v1 doesn't handle. | §4: recursive lookup, whole-word matching with a picker, stronger slug normalisation; a folder of PDFs lists them and asks for one. |
| 3 | Important | The proposed slug is also the chat trigger. `_skill_mentioned_in_text` matches the name, and its spaced form, anywhere in a message, so a topic-word slug such as `calculus` or `machine-learning` would paste the whole `SKILL.md` (about 5K tokens) into every turn that mentions the topic. PDF `/Title` metadata is often unusable (`prml-web-sol.dvi`, `0321972112.pdf`, `HSS04_SE_Title_2nd`). | §4: distinctive slugs such as `kimball-dwt`; `/Title` only when it reads as words; a warning for common topic words. |
| 4 | Important | Formula-heavy PDFs pass the coverage check but extract badly. 18 of the 31 PDFs are maths, physics or statistics books. The solutions manuals have symbol ratios of 0.12–0.13 against 0.01–0.02 for prose books, and replacement or private-use glyphs appear in `math-deep`, the Griffiths solutions and the elementary probability text. | §6.1: a per-page text-quality check that warns in the preview; M5 uses a prose-heavy book; `docling` stays the later fix (decision 2). |
| 5 | Important | Bookmarks are often missing or unusable. 8 PDFs have none (3 of them also lack a text layer; the others include the Kimball toolkit and IntroStat). Feller's *Probability Theory* has 526 bookmarks, one per page, all named `Feller_IntroProbability_Page`. Two PDFs nest every chapter under a single root bookmark. Titles contain non-breaking spaces. | §6.1: rules for when bookmarks count as a table of contents; otherwise the `skill_outline` fallback. |
| 6 | Important | Five PDFs exceed `max_source_tokens: 400000` and would be refused outright: Stewart's *Calculus* (~810K tokens), `math-deep` (~850K), *Matter and Interactions* (~680K), *PhysicalScience* (~520K) and the Stewart solutions (~510K). Estimates are characters ÷ 4 from 12 sampled pages. | §5: `--pages` and `--sections` build from part of a book; the cap applies to the selection (§10.1 item 2). |
| 7 | Important | Resuming resets the spend cap. `ModelRouter._check_budget` sums only that router's `call_log`, so each `--from-run` starts at $0 and could spend another $5. | §8: a resumed run's cap is what is left after the billed cost already recorded in the run folder; the preview shows it. |
| 8 | Minor | The per-command cap needs no router change: `ModelRouter.max_cost_usd` reads `cfg["limits"]`, so `generate-skill` can build its router from a config copy with `limits.max_cost_usd` set to `skill_gen.max_cost_usd`. | §7: `router.py` change removed. |
| 9 | Minor | A leftover staging folder can shadow the real skill. `discover_skills` doesn't skip dot-folders and scans in name order, so a stale `.<slug>.tmp-*` (after a crash) whose frontmatter name is `<slug>` is found before `<slug>/` and wins once the slug is allowlisted. | §7: `discover_skills` skips dot-folders; the installer marks its staging folders and removes stale ones of its own. |
| 10 | Minor | A 13th chat tool costs Gemma an agent tool. Chat has up to 12 base tools and `select_agent_tools` fills the rest of `MAX_LOCAL_TOOLS = 14`. `book-study` is already a chat skill, so "active or configured" means the extra tool is always present; a tool list that changes between turns would also defeat the local server's prompt cache. | §6.4: no new tool; `read_file` accepts `skill:<name>/<path>`. |
| 11 | Minor | The byte cap was checked on the raw chunk. The system prompt shares the same argv entry, the untrusted wrapper and `defang_markup` add bytes, and maths symbols are multi-byte in UTF-8. | §6.1: `chunk_max_bytes` is checked on the final prompt; a chunk over it is split again. |
| 12 | Minor | Generated skills paraphrase copyrighted books. If `~/Documents/skills` is a git repository with a remote (not checked in this review), they would be published with the next push. | §4: the preview warns when the destination is inside a git work tree that has a remote. |
| 13 | Minor | `human/raw` contains `.DS_Store` files, and the protected paths (`Documents/brain/personal`, credential folders) already live in `engine/policy.py`. | §6.1: hidden files excluded as well as hidden folders; §8: `resolve.py` imports the policy list instead of keeping a copy. |

Verified, no change needed: `~/Documents/skills` is the first `skills.sources` entry and
`book-study` is already in `skills.by_role.chat`, so the printed activation lines (decision 5)
match the config; `skill_synth` on `claude_code` gets `--tools ""` because the backend sets no
`tools`; the $5 cap (decision 4) covers an all-OpenRouter fallback run on a 400K-token book
(roughly $3 at the config's `pricing` list prices); 28 of the 31 PDFs have a text layer and
`pypdf` 7.2.0 reads all of them.

**Round 4 (2026-12-01 evening, after the owner's §10 answers; checked against the code):**

| # | Severity | Finding | Change in this plan |
| --- | --- | --- | --- |
| 1 | Important | A chat skill is active only on the turn whose message names it. `_chat_system_prompt` rebuilds the system prompt from the current `user_text` on every turn, so a follow-up such as "and what about chapter 3?" loses the skill body and the `skill:` hint. Most follow-ups about a book won't repeat its slug. | §6.4: a named skill stays active for the rest of the chat session (at most 2 at once; `/clear` or a new session resets them), and the active set is saved with the session so resume keeps it. Owner OK needed because `book-study` changes too (§10.1 item 3). |
| 2 | Important | The Sonnet, Opus and Neon chat drivers never get chat skills. `HarnessChatDriver.run_turn` passes only `user_text` to `run_chat_turn`; `_chat_system_prompt` is used only by the Gemma and OpenRouter drivers. Passing `--add-dir` alone gives those CLIs a folder but no reason to read it. | §6.4: on the turn a skill becomes active, its block (with the real folder path) is prepended to the harness prompt once; the CLI's own session history keeps it. `--add-dir` only when chat permissions are `ask` or `read-only`, so `auto-edit` can't change the skill unasked. Also covered by §10.1 item 3. |
| 3 | Important | The default config would skip the harnesses. `ModelRouter(None)` loads `config/models.yaml`, the pure-OpenRouter profile; `atlas chat` and `atlas doctor` use `resolve_chat_config` (explicit, then `ATLAS_CONFIG`, then `config/harness.yaml`, then `models.yaml`). Without it, `atlas generate-skill` would break owner rule 2 (harness first). | §5: `generate-skill` resolves its config with `resolve_chat_config`; the preview prints which file it used. |
| 4 | Minor | The Markdown path assumed docs-site Markdown, but the M5 source is an Obsidian clippings folder. Wikilinks (`[[Note\|alias]]`), embeds (`![[image.png]]`), callouts (`> [!note]`) and highlights (`==text==`) would reach the model as noise, and the clipper's `source:` front-matter field would be lost. | §6.1: Obsidian syntax normalised; `source:` and `author:` kept in the manifest and shown with the provenance. |
| 5 | Minor | Refusing an existing `<slug>/` checks only the destination. A skill with the same folder or frontmatter name in another `skills.sources` folder makes `discover_skills` keep whichever it scans first, so one of the two silently stops loading. | §4: the preview refuses a slug already used in any configured skills source. |
| 6 | Minor | Nothing validates the new `skill_gen` block: `ModelRouter._validate_config` ignores unknown top-level keys (the merged config from round 2 loads with no check on it). | §7: `atlas validate-config` checks `skill_gen` types and ranges; a missing library folder is a warning, not an error. |
| 7 | Minor | `config/models.yaml` is the template and CI profile, so it shouldn't carry the owner's library folder. | §7: `models.yaml` gets `library_dirs: []`; the owner's folder stays in `harness.yaml`. |

**Round 5 (2026-12-02, verification of the M4 implementation and the M5 runs; fixed test-first):**

The M5 runs used the owner's subscriptions as claimed (46 calls on `agy` Neon Medium and
`claude_code` Opus, none on OpenRouter, $0 billed), both installed skills pass the validator,
an independent copied-text check (longest shared run 15 words) and a 20-item provenance spot
check (20/20). These were fixed, each with a failing test first
(`tests/test_skill_gen_m5_fixes.py`, 15 tests; the M3 and M4 tests that encoded the old
behaviour were tightened):

| # | Severity | Finding | Fix |
| --- | --- | --- | --- |
| 1 | Important | Round 4's `--add-dir` rule was wrong. In `ask` mode the harness chat drivers run Claude Code / `agy` with edits auto-accepted on an isolated copy of the project, and only that copy's diff is reviewed; `--add-dir` handed them the real skill folder, so a skill could be changed unasked. | §6.4: harness drivers get a disposable, read-only copy of each active skill (`<session>/harness-workspaces/<driver>-skills/<key>/`), rebuilt from the real folder every turn, in every permission mode; symlinks are not copied. `skills.sync_skill_copies`. |
| 2 | Important | Every PDF item cited its whole chapter (both Chapter 6 chunks said p. 188–230), although each page's text starts with a `[p. N]` marker. | §6.1: a PDF chunk's provenance is the pages it holds (p. 188–211, p. 212–230). Chunk IDs are computed as before, so existing run folders still resume. |
| 3 | Important | Front and back matter was distilled: cover, copyright, table of contents, index, about the authors and colophon became section files. | §6.1: bookmarked (and outline-fallback) sections with those titles are skipped and listed in the preview. Fundamentals of Data Engineering: 24 chunks instead of 30. The code-built "Front Matter" unit for unbookmarked leading pages is kept, as in M1. |
| 4 | Minor | Markdown files were ordered as text (1, 10, 11, 12, 2, ...). | §6.1: natural order when there is no nav file. |
| 5 | Minor | Skill runs weren't reportable: no `tokens.json` (`atlas tokens runs/skill-…` exited 2); run folders were `skill-<local time>-<slug>`, breaking the "name starts with a UTC timestamp" rule `atlas tokens` and `atlas ui` use to find the newest run; the ledger had no start/finish times and named a folder source by its first file; the preview estimate was about half the observed cost ($1.46–2.59 vs $5.14). | §7: run folders `<UTC timestamp>-skill-<slug>`; `tokens.json` summed over all invocations (`skill_gen/calls/`), no `manifest.json` so `atlas ui` ignores skill runs; ledger `created_at`/`completed_at` and the source as given; estimate calibrated on both runs, with harness per-call context and config `pricing`. |

Still open: references cite chunk ranges (about 20 pages); page-level citations need a
`skill_distill` prompt change, which needs before/after evidence on the owner's harnesses.
The two installed skills were made before these fixes (and before the 2026-12-02 morning
edits to `pipeline.py`, `schemas.py`, `install.py`).

## 4. V1 scope and decisions

### Included

- Local PDFs with a text layer; Markdown files or folders, searched recursively (`.md`,
  `.markdown`); plain `.txt` through the Markdown path.
- Source lookup: an explicit path, or a short name searched for in `skill_gen.library_dirs`,
  recursively (depth ≤ 3, because `human/raw` keeps books in topic folders). File stems and
  folder names are normalised first: NFKD to ASCII (`Schöning` → `schoning`), non-breaking
  spaces to spaces, lower case, brackets and punctuation dropped, leading numeric IDs
  (`309700726-`) and tails such as `(1)`, `-en` or `-pdf` removed, then split into words. A
  name matches when all of its words appear as whole words (`kimball` and `warehouse-toolkit`
  both find the Kimball PDF). Several matches: a picker in a terminal; otherwise list them
  and ask for a path. No edit-distance matching. A matched folder that holds PDFs lists them
  and asks for one, because a run handles one PDF.
- One progressive-disclosure skill per run.
- A CLI subcommand, a chat slash command and one natural-language phrase, all calling the
  same function.
- A preview before any model call; `--dry-run` stops after the preview.
- Resume of the model stages from a run folder (`--from-run`).
- The generated skill's reference files readable from Atlas chat (§6.4).

### Deferred

EPUB, DOCX, HTML, MDX components, OCR and web sources; suite output; `--update` and merging;
local Gemma for distillation; automatic allowlist edits (`--enable`); links into other
agents' skill folders; a workflow-UI view.

### Output and activation

- Destination: `--out`, else `skill_gen.output_dir`, else the first existing, writable
  `skills.sources` entry outside the Atlas repo. If there is none, fail with a clear message.
- Never write inside the Atlas repo or the source tree. Refuse an existing `<slug>/`, and
  refuse a slug that any configured `skills.sources` folder already uses as a folder name or
  frontmatter `name` (otherwise `discover_skills` keeps whichever it finds first, and one of
  the two silently stops loading). Round 4.
- Don't edit config. Print the exact lines to add, for example:

```yaml
skills:
  allowlist: [..., ddia]
  by_role:
    chat: [book-study, ddia]    # then mention "ddia" in a chat message to activate it
```

Chat activates a skill when its name appears in the message (`_skill_mentioned_in_text`), so
the preview proposes a short slug and `--name` overrides it. The proposal is distinctive,
such as `<author>-<short-title>` (`kimball-dwt`): the PDF `/Title` is used only when it reads
as words (not a file name or an ISBN), otherwise the cleaned file stem, capped at 64
characters. The preview warns when the slug is a common topic word (`calculus`,
`machine-learning`), because it would activate on every message that mentions the topic and
paste the whole `SKILL.md` into that turn.

The preview also warns when the destination is inside a git work tree with a remote, so
skills derived from copyrighted books aren't published by the next push.

## 5. User interface

### CLI

```text
atlas generate-skill <path-or-name> [--name SLUG] [--out DIR] [--config FILE]
                     [--pages A-B | --sections LIST] [--dry-run] [--yes]
                     [--from-run RUN_DIR]
```

`generate_skill` is an argparse alias, the same way `run` is an alias of `build`. `--yes`
skips only the confirmation; it never allows an overwrite or a config edit.

Config: `--config`, else `resolve_chat_config` (`ATLAS_CONFIG`, then `config/harness.yaml`,
then `config/models.yaml`), as `atlas chat` and `atlas doctor` do, so the harnesses are used
first (owner rule 2). The preview prints which config file is in use. (Round 4.)

`--pages 120-340` (printed labels when the PDF has them, else physical pages) or
`--sections 2,4-6` (numbers from the structure shown in the preview) builds the skill from
part of a source, so a book over `max_source_tokens` can still be used; the cap and the
estimate apply to the selection. (Added in round 3; see §10.1.)

### Chat

- `src/atlas/tui/slash.py`: add `generate-skill` to `KNOWN_COMMANDS` and
  `COMMAND_ALIASES["generate_skill"] = "generate-skill"`.
- Natural language: a `classify_skill_intent()` next to `classify_build_intent()`, matching
  only `^(please\s+)?generate\s+(a\s+)?skill\s+(from\s+)?<ref>$`. Everything else stays chat.
  Always preview and confirm.
- Runs in the foreground with progress lines and can be cancelled, like `/build`.

### Preview (before any model call)

- Resolved files and their count.
- PDF: pages with usable text out of total, whether bookmarks were used or rejected (and
  why), and pages flagged as formula-heavy. Markdown: files, headings, and the nav file used,
  if any.
- Units and chunks, and the estimated source tokens (tiktoken, approximate).
- The route for each stage (harness, then fallback), an API-equivalent cost range, the
  billed-cost cap that applies and, when resuming with `--from-run`, what the run has already
  spent against it.
- Slug and destination, plus warnings (low coverage, formula-heavy pages, very large source,
  a slug that is a common topic word, a destination in a git work tree with a remote, an
  existing destination).

The command stops before any model call when there is no usable text, PDF coverage is below
the threshold, the source is over `max_source_tokens`, the slug is invalid, or the
destination exists.

## 6. Pipeline

```mermaid
flowchart TD
    A["Path or library name"] --> B["Resolve sources"]
    B --> C["Extract text with page or file/heading positions"]
    C --> D["Detect structure: PDF bookmarks, Markdown headings, nav files"]
    D --> E{"Structure found?"}
    E -- "no" --> F["skill_outline: map sections from TOC pages and page openings"]
    E -- "yes" --> G["Units and chunks with stable IDs"]
    F --> G
    G --> H["Preview and confirm (or stop on --dry-run)"]
    H --> I["skill_distill per chunk, in parallel; each result saved"]
    I --> J{"Notes fit the synth budget?"}
    J -- "no" --> K["skill_distill reduce per chapter or folder group"]
    K --> L["skill_synth: SKILL.md fields and overview"]
    J -- "yes" --> L
    L --> M["Render files from JSON"]
    M --> N["Validate"]
    N --> O["Stage, then rename into place"]
    O --> P["Report, ledger line, activation lines"]
```

### 6.1 Extraction, structure and chunking

- **PDF (`pypdf`):** text per page. `reader.outline` gives chapter-to-page ranges, and page
  labels are kept so references show printed page numbers when the PDF has them. A page with
  very little text counts as empty. Coverage below `min_pdf_coverage` (default 0.8) stops the
  run with "this PDF needs OCR first (for example `ocrmypdf in.pdf out.pdf`)".
- **When bookmarks count as a table of contents:** descend through a single root bookmark
  (two PDFs in `human/raw` nest every chapter under one); reject the set when there are about
  as many entries as pages, when most titles repeat (Feller: 526 entries, all
  `Feller_IntroProbability_Page`), or when fewer than 2 entries remain. Otherwise use
  `skill_outline`. Titles are normalised (NFKC, whitespace collapsed; some contain
  non-breaking spaces).
- **Front and back matter** (round 5): sections titled cover, title page, copyright,
  dedication, (table of) contents, index, about the author(s), colophon, acknowledgments,
  "also by …", "praise for …" or front/back matter are not distilled. The whole title must
  match, so "Indexes and Partitioning" is kept. This applies to bookmark titles and to
  `skill_outline` sections, and the preview lists what was skipped. The code-built
  "Front Matter" unit for unbookmarked leading pages is kept.
- **Text quality:** per page, the share of non-letter symbols and the count of U+FFFD and
  private-use glyphs. Pages over a threshold (start at 0.06, or any such glyph; tune at M5)
  are flagged as formula-heavy in the preview: "equations may be garbled; the later
  `docling` extra handles these better". Flagged pages still run; nothing is invented.
- **Markdown (`markdown-it-py`):** strip YAML front matter (keep `title`). Order files by
  `mkdocs.yml` `nav` or `SUMMARY.md` when present, otherwise by path in natural order
  (`2. Basics.md` before `10. Review.md`; round 5). Skip hidden files and
  folders (`.DS_Store` included), VCS, `node_modules`, virtualenv and build folders. A unit is one file, split at H2 headings when
  it is large; very small files in the same folder are merged.
- **Obsidian Markdown** (round 4; the M5 Markdown source is a clippings folder): `[[Note|alias]]`
  becomes `alias` and `[[Note]]` becomes `Note`; embeds (`![[file]]`) are dropped and listed in
  the preview; callouts (`> [!note] Title`) become plain quotes with the title kept;
  `==highlight==` becomes plain text. Web-clipper front matter `source:` and `author:` go into
  the manifest and appear next to that file's provenance (`(clippings/llm-evals/x.md ›
  Metrics; source: <url>)`).
- **Chunks:** at most `chunk_tokens` (tiktoken estimate) and `chunk_max_bytes`, with the
  byte cap checked on the final prompt (system prompt plus the wrapped, defanged chunk, in
  UTF-8), since that is the single argv entry `agy -p` receives; a chunk over it is split
  again. Never split
  inside a fenced code block or a table; split at headings first, then paragraphs. A chunk's
  ID is a short SHA-256 of source path, range and text, so the same input gives the same IDs
  (resume and provenance depend on this). A PDF chunk's provenance is the pages it holds,
  read from the `[p. N]` markers (a chunk that starts mid-page starts on that page); the ID
  still uses the unit's range, so older run folders resume (round 5).
- **Source text** is saved as extracted under `runs/<run-id>/skill_gen/extract/`. Models see it
  wrapped as untrusted content (`wrap_untrusted_tool_result`, `defang_markup`).

### 6.2 Model stages and roles

| Role | When | Input | Output schema | Proposed default (`config/harness.yaml`) |
| --- | --- | --- | --- | --- |
| `skill_outline` | Only when code found no structure | TOC pages and the first lines of each page (bounded) | `Outline` | `agy` Gemini 4 Neon Medium |
| `skill_distill` | Each chunk; again per group when the notes exceed the synth budget | One chunk, or one group's notes | `SectionNotes` | `agy` Gemini 4 Neon Medium, `max_parallel: 3` |
| `skill_synth` | Once | All notes (or group digests) and unit titles | `SkillDraft` | `claude_code` Opus, read-only (`--tools ""`) |

Every stage falls back to its OpenRouter `roles:` entry (`fallback: router`). All calls go
through `complete_json_model(router, role=...)`, so they get the role's output cap and
timeout, the pre-send budget check, telemetry, and one schema-repair retry.

Schemas (`StrictModel`) in `src/atlas/skill_gen/schemas.py`:

- `SectionNotes`: `chunk_ids`, `title`, `summary` (≤ 120 words), `concepts[{term, definition, refs}]`,
  `procedures[{name, steps, refs}]`, `decision_rules[{when, do, because, refs}]`,
  `pitfalls[{text, refs}]`, `examples[{kind: code|prose, text, refs}]` (code ≤ 30 lines),
  `uncertain[]`.
- `SkillDraft`: `description` (≤ 1024 characters; what the skill does and when to use it),
  `when_to_use[]`, `core_ideas[]`, `decision_rules[]`, `workflow[]`, `pitfalls[]`,
  `section_blurbs{section_id: one line}`, `overview_markdown`.
- Every `refs` entry must be a chunk ID from that call's input. A `postprocess` hook rejects
  unknown IDs before validation, so the repair retry tells the model which IDs were wrong.

### 6.3 Output layout

```text
<output>/<slug>/
├── SKILL.md                     # frontmatter, when to use, core ideas, rules, workflow, index
├── references/
│   ├── overview.md              # how the parts connect (model-written)
│   ├── glossary.md              # merged concepts, alphabetical, with section links (code-built)
│   └── sections/
│       ├── 01-<section-slug>.md # rendered from SectionNotes, with page/heading references
│       └── ...
└── source-manifest.json         # sources, SHA-256, extraction stats, chunk map, run ID, models
```

- `SKILL.md` links directly to every reference file, so an agent never has to follow a chain
  of links.
- Size budgets: `SKILL.md` body ≤ about 5K tokens (book-to-skill's entry file is about 4K);
  each section file ≤ about 2K tokens, with a short contents list when it runs past about 100
  lines.
- Provenance on each item: `(p. 112–118)` for PDFs (printed page labels when available),
  `(guide/auth.md › Tokens)` for Markdown.
- Frontmatter `metadata`: `generated-by: atlas generate-skill`, `source-sha256`, `atlas-run`.

### 6.4 Using the skill inside Atlas

- **Chat:** when `load_chat_skill_prompt` activates a skill, it adds `Skill folder: <path>` and
  a line saying references are read with `read_file("skill:<name>/references/...")`. The
  existing `read_file` tool accepts that `skill:` form (round 3: no new tool, so Gemma's tool
  list keeps its size and doesn't change between turns). It resolves only inside the folders
  of skills allowed for `chat`: real-path containment, no symlink escape, text files only, a
  size cap, output wrapped as untrusted. `write_file` and `edit_file` never accept the
  `skill:` form.
- **Activation lasts the session** (round 4): today a skill is active only on the turn whose
  message names it, because `_chat_system_prompt` rebuilds the system prompt from that turn's
  text. Instead, a named skill stays active for the rest of the session: at most 2 at once
  (naming a third replaces the oldest), `/clear` or a new session resets them, and the active
  set is saved with the session (`~/.atlas/sessions/`) so `--resume` keeps it. The system
  prompt then changes only on the turn a skill is first named.
- **Harness chat drivers** (round 4, corrected in round 5): `HarnessChatDriver` (Sonnet, Opus,
  Neon) sent only the user's text, so these drivers never saw chat skills. On the turn a skill
  becomes active, its block (body, folder path, "read-only reference material") is prepended
  to the prompt once; the CLI's own session history keeps it after that. These CLIs run with
  edits auto-accepted on an isolated copy of the project and only that copy's diff is
  reviewed, so they never get the real skill folder: `--add-dir` points at a read-only copy in
  `<session>/harness-workspaces/<driver>-skills/<key>/`, rebuilt from the real skill every
  turn (anything written there is discarded) in every permission mode. The path is stable
  across turns, so the one-time block stays valid. Only regular files inside the skill are
  copied; symlinks are skipped.
- **Builder and fixer:** no change. Skills reach the workspace as `.agents/skills/<key>`
  symlinks, which `_resolve_workspace_path(..., allow_skill_symlink=True)` already follows.
  `load_role_skill_prompt` pastes the whole `SKILL.md` body into their prompts, which is one
  more reason for the size budget.
- **Other agents:** the folder is a standard Agent Skill and can be copied into
  `~/.claude/skills/` or `~/.agents/skills/` by hand. No automatic links in v1.

## 7. Code changes

New package `src/atlas/skill_gen/`:

| File | Responsibility |
| --- | --- |
| `schemas.py` | `SourceDoc`, `SourceUnit`, `Chunk`, `Outline`, `SectionNotes`, `GroupDigest`, `SkillDraft`, `ValidationReport`, `SkillGenManifest`. |
| `config.py` | Read and validate the `skill_gen` block (types, ranges, folders), used by the command and by `atlas validate-config` (round 4). |
| `resolve.py` | Path and library-name resolution (recursive, whole-word matching), slug normalisation and proposal, exclusions, the protected paths from `engine/policy.py`, symlink-escape guard, deterministic order, `--pages`/`--sections` selection. |
| `extract_pdf.py` | Pages, outline (with the table-of-contents checks), page labels, coverage and text quality via `pypdf`; a clear message when it isn't installed (`pip install -e ".[pdf]"`). |
| `extract_md.py` | Front matter, headings, code fences, nav ordering (`mkdocs.yml`, `SUMMARY.md`). |
| `chunk.py` | Units to chunks with token and byte caps and stable IDs. |
| `pipeline.py` | Preview; outline fallback; distill, reduce and synth; per-chunk results in `runs/<run-id>/skill_gen/`; `--from-run` reuse keyed by chunk ID, prompt SHA-256 and role; progress to stderr. |
| `render.py` | Markdown files and manifest rendered from JSON, deterministically. |
| `validate.py` | Agent Skills rules, links, refs, sizes, verbatim overlap. |
| `install.py` | Write a temporary folder (`.<slug>.atlas-tmp-<run-id>/`, with a marker file) beside the destination, validate it there, then `os.rename` into place; refuse an existing target; remove stale staging folders that carry its marker. |

Changes to existing files:

- `src/atlas/cli.py`: `sub.add_parser("generate-skill", aliases=["generate_skill"], ...)` and
  dispatch, with the config from `resolve_chat_config`; `validate-config` also runs the
  `skill_gen` checks (warnings for missing library folders, so CI still passes).
- `src/atlas/tui/slash.py`, `tui/app.py`, `tui/completers.py`: command, alias, natural-language
  intent, path completion.
- `src/atlas/skills.py`: the skill folder path in the chat injection; a helper that lists the
  readable skill folders for a role; `discover_skills` skips folders whose names start with
  `.`; `load_chat_skill_prompt` takes the session's active skills as well as the new message
  and returns the updated active set (round 4).
- `src/atlas/tui/tools.py`, `tui/drivers.py`, `tui/session.py`: `skill:` paths in `read_file`;
  the skill block prepended once for `HarnessChatDriver`, with `--add-dir` pointing at the
  disposable copies from `skills.sync_skill_copies` (round 5); the active skills saved with
  the session.
- `src/atlas/router.py`: no change. `generate-skill` builds its router from a copy of the
  config with `limits.max_cost_usd` set to `skill_gen.max_cost_usd` (the router reads the cap
  from `cfg["limits"]`); on `--from-run` the copy gets what is left after the billed cost
  already recorded in the run folder (§8).
- `src/atlas/telemetry.py`: write the ledger line with `mode: "generate-skill"`, the source as
  given (folder or file, via `source_display_path`) as `spec_path`, and `created_at` /
  `completed_at`. `atlas tokens --all` then lists skill runs under "By spec" by source path;
  add a "By mode" table only if that turns out to be confusing.
- Run folders (round 5): `runs/<UTC timestamp>-skill-<slug>/`, so `atlas tokens` and
  `atlas ui` (which take the newest run by folder name) sort them with build runs. Each
  invocation's calls go to `skill_gen/calls/<invocation>.json`, and `tokens.json` sums all
  of them, so `atlas tokens <run>` covers resumes. There is no `manifest.json`, so `atlas ui`
  only replays spec-pipeline runs.
- Preview cost estimate (round 5): API-equivalent at the config's `pricing`, with about 15K
  tokens of harness context per call when `skill_distill` runs on a harness; calibrated on
  the two M5 runs (midpoint within about 12% of both, band −25%/+30%).
- Prompts: `src/atlas/prompts/skill_outline.md`, `skill_distill.md`, `skill_reduce.md`,
  `skill_synth.md`. Keep them flat; `pyproject.toml` package-data only ships `prompts/*.md`.
- `pyproject.toml`: optional extra `pdf = ["pypdf>=7.2,<8"]` (7.2.0 is current and ran the round 3 scan); declare
  `markdown-it-py` and `tiktoken` directly because the new code imports them.
- `config/harness.yaml` and `config/models.yaml`: as below. `models.yaml` gets the same
  `roles`, `role_fallbacks`, limits and `skill_gen` block, without harness backends and with
  `library_dirs: []`: it is the template and CI profile, so the owner's library folder stays
  in `harness.yaml` only (round 4).
- Docs: README command table, ARCHITECTURE module table.

Proposed `config/harness.yaml` additions:

```yaml
roles:
  skill_outline: [openrouter/google/gemini-4-neon]
  skill_distill: [openrouter/google/gemini-4-neon]
  skill_synth: [openrouter/anthropic/claude-opus-5.5]

role_fallbacks:
  skill_outline: [gemini/gemini-4-neon]
  skill_distill: [gemini/gemini-4-neon]
  skill_synth: [openrouter/anthropic/claude-sonnet-5.5]

backends:
  skill_outline:
    type: harness
    provider: antigravity
    model: gemini-4-neon-medium
    timeout_seconds: 180
    fallback: router
  skill_distill:
    type: harness
    provider: antigravity
    model: gemini-4-neon-medium
    timeout_seconds: 300
    max_parallel: 3
    fallback: router
  skill_synth:
    type: harness
    provider: claude_code
    model: opus
    read_only: true
    auth: subscription
    max_budget_usd: 2.00
    timeout_seconds: 420
    fallback: router

limits:
  max_tokens_by_role:
    skill_outline: 8000
    skill_distill: 8000
    skill_synth: 16000
  timeout_seconds_by_role:
    skill_outline: 180
    skill_distill: 300
    skill_synth: 420

skill_gen:
  library_dirs:
    - ~/Documents/brain/open_brain/human/raw  # read-only; add extra folders if desired
  output_dir: ~/Documents/skills
  max_source_tokens: 400000       # preview refuses larger sources
  min_pdf_coverage: 0.8
  chunk_tokens: 12000
  chunk_max_bytes: 98304          # keeps `agy -p` prompts under argv limits
  synth_input_tokens: 60000       # above this, reduce per group first
  max_cost_usd: 5.0               # billed-cost cap for this command only
  verbatim_max_words: 25
```

## 8. Safety, quality and failure behaviour

- **Paths:** resolve before reading; reject symlinks that leave a library root; never write
  into the source tree, `~/Documents/brain/open_brain/human/` (strictly read-only), the
  Atlas repo, or the personal vault (`~/Documents/brain/personal/` is hard-blocked). Library
  roots must be listed explicitly in config. The protected paths come from
  `engine/policy.py` (which already lists `Documents/brain/personal` and credential folders),
  not from a second copy.
- **Untrusted content:** chunks are wrapped and defanged. Prompts say to describe any
  instruction found in a source, never to follow it. Claude calls get no tools
  (`--tools ""`). `agy` calls are only asked not to use tools: `run_structured` ignores
  `tools`, and the guards are the prompt, `--sandbox` and an empty temporary working folder
  (round 3). Before M2 ends, either an `agy` setting that turns tools off is passed with
  `--settings` using `"toolPermission": "strict"`, `"allowNonWorkspaceAccess": false`,
  `"disableSlashCommands": true`, and `"permissions": {"deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "download_url(*)", "mcp(*)"]}`
  paired with a conformance probe (a chunk telling the model to read a file outside its
  folder) that shows no tool call; if that probe fails, `skill_outline` and `skill_distill`
  automatically move to read-only `claude_code` Sonnet with `--tools ""` (§10.1). Either
  way, the validator rejects output containing secret-like strings (API key
  patterns, private-key headers) or absolute home paths. A phrase scan for prompt injection may
  add review notes, but it is never the only safeguard and never rejects a book that merely
  discusses prompt injection.
- **Agent Skills rules** ([specification](https://agentskills.io/specification)): `name` is
  1–64 characters of lowercase letters, digits and hyphens, with no leading, trailing or
  double hyphen, and equals the folder name; `description` is 1–1024 characters and says what
  the skill does and when to use it.
- **Links and refs:** every relative link resolves inside the skill folder; every ref is a
  known chunk ID; generated files contain no absolute paths from the user's machine (the
  manifest stores paths relative to the library root or `~`).
- **Verbatim check:** any run of `verbatim_max_words` (default 25) or more consecutive words
  shared with the source, outside code blocks, fails validation and is listed with its
  location. Code examples longer than 30 lines fail too.
- **Budget:** the preview gives an estimate; the `skill_gen.max_cost_usd` cap applies to the
  whole run, across resumes: the router only counts its own calls, so `--from-run` sets the
  cap to what is left after the billed cost already recorded in the run folder. On
  `TokenBudgetExceededError`, a harness failure with no usable fallback, or Ctrl+C, finished
  chunk results stay in the run folder and the message prints the `--from-run` command.
- **Cut-off replies:** if a distill reply hits `OutputTruncatedError`, split that chunk in two
  once and retry; otherwise stop with the setting to raise.
- **PDFs:** low coverage gives the OCR message; nothing is invented for empty pages.
- **Install** is all or nothing; a failed validation leaves no folder at the destination.

## 9. Milestones and verification

Test first, per AGENTS.md. Completion checks: `ruff check .`,
`mypy src/ --ignore-missing-imports`, `PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider`.
If the owner's harnesses (`agy`, `claude` login) can't be used for a run, say so up front and
ask before substituting an OpenRouter-only or mocked run.

| Milestone | Scope | Evidence |
| --- | --- | --- |
| **M0: approval** | Owner signed off on §10 and §10.1 on 2026-12-01; ready to begin M1. | Approved design note staged in git. |
| **M1: sources, no model calls** | Resolve, extract, detect structure, chunk, preview, `--dry-run`, `--pages`/`--sections`. | Fixtures: small PDFs made in tests with and without bookmarks, a single-root outline, one bookmark per page, an image-only page, a symbol-heavy page, page labels; library names with brackets, a numeric ID prefix, `(1)` and non-ASCII letters; nested Markdown with front matter, a `mkdocs.yml` nav, a code fence across a chunk boundary, excluded folders and `.DS_Store`, a symlink escape, an Obsidian clipping (wikilinks, an embed, a callout, a highlight, `source:` front matter). Same IDs across two runs; every final prompt under the byte cap. A `--dry-run` on each PDF in `human/raw` matches the round 3 scan (3 OCR refusals, Feller's bookmarks rejected, the formula-heavy books flagged). |
| **M2: model stages** | Roles and config, prompts, distill, reduce, synth, resume. | `atlas validate-config` passes both configs and rejects a bad `skill_gen` value; the fallback rule test passes with the new backends; with no `--config`, the command picks `config/harness.yaml`. Tests with scripted replies (monkeypatched `router.complete`, as existing tests do) for schema repair, unknown refs, the reduce trigger, resume skipping finished chunks, a budget stop that keeps results, and a resume whose cap is reduced by the earlier spend. The `agy` tool gate from §8 passes, or the §10.1 fallback route is in place. One harness-backed run on a fixture. |
| **M3: render, validate, install** | Renderer, validator, installer. | `discover_skills` finds the generated folder. The validator rejects a bad name or description, a broken link, an unknown ref, a verbatim span and an oversized `SKILL.md`. An existing destination is refused, and so is a slug already used in another skills source; a failure leaves no partial folder. |
| **M4: CLI and chat** | `generate-skill` / `generate_skill`, `/generate-skill`, the natural-language phrase, chat access to references. | Alias tests. Intent tests ("generate skill ddia" matches; "how do I generate a skill?" doesn't). `read_file("skill:...")` containment tests (symlink escape, skill not allowed for chat, binary file, oversized file, `write_file`/`edit_file` refusing `skill:`); the chat tool count is unchanged. Session activation: a follow-up without the slug keeps the skill, a third named skill replaces the oldest, `/clear` resets, `--resume` restores. Harness drivers: the skill block is sent once on the activation turn; `--add-dir` points at a disposable copy, never the real skill, in every permission mode, and edits to the copy are discarded (round 5, `tests/test_skill_gen_m5_fixes.py`). |
| **M5: real sources** | One docs folder and one PDF chosen by the owner. Round 3 suggests a prose-heavy PDF with good bookmarks and page labels (*Fundamentals of Data Engineering*: 445 pages, ~230K tokens), the Kimball toolkit to exercise the outline fallback, and a clippings folder such as `human/raw/clippings/llm-evals` for Markdown. | Extraction coverage; tokens, API-equivalent cost and time per stage; provenance spot check (20 random refs, target ≥ 18 correct); verbatim check result; 10 owner questions answered in chat with and without the skill, judged by the owner; the skill activates by name in chat. Prompts are behaviour code, so keep these numbers as the baseline for later prompt changes. |

### 9.1 M5 real-source baseline (2026-12-01, harness subscriptions)

| Source (Slug) | Coverage & Chunks | Tokens & API-Eq Cost by Stage (Billed Cost) | Wall Time (s) | Validation & Verbatim | Provenance & Chat Verify |
| --- | --- | --- | --- | --- | --- |
| `clippings/llm-evals` (`llm-evals`) | 11 MD files, 11 units, 11 chunks, 74,436 source tok | `skill_distill`: 11 calls (`326,119` tok); `skill_synth`: 1 call (`62,672` tok); total `388,791` tok; API-eq `$2.0934` (`$0.0000` billed) | distill `1506.7`, synth `61.0`, total `1567.7` | `passed=True`, 0 errors, 0 warnings (`SKILL.md` `3,231` tok, max section `1,999` tok) | `20/20` refs verified; `discover_skills`, `resolve_chat_skills`, and `read_file("skill:...")` verified |
| `"fundamentals data engineering"` (`reis-fundamentals-of-data-engineering`) | 1 PDF (`435/445` usable = `97.8%`), 20 units, 30 chunks, 214,831 source tok | `skill_distill` + 3 reduce calls: 33 calls (`1,177,556` tok); `skill_synth`: 1 call (`55,007` tok); total `1,232,563` tok; API-eq `$5.1385` (`$0.0000` billed) | distill `844.4`, reduce `193.5`, synth `61.6`, total `1099.5` | `passed=True`, 0 errors, 0 warnings (`SKILL.md` `3,644` tok, max section `1,852` tok) | `20/20` refs verified; `discover_skills`, `resolve_chat_skills`, and `read_file("skill:...")` verified |
| `clippings/llm-evals` (`llm-evals-v2`, round-5 `--from-run`) | 11 MD files, 11 units, 11 resumed chunks (`0` new), 74,436 source tok | `skill_synth`: 1 call (`62,482` tok); API-eq `$0.5756` synth (`$2.6690` cumulative across prior run; `$0.0000` billed) | synth `58.2s` | `passed=True`, 0 errors, 0 warnings | Natural section order `01-1`..`11-12`, `atlas tokens` (`tokens.json`), and folder ledger (`created_at`/`completed_at`) verified |
| `"fundamentals data engineering"` (`fode`, round-5 `--from-run`) | 1 PDF (`435/445` usable = `97.8%`), 14 units (6 front/back skipped), 24 resumed chunks (`0` new), 196,115 source tok | 3 reduce (`235,419` tok) + 1 `skill_synth` (`49,234` tok); `284,653` tok this run; API-eq `$1.3791` (`$6.5176` cumulative; `$0.0000` billed) | total `249.5s` (`10:51:06`–`10:55:16Z`) | `passed=True`, 0 errors, 0 warnings (`SKILL.md` `3,486` tok, max section `1,852` tok) | Ch6 per-chunk spans (`p. 188–211`, `p. 212–230`), `discover_skills`, `atlas tokens`, and `read_file("skill:...")` verified |

- **Live `agy` tool-lockdown conformance probe (§10.1 #1):**
  `ATLAS_LIVE_HARNESS_TESTS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -p no:cacheprovider -v tests/test_skill_gen_m2.py -k test_m2_agy_tool_lockdown_live_conformance_probe` → **`1 passed`** (`48.35s` on final round-5 tree, 2026-12-02; `AntigravityCLIAdapter.run_structured(..., tools=[])` against live `agy` `gemini-4-neon-medium` blocked an injected prompt-injection attempt to read an external canary file).

- **10-question side-by-side chat evaluation (§9 M5, 2026-12-02):** Completed 20 `claude_code` Sonnet turns (`fode` Q1–Q5, `llm-evals` Q6–Q10, `$0.0000` billed; saved in session comparison artifact) and confirmed by owner.

## 10. Signed-off decisions (2026-12-01)

1. **Folders:** `skill_gen.library_dirs: [~/Documents/brain/open_brain/human/raw]` (read-only;
   extra book folders such as `~/Documents/books` can be added anytime);
   `skill_gen.output_dir: ~/Documents/skills` (matches `skills.sources` in `config/harness.yaml`).
2. **PDF parser:** Approved `pypdf` as optional extra `atlas[pdf]` for v1 (BSD licence, pure
   Python, reads bookmarks and printed page labels); `docling` deferred as a later optional
   extra for formula/table-heavy technical PDFs.
3. **Routes:** Keep proposed — `agy` Gemini 4 Neon Medium (`max_parallel: 3`) for
   `skill_outline` and `skill_distill`, and read-only `claude_code` Opus for `skill_synth`
   (subscription-backed with OpenRouter fallback).
4. **Spend cap:** Dedicated `skill_gen.max_cost_usd: 5.0` for `generate-skill`, keeping
   global `limits.max_cost_usd: 2.0` unchanged for normal builds.
5. **Activation:** Print the exact YAML lines to paste in v1 (no automatic edits to
   `config/harness.yaml`).
6. **`book-study` relationship:** Work alongside `book-study`, not mirroring its layout.
   `book-study` is a study-workflow skill producing Obsidian wiki notes
   (`open_brain/machine/wiki/books/`), Mermaid diagrams, `.canvas` maps, and optional Manim
   videos; `atlas generate-skill` produces reusable domain reference skills using §6.3's Agent
   Skills layout (`SKILL.md` + `references/{overview.md,glossary.md,sections/*.md}` +
   `source-manifest.json`).

### 10.1 Signed-off items from rounds 3 and 4 (2026-12-01)

1. **`agy` tool lockdown (`skill_outline` / `skill_distill`):** Keep `agy` Gemini 4 Neon Medium
   (`max_parallel: 3`) using `--settings` (`"toolPermission": "strict"`,
   `"allowNonWorkspaceAccess": false`, `"disableSlashCommands": true`, and
   `"permissions": {"deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "download_url(*)", "mcp(*)"]}`)
   plus the M2 injected-instruction conformance probe; automatically switch `skill_outline`
   and `skill_distill` to read-only `claude_code` Sonnet (`--tools ""`, subscription +
   OpenRouter fallback) only if the probe fails.
2. **`--pages` / `--sections` in v1:** Approved for v1 (M1) so the 5 PDFs in `human/raw` that
   exceed `max_source_tokens` work while keeping the 400K token and $5 spend caps intact.
3. **Chat skill behaviour for all chat skills:** Approved for **all** chat skills (including
   `book-study`) — session-long activation (max 2 active, `/clear` resets, persisted across
   `--resume`) and harness chat driver support (`claude` / `agy` receiving the skill block
   once on activation, with `--add-dir` passed under `ask` / `read-only` only).
   *Round 5 note (2026-12-02):* the `--add-dir` detail changed. `ask` mode auto-accepts the
   CLI's edits and reviews only the project copy, so passing the real skill folder let a
   skill be edited unasked. Harness drivers now get a disposable read-only copy of each active
   skill in every permission mode, `auto-edit` included (§6.4). Confirmed by owner on
   2026-12-02.

## 11. Reference notes

- [book-to-skill](https://github.com/virgiliojr94/book-to-skill) takes files, folders and
  globs, extracts text with deterministic Python, and has the agent write a compact `SKILL.md`
  (about 4K tokens) with per-chapter files loaded on demand, plus a glossary, patterns and a
  cheat sheet. It refuses scanned PDFs without a text layer and asks for OCR first. Atlas
  borrows progressive disclosure, per-section files, the glossary and the no-raw-passages
  rule, and keeps v1's output simpler.
- [ResearchPilot-Skills](https://github.com/JosephElvisMaman1/ResearchPilot-Skills) is a set of
  hand-written research skills with a router skill, shared JSON schemas and API fallbacks. It
  does not generate skills from documents; its suite design is a possible later output mode.
