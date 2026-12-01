# Atlas Document-to-Skill Generator Plan

> **Status:** Proposed — §10 decisions recorded on 2026-12-01; awaiting final review before M1.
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

## 4. V1 scope and decisions

### Included

- Local PDFs with a text layer; Markdown files or folders, searched recursively (`.md`,
  `.markdown`); plain `.txt` through the Markdown path.
- Source lookup: an explicit path, or an exact short name in `skill_gen.library_dirs` (file
  stem or folder name, compared after slug normalisation: lower case, `_` and spaces become
  `-`). Several matches: a picker in a terminal; otherwise list them and ask for a path. No
  fuzzy matching.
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
- Never write inside the Atlas repo or the source tree. Refuse an existing `<slug>/`.
- Don't edit config. Print the exact lines to add, for example:

```yaml
skills:
  allowlist: [..., ddia]
  by_role:
    chat: [book-study, ddia]    # then mention "ddia" in a chat message to activate it
```

Chat activates a skill when its name appears in the message (`_skill_mentioned_in_text`), so
the preview proposes a short slug and `--name` overrides it.

## 5. User interface

### CLI

```text
atlas generate-skill <path-or-name> [--name SLUG] [--out DIR] [--config FILE]
                     [--dry-run] [--yes] [--from-run RUN_DIR]
```

`generate_skill` is an argparse alias, the same way `run` is an alias of `build`. `--yes`
skips only the confirmation; it never allows an overwrite or a config edit.

### Chat

- `src/atlas/tui/slash.py`: add `generate-skill` to `KNOWN_COMMANDS` and
  `COMMAND_ALIASES["generate_skill"] = "generate-skill"`.
- Natural language: a `classify_skill_intent()` next to `classify_build_intent()`, matching
  only `^(please\s+)?generate\s+(a\s+)?skill\s+(from\s+)?<ref>$`. Everything else stays chat.
  Always preview and confirm.
- Runs in the foreground with progress lines and can be cancelled, like `/build`.

### Preview (before any model call)

- Resolved files and their count.
- PDF: pages with usable text out of total, and whether bookmarks were found. Markdown: files,
  headings, and the nav file used, if any.
- Units and chunks, and the estimated source tokens (tiktoken, approximate).
- The route for each stage (harness, then fallback), an API-equivalent cost range, and the
  billed-cost cap that applies.
- Slug and destination, plus warnings (low coverage, very large source, existing destination).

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
- **Markdown (`markdown-it-py`):** strip YAML front matter (keep `title`). Order files by
  `mkdocs.yml` `nav` or `SUMMARY.md` when present, otherwise by path. Skip hidden, VCS,
  `node_modules`, virtualenv and build folders. A unit is one file, split at H2 headings when
  it is large; very small files in the same folder are merged.
- **Chunks:** at most `chunk_tokens` (tiktoken estimate) and `chunk_max_bytes`. Never split
  inside a fenced code block or a table; split at headings first, then paragraphs. A chunk's
  ID is a short SHA-256 of source path, range and text, so the same input gives the same IDs
  (resume and provenance depend on this).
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

- **Chat:** when `load_chat_skill_prompt` activates a skill, it adds `Skill folder: <path>`. A
  new read-only chat tool, `read_skill_file(skill, path)`, reads text files only inside the
  resolved folders of skills allowed for `chat`: real-path containment, no symlink escape,
  a size cap, output wrapped as untrusted. To keep Gemma safely within `check_local_tool_budget`'s
  14-tool cap, `read_skill_file` is appended to `chat_tool_schemas` only on turns where an
  allowlisted chat skill is active (or configured). For the `claude` and `agy` chat drivers,
  pass the active skill folder with `--add-dir` where the CLI supports it (`antigravity.py`
  already probes for `--add-dir`).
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
| `resolve.py` | Path and library-name resolution, slug normalisation, exclusions, symlink-escape guard, deterministic order. |
| `extract_pdf.py` | Pages, outline, page labels and coverage via `pypdf`; a clear message when it isn't installed (`pip install -e ".[pdf]"`). |
| `extract_md.py` | Front matter, headings, code fences, nav ordering (`mkdocs.yml`, `SUMMARY.md`). |
| `chunk.py` | Units to chunks with token and byte caps and stable IDs. |
| `pipeline.py` | Preview; outline fallback; distill, reduce and synth; per-chunk results in `runs/<run-id>/skill_gen/`; `--from-run` reuse keyed by chunk ID, prompt SHA-256 and role; progress to stderr. |
| `render.py` | Markdown files and manifest rendered from JSON, deterministically. |
| `validate.py` | Agent Skills rules, links, refs, sizes, verbatim overlap. |
| `install.py` | Write a temporary folder beside the destination, validate it there, then `os.rename` into place; refuse an existing target. |

Changes to existing files:

- `src/atlas/cli.py`: `sub.add_parser("generate-skill", aliases=["generate_skill"], ...)` and
  dispatch.
- `src/atlas/tui/slash.py`, `tui/app.py`, `tui/completers.py`: command, alias, natural-language
  intent, path completion.
- `src/atlas/skills.py`: the skill folder path in the chat injection; a helper that lists the
  readable skill folders for a role.
- `src/atlas/tui/tools.py`, `tui/drivers.py`: the `read_skill_file` tool; `--add-dir` for
  harness chat drivers.
- `src/atlas/router.py`: accept a per-run override of `limits.max_cost_usd` (used when
  `skill_gen.max_cost_usd` is set); no global change.
- `src/atlas/telemetry.py`: write the ledger line with `mode: "generate-skill"` and the source
  path as `spec_path`. `atlas tokens --all` then lists skill runs under "By spec" by source
  path; add a "By mode" table only if that turns out to be confusing.
- Prompts: `src/atlas/prompts/skill_outline.md`, `skill_distill.md`, `skill_reduce.md`,
  `skill_synth.md`. Keep them flat; `pyproject.toml` package-data only ships `prompts/*.md`.
- `pyproject.toml`: optional extra `pdf = ["pypdf"]` (pin the current release at M1); declare
  `markdown-it-py` and `tiktoken` directly because the new code imports them.
- `config/harness.yaml` and `config/models.yaml`: as below. `models.yaml` gets the same
  `roles`, `role_fallbacks`, limits and `skill_gen` block, without harness backends.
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
  roots must be listed explicitly in config.
- **Untrusted content:** chunks are wrapped and defanged. Prompts say to describe any
  instruction found in a source, never to follow it. Model calls get no tools (`--tools ""`
  for Claude; `agy` single-turn with `--json-schema`). A phrase scan for prompt injection may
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
- **Budget:** the preview gives an estimate; the router cap applies. On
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
| **M0: approval** | Owner §10 decisions recorded; awaiting final review of this design note. | Final owner sign-off before M1. |
| **M1: sources, no model calls** | Resolve, extract, detect structure, chunk, preview, `--dry-run`. | Fixtures: small PDFs made in tests with and without bookmarks, an image-only page, page labels; nested Markdown with front matter, a `mkdocs.yml` nav, a code fence across a chunk boundary, excluded folders, a symlink escape. Same IDs across two runs; every chunk under the byte cap. |
| **M2: model stages** | Roles and config, prompts, distill, reduce, synth, resume. | `atlas validate-config` passes both configs; the fallback rule test passes with the new backends. Tests with scripted replies (monkeypatched `router.complete`, as existing tests do) for schema repair, unknown refs, the reduce trigger, resume skipping finished chunks, and a budget stop that keeps results. One harness-backed run on a fixture. |
| **M3: render, validate, install** | Renderer, validator, installer. | `discover_skills` finds the generated folder. The validator rejects a bad name or description, a broken link, an unknown ref, a verbatim span and an oversized `SKILL.md`. An existing destination is refused; a failure leaves no partial folder. |
| **M4: CLI and chat** | `generate-skill` / `generate_skill`, `/generate-skill`, the natural-language phrase, chat access to references. | Alias tests. Intent tests ("generate skill ddia" matches; "how do I generate a skill?" doesn't). `read_skill_file` containment tests (symlink escape, skill not allowed for chat, binary file, oversized file). `--add-dir` tests for the harness drivers. |
| **M5: real sources** | One docs folder and one PDF chosen by the owner. | Extraction coverage; tokens, API-equivalent cost and time per stage; provenance spot check (20 random refs, target ≥ 18 correct); verbatim check result; 10 owner questions answered in chat with and without the skill, judged by the owner; the skill activates by name in chat. Prompts are behaviour code, so keep these numbers as the baseline for later prompt changes. |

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
