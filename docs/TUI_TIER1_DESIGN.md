# Atlas TUI Tier 1 Upgrade Design

> **Update (2026-12-03).** The bottom toolbar's first line is now a border under the input line, and the toolbar sits directly under the input (`CompactPromptSession` stops prompt_toolkit reserving completion-menu rows and stretching the input to the bottom of the terminal). The mode (`plan`, `ml`) shows only in the toolbar, except in plain terminals, where the prompt carries it: `(plan, ml) > `.

> **Status:** Implemented (2026-12-01) — Milestones M1–M6 complete; review fixes applied (§9).
> **Builds on:** [ATLAS_TUI_PRESENTATION_DESIGN.md](ATLAS_TUI_PRESENTATION_DESIGN.md) (implemented baseline) and UX patterns from `xai-org/grok-build` (`--minimal` / pager) and `agy`.
> **Scope:** Scrollback-native TUI upgrades on the existing Rich + `prompt_toolkit` stack (zero new runtime dependencies).

---

## 1. Why

[ATLAS_TUI_PRESENTATION_DESIGN.md](ATLAS_TUI_PRESENTATION_DESIGN.md) established a clean baseline for `atlas chat`: the 5-row side-by-side LUNGISI half-block crest, Lungisi green/gold Markdown theme, `!cmd` direct shell escape with tree output, `?` shortcuts, numbered `TurnActivity` rows, pipe-safe table wrapping, `NO_COLOR`/narrow-width fallbacks, and the styled `YOU` / `❯` prompt.

Comparing Atlas today against `agy` and `xai-org/grok-build` reveals concrete daily-driver usability gaps:

1. **No framed composer or live status bar:** The prompt (`❯`) has no live mode/context/git-branch toolbar and no `Shift+Tab` mode cycling.
2. **Raw text prompts for selections and approvals:** `_approval_cb` prompts with `[y]es / [n]o / [a]uto-edit`, while `/resume`, `/model`, `/rewind`, and `/theme` require typing raw IDs or prefixes rather than navigating an arrow-key selector.
3. **Flat `ACTIVITY` table instead of tool blocks:** All tool calls print as uniform timestamped rows rather than compact, structured blocks (`Read`, `Edit`, `Search`, `Bash`) with short tree previews (`┗`) and indexed expansion.
4. **Buffered-only assistant replies:** Model text stays hidden behind a spinner until the whole turn completes, instead of streaming Markdown progressively as top-level blocks close.
5. **Missing daily-driver terminal ergonomics:** No single-slot prompt draft stash (`Ctrl+S`), no `Esc Esc` quick clear/rewind gesture, no `$EDITOR` prompt editing (`Ctrl+G`), no `/copy` + `/export` clipboard/file commands, no selectable `/theme` (`dark` / `light` / `terminal` / `auto`), no terminal diagnostics in `atlas doctor`, no `Ctrl+B` backgrounding for long `!cmd` runs, and no user-only status line hook.

---

## 2. Goals

- Close the UX gap with `agy` and `grok-build --minimal` on the existing Python `Rich` + `prompt_toolkit` stack with **zero new runtime dependencies**.
- Preserve **native terminal scrollback**, native mouse selection/copy-paste, `NO_COLOR`, `TERM=dumb`, narrow terminals (`< 72` columns), and non-TTY/pipe behavior.
- Preserve every Atlas safety and reliability invariant:
  - `PolicyRail` + macOS Seatbelt sandbox enforcement on shell execution (including backgrounded `!cmd` jobs).
  - `SecretRegistry` masking across streamed Markdown blocks, final replies, structured tool blocks, `/copy`, `/export`, and `/jobs` output.
  - Zero additions to Gemma's 14-tool schema cap (all features are TUI/host-side).
  - Strict user-only trust boundary for any executable status-line hook (never loaded from repo-local `config/*.yaml`).

---

## 3. Non-Goals (Deferred to Tier 2 or Skipped)

- **No alternate-screen / full-screen framework (`Textual`) in Tier 1:** Mouse click-to-fold on historical blocks, `/dashboard` multi-session live roster, split-pane `/plan` inline line-commenting, and mid-turn prompt queueing belong to an optional future `atlas chat --fullscreen` Tier 2 design.
- **No `grok-build` heavy subsystems:** No custom cell-buffer engine, Mermaid-to-ASCII renderer, voice capture, `/imagine-video`, enterprise OTLP fleet telemetry, or Rhai workflow scripting.
- **No pipeline/harness policy changes:** `config/harness.yaml` fallback guarantees and build pipeline contracts remain untouched.

---

## 4. Approaches Considered & Decision

- **Option A — Incremental scrollback-native upgrade on `Rich` + `prompt_toolkit` (Chosen):**
  Build reusable `prompt_toolkit` inline selectors (`Application`/prompt bindings), framed composer + toolbar, structured Rich tool blocks, stateful block-streaming Markdown via `Rich.Live`, and stdlib clipboard/theme/background helpers. Keeps pure-Python footprint, zero dependency churn, and native terminal scrollback.
- **Option B — Migrate `atlas chat` to `Textual` full-screen TUI (Deferred to Tier 2):**
  Adds a heavy UI dependency and takes over the alternate screen buffer, breaking native terminal scrollback and mouse text selection unless re-implemented.
- **Option C — Shell out to external pickers like `fzf` (Rejected):**
  Introduces fragile host binary requirements and inconsistent styling when `prompt_toolkit` is already a core dependency.

**Decision:** Execute Option A across six small, testable milestones. Keep `docs/ATLAS_TUI_PRESENTATION_DESIGN.md` behavior intact as the baseline and `--plain` fallback.

---

## 5. Detailed Design (6 Pillars)

### Pillar 1 — Framed Composer, Live Toolbar & Keybinding Ergonomics
**Files:** `src/atlas/tui/app.py`, `src/atlas/tui/keys.py`, `src/atlas/tui/renderer.py`, `src/atlas/tui/slash.py`

- **Framed composer & live `bottom_toolbar`:**
  - Draw a subtle horizontal separator above the `❯ ` composer (`prompt_before` / rule) and render a dynamic `bottom_toolbar` showing:
    `mode · driver · ctx% · git branch · [Stashed] · [bg: N] · ? shortcuts`
  - Below 72 columns, compact to `mode · driver · ctx% · ?`; omit completely in `--plain` / non-TTY mode.
- **`Shift+Tab` (`s-tab`) mode cycling:**
  - Cycles permission/plan mode right from the composer, persists `meta.permissions` (and next-turn plan flag if enabled) via `SessionStore`, and forces an immediate toolbar redraw (`app.invalidate()`).
- **`Ctrl+S` / `Alt+S` draft stash & pop:**
  - Single-slot in-memory stash on `ChatSessionApp` (`_stashed_draft: str | None`).
  - With non-empty composer text: saves text, clears buffer, shows `Stashed` badge in toolbar.
  - With empty composer text: pops stash back into buffer (cursor at end).
  - Stashed draft auto-restores after the user sends their next prompt (unless cleared intentionally via `Esc Esc`).
- **`Esc Esc` quick clear / rewind (800 ms window while idle):**
  - First `Esc` starts an 800 ms window; if non-empty draft, second `Esc` clears & stashes it (`Ctrl+S` recovers it).
  - If empty draft and conversation has at least one turn, second `Esc` invokes `/rewind`.
  - **Mid-turn safety guard:** `InterruptWatcher.stop()` records `_last_turn_ended_at`; ignore the idle `Esc Esc` rewind trigger for 1.0 s after turn end so mashing `Esc` to cancel a turn never silently opens `/rewind`.
- **`Ctrl+G` & `/edit-prompt` external editor:**
  - Pauses `InterruptWatcher`, writes current draft to a `0600` temp `.md` file, opens `$VISUAL` → `$EDITOR` → `vi` (parsed cleanly with `shlex.split`), and loads the saved content (stripping single trailing editor newline) back into the composer without auto-sending.
- **`/ml` (`/multiline`) toggle & `Alt+Enter`:**
  - `/ml` (alias `/multiline`) toggles multiline composer mode (`Enter` inserts newline, `Alt+Enter` / `Esc+Enter` submits; when multiline is off, `Alt+Enter` inserts newline).

### Pillar 2 — Interactive Arrow-Key Pickers & Approval Cards
**Files:** new `src/atlas/tui/pickers.py`; wired in `src/atlas/tui/app.py`, `src/atlas/tui/ergonomics.py`

- **Reusable `select_option()` helper in `src/atlas/tui/pickers.py`:**
  - Lightweight `prompt_toolkit` inline list/modal control supporting:
    - `↑`/`↓` and `j`/`k` navigation (clamped/wrapped cleanly)
    - Live fuzzy/substring filter typing (with `Backspace` editing)
    - `1`–`9` direct selection hotkeys (when filter is inactive or numeric shortcut mode)
    - `Enter` to confirm, `Esc` / `Ctrl+C` to cancel (`None`)
  - **Non-TTY / `--plain` / mocked-input fallback:** Automatically falls back to numbered list + `_ask()` input when `!sys.stdin.isatty()` or in `--plain` mode so automated/piped runs remain deterministic.
- **Interactive pickers wired to existing commands:**
  - Bare `/resume`: lists sessions sorted by recency with title, driver, relative time, and live search across both title and transcript snippet text.
  - Bare `/model`: lists available local Gemma model(s), configured harnesses (`sonnet`, `opus`, `neon-medium`, `neon-high`), and OpenRouter presets.
  - Bare `/rewind`: lists user turns newest-first with prompt snippet and touched file summary.
  - Bare `/theme`: lists `lungisi-dark`, `lungisi-light`, `terminal`, `auto` with descriptions.
  - **`Ctrl+P` Command Palette:** Opens `select_option()` over `KNOWN_COMMANDS` + quick actions (switch mode, toggle multiline, stash/pop draft, expand last detail).
- **Interactive approval cards:**
  - Upgrade `_approval_cb` and `_diff_approval_cb` in `app.py` to use `select_option()` (`Allow once`, `Auto-edit (this session)` for edits, `Deny`, plus `[e] Expand full diff`) while keeping `--plain`/non-TTY `[y/n/a]` text compatibility.

### Pillar 3 — Structured Tool Blocks & Indexed `/expand`
**Files:** `src/atlas/tui/renderer.py`, `src/atlas/tui/drivers.py`, `src/atlas/tui/app.py`

- **Compact, readable tool blocks replacing flat `ACTIVITY` spam:**
  - Render tool/model activity as scannable status lines:
    - `● Read src/atlas/tui/app.py (120 lines)`
    - `● Edit src/atlas/tui/renderer.py (+14 -3)`
    - `● Search "render_activity_row" (6 matches)`
    - `● Bash pytest -q (exit 0 · 1.2s)`
    - `● #2 Turn · 2,132 in · 27 out · tool call`
  - Optional 1–3 line muted tree preview (`┗ ...` in Unicode mode, `` `- ... `` in ASCII/plain mode) for file/command results.
  - Retain all existing fields (timestamp, turn number, tool name, token counts, finish reason) so zero diagnostic information is lost (`ATLAS_TUI_PRESENTATION_DESIGN.md` contract).
- **Live active-tool spinner:**
  - Update `_WorkingIndicator` label dynamically (`Working · Read app.py…`, `Working · Bash…`) instead of only `"Working..."`.
- **Indexed `/expand [n]`:**
  - Keep `expandable_details` indexed `(1..N)`:
    - `Ctrl+O`: expands the most recent detail (existing behavior preserved).
    - `/expand <n>`: renders detail `#n` directly.
    - `/expand` (bare): opens `select_option()` picker over recent expandable entries.

### Pillar 4 — Progressive Block-Streaming Markdown
**Files:** new `src/atlas/tui/streaming.py`; wired in `src/atlas/tui/app.py`, `src/atlas/tui/renderer.py`, `src/atlas/router.py`

- **`MarkdownStreamBuffer` state machine (`src/atlas/tui/streaming.py`):**
  - Accepts incremental deltas from `on_text_delta`.
  - Tracks fence state (`` ``` `` / `~~~`, matching backtick/tilde counts per CommonMark) so blocks inside an open code fence are **never** split early.
  - Emits **completed top-level blocks** (heading + blank line, completed paragraph, completed list/blockquote, closed fenced code block, completed Markdown table) permanently into scrollback via `TUIRenderer.render_markdown()`.
  - Displays the **currently incomplete trailing block** inside a transient `Rich.Live` region above the cursor, cleanly clearing the live region on final `flush()` so zero text is duplicated or lost.
- **Safety & fallback guarantees:**
  - Applies `SecretRegistry.mask_text()` to every flushed block and live preview chunk before rendering.
  - On cancellation (`asyncio.CancelledError`) or driver error, stops `Live` and flushes remaining text as `ATLAS (partial, cancelled|incomplete)` with unclosed code fences auto-closed visually without altering persisted transcript content.
  - Controlled via `chat.stream_markdown` in config schema (`src/atlas/router.py`, bool, default configurable; forced `False` on `--plain`, non-TTY, or `TERM=dumb`).

### Pillar 5 — Clipboard (`/copy`), Export (`/export`), Themes (`/theme`) & Terminal Doctor
**Files:** new `src/atlas/tui/clipboard.py`; updates to `src/atlas/tui/branding.py`, `src/atlas/tui/renderer.py`, `src/atlas/tui/ergonomics.py`, `src/atlas/tui/slash.py`, `src/atlas/harnesses/__init__.py`

- **`/copy [n] [path]` (`src/atlas/tui/clipboard.py`):**
  - Extracts the Nth-latest assistant response (default `1`) from the active transcript branch and masks via `SecretRegistry`.
  - Always writes a `0600` backup copy to `.atlas/last-copy.txt` (or `ATLAS_COPY_FILE`).
  - If `[path]` is given, writes directly to that workspace-checked path; otherwise writes to clipboard via:
    1. Native clipboard (`pbcopy` on macOS, `wl-copy` / `xclip -selection clipboard` / `xsel --clipboard` on Linux), and
    2. OSC 52 escape sequence when over SSH/tmux (unless `ATLAS_NO_OSC52=1`).
  - Reports exact route + backup path (e.g. `Copied reply #1 via pbcopy (backup: .atlas/last-copy.txt)`).
- **`/export [path]`:**
  - Formats the active conversation branch as Markdown (user prompts, assistant replies, tool summaries), runs `SecretRegistry.mask_text()`, and writes to `[path]` (default `.atlas/exports/<session-id>.md` with `0600` permissions).
- **`/theme [lungisi-dark|lungisi-light|terminal|auto]`:**
  - Centralizes palette tokens in `TUITheme` inside `src/atlas/tui/branding.py`:
    - `lungisi-dark`: existing Lungisi green (`#4ca32a`) + gold (`#d99b38`) + blue prompt (`#3b82f6`) with `ansi_dark` code theme.
    - `lungisi-light`: darker forest green (`#1e5210`) + deep amber (`#9a6510`) + deep blue (`#1d4ed8`) + `ansi_light` code theme for light terminal backgrounds.
    - `terminal`: pure 16-color ANSI names (`green`, `yellow`, `blue`, `default`) with no RGB overrides or background fills, adapting cleanly to transparent/custom terminal profiles.
    - `auto`: detects macOS `defaults read -g AppleInterfaceStyle` (`Dark` vs light) and `COLORFGBG` fallback at startup/switch and selects `lungisi-dark` or `lungisi-light`.
- **`atlas doctor` terminal diagnostics (`src/atlas/harnesses/__init__.py`):**
  - Add a `terminal` block to `run_doctor()` output (`atlas doctor` / `--json` / `/doctor`):
    - Detected terminal (`TERM_PROGRAM`, `TERM`), color depth (`truecolor` / `256` / `16` / `NO_COLOR`), UTF-8 support, clipboard route (`pbcopy` / `wl-copy` / `xclip` / `OSC52`), resolved editor (`$VISUAL` / `$EDITOR` / `vi`), and actionable hints if inside `tmux` without `RGB` or `allow-passthrough`.

### Pillar 6 — Background Shell Commands (`Ctrl+B`) & User-Only Status Line
**Files:** new `src/atlas/tui/background.py`; updates to `src/atlas/tui/app.py`, `src/atlas/tui/keys.py`, `src/atlas/tui/slash.py`, `src/atlas/router.py`

- **`Ctrl+B` backgrounding for `!cmd` (`src/atlas/tui/background.py`):**
  - `BackgroundTaskManager` tracks detached `asyncio.subprocess.Process` handles launched from `!cmd`.
  - **Enforces exact existing guardrails:** the `PolicyRail` check happens *before* process creation, so pressing `Ctrl+B` simply detaches the already-checked running task rather than creating an unguarded subprocess. Seatbelt is opt-in for `!cmd` (`chat.shell_sandbox: true`): it is the user's own command, and the sandbox breaks `git push`, global installs and other writes outside the workspace.
  - Captures stdout/stderr into a bounded ring buffer (e.g. 512 lines / 64 KB), masked through `SecretRegistry` and stripped of terminal control codes via `_strip_terminal_controls()`.
  - Returns control to the REPL immediately, increments `bg: N` in `bottom_toolbar`, prints a non-intrusive completion notice (`[bg #1 exited 0 · /jobs show 1]`) between prompts, and adds `/jobs [list|show <id>|kill <id>]`.
  - Cleanly terminates (`SIGTERM` → `SIGKILL` after grace timeout) remaining background jobs on REPL exit.
- **Optional user-only status line command:**
  - Read **only** from `~/.atlas/config.yaml` (`chat.status_line_command`) or `ATLAS_STATUS_LINE_CMD` — **explicitly ignored / rejected if placed in repo-local `config/*.yaml` or `.atlas/`** so cloning an untrusted repo cannot trigger arbitrary command execution.
  - Passes a compact JSON snapshot (`session_id`, `workspace`, `driver`, `permissions`, `ctx_pct`, `git_branch`, `bg_jobs`) on stdin with a hard 500 ms timeout; strips ANSI escapes and truncates to terminal width for `bottom_toolbar`.

---

## 6. Small-Task Implementation Plan (6 TDD Milestones)

All milestones follow `AGENTS.md`: write failing tests first, verify failure, implement cleanly, run `ruff`, `mypy`, `validate-config`, and `pytest`.

| Milestone | Scope | Files Touched | Key Tests (TDD First) |
|---|---|---|---|
| **M1** | Framed composer, live toolbar, `Shift+Tab`, `Ctrl+S` stash, `Esc Esc` clear/rewind + 1 s guard, `Ctrl+G`/`/edit-prompt`, `/ml` | `src/atlas/tui/app.py`, `src/atlas/tui/keys.py`, `src/atlas/tui/renderer.py`, `src/atlas/tui/slash.py` | `tests/test_tui_composer.py`: toolbar rendering (<72 cols, plain, stashed, bg count), `Shift+Tab` cycle persistence, `Ctrl+S` stash/pop/auto-restore, `Esc Esc` timing & post-turn 1 s grace window, `/edit-prompt` & `/ml`. |
| **M2** | Reusable `select_option` picker, `Ctrl+P` palette, bare `/resume`/`/model`/`/rewind`/`/theme` pickers, arrow-key approval cards | `src/atlas/tui/pickers.py`, `src/atlas/tui/app.py`, `src/atlas/tui/ergonomics.py` | `tests/test_tui_pickers.py`: filter/up/down/hotkey/esc state machine, non-TTY numeric fallback, `/resume` content search, `Ctrl+P` command palette, approval card `auto-edit` persistence. |
| **M3** | Structured tool blocks (`Read`/`Edit`/`Search`/`Bash` + `┗` preview), live tool spinner label, indexed `/expand [n]` | `src/atlas/tui/renderer.py`, `src/atlas/tui/drivers.py`, `src/atlas/tui/app.py`, `src/atlas/tui/slash.py` | `tests/test_tui_tool_blocks.py`: Unicode vs ASCII/NO_COLOR/narrow formatting, secret masking in previews, token/finish-reason preservation, `/expand <n>` & bounds error handling. |
| **M4** | `MarkdownStreamBuffer`, Rich `Live` progressive block commit, `chat.stream_markdown` config flag | `src/atlas/tui/streaming.py`, `src/atlas/tui/app.py`, `src/atlas/tui/renderer.py`, `src/atlas/router.py` | `tests/test_tui_streaming.py`: fenced-code boundary protection, tables/lists flush once without duplication, SecretRegistry masking across chunk boundaries, partial cancel/error flush, `--plain` bypass. |
| **M5** | `/copy`, `/export`, `/theme` (`lungisi-dark`/`lungisi-light`/`terminal`/`auto`), `atlas doctor` terminal diagnostics | `src/atlas/tui/clipboard.py`, `src/atlas/tui/branding.py`, `src/atlas/tui/renderer.py`, `src/atlas/tui/ergonomics.py`, `src/atlas/tui/slash.py`, `src/atlas/harnesses/__init__.py` | `tests/test_tui_clipboard_themes.py`: `/copy` `0600` backup & secret redaction & `ATLAS_NO_OSC52`, `/export` path traversal & masking, theme palette switching + `auto` OS detection, `run_doctor` terminal section JSON schema. |
| **M6** | `Ctrl+B` background `!cmd` (`BackgroundTaskManager`), `/jobs`, user-only `status_line_command` | `src/atlas/tui/background.py`, `src/atlas/tui/app.py`, `src/atlas/tui/keys.py`, `src/atlas/tui/slash.py`, `src/atlas/router.py` | `tests/test_tui_background.py`: `PolicyRail`/Seatbelt preserved when backgrounded, ring buffer + control-code strip + secret masking, cleanup on REPL exit, `/jobs` commands, repo-local `status_line_command` rejection. |

**Milestone verification suite (run after every milestone):**
```bash
ruff --no-cache check .
mypy --no-incremental --cache-dir=/dev/null src/ --ignore-missing-imports
.venv/bin/atlas validate-config
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -p no:cacheprovider -q
```

---

## 7. Security & Compatibility Checklist

- [x] `PolicyRail` enforced before `!cmd` launch; Seatbelt when `chat.shell_sandbox: true`; `Ctrl+B` cannot bypass either.
- [x] `SecretRegistry.mask_text()` applied before streamed Markdown commit, live preview, final reply, tool block preview, `/copy`, `/export`, and `/jobs` logs.
- [x] `status_line_command` loaded strictly from user home config (`~/.atlas/config.yaml`) or `ATLAS_STATUS_LINE_CMD`; repo-local configs ignored/rejected.
- [x] `NO_COLOR`, `TERM=dumb`, width `< 72`, and non-TTY/pipe runs remain clean, readable, and deterministic.
- [x] Gemma's active tool list stays strictly unchanged (`<= 14` tools).

---

## 8. Owner Decisions (Signed Off 2026-12-01)

1. **Default theme:** Keep `lungisi-dark` as the default (with `/theme auto`, `/theme terminal`, and `/theme lungisi-light` available).
2. **`Shift+Tab` cycle order:** Include `plan (next)`: `ask → plan (next) → auto-edit → read-only → ask`.
3. **Progressive Markdown streaming default:** Keep `chat.stream_markdown: false` by default so buffered rendering remains intact initially, with `/stream on` (or `chat.stream_markdown: true`) ready to try live with Gemma in LM Studio.

---

## 9. Review Fixes (2026-12-01)

A review of the implementation found edge cases the milestones' tests missed. All are fixed, with tests in `tests/test_tui_tier1_review_fixes.py`.

**Approvals and pickers**
- Approval cards start on **Deny**, so a stray Enter never approves. Letter keys match the old prompt: `y` allow, `n` deny, `a` auto-edit (edits only), `e` show the full detail. Digit hotkeys are off on these cards.
- Every picker and question first commits the streamed text so far, pauses the spinner and the key watcher, and re-installs the Ctrl+C handler afterwards. The old text prompt did this; the new picker did not.
- When a picker filters, digits are filter text (session ids and model names often start with one). Digit hotkeys work only in pickers without a filter.
- The fallback numbered list (no TTY, `--plain`) prints labels as plain text. Before, `[a-z]` disappeared and `[/x]` crashed `/resume`.

**Streaming (`/stream on`)**
- Text is committed when the model's turn ends (before a tool runs or a prompt opens). It stays above the tool block, and the next turn starts a new block instead of running into it ("file.The …").
- If the turn's answer is not what was streamed, it is printed as well, labelled "final answer". This covers a hand-off to Sonnet after Gemma got stuck, which used to show only Gemma's abandoned text.
- Fences follow CommonMark: a closing fence may not carry an info string, so ` ```python ` inside an open block no longer ends it.
- A loose list stays one block, including indented continuation lines.
- A `\r\n` split across two deltas is no longer a blank line.
- A live preview taller than the screen shows its newest lines (with the fence opener kept) instead of being cut off at the bottom.
- The spinner comes back while tools run after text has streamed.

**Tool blocks (Pillar 3)**
- `● Read notes.md (2 lines)`, `● Edit a.py (+2 -1)`, `● Search "x" (6 matches)` and `● Bash pytest -q (exit 1)` are now drawn for every chat tool call, with up to 3 preview lines. The full output is kept for `/expand <n>`. Before, `render_tool_block` existed but nothing called it.
- The spinner names the tool while it runs (`Working · Bash npm test…`). Before, it named the previous tool after it had finished.
- The per-turn ACTIVITY rows (tokens, finish reason) are unchanged.

**Files**
- `/copy`'s backup, `/copy <path>` and `/export` write without following a symlink. The folder that receives the file must resolve inside the workspace. This stops a cloned repo that ships `.atlas/last-copy.txt -> ~/.zshrc` from redirecting the write. Artifacts and lessons have the same guard.
- An existing file is overwritten only after a yes, and keeps its mode (a script stays executable). New files are 0600.
- OSC 52 payloads over 100 KB are not sent, and the copy is reported as backup-only. Terminals drop them silently.
- `/export` labels each reply with the model that wrote it and lists the files that turn changed.

**`!cmd` and background jobs**
- `!cmd` gets no keyboard (`stdin` is `/dev/null`): a backgrounded job can't steal keystrokes, and `!cat` ends at once instead of hanging.
- Each command runs in its own process group. A timeout, `/jobs kill`, exit, SIGTERM or SIGHUP (terminal closed) stops everything it started, not just the shell.
- Only the last 20 finished jobs are kept.
- Seatbelt for `!cmd` is opt-in with `chat.shell_sandbox: true`: workspace-only writes, no credential reads, network allowed.

**Composer, keys and commands**
- A user status line is appended after Atlas's badges instead of replacing them. Mode, `Stashed` and `bg: N` stay visible, and transient hints (mode changed, draft stashed) still show.
- Hints stay up for 3 seconds instead of one redraw.
- The context percentage is computed once per prompt, not on every keystroke.
- Shift+Tab is ignored while the completion menu is open, where it moves to the previous suggestion.
- Ctrl+P keeps the draft and restores it when the palette closes.
- When a stash is replaced (a second Ctrl+S, or Esc Esc), the older draft moves into prompt history (↑) instead of being lost.
- `/undo` rewinds one turn again; bare `/rewind` opens the picker. The picker also works with `/history off`.
- The external editor (Ctrl+G, `/edit-prompt`) runs off the event loop, so background jobs keep draining their output.
- `/theme auto` trusts the terminal's own `COLORFGBG` before the macOS appearance setting. ANSI background 7 counts as light.
- `chat.theme` sets the starting theme.
- `/stream on` says when it can't apply: plain mode, no TTY, or Sonnet/Neon drivers, which return replies whole.
- `atlas doctor` now prefers `config/harness.yaml` automatically (matching `atlas chat`) and prints the `Terminal:` diagnostics line in plain-text CLI output.
- `atlas doctor` now prefers `config/harness.yaml` automatically (matching `atlas chat`) and prints the `Terminal:` diagnostics line in plain-text CLI output.
