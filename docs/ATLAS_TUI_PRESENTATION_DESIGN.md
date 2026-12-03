# Atlas Terminal Presentation Design

> **Update (2026-12-03).** The `YOU` label above each message is gone. The input line is now `❯ ` between two borders (the divider above it and the first line of the bottom toolbar), with the status line right under it; sent messages keep both borders in the scrollback. Plain terminals show `> ` (with the mode in front, e.g. `(plan) > `). See `build_prompt_spec` and `CompactPromptSession` in `src/atlas/tui/app.py`.

> **Status:** Implemented (5-row side-by-side LUNGISI crest, Lungisi green/gold Markdown theme, `!cmd` direct shell escape with tree output, `?` shortcuts & bottom bar, compact header/status bar, numbered `TurnActivity` rows, pipe-safe wide-table wrapping, `NO_COLOR`/narrow-width fallbacks, styled `YOU` / `❯` prompt, and visible partial answers on cancellation/errors); 2026-12-01.
> **Scope:** Improve Atlas chat input and output hierarchy while preserving the current content,
> session details, tool activity, controls, and inline-scrollback workflow.

## Design goal

Make Atlas’s terminal conversation easy to scan at a glance. The visual direction takes cues from
the Antigravity example: open layout, clear prompt and answer separation, real typographic emphasis,
and compact secondary status. Atlas keeps its green and gold identity, with a small blue accent for
the active prompt.

Atlas can apply ANSI bold and color, but the terminal application controls the font family and font
size. Bold will use the terminal font’s actual bold face where available.

## What is happening now

The TUI renderer already has Rich Markdown support in `src/atlas/tui/renderer.py`. During streamed
Gemma and OpenRouter replies, however, `src/atlas/tui/app.py` writes each text chunk directly with
`markup=False`. This prints Markdown markers such as `**` and list syntax literally instead of
rendering them. The active prompt also uses an unstyled `> `, and status is printed as a repeated,
dimmed line after each answer.

## Proposed transcript

The example below keeps the workspace context, model/provider, permission mode, token usage, API
estimate, tool-call details, and every fact in the answer. `**bold**` is Markdown source notation;
Atlas should render the enclosed words in actual bold, without showing the asterisks.

```text
ATLAS  ·  Gemma 4 / LM Studio                         ~/Documents/Data Engineering/atlas
Permission: ask before edits  ·  7,224 session tokens  ·  API estimate ≈ $0.000
─────────────────────────────────────────────────────────────────────────────────────────

YOU
❯ What is JLP?

ACTIVITY
  22:16:29  #1 brain search       1,617 in · 16 out · tool call
  22:16:31  #2 Qdrant search      1,703 in · 29 out · tool call
  22:16:40  #3 final response     2,646 in · 239 out · stop

ATLAS
In the context of your workspace and the knowledge base, **JLP** refers to
**John Lewis & Partners**.

Based on the retrieved data, here is the specific context:

• **Client Identity:** It is a major retail client for Equal Experts.

• **Key Projects:**
  – **JLDP (John Lewis & Partners Digital Platform):** A large-scale digital platform partnership
    involving over 30 teams and 100 microservices.
  – **PDP (Partnership Data Platform):** A specific data platform project involving onboarding
    materials and internal documentation for the Equal Experts team.
  – **Metadata & Data Engineering:** Recent activity (September 2026) involves **Collibra lineage
    mapping** for Snowflake/dbt models, with a focus on using Collibra REST API and parsing
    `manifest.json` for dbt lineage.
  – **Recent Activity:** A kickoff meeting occurred on September 2, 2026, regarding metadata
    mapping with a budget of R450,000 and a deadline of late October 2026.

─────────────────────────────────────────────────────────────────────────────────────────
Gemma 4 · LM Studio  │  Permission: ask  │  13,467 tokens  │  API estimate ≈ $0.000

❯ ▏
```

## Visual rules

### Hierarchy and spacing

- Show a compact Atlas/session header once at startup. Keep the model, local provider, workspace,
  and permission mode visible without the large logo taking space from the conversation.
- Mark each user request with a blue `❯` and a small `YOU` label. Keep entered text at normal
  weight; color the prompt marker, not the whole line.
- Start assistant output with a small green `ATLAS` label, then render the answer with Rich
  Markdown. Avoid a border around every answer so long responses remain open and readable.
- Keep one blank line between paragraphs and list groups. Indent nested items under their parent.
- Use the existing `Ctrl+O` expansion path for long diagnostics and supervisor detail.
- Keep the input prompt anchored after the latest response. Separate it from prior content with a
  subtle rule so it is easy to find after a long answer.

### Typography and color

- Use actual ANSI bold for Markdown strong text and headings. Do not print Markdown delimiters
  literally in the interactive TUI.
- Use Atlas green for the assistant label and successful status, gold for supervisor or caution
  details, blue for the active prompt and tool activity, and a readable neutral for body text.
- Use muted text only for secondary metadata such as timestamps and token counts. Keep the same
  terminal font size so essential information remains readable.
- Pair color with labels or symbols (`PASS`, `FAIL`, `warning`) so meaning does not depend on color
  alone.
- Respect `NO_COLOR`, `TERM=dumb`, non-TTY output, and terminals without Unicode support. Use plain
  labels and ASCII markers in fallback mode.

### Activity, status, and input

- Keep every local model call visible with its timestamp, tool/turn name, input and output token
  counts, and finish reason. Render these as short, aligned, subdued rows rather than raw logger
  fragments mixed into answer paragraphs.
- Keep the cumulative token total and API-equivalent estimate in the status row. Show actual billed
  cost separately when available; do not imply that a local call incurred a provider charge.
- Style the prompt marker using `prompt_toolkit` so the input cursor and current prompt are visually
  distinct. Preserve existing completion, slash commands, typed-ahead input, cancellation, and
  permission behavior.
- Keep detailed tool output available through the existing expansion affordance; do not remove or
  summarize away information the current transcript exposes.

## Streaming decision

For the first implementation, collect visible answer chunks during generation and render the
completed `res.text` once through Rich Markdown. While Atlas is working, show the current tool/model
activity and a concise “working” indicator. This avoids partially parsed bold, lists, and code
fences, and matches the completed-answer presentation in the Antigravity reference. The trade-off
is that answer text appears after the model turn completes rather than token by token. If retaining
token streaming is important, a later option is to render complete Markdown blocks as they close
while buffering the current paragraph or code fence.

## Layout and content edge cases

- **Narrow terminals:** At widths below 72 columns, wrap the header onto two short lines. Never put
  essential status fields in side-by-side columns that force horizontal scrolling.
- **Long paths, URLs, and unbroken strings:** Wrap or soft-break them without clipping adjacent
  content. Preserve the original value when copied from scrollback.
- **Lists and tables:** Render nested ordered and unordered lists with clear indentation. For wide
  Markdown tables, use a wrapped key/value layout instead of allowing the table to run past the
  terminal edge. Do not split escaped pipes or pipes inside inline code, discard extra cells, or
  erase a table that has headers but no data rows.
- **Code:** Keep fenced code distinct from prose with syntax coloring and wrapping where safe. Do
  not interpret Markdown inside code fences.
- **Incomplete Markdown:** If a model ends with an unclosed code fence or formatting marker, render
  the remaining text safely and retain every character.
- **Markup-looking model text:** Pass response text as Markdown content, not as Rich markup strings,
  so literal tags or bracketed text cannot inject terminal styles.
- **Non-interactive output:** Keep stdout suitable for piping and strip terminal control codes when
  output is redirected. Continue sending diagnostics to stderr.
- **Cancellation and tool events:** Ensure cancellation, handoff, and tool notifications remain
  visible and do not splice into the middle of a rendered paragraph. Preserve any generated partial
  answer on cancellation or driver errors and label it as incomplete.

## Suggested implementation boundary

1. Add focused renderer methods for user prompts, completed Markdown answers, activity rows, and the
   session status line in `src/atlas/tui/renderer.py`.
2. Update `src/atlas/tui/app.py` so streamed answer chunks are buffered and the final response goes
   through `render_markdown`; retain the existing turn history and tool event content.
3. Apply a `prompt_toolkit` style to the REPL prompt and keep plain, non-TTY behavior intact.
4. Format local turn diagnostics emitted from `src/atlas/engine/loop.py` as structured activity
   data, preserving the current fields.

## Acceptance criteria for implementation

- `**bold**`, headings, nested lists, links, and fenced code render as formatting rather than visible
  Markdown delimiters.
- The transcript preserves the current answer text, model/provider, permission mode, timestamps,
  tool names, finish reasons, token counts, cost estimates, and expandable details.
- The user prompt, assistant response, activity, and next input are distinct at 80, 100, and 140
  terminal columns, with no clipped lines.
- `NO_COLOR`, non-TTY output, and narrow terminals remain legible and functional.
- Long answers, unclosed code fences, cancellation, tool calls, handoffs, and plain text without
  Markdown render without losing or duplicating content.
- The terminal font remains user-controlled; Atlas provides real bold styling where the selected
  font and terminal support it.
