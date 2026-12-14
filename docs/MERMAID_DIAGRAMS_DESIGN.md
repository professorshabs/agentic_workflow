# Mermaid diagrams drawn in the chat

Status: built 2026-12-10. Owner request (with a screenshot of a reply whose ```` ```mermaid ````
block came out as raw source): "I see that atlas can't render a mermaid, how can I render it?",
then "okay do it, option 1. follow the current structure".

## Before
Replies go through `TUIRenderer.build_markdown_renderable` (Rich `Markdown`), both buffered and
streamed (`LiveMarkdownStreamer` commits each finished block through the same method). A
```` ```mermaid ```` fence is just a code block, so diagrams arrive as source text.

## Options considered
1. **Draw in the terminal with box characters** (termaid: pure Python, no dependencies, MIT,
   flowcharts with subgraphs and edge labels, state, ER, sequence, class and more). Works offline,
   in any terminal, inside the existing Rich output.
2. Render an image offline with mermaid-cli (`mmdc`, Node + headless Chrome) and open it or show
   it with a terminal image protocol. Heavier install, terminal-dependent.
3. Web render (mermaid.ink, Kroki). Sends the diagram to a third party, fails offline, and every
   call would go through Atlas's web approvals.

Decision: option 1 (owner's choice).

## Design
- `src/atlas/tui/diagrams.py`:
  - `split_mermaid_blocks(text)` splits Markdown into text and closed ```` ```mermaid ```` fences
    (CommonMark fence rules, as in `streaming.py`). Fences inside other fences are left alone; an
    unclosed fence stays text, so a diagram still streaming shows as code until it closes.
  - `draw_mermaid(source, width=…, use_ascii=…, color=…)` draws with termaid and returns a Rich
    `Text`, or `None` when it can't: termaid missing, a diagram type it doesn't know, an error, an
    empty drawing, or a drawing wider than the terminal even after shrinking spacing and wrapping
    labels. Results are cached (the live preview redraws up to 12 times a second).
- `TUIRenderer.build_markdown_renderable` returns the plain `Markdown` as before when there is no
  diagram (or diagrams are off). Otherwise it returns a `Group`: Markdown, drawing (with a dim
  `mermaid diagram · /copy has the source` caption), Markdown… A diagram that can't be drawn
  stays as its original code block.
- Drawn only when the console is a terminal: piped and headless output keep the Mermaid source.
  `NO_COLOR` / `TERM=dumb` get an uncoloured ASCII drawing, like the rest of the plain UI
  (`TUIRenderer._use_unicode` is off in plain mode); otherwise ASCII only when the terminal
  isn't UTF-8. (Corrected 2026-12-14: the note used to say plain mode kept Unicode.)
  Dark themes use termaid's colours; `lungisi-light` gets the terminal's own text colour.
- Setting: `chat.render_diagrams: true` (validated as a boolean). `/copy` still copies the raw
  Markdown, Mermaid source included.
- Dependency: `termaid>=0.16,<0.17` in `pyproject.toml` and `requirements.txt` (pinned to the
  minor version: Atlas uses `render`, `render_rich` and `type_problem`).

## Non-goals
- Images, browser previews, a `/diagrams` toggle (the config key covers it for now).
- Fixing a model's invalid Mermaid: a broken flowchart stays as its code block (see the review
  fixes below); other diagram types get termaid's best-effort drawing or the code block.

## Risks
- termaid's layout is approximate: dense diagrams can have crossing lines or tall gaps. Wide
  diagrams that still don't fit fall back to the source.
- A new runtime dependency (pure Python, no transitive dependencies); `pip-audit` covers it in CI.

## Review fixes (2026-12-10, Claude, test-first)
Found by testing termaid 0.16.0 against broken input and by reading the streaming path.
- **Broken flowcharts are no longer drawn wrong.** termaid never raises on bad Mermaid: a missing
  bracket or `—>` written for `-->` came out as boxes like `One] —— B[Two`, with the source
  hidden. `diagrams._flowchart_looks_broken` parses `graph`/`flowchart` sources with
  `termaid.parse` and keeps the code block when a node id still holds whitespace, brackets,
  quotes or dashes, or a label has unpaired brackets. Checked against 13 valid flowcharts (the
  owner's screenshot diagram, every node shape, edge labels, quoted labels with brackets,
  `:::class`, `classDef`/`style`, `&`, subgraphs with quoted titles, front matter, `%%`
  comments, `@{ shape }`, Unicode ids, dashes in labels): all still drawn. Known false positive:
  a quoted label with an unpaired bracket (`A["a ] b"]`) shows as code.
- **The live streaming preview keeps an unfinished diagram as code.** `pending_preview` closes an
  open fence itself, so with `/stream on` every update drew the half-written diagram (a different
  source each time, so no cache hit). `build_markdown_renderable(..., draw_diagrams=False)` for
  the preview; the diagram is drawn once, when its block is committed.
- **ASCII caption.** Terminals that aren't UTF-8 get `mermaid diagram | /copy has the source`.
- Tests: 11 new cases in `tests/test_tui_diagrams.py` (all failed first for the right reason).

## Follow-up (2026-12-10 ~17:00, owner: "doesn't seem this is working", Claude, test-first)
- **Cause:** termaid was added to `pyproject.toml` but the owner's `.venv` was never reinstalled,
  so `import termaid` failed and every diagram silently stayed as code. Fix for an existing
  checkout: `pip install -e .` (or `pip install "termaid>=0.16,<0.17"`) in the venv, then restart
  Atlas. The renderer now says so once per session under the first diagram it can't draw
  (`diagrams.INSTALL_HINT`, only when termaid is missing).
- **Tall gaps:** with that reply's subgraphs, termaid 0.16 drew a 216-row vertical line under the
  first node (277 rows for 10 boxes). Runs of identical rows are now cut to 3 (plain and coloured
  drawings); the reply draws in 64 rows. Identical neighbouring rows only shorten vertical lines.
- Still termaid's layout: chained subgraphs that share nodes are drawn with touching borders.
- Tests: 4 more in `tests/test_tui_diagrams.py` (3 failed first; the "no install note for other
  failures" guard passed from the start).
