# Gemma: past your notes — web search and a cloud question — Design Note

**Status:** Built (2026-12-20) on `feat/gemma-web-lookup`, from the owner's answers; a real web search and Gemma's use of the tools need a check on the Mac
**Builds on:** [GEMMA_ON_REQUEST_REVIEW_DESIGN.md](GEMMA_ON_REQUEST_REVIEW_DESIGN.md) (reviews only on request, `/review`'s cheap Claude call)

## Why
Asked "what is the distance from Cape Town to Mbombela?", Gemma got four unrelated Obsidian notes (Qdrant was down), treated them as the only source and answered that it couldn't find it. It had no way past the notes:
- no web search: `web_fetch` reads a page only when the model already has the URL;
- the cloud question (`ask_oracle`) is off by default, and since 2026-12-18 Gemma calls no cloud model on its own;
- the prompt says to answer from general knowledge only after searching the notes again, so a 12B model stopped at "not in your notes".

## Decisions (the owner's answers)
1. **A lookup ladder.** Your notes first (as now). If they don't answer: a well-known, stable fact Gemma is sure of, it answers itself and says it is general knowledge; numbers, distances, prices, versions, current events or anything it is unsure of → `web_search`; a hard question the web won't answer → `ask_cloud`. It never stops at "not in your notes".
2. **Approval once per session.** The first lookup shows the web approval card (same as `web_fetch`); `w` allows web pages, searches and cloud questions for the rest of the session (`meta.allow_web`). Allowed in every permission mode: a lookup changes no file.
3. **Haiku via Claude Code** (`chat.lookup_model: haiku`). Lookups are not reviews: `/review`, `/supervise` and hand-offs stay on request.

## Approach
- Two Gemma tools, only when `chat.lookups: true` (default) and the model is a Claude Code model:
  - `web_search(query)`: `claude -p` with Atlas's own short system prompt (`--system-prompt`), `--tools WebSearch --allowedTools WebSearch`; returns a short answer with source URLs.
  - `ask_cloud(question, context)`: the same call with no tools.
- At most 3 lookups per message. Query and context are masked with the session's `SecretRegistry` before the card and the call. The reply goes back to Gemma as untrusted tool output.
- Usage is recorded as `chat_lookup`, so the turn's cost line includes it.
- Prompt: the knowledge paragraph says the notes are not the only source; the lookup sentence is there only when the tools are. The `<RETRIEVED_KNOWLEDGE>` block ends with a reminder that it holds only the user's notes.
- `ClaudeCodeAdapter.run_structured` accepts `WebSearch` (read-only with respect to the folder) and pre-allows it with `--allowedTools`.

## Measured
The real `claude 2.1.332` (mock API, throwaway HOME) with `--safe-mode --tools WebSearch --allowedTools WebSearch --system-prompt …` offers `WebSearch` and nothing else that touches files. A real search needs the real API: checked on the Mac.

## Non-goals
OpenRouter models get no lookup tools (they are cloud models already); `ask_oracle` and `switch_llm` are unchanged; agy as the lookup model (Claude Code only for now).

## Tests
Offline, no real harness: tools offered only when enabled; approval asked once and `w` remembered; declined → no call; secrets masked; the 3-per-message limit; usage recorded; `--tools WebSearch --allowedTools WebSearch --system-prompt` on the command line; prompt sentences; config validation. A real-CLI contract (`ATLAS_CLAUDE_CONTRACT=1`) that `WebSearch` is offered. Prompts are behaviour code: Gemma's use of the tools is checked on the Mac.
