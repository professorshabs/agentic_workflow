# Typing a steer while a Claude Code turn runs — Design Note

**Status:** Built (2026-12-18, option (a)) on `feat/gemma-cheap-review-and-steer`; needs a check in a real terminal on the Mac
**Builds on:** [CLAUDE_LIVE_SESSION_DESIGN.md](CLAUDE_LIVE_SESSION_DESIGN.md) (`ClaudeLiveSessionManager.steer()`, `queued_steer_count`)

## Why
The live Claude session can take a message in the middle of a turn, but nothing called `steer()`: while a turn runs no prompt reads, and `InterruptWatcher` (`tui/keys.py`) silently collected printable keys as the next prompt's draft. You typed blind and Enter did nothing.

## Goals
1. While a Claude Code turn runs on the live process, a line typed and sent with **Enter** goes to Claude (`steer()`).
2. The draft is visible on the working line (`Running sonnet... · › check the edge cases`).
3. After Enter: a dim line `↳ sent to Claude: …`; the working line shows `[queued]` until Claude takes it.
4. **Decision (a):** where steering isn't possible (Gemma, agy, OpenRouter, Claude in an untrusted copy, `chat.claude_live_session: false`), Enter keeps the text as the next prompt's draft, as before, with a one-time hint.
5. `Esc` still cancels the turn and keeps an unsent draft.

Non-goals: multi-line drafts, cursor movement or history in the draft (Backspace only), steering agy or Gemma, auto-sending a queued message after a turn.

## Approach
`InterruptWatcher` gains `on_submit(text) -> bool` (Enter; the draft is cleared only on True) and `on_draft_change(text)`; it turns on bracketed paste while it watches, and a paste joins the draft with newlines turned into spaces and never submits. Terminals without bracketed paste send a pasted line break with more text in the same read, which is treated the same way; a `\r\n` pair is one Enter. The app answers `on_submit` with `ClaudeLiveSessionManager.steer()`, which is True only while a live Claude turn runs. The working line (`_WorkingLine` in `ui_helpers.py`, re-read on every spinner refresh) shows the draft's last 60 characters and `[queued]` while `queued_steer_count` is above zero.

## Tests
Watcher: Enter submits / keeps the draft on False, Backspace, paste, Esc. App: a live Claude turn steers, prints the notice and clears the draft; Gemma keeps the draft and hints once.
