# Gemma: reviews only on request, a cheap `/review`, and cost per command — Design Note

**Status:** Built (2026-12-18) on `feat/gemma-cheap-review-and-steer`, from the owner's answers; Gemma's prompt change still needs a check on the Mac with LM Studio
**Goal set by the owner:** "when I work with Gemma I get a reviewer any time I choose, and it should be 100× cheaper."

## 1. Why

Gemma runs locally and costs nothing; the cloud spend in a Gemma session comes from the models around it. In the old repo ledger (`usage/ledger.jsonl`, Gemma chat sessions):

- each supervisor consult cost **20–40k tokens of Sonnet or Opus** (one long session: 6 consults, 246k tokens, plus 88k of hand-offs);
- those calls happen without the user asking: Gemma may call `consult_supervisors` itself; when it gets stuck (repeats, tool errors, an empty answer, a timeout) Atlas consults Sonnet + Neon Medium (merged by Neon) and then hands the task to Sonnet / Neon; when Gemma can't start, Atlas hands off at once.

`/supervise` is the deep review: by default two models each work in a copy of the folder with full access, then Sonnet merges their reviews — the most expensive path.

## 2. Decisions (the owner's answers)

1. **Reviewers come in only when asked.** With `chat.gemma_reviews: on_request` (the new default) Gemma has no `consult_supervisors` tool and no line in its prompt about it, and Atlas doesn't consult or hand off by itself, when Gemma gets stuck or can't start. It says what happened and what the user can run (`/review`, `/supervise`, `/handoff`, `/model`). `auto` keeps today's behaviour.
2. **A cheap review, `/review [MODEL] [FOCUS]`.** One reviewer, no merger. It sees only the last question, the last answer and the diff of what that turn changed (from the per-turn checkpoint, secrets masked, capped at 24k characters). It runs with no tools and a short system prompt of its own (`claude -p --system-prompt … --tools ""`), so Claude Code's default prompt and tool definitions aren't sent. The model is `chat.review_model` (default **Haiku**), or one named on the command.
3. **It may suggest fixes** (the owner didn't choose "advice only"): exact edits (`path`, `old_text`, `new_text`, `why`; never to secrets files), which Atlas applies with the same edit tool and approvals as Gemma's own edits (an approval card in `ask`, applied in `auto-edit`, refused in `read-only`). The review also goes into the next message to the chat model.
4. **Cost per command.** After every reply the status line shows this turn's tokens and API-equivalent cost next to the session total; any other command that spent tokens (`/review`, `/supervise`, `/plan` …) prints one line with what it used.

`/supervise` stays as the deep review, unchanged.

## 3. How much cheaper (measured)

The same question, answer and a 60-line diff, sent by the real `claude 2.1.332` to a mock API (tokens counted with cl100k as a proxy):

| | system | tool definitions | messages | first request |
|---|---|---|---|---|
| Today's supervisor call (`--safe-mode`, `Read,Grep,Glob`) | 1,118 | 1,707 | 781 | ~3,600 |
| `/review` (`--system-prompt`, `--tools ""`) | 132 | 159 | 769 | ~1,060 |

A supervisor then explores the repo over several requests (20–40k tokens in the ledger); `/review` makes one request. With Atlas's prices (Sonnet $2/$10, Haiku $0.80/$4 per million tokens; Neon $3/$15):

- a consult today (Sonnet ~30k + Neon ~30k + Neon merge ~6k): **≈ $0.15–0.25**;
- a `/review` (Haiku ~1–3k in, a few hundred out): **≈ $0.002–0.005**, about **50–100× cheaper**, and the deep `/supervise` is more again;
- with no automatic consults, a Gemma session spends **nothing** in the cloud until the user asks.

The per-command cost line shows the real number on the Mac.

## 4. Non-goals

- `/supervise`, hand-off and the plan flow are unchanged; `chat.gemma_reviews: auto` restores today's Gemma behaviour.
- `chat.ask_oracle` (opt-in, off by default) and `switch_llm` (asks the user first) are unchanged: both are already the user's choice.
- The OpenRouter chat driver no longer gets the prompt line about `consult_supervisors` it never had the tool for.

## 5. Changes

- `config_loader.py`: `chat.gemma_reviews` (`on_request` | `auto`), `chat.review_model` (a model name). Both `harness.yaml` files.
- `tui/drivers.py`: `LocalGemmaDriver` reads `gemma_reviews`; with `on_request`: no consult tool, prompt line or callback, a repetition hint without it, and a stuck turn ends with an explanation instead of a consult / hand-off. `_chat_system_prompt_and_skills(consult_hint=)`.
- `tui/quick_review.py` (new): the reviewer's prompt and JSON schema, the request (`build_review_request`), the reply (`parse_review`), the note for the next message.
- `tui/app.py`: no automatic hand-off when Gemma can't start (`on_request`); `/review` (`_quick_review`, `_apply_review_edits`); per-command usage (`_usage_snapshot` / `_usage_since`, the status line, one line after other commands).
- `tui/renderer.py`: `render_status_bar(turn_tokens=, turn_cost=)`.
- `workspace_checkpoints.py`: `WorkspaceCheckpointStore.diff_since(turn_index)` (a snapshot of now against that turn's checkpoint, in the shadow repo; sensitive files are never in checkpoints).
- `harnesses/claude_code.py`: `run_structured(replace_system_prompt=True)` passes `--system-prompt` and sends only the user text.

## 6. Tests

Offline, no real harness: the on-request Gemma turn (no consult tool or prompt line; a stuck turn calls no supervisor or hand-off and explains), `auto` unchanged, the app's no-hand-off when Gemma is down, `/review` (prompt content, diff from the checkpoint, secrets masked, `--system-prompt` / no tools on the command line, usage recorded, edits applied through approvals, read-only refuses, the note reaches the next turn), the status line and per-command line, config validation. Prompt changes are behaviour code: the Gemma turns need a check on the Mac with LM Studio.
