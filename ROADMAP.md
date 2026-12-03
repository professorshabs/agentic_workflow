# Atlas Roadmap

## Current: a harness-driven coding agent

Atlas runs in any folder and edits it with the model you choose: local Gemma 4, any Claude Code model, any `agy` model, or OpenRouter on request.

It includes:

- **The chat session** (`atlas`):
  - permission modes;
  - diff-approved edits;
  - session resume;
  - interrupts (`Esc` / `Ctrl+C`).
- **Escalation** from the local model: read-only supervisors (any mix of Claude Code and `agy` models, merged by Neon Medium), then a hand-off in a scratch copy, then OpenRouter only with your yes.
- **The plan flow**: requirements → `PLAN.md` → supervisor review → one revision → build with a picked model. An empty folder offers it on the first message.
- **Local model start-up** (LM Studio first, then Ollama) that asks before unloading anything it didn't load.
- **Knowledge search** (Qdrant, the Obsidian brain), chat skills, and the document-to-skill generator (`atlas generate-skill`).
- **`atlas verify`** for Python and Node projects, with no model calls.
- **Token and cost tracking** per session in `usage/ledger.jsonl`, with API-equivalent estimates for subscription calls.
- **The inner engine** (`src/atlas/engine/`): edits, policy and sandbox, secret masking, stuck detection, condensing, goal critics.

## Next

- [ ] Use it on real repositories and empty-folder builds, and tune the escalation thresholds and the plan prompts from what happens (supervisor review quality, how often the build needs a hand-off).
- [ ] Stream replies from Claude Code and `agy` chat models (they arrive whole today).
- [ ] Add verification for more stacks when real projects need it (Go, TypeScript, dbt).
- [ ] Decide whether `atlas` gets a `lungisi` command name.

## Later

A hosted version would only make sense after the terminal agent has been used enough to know its typical cost, its escalation rate, and how often plans survive review unchanged.
