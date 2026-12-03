# Testing Atlas locally

How to check Atlas itself on your Mac, try it on a real folder, and read what it spent. Atlas no longer builds products through a pipeline: projects you build with it live in their own folders, with their own tests and deployment.

---

## Step 1: offline checks (no tokens)

From the repository root:

```bash
python3 -m venv .venv            # first time only
source .venv/bin/activate
pip install -e ".[dev,pdf]"      # add ",harnesses" for the optional Antigravity SDK adapter

ruff check .
mypy src/ --ignore-missing-imports
pytest
atlas validate-config --config config/harness.yaml
atlas validate-config --config config/models.yaml
```

All of them should pass. The tests never call `claude`, `agy`, LM Studio or OpenRouter: chat models, supervisors and the model list are stand-ins.

Optional, still no tokens:

```bash
pytest --cov=atlas --cov-report=term-missing:skip-covered   # CI requires 84 %
# Claude Code adapter against your installed `claude`, using a local mock API and a
# throwaway HOME (your login is not used):
ATLAS_CLAUDE_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_claude
```

Install the hooks once per clone:

```bash
pre-commit install --hook-type pre-commit --hook-type pre-push
```

## Step 2: harness set-up

```bash
atlas doctor                # claude / agy sign-in, OPENROUTER_API_KEY, LM Studio / Ollama, skills, terminal
atlas detect-local          # which local model Atlas would use
atlas detect-local --ensure # start LM Studio (or Ollama) and load Gemma 4 12B
```

What `atlas doctor` shows:
- **Claude Code:** whether its role calls run with `--safe-mode`, so your own `CLAUDE.md`, plugins and hooks stay out of supervisor calls.
- **Terminal:** diagnostics.

Live checks (these use your subscriptions):

```bash
atlas doctor --conformance                                    # five probes per harness
ATLAS_AGY_CONTRACT=1 pytest tests/test_harness_cli_contracts.py -k real_agy
ATLAS_SEATBELT_CONTRACT=1 pytest -p no:cacheprovider -q       # macOS sandbox contract
agy models                                                    # the models /supervisors will offer
```

## Step 3: try it

### An existing folder

```bash
cd ~/code/some-project
atlas                    # Gemma by default; `atlas --model sonnet` or `--model neon-high` to start elsewhere
```

Things to try:
- Ask a question about the code.
- Ask for a small change and approve or decline the diff.
- `/supervisors` to pick a panel, then `/supervise why is X slow?`.
- `/handoff sonnet <task>`.
- `Esc` partway through a reply should cancel it.

### An empty folder (plan → review → build)

```bash
mkdir /tmp/atlas-try && cd /tmp/atlas-try
atlas
```

Type your requirements, for example "a small Flask todo app with SQLite and tests", then answer **y** to "Turn your requirements into a plan?". Expect:

1. `Saved PLAN.md`.
2. "Asking … to review PLAN.md (read-only)", then the consolidated review.
3. "Revised the plan using the supervisors' review".
4. `PLAN.md: [b]uild / [r]evise / [c]ancel`. Choose **b**, then pick the build model.
5. `Plan approved (sha256 …); building with <model>`.

`.atlas/artifacts/` keeps `plan.md`, `review.md` and `plan.approval.json`. You can edit `PLAN.md` before choosing build: the approval is bound to the edited file.

### Verify a project (no tokens)

```bash
atlas verify                       # current folder
atlas verify --app-dir ../other --test-hygiene
```

## Step 4: tokens and cost

```bash
atlas tokens --all                 # every recorded session and skill run (usage/ledger.jsonl)
atlas tokens --session <uuid>      # one chat session
```

Inside chat, `/tokens` shows the session so far. `cost_usd` is billed cost. `api_cost_usd` estimates what your Claude Code and `agy` calls would cost on pay-per-token APIs; it is not a charge.

## Troubleshooting

| Symptom | Likely cause and fix |
| :--- | :--- |
| "No supervisor could review the plan" | `claude` / `agy` not signed in, or `agy` out of quota. Check `atlas doctor`; the plan is still saved and you can build. |
| A model name is refused by `/supervisors` or `/model` | Not a known Claude Code or `agy` model. Run `agy models`, or use `claude:<id>` / `agy:<id>`. |
| Local model rejected for a small context | Load Gemma with at least 49152 tokens of context (`lms load google/gemma-4-12b-qat --context-length 49152`), or let `atlas detect-local --ensure` do it. |
| Atlas asks to unload a model on start-up | LM Studio has another model loaded. Answer **n** to keep it; Gemma then loads alongside it, or isn't used if the other model is over 14B. |
| OpenRouter 401 / 402 | Check `OPENROUTER_API_KEY` in `.env` (only needed for OpenRouter models or fallback). |

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs `ruff`, `mypy`, `pytest` with an 84 % coverage floor, and `pip-audit` on pushes and pull requests to `main`. It installs `.[dev,pdf]`, because the skill-generator tests need `pypdf`.
