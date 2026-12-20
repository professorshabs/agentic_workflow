# `/supervise`: focus, whole-session supervision, full access (2026-12-05)

Status: **Phase 1 approved by the owner in chat (2026-12-05) and built. Phase 2 approved by the
owner in chat (2026-12-05, decisions below) and built the same day; live checks on the Mac are
listed under "Phase 2: what was built".**

> **Since 2026-12-18** ([GEMMA_ON_REQUEST_REVIEW_DESIGN.md](GEMMA_ON_REQUEST_REVIEW_DESIGN.md)): the supervisor panel (`/supervisors`, shown in the start-up banner) runs only when you ask: `/supervise`, `--whole-session`, or the `/plan` review. Gemma no longer consults it on its own unless `chat.gemma_reviews: auto`. For a cheap second opinion, `/review` asks one model (Haiku by default, no tools) about the last question, answer and diff. The banner says which applies: `· only when you ask (/supervise)`, `· reviewing every answer: …`, or `· when you ask, or when Gemma is stuck`.

## Owner decisions (2026-12-05)
1. `/supervise <models> "focus"` passes the focus to the supervisors (already supported: the
   quoted text arrives as one argument).
2. `/supervise <models> --whole-session ["focus"]`: the chosen supervisors review **every** answer
   for the rest of the session and write a better answer, as `/supervise` does today.
3. If there is no answer yet, the chat model (Gemma or a cloud model) answers first, then the
   supervisor reviews.
4. Supervisors and chat models get read + write and web access. Supervisor edits come back as a
   **diff you approve** (per `/permissions`). Reach: the project folder **plus folders you add**.
   Chat models get the same powers; commands still follow your approvals.

## Phase 1: whole-session supervision and "chat model first" (built)

### Behaviour
- `/supervise [MODELS] --whole-session [FOCUS]` (aliases `--session`, and `-- whole-session` as
  typed) turns session supervision on: MODELS (or the current panel), FOCUS and `--merge-by`
  are saved in `SessionMetadata` (`auto_supervise`, `auto_supervise_focus`,
  `auto_supervise_merger`), so `atlas -c` keeps them.
- `/supervise off` turns it off.
- After **every chat turn that produced an answer**, Atlas runs the same review as `/supervise`
  with the saved models, focus and merger. The better answer becomes the latest reply.
  Not after slash commands, `!commands`, `/plan`, skill generation, or a failed or cancelled turn.
- Turning it on before any answer only enables it: the next message goes to the chat model
  first, then to the supervisors.
- `/supervise MODELS QUESTION` with no earlier answer: the chat model answers QUESTION, then the
  supervisors review it. With session supervision on, the per-turn review does this, so it runs
  once. If the chat model gives no answer, the supervisors answer QUESTION themselves, as before.
- `/supervise` with no answer and no text: "Nothing to review yet" (unchanged).
- Supervisors stayed read-only in Phase 1 (Phase 2 below changes that).

### Files
`tui/app.py` (`_supervise` flags; `_review_last_answer`, split out of `_supervise`; the hook at the
end of `handle_chat_turn`), `tui/session.py` (3 fields), `/supervise` help text, README,
ARCHITECTURE. Tests: `tests/test_supervise_session.py`; `test_supervise_without_an_answer` updated
to decision 3.

### Cost
Each turn adds a supervisor call. Opus takes about 1–4 minutes per review.

## Phase 2: full access for supervisors and chat models

### Goals (decision 4)
- Supervisors can edit, run commands (tests) and fetch web pages. Their edits come back as a diff
  you approve.
- Chat models (Claude Code, agy, Gemma) can run commands and fetch web pages. Commands follow
  Atlas's approvals, including the session approvals in `docs/SESSION_COMMAND_APPROVALS.md`.
- Reach: the project folder plus folders you add with `/add-dir`.

### Approach
- **Reach:** `/add-dir <path>` adds to the session's `extra_dirs`. Atlas passes them as
  `--add-dir` to `claude`/`agy` and as extra roots for Gemma's file tools (same approvals).
  Credential paths stay blocked.
- **Supervisors that edit:** each supervisor runs in its own copy of the folder (like a hand-off)
  with full tools. It returns `problems`, a `better_answer` and its diff. Atlas applies the
  diffs one at a time per `/permissions` and skips a diff whose files changed in the meantime.
- **Live approvals for Claude** (commands, web):
  - **A, recommended:** the Python `claude-agent-sdk` with `can_use_tool` calling Atlas's
    approval prompt. The contract is documented: allow, optionally with a changed input, or deny
    with a message. This is the same work as W2 in `HARNESS_FULL_POWER_PLAN.md`. Policy note:
    Anthropic asks products built on the Agent SDK to use API keys. Atlas is personal and local,
    but this route is closer to that wording.
  - **B:** `claude -p --permission-prompt-tool mcp__atlas__approve`, with a small Atlas MCP server
    that reaches the chat over a per-session unix socket and token. No new dependency, but the
    flag's contract is thinly documented (anthropics/claude-code#1175), so its exact JSON must
    be checked on the Mac.
- **agy:** headless `-p` can't ask while it runs. Atlas turns your approvals into agy settings
  (`permissions.allow` rules from the session approvals; "all commands" becomes `command(*)` with
  deny rules for high-risk prefixes, and `--mode` stays `accept-edits`) and reports actions agy
  skipped. Live approvals come with the `agy acp` driver (plan W3).
- **Gemma:** a `web_fetch` tool (`httpx` GET, text only, size cap, marked as untrusted
  content), asked like `run_command`, with a session option. Gemma already runs commands with
  approvals. There is no search API: Gemma fetches pages by URL.
- **Tests in copies:** copies leave out `.venv` and `node_modules`, so tests run in a copy can't use
  the project's environment. Link those folders into the copy, or run tests with `uv run`.

### Owner decisions on the open questions (2026-12-05)
1. Claude approvals: **B, the prompt-tool bridge** (`claude -p --permission-prompt-tool`), no
   Agent SDK.
2. Several supervisors editing: **apply each diff in turn, skip a diff whose files changed**.
3. Gemma: **fetch by URL only** (no search provider).
4. `/add-dir` folders: **copied with diff approval**, like the project folder.

### Verified against the real `claude` 2.1.337 (mock API, throwaway HOME, 2026-12-05)
- The prompt tool is called with `{"tool_name", "input", "tool_use_id"}`. One text block
  `{"behavior": "allow"}` or `{"behavior": "deny", "message": ...}` works; denials are listed in
  the result's `permission_denials`.
- `--permission-mode default --allowedTools Read,Grep,Glob,Edit,Write` sends every Bash command
  outside Claude's read-only set (`ls`, `cat`, ...) and every WebFetch to the prompt tool, and lets
  edits through (they land in the copy and come back as a diff). `acceptEdits` would let
  filesystem commands such as `echo > file` run unasked, so it is not used.
- `--safe-mode` turns off `--mcp-config` servers ("MCP tool ... not found"). Calls that need
  approvals use `--restricted --strict-mcp-config` instead.
- `MCP_TOOL_TIMEOUT` (ms) is how long Claude waits for the answer (2 s timed out; 600 s didn't).

### Earlier open questions (answered above)
1. Claude approvals: A (Agent SDK) or B (prompt-tool bridge)?
2. Several supervisors editing: apply each diff in turn and skip conflicts, or let only the first
   (or the merger's choice) edit?
3. Gemma web search: fetch by URL only, or add a search provider (needs an API key)?
4. `/add-dir` folders: copied with diff approval like the project, or edited in place with
   approval for each edit?

## Phase 2: what was built (2026-12-05)

### Behaviour
- **Claude Code chat models** (`HarnessChatDriver`) get `Bash`, `WebFetch` and `WebSearch` besides
  the file tools, still in their copy of the folder. `claude -p` runs with `--permission-mode
  default --allowedTools Read,Grep,Glob,Edit,Write` and `--permission-prompt-tool
  mcp__atlas__approve`. Every command outside Claude's read-only set and every web page comes to
  the chat as an approval card while Claude waits; waiting doesn't count against the turn's time
  limit. Commands follow `/permissions`, the policy rail (hard-denied commands are refused
  without asking) and the session approvals; web pages follow the new web approval. In
  `read-only`, Claude gets the web tools but no `Bash`, `Edit` or `Write`.
- **The bridge:** `harnesses/approval_bridge.py` (Atlas side: a unix socket in a private
  `/tmp/atlas-ap-*` folder, a per-run token, an `--mcp-config` file, answers one request at a
  time) and `harnesses/approval_mcp.py` (a standard-library stdio MCP server that Claude starts
  with `python -I`; if Atlas can't be reached it denies).
- **Web approval:** the card for a page offers Deny / Allow once / **Allow web access (session)**
  `[w]` (saved as `SessionMetadata.allow_web`).
- **Gemma and OpenRouter:** a `web_fetch` tool (`atlas/webfetch.py`): http(s) only, public addresses
  only (also after redirects), 2 MB cap, HTML turned into text, result marked as untrusted.
- **`/permissions allow PROGRAM | all | web`** approves ahead of time (needed for agy, which can't
  ask). `/permissions` shows the web approval and added folders; `/permissions <mode>` clears all
  session approvals.
- **agy chat models:** the session approvals go to `agy --settings` as `permissions.allow`
  (`command(<program>)`, `command(*)` for "all commands" with deny rules for `sudo`, `rm -rf`,
  force push, hard reset, `git clean`; `read_url(*)` for the web). Lines in agy's output that
  report a skipped ("auto-denied") action are shown after the reply with a hint to allow it.
- **`/add-dir PATH`** (`--remove PATH`; no argument lists them) saves `extra_dirs`. Refused: not a
  folder, `/`, the home folder, credential or app-data folders (`.ssh`, `.aws`, `.claude`,
  `.gemini`, `.atlas`, ...), the project or a folder inside it, a folder that contains it. Gemma's
  file tools reach an added folder by absolute path with the usual approvals. Claude Code and agy
  get a copy of each (`--add-dir`, with the real-path-to-copy mapping in the prompt); its changes
  join the turn's one diff, headed `# <folder>`, and nothing is applied if any folder changed.
- **Tests in copies:** a top-level `.venv`, `venv` or `node_modules` is linked into the copy.
- **`/supervise` with full access** (`chat.supervise_access: full`, the default; `read-only` keeps
  the old behaviour, and a `read-only` session always does): each supervisor gets its own copy
  of the project and added folders (`handoff.copy_folders`). Claude runs `run_review_task`
  (`--restricted --strict-mcp-config --no-session-persistence`, no `--safe-mode`, live approvals);
  agy runs `run_structured(..., mode="accept-edits", allow_changes=True)` with the session
  approvals as settings. The merged answer is shown first; then each supervisor's changes are
  offered in turn (`apply_supervisor_edits`): `ask` shows the diff, `auto-edit` applies,
  `read-only` discards, and a diff touching a file that changed since its copy was made (by you
  or an earlier supervisor's diff) is skipped. Copies are always removed.

### Files
`harnesses/approval_bridge.py`, `harnesses/approval_mcp.py`, `harnesses/claude_code.py`
(`run_chat_turn(approver=, allowed_tools=)`, `run_review_task`, pause-aware time limit),
`harnesses/antigravity.py` (`skipped=`, `agy_skipped_actions`, `run_structured(allow_changes=)`),
`webfetch.py`, `tui/tools.py` (`make_harness_approver`, `confirm_web`, `web_fetch`,
`extra_roots`, `agy_permission_settings`), `tui/drivers.py`, `tui/handoff.py` (`copy_folders`,
linked env folders), `tui/supervisors.py` (full access, `SupervisorEdit`,
`apply_supervisor_edits`), `tui/app.py` (approval card, `/add-dir`, `/permissions allow`,
wiring), `tui/session.py` (`allow_web`, `extra_dirs`), `router.py` (`chat.supervise_access`),
`config/harness.yaml`.

### Evidence
- Tests: `test_approval_bridge.py` (drives the MCP server over stdio with the message shapes
  captured from `claude` 2.1.337), `test_harness_live_approvals.py`, `test_web_access.py`,
  `test_add_dir.py`, `test_agy_approvals.py`, `test_supervise_full_access.py`. Full suite, ruff
  and mypy pass.
- The bridge and MCP server, as committed, were also run end to end with the real `claude`
  2.1.337 against a mock API (allow: the command ran; deny: it didn't and appeared in
  `permission_denials`; a 1.5 s "user" wait was counted as waiting time).

### Not checked on the Mac yet
1. A real Claude chat turn and a full-access `/supervise` with your login: the approval card,
   `MCP_TOOL_TIMEOUT`, and how long a turn takes with the MCP server attached.
2. agy: whether `--settings` permission rules merge with your global settings (agy evaluates
   Deny > Ask > Allow, so a global `command(*)` ask rule would win), and the exact wording of
   skipped-action lines (the matcher looks for "auto-denied", "soft-denied", "cannot prompt").
3. agy with `--mode accept-edits` as a supervisor (`allow_changes=True`).
4. Gemma's `web_fetch` through your proxy settings, and whether Gemma uses it well (the chat
   prompt gained one line; AGENTS.md asks for before/after evidence on real tasks).
5. `claude --restricted` on your version still honours `--tools` naming `Bash` and `WebFetch`.
