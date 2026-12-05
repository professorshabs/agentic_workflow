# Session approvals for shell commands (2026-12-04)

Status: approved by the owner in chat (option "Both").

## Why
In `ask` mode every `run_command` call asks again, even `ls -F a`, `ls -F b`, `ls -F c` in a row.
Edits already have "Auto-edit (session)"; commands had no session option.

## Goals
- The command approval prompt offers two session options next to Deny / Allow once / Expand:
  - **Allow `<program>` this session** `[s]`: later commands made only of programs you allowed run
    without asking.
  - **Allow all commands (session)** `[a]`: no more command prompts this session.
- Both are saved in the session metadata (`allowed_commands`, `auto_run_commands`), so
  `atlas -c` keeps them, and `/permissions <mode>` clears them. `/permissions` shows them.
- The policy rail (`engine/policy.py`) decides what can run unasked. High-risk commands always
  ask, and the prompt names the reason.

## Non-goals
- No change to file edits (`Auto-edit (session)` stays), harness chat models (Claude Code / agy
  run their own tools), `!command`, or read-only mode.
  - Update 2026-12-05: Phase 2 of `docs/SUPERVISE_SESSION_DESIGN.md` now uses these approvals for
    Claude Code's commands too (asked live through `--permission-prompt-tool`), passes them to
    `agy` as `--settings` permission rules, adds a session web approval (`[w]`), and adds
    `/permissions allow PROGRAM | all | web` to approve ahead of time.
- No rules saved across sessions or in config.

## Rules
- `session_command_keys(command)` gives one key per program, or `None` (option not offered,
  rule never matches) when the command:
  - has an unquoted `>` or `<` (redirects, here-docs), `$(...)`, backticks or `<(...)`;
  - doesn't parse;
  - uses a shell (`sh`, `bash`, …), `eval`, `source`, `.`, `exec`, `xargs`, `sudo`, `doas`;
  - uses `find` with `-exec`, `-execdir`, `-ok`, `-okdir`, `-delete`, `-fprint*`, `-fls`;
  - runs inline code (`python -c`, `node -e`, a bare interpreter).
- Keys: the program name (`ls`); `<program> <subcommand>` for multi-command tools (`git status`,
  `npm test`, `uv run`); `<interpreter> <script>` or `<interpreter> -m <module>`
  (`python -m pytest`).
- The `[s]` option appears only when the command has keys **and** the rail rates it low risk
  (deletes, network and installs are medium, so they only get Allow once / Allow all).
- A command runs unasked when the rail neither hard-denies it nor rates it high (or unknown) risk,
  and either "all commands" is on (any low or medium risk command), or it rates low and every key is
  in the allowed list.

## Approach
- `engine/policy.py`: `session_command_keys`, `session_rule_offer`, `session_allows_command`
  (pure, no model call).
- `tui/tools.py`: `WorkspaceToolkit(session_command_rules=…, auto_run_commands=…)`; `_confirm`
  checks the rules before asking and records `"session"` / `"all"` answers. High-risk commands
  get the rail's reason in the prompt title. The approval callback keeps its 3 arguments.
- `tui/app.py`: the approval card adds the two options (`s`, `a`; text prompt too), saves them to
  `SessionMetadata`; `_make_toolkit` passes them in; `/permissions` shows and clears them.
- `tui/session.py`: `allowed_commands: list[str]`, `auto_run_commands: bool`.

## Evidence
`tests/test_session_command_approvals.py`; full suite, ruff, mypy.
