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

## As built for `agy` (recorded 2026-12-14)
The agy part was built on 2026-12-09/10 without its own note; this records what the code does.

- **Why:** headless `agy -p` can't ask before a command, so without a rule even `ls` is
  skipped and agy often stops with no reply.
- **Rules file:** `agy_permission_settings` (`tui/tools.py`) writes the session approvals as an
  `agy --settings` file.
  - Allowed: `AGY_READ_ONLY_COMMANDS` always, `chat.agy_allow_commands` (plain commands only,
    validated in `config_loader.py`; the owner's config allows `brain context`), and the
    session's allowed commands. "All commands" becomes `command(*)`.
  - Denied: `AGY_HIGH_RISK_PREFIXES` (deny beats allow in agy, so `ls && rm -rf x` stays
    blocked).
- **The read-only list:** `ls`, `pwd`, `cat`, `head`, `tail`, `wc`, `stat`, `which`, `du`,
  `grep`, `git status` and version checks. agy matches a rule as a token prefix, so a rule
  also allows every option.
  - On 2026-12-14 `git log`, `tree` and `file` were removed: `git log --output=F`,
    `tree -o F` and `file -C` write files.
  - Test: `tests/test_code_review_fixes.py::test_read_only_agy_commands_cannot_write_files`.
- **"Carry on" retry:** when agy stops with no reply after refused commands
  (`_AgyStoppedForApproval`), `run_chat_turn` (`harnesses/antigravity.py`) asks once, in the
  same conversation, to carry on without them, naming them, and to finish by naming any that
  is essential.
  - Both runs' tokens are counted.
  - It is one retry, never a loop, and it can't grant anything: the rules file is the same.
- **Open:** whether agy treats shell redirections (`cat a > b`) as matching the `cat` rule is
  not verified. A live check on the Mac (`ATLAS_AGY_CONTRACT=1`) should settle it; until then,
  treat it as a possible gap.
