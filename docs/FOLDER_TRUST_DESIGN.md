# Trusted folders: Claude Code and agy work in your folder

Status: built 2026-12-07 (commit `27a5ee2`). Owner request: "I started atlas on test folder, I expect
the work to be done there unless I say so", and "allow Atlas to trust a folder; then the CLIs
(agy and Claude Code) get access to the trusted folder and inherit whatever rights were given".

## Before
Every Claude Code / agy chat turn ran in a copy under `~/.atlas/sessions/<id>/harness-workspaces/`
and its changes came back as one diff at the end. The tool rows showed the copy's paths, the
model didn't know the real folder, and a cut-off turn lost its work. Grok Build, by contrast,
works in the launch folder (its sandbox writes to the CWD; per-edit approval in `ask` mode) and
shows the folder in its status line (`items = ["cwd", "model", "context"]`).

## Design
- **Trust store:** `~/.atlas/trusted-folders.json` (`atlas.trust.TrustStore`; `ATLAS_TRUST_FILE`
  overrides the path). A folder is trusted when it or a parent is listed. `/` and the home folder
  can't be trusted. `/trust` shows the state, `/trust on` trusts the session's folder, `/trust off`
  removes it. The first time a Claude Code or agy turn runs in an untrusted folder in a terminal
  session, Atlas asks once ("Trust …?"); headless runs never ask.
- **Trusted folder = the CLI works in it directly,** with the session's rights:
  - Claude Code: `cwd` is the folder. `auto-edit`: edits are applied as made. `ask`: each edit
    and each command is an approval card (Atlas's approval tool now answers `Edit`, `MultiEdit`
    and `Write` with a diff preview; "auto" switches the session to `auto-edit`). `read-only`:
    read tools only. Session command approvals, web access and `/add-dir` folders (passed as
    they are) apply as before. Reading credential/secret files (e.g. `.env`, `.env.*`, `.envrc`,
    `.netrc`, `.npmrc`, `.pypirc`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.tfstate`, `*.token`,
    keystores/certs, SSH keys, `credentials*`, `secrets.json`, and folders `.aws/**`, `.ssh/**`,
    `secrets/**`, `certs/**`, `certificates/**`, `credentials/**`, `private/**`) is denied with
    `--disallowedTools` rules derived automatically from `atlas.engine.policy`'s single
    sensitive-path definition (`CLAUDE_SENSITIVE_READ_RULES`), since Claude's `Read` doesn't ask.
  - agy: works in the folder in `auto-edit` (its `--settings` rules carry the session's command
    approvals). In `ask` and `read-only` it keeps the copy, because headless agy can't ask before
    an edit and its plan mode isn't enforced.
  - Undo: the per-turn checkpoint (`/rewind <n> --files`).
- **Untrusted folder:** the copy as before, but the prompt names the real folder and says the
  changes are applied there at the end of the turn.
- **Worktree sessions** (`--worktree`, `/worktree on`) work directly in the worktree: it is
  already an isolated copy.
- **Visible folder:** the toolbar starts with the folder's name, plus `trusted` when it is.

## Risks
- In a trusted folder a turn's edits land immediately; a bad turn is undone with
  `/rewind --files` (checkpoint taken before every turn), not by declining one diff.
- The Read deny patterns (`Read(**/.env)` …) follow Claude Code's permission-rule syntax; they
  have not been run against the real `claude` here.
