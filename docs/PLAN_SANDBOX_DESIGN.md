# `/plan` builds in a sandbox, applied when the checks pass

Status: built 2026-12-08 (commit `27a5ee2`). Owner decision: "make the sandbox default for /plan only".

## Why
A build from a plan goes through many broken states. Built in the folder, a stopped or failed
build leaves half-done code behind; built in a per-turn copy (before trusted folders) it was
invisible and was lost when a turn timed out. Everyday chat edits stay in the folder
(docs/FOLDER_TRUST_DESIGN.md): a sandbox only pays off for whole builds.

## Flow
1. `/plan` → `b  Build it` → model picked → a second card:
   `s  In a sandbox, apply when the checks pass` (highlighted) or `f  In this folder`. The card
   shows the check command, so choosing the sandbox approves running it.
2. **Check command:** the plan prompt asks for a `## Check` section with one shell command that
   installs, tests and builds from a clean folder (e.g. `npm install && npm test -- --run &&
   npm run build`). Without one, Atlas uses its own `atlas verify` checks on the sandbox, and if
   those find nothing to run, it asks before applying unchecked work. A check the policy rail
   hard-denies (`curl … | sh` …) is refused. Since 2026-12-11 the command is read by
   `plan_check_command` in `tui/plan_review.py`, which joins `\` continuations and lines ending
   in `&&`, `||`, `|` or `;`, and skips comment lines inside the fence
   ([PLAN_REVIEW_UPGRADE_DESIGN.md](PLAN_REVIEW_UPGRADE_DESIGN.md)).
3. **Sandbox:** a copy of the start folder at `~/.atlas/sessions/<id>/plan-sandbox/` (credential
   files, `.git`, `node_modules`, `.venv`, `dist`, `build` left out; nothing linked back to the
   real folder). It is kept until applied or discarded, with `plan-sandbox.json` beside it
   (check command, file hashes of the start folder when the sandbox was made), so
   `atlas --resume` reattaches it. While it is active, the session works in it: the toolbar says
   `sandbox`, Claude Code / agy work in it directly, and edits there don't ask (they are
   reviewed when applied); commands still follow the session's approvals.
4. **Build loop:** build turn → Atlas runs the check in the sandbox itself (process group,
   `chat.plan_check_minutes`, 20) → on failure the last output goes back to the model for a fix
   turn, up to `chat.plan_build_attempts` (3) turns in all.
5. **Apply** when the check passes: the diff (start folder vs sandbox) is shown and applied
   (`auto-edit`) or approved (`ask`); new `node_modules/`, `dist/`, `build/` are moved over. Files
   that changed in the start folder since the sandbox was made and also in the sandbox are listed
   and need a yes (never overwritten silently; refused when nobody can be asked). Then the
   sandbox is deleted, the session returns to the folder, and the check runs once more there.
6. **Not passing:** nothing touches the folder. The sandbox stays; `/sandbox status | diff |
   apply | discard` manage it, and further messages keep working in it.

## Later changes (2026-12-09)
- A check part that starts a server or watcher (`npm run dev`, `npm start`, bare `vite`,
  `python -m http.server` …) is left out of the check with a notice: it never exits, so the
  check could only time out. The plan prompt asks for a check that exits.
- In the sandbox, `agy` may run any command but the high-risk ones (sudo, `rm -rf`, force
  pushes, hard resets): headless agy can't ask, and a refused `find` or `npm` stopped the
  build. Read-only mode stays read-only, and leaving the sandbox restores the session's rules
  (`AtlasInteractiveSession._agy_settings`). Its build turn is told so, and not to start a dev
  server. Claude Code still asks before every command (approved live), and its edits in the
  sandbox don't ask.
- Risk: those agy commands are not reviewed one by one; a command can still reach files
  outside the sandbox. The deny list stops only the high-risk prefixes.

## Not done / risks
- The check runs model-written shell (approved with the plan and the card); the policy rail
  blocks the worst patterns only.
- Credential files aren't in the sandbox, so checks that need `.env` fail there.
- A Python `.venv` made in the sandbox can't be moved; the re-check in the folder will say so.
