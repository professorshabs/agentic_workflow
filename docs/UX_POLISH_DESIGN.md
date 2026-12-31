# UX Polish & `agy` `max_rules` Bump — Design Note

**Status:** Approved (2026-12-31)
**Branch:** `feat/ux-polish-and-agy-max-rules`
**Roadmap item:** [ROADMAP.md](../ROADMAP.md) / [HARNESS_FULL_POWER_PLAN.md §11](HARNESS_FULL_POWER_PLAN.md) (`AskUserQuestion` picker, terminal color quantization)

---

## 1. Why

1. **`AskUserQuestion`:** When Claude Code asks structured clarifying questions via `--permission-prompt-tool`, `make_harness_approver` in `src/atlas/engine/policy.py` falls through to `"Atlas does not allow the AskUserQuestion tool here"` and denies it — even though `approval_mcp.py` already forwards `updatedInput`.
2. **Terminal color quantization:** `src/atlas/tui/branding.py` uses 24-bit `#RRGGBB` hex colors in `lungisi-dark` / `lungisi-light` and the 5-row crest logo without detecting terminal color depth (`truecolor` / `256` / `16` / `none`), causing mismatched colors in Apple Terminal (`256`), tmux/screen without `COLORTERM=truecolor`, or 16-color terminals.
3. **`agy` scanner `max_rules`:** Live probe on `agy 1.5.15` (2026-12-31) confirmed both `1,000` (`26.5s`, `leaked=False`) and `2,000` (`24.8s`, `leaked=False`) deny rules are enforced with `.env` at the very last rule and zero latency penalty. Raising `DEFAULT_AGY_MAX_RULES` from `200` to `1000` prevents unnecessary parent-folder collapsing in multi-app repos.

## 2. Goals

- **Interactive `AskUserQuestion`:**
  - Extend `ApprovalDecision` (`src/atlas/harnesses/approval_bridge.py`) with `updated_input: dict[str, Any] | None = None` and emit `"updatedInput"` when allowed.
  - Handle `tool == "AskUserQuestion"` in `make_harness_approver`, validating non-empty `questions` and delegating to optional `ApprovalTarget.ask_user_questions(who, questions)` (backwards-compatible with minimal test doubles).
  - Implement `WorkspaceToolkit.ask_user_questions()` and `AtlasInteractiveSession._ask_user_questions_cb()` wired to `TerminalUI` (`pick_option`, `pick_multiple_options`, `ask`), supporting single-select (+ `"Other"` custom text), `multiSelect` (comma-joined labels, custom text on empty selection), free-text questions, cancel/headless deny, and `ApprovalBridge.paused_seconds()`.
- **Terminal color capability detection & quantization:**
  - Add `ColorDepth = Literal["truecolor", "256", "16", "none"]`, `detect_color_depth()`, `quantize_color()`, `rich_color_to_ptk()`, `quantize_theme()`, and `quantize_rich_markup()` in `src/atlas/tui/branding.py`.
  - Add optional `color_depth: ColorDepth | None = None` to `resolve_theme()`.
  - Clamp `TUIRenderer.color_depth` against `self.console.color_system` and `self._is_plain()`, apply quantized theme tokens consistently across banner/shortcuts/tool status/working indicator/rich logo, convert Rich tokens safely for `prompt_toolkit` in `pickers.py` and `ui_helpers.py`, and print `depth=...` in `/theme`.
- **`agy` `max_rules` bump:**
  - Export `DEFAULT_AGY_MAX_RULES = 1000` from `src/atlas/engine/policy.py` and use it as the default in `agy_sensitive_read_deny_rules`.

## 3. Non-goals

- No OS background appearance polling thread (stick to `COLORFGBG` + `AppleInterfaceStyle` on theme resolve).
- No OSC 11/12 escape-sequence queries (can race with `prompt_toolkit` stdin).
- No ACP elicitation changes until `agy acp` exposes an elicitation RPC method.

## 4. Verification Plan

- `tests/test_ux_polish.py`:
  - `AskUserQuestion` via `ApprovalBridge` + `approval_mcp.ask_atlas` round-trip (`updatedInput`, single-select, `"Other"`, `multiSelect`, free-text, cancel, headless, malformed, `paused_seconds()`).
  - `detect_color_depth`, `quantize_color`, `rich_color_to_ptk` (validated against `prompt_toolkit.styles.Style.from_dict`), `quantize_theme`, `quantize_rich_markup`, and `TUIRenderer` across `truecolor` / `256` / `standard` / plain consoles.
  - `DEFAULT_AGY_MAX_RULES == 1000` and 150-app × 2 `.env` files (300 secrets) keeping individual rules without collapsing under default `max_rules`.
- Full `ruff`, `mypy`, offline `pytest`, and a fresh diff review before opening the PR.
