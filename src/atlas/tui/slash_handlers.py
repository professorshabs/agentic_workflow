"""Extracted slash command handlers for `AtlasInteractiveSession` (Candidate 3 split)."""

from __future__ import annotations

import asyncio
import shlex
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from atlas.skill_gen import (
    build_preview,
    format_activation_yaml,
    format_preview,
    install_skill,
    load_skill_gen_config,
    resolve_source,
    run_skill_gen_pipeline,
    source_display_path,
)

from .pickers import PickerOption

if TYPE_CHECKING:
    from .app import AtlasInteractiveSession


async def handle_generate_skill_command(
    sess: AtlasInteractiveSession, raw_arg: str
) -> None:
    """Handle `/generate-skill` preview, model execution, and install workflow."""
    from atlas.router import TokenBudgetExceededError
    from atlas.schemas import TokenUsageSummary
    from atlas.state_paths import default_ledger_path
    from atlas.telemetry import append_ledger, ledger_entry, summarize_usage

    tokens = shlex.split(raw_arg) if raw_arg.strip() else []
    dry_run = False
    yes = False
    name_override: str | None = None
    out_dir: Path | None = None
    pages: str | None = None
    sections: str | None = None
    from_run: Path | None = None
    source_tokens: list[str] = []

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--dry-run":
            dry_run = True
        elif tok in ("--yes", "-y"):
            yes = True
        elif tok in (
            "--name",
            "--slug",
            "--out",
            "--output",
            "--pages",
            "--sections",
            "--from-run",
        ):
            if idx + 1 >= len(tokens):
                sess.renderer.render_error(f"Option `{tok}` requires a value.")
                return
            val = tokens[idx + 1]
            idx += 1
            if tok in ("--name", "--slug"):
                name_override = val
            elif tok in ("--out", "--output"):
                out_dir = Path(val)
            elif tok == "--pages":
                pages = val
            elif tok == "--sections":
                sections = val
            elif tok == "--from-run":
                from_run = Path(val)
        elif any(
            tok.startswith(f"{flag}=")
            for flag in (
                "--name",
                "--slug",
                "--out",
                "--output",
                "--pages",
                "--sections",
                "--from-run",
            )
        ):
            flag, val = tok.split("=", 1)
            if flag in ("--name", "--slug"):
                name_override = val
            elif flag in ("--out", "--output"):
                out_dir = Path(val)
            elif flag == "--pages":
                pages = val
            elif flag == "--sections":
                sections = val
            elif flag == "--from-run":
                from_run = Path(val)
        elif tok.startswith("-"):
            sess.renderer.render_error(f"Unknown option `{tok}` for /generate-skill.")
            return
        else:
            source_tokens.append(tok)
        idx += 1

    if pages is not None and sections is not None:
        sess.renderer.render_error("Pass either `--pages` or `--sections`, not both.")
        return

    source_arg = " ".join(source_tokens).strip()
    if not source_arg:
        sess.renderer.render_error(
            "Usage: /generate-skill <pdf|folder|short-name> "
            "[--dry-run] [--name SLUG] [--out DIR] [--pages 1-20 | --sections 1,3] "
            "[--from-run DIR] [--yes]"
        )
        return

    try:
        preview_report = await asyncio.to_thread(
            build_preview,
            source_arg,
            router_cfg=sess.router.cfg,
            config_path=sess.router.path,
            skills_cfg=sess.router.skills_config(),
            name_override=name_override,
            out_dir=out_dir,
            pages=pages,
            sections=sections,
            from_run=from_run,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        sess.renderer.render_error(str(exc))
        return

    sess.renderer.render_markdown(f"```text\n{format_preview(preview_report)}\n```")
    if preview_report.blocking_errors:
        for err_msg in preview_report.blocking_errors:
            sess.renderer.render_error(err_msg)
        return
    if dry_run:
        return
    if not yes and not await sess.ui.confirm_yes_no(
        f"Generate skill '{preview_report.suggested_slug}'?"
    ):
        sess.renderer.render_notice("Cancelled.")
        return

    started_at = datetime.now(UTC).isoformat()
    sess.working_indicator.start(f"Generating skill '{preview_report.suggested_slug}'...")
    try:
        result = await run_skill_gen_pipeline(
            preview_report,
            router=sess.router,
            from_run=from_run,
            on_progress=lambda msg: sess.working_indicator.update(msg),
        )
        sg_cfg, _ = load_skill_gen_config(sess.router.cfg)
        src_res = resolve_source(source_arg, sg_cfg.library_dirs)
        src_resolved = src_res.path or Path(source_arg)
        installed_dir, val_report = install_skill(
            result,
            destination=Path(preview_report.destination),
            skills_cfg=sess.router.skills_config(),
            source_path=src_resolved,
            skill_gen_cfg=sg_cfg,
        )
    except (TokenBudgetExceededError, FileNotFoundError, ValueError, RuntimeError) as exc:
        sess.renderer.render_error(str(exc))
        return
    finally:
        sess.working_indicator.stop()

    for warn in val_report.warnings:
        sess.renderer.render_notice(
            f"WARN [{warn.code}] {warn.path}: {warn.message}", style="yellow"
        )

    usage_obj = TokenUsageSummary.model_validate(
        result.usage_summary or summarize_usage([])
    )
    entry = ledger_entry(
        run_id=Path(result.run_dir).name,
        mode="generate-skill",
        spec_path=source_display_path(src_resolved.resolve(), src_res.library_root),
        status="installed" if val_report.passed else "validation_failed",
        summary=usage_obj,
        created_at=started_at,
        completed_at=datetime.now(UTC).isoformat(),
        workspace=str(sess.real_workspace.resolve()),
    )
    append_ledger(default_ledger_path(), entry)

    if not val_report.passed:
        for val_err in val_report.errors:
            sess.renderer.render_error(
                f"ERROR [{val_err.code}] {val_err.path}: {val_err.message}"
            )
        return

    chat_skills = list((sess.router.skills_config().get("by_role") or {}).get("chat") or [])
    sess.renderer.render_notice(
        f"Installed skill: {installed_dir} "
        f"(run: {result.run_dir}; chunks: {result.resumed_chunks} resumed, "
        f"{result.new_chunks} distilled; billed=${result.spend.billed_cost_usd:.4f}, "
        f"api_eq=${result.spend.api_equivalent_cost_usd:.4f})",
        style="green",
    )
    yaml_snippet = format_activation_yaml(
        preview_report.suggested_slug, existing_chat_skills=chat_skills
    )
    sess.renderer.render_markdown(
        "Add these lines to `config/harness.yaml` to enable in chat:\n\n"
        f"```yaml\n{yaml_snippet}\n```"
    )


async def handle_sandbox_command(sess: AtlasInteractiveSession, args: list[str]) -> str:
    """`/sandbox [status | diff | apply | discard]`: a `/plan` build waiting in its sandbox."""
    sub = args[0].lower() if args else "status"
    sandbox = sess.sandbox
    if sandbox is None:
        sess.renderer.render_notice(
            "No sandbox build in this session. `/plan` builds in one unless you pick "
            "\"In this folder\"."
        )
        return "continue"
    if sub == "status":
        changes = sandbox.changes()
        sess.renderer.render_notice(
            f"Sandbox build for {sandbox.real}: {sandbox.root}\n"
            f"  check: {sandbox.check or 'atlas verify'}\n"
            f"  changed: {len(changes.files)} file(s)"
            + (f"; also changed in your folder: {', '.join(changes.conflicts)}"
               if changes.conflicts else ""),
            style="cyan",
        )
        return "continue"
    if sub == "diff":
        changes = sandbox.changes()
        if not changes.diff.strip():
            sess.renderer.render_notice("The sandbox build hasn't changed any file yet.")
        else:
            sess.renderer.render_diff(changes.diff, title=f"Sandbox build vs {sandbox.real}")
        return "continue"
    if sub == "apply":
        outcome = await sess.run_sandbox_check(sandbox.check, sandbox.root, place="the sandbox")
        if outcome.passed:
            await sess.apply_plan_sandbox(checked=True)
        elif await sess.ui.confirm_yes_no(
            "The build didn't pass its check. Apply it to your folder anyway?"
        ):
            await sess.apply_plan_sandbox(checked=False)
        else:
            sess.renderer.render_notice("Nothing applied; the sandbox stays.")
        return "continue"
    if sub == "discard":
        count = len(sandbox.changes().files)
        if await sess.ui.confirm_yes_no(
            f"Drop the sandbox build ({count} changed file(s))? Your folder is not touched."
        ):
            sess.leave_plan_sandbox(discard=True)
            sess.renderer.render_notice(
                f"Dropped the sandbox; back in {sess.workspace}.", style="cyan"
            )
        return "continue"
    sess.renderer.render_error("Usage: /sandbox [status | diff | apply | discard]")
    return "continue"


def handle_trust_command(sess: AtlasInteractiveSession, args: list[str]) -> str:
    """`/trust [status | on | off]`: whether Claude Code and agy work in this folder itself."""
    sub = args[0].lower() if args else "status"
    folder = sess.real_workspace
    if sub in ("on", "yes"):
        try:
            sess.trust.trust(folder)
        except ValueError as exc:
            sess.renderer.render_error(str(exc))
            return "continue"
        sess.renderer.render_notice(
            f"Trusted {folder}: Claude Code and agy work in it directly, with this session's "
            f"permissions ({sess.meta.permissions}).",
            style="green",
        )
        return "continue"
    if sub in ("off", "no"):
        root = sess.trust.trusted_root(folder)
        if root is not None and root != folder:
            sess.renderer.render_notice(
                f"{folder} is trusted through {root}; run `/trust off` there to remove it."
            )
            return "continue"
        sess.trust.untrust(folder)
        sess.renderer.render_notice(
            f"{folder} is not trusted: Claude Code and agy work in a copy, and their changes "
            "come back when each turn ends."
        )
        return "continue"
    if sub == "status":
        root = sess.trust.trusted_root(folder)
        if root is None:
            sess.renderer.render_notice(
                f"{folder} is not trusted: Claude Code and agy work in a copy. "
                "`/trust on` lets them work in it directly."
            )
        else:
            via = "" if root == folder else f" (through {root})"
            sess.renderer.render_notice(
                f"{folder} is trusted{via}: Claude Code and agy work in it directly. "
                f"Trusted folders are listed in {sess.trust.path}.",
                style="cyan",
            )
        return "continue"
    sess.renderer.render_error("Usage: /trust [status | on | off]")
    return "continue"


async def handle_worktree_command(
    sess: AtlasInteractiveSession, args: list[str]
) -> str:
    """Manage opt-in isolated git worktree for the interactive session."""
    sub = args[0].lower() if args else "status"
    if sub == "on":
        try:
            wt = sess.enable_worktree()
        except RuntimeError as exc:
            sess.renderer.render_error(str(exc))
            return "continue"
        sess.renderer.render_notice(f"Worktree active: {wt}", style="green")
        return "continue"
    if sub == "diff":
        patch = sess.worktree_diff()
        if not patch.strip():
            sess.renderer.render_notice("No uncommitted worktree changes.")
            return "continue"
        sess.renderer.render_markdown(f"```diff\n{patch}\n```")
        return "continue"
    if sub == "apply":
        ok, msg = sess.apply_worktree()
        if ok:
            sess.renderer.render_notice(msg, style="green")
        else:
            sess.renderer.render_error(msg)
        return "continue"
    if sub == "off":
        if sess.worktree_dir is None:
            sess.renderer.render_notice("Worktree is not active.")
            return "continue"
        has_changes = bool(sess.worktree_diff().strip())
        if has_changes and not await sess.ui.confirm_yes_no(
            "Discard unapplied changes in the session worktree?"
        ):
            sess.renderer.render_notice("Kept active worktree.")
            return "continue"
        sess.disable_worktree(remove=True)
        sess.renderer.render_notice(
            f"Returned to real workspace: {sess.workspace}", style="cyan"
        )
        return "continue"
    if sub == "status":
        if sess.worktree_dir is None:
            sess.renderer.render_notice(
                f"Worktree: off (working directly in {sess.real_workspace}). "
                "Run `/worktree on` to isolate changes."
            )
        else:
            dirty = "with uncommitted changes" if sess.worktree_diff().strip() else "clean"
            sess.renderer.render_notice(
                f"Worktree: ON ({sess.worktree_dir}, {dirty}; source={sess.real_workspace})",
                style="cyan",
            )
        return "continue"
    sess.renderer.render_error("Usage: /worktree [status | on | diff | apply | off]")
    return "continue"


def handle_stream_command(sess: AtlasInteractiveSession, args: list[str]) -> str:
    """Handle `/stream [on|off|status]`."""
    arg = args[0].lower() if args else "status"
    if arg == "on":
        sess.stream_markdown = True
        sess.renderer.render_notice("Progressive Markdown streaming is ON.", style="cyan")
        if not sess.ui.interactive or sess.renderer.is_plain:
            sess.renderer.render_notice(
                "It only applies in an interactive terminal without --plain; "
                "replies here stay buffered."
            )
    elif arg == "off":
        sess.stream_markdown = False
        sess.renderer.render_notice(
            "Progressive Markdown streaming is OFF (buffered).", style="cyan"
        )
    else:
        lbl = "ON (progressive)" if sess.stream_markdown else "OFF (buffered)"
        sess.renderer.render_notice(
            f"Markdown streaming is {lbl}. Toggle with `/stream on` or `/stream off`."
        )
    return "continue"


async def handle_utility_slash_command(
    sess: AtlasInteractiveSession,
    name: str,
    args: list[str],
    raw_arg: str,
) -> str | None:
    """Handle extracted UI/session utility slash commands; return None if unhandled."""
    if name == "worktree":
        return await handle_worktree_command(sess, args)
    if name == "trust":
        return handle_trust_command(sess, args)
    if name == "sandbox":
        return await handle_sandbox_command(sess, args)
    if name == "theme":
        theme_opts = [
            PickerOption(
                "lungisi-dark",
                "lungisi-dark",
                "Lungisi green & gold dark theme (default)",
            ),
            PickerOption(
                "lungisi-light",
                "lungisi-light",
                "High-contrast light terminal theme",
            ),
            PickerOption("terminal", "terminal", "Native 16-color terminal ANSI theme"),
            PickerOption("auto", "auto", "Follow OS light/dark appearance"),
        ]
        target_theme: str | None = args[0] if args else None
        if target_theme is None:
            picked = await sess.ui.pick_option(
                f"Select Theme (current: {sess.renderer.theme_name})", theme_opts
            )
            if picked is None:
                return "continue"
            target_theme = picked.value
        try:
            applied = sess.renderer.apply_theme(target_theme)
        except ValueError as exc:
            sess.renderer.render_error(str(exc))
            return "continue"
        sess.renderer.render_notice(
            f"Theme set to '{applied.name}' "
            f"(code={applied.code_theme}, depth={sess.renderer.color_depth}).",
            style="green",
        )
        return "continue"
    if name == "multiline":
        arg = args[0].lower() if args else ""
        if arg == "on":
            sess.multiline_mode = True
        elif arg == "off":
            sess.multiline_mode = False
        else:
            sess.multiline_mode = not sess.multiline_mode
        state_lbl = (
            "on (Enter inserts newline; Alt+Enter sends)"
            if sess.multiline_mode
            else "off"
        )
        sess.renderer.render_notice(f"Multiline mode is {state_lbl}.", style="cyan")
        return "continue"
    if name == "jobs":
        sub = args[0].lower() if args else "list"
        if sub == "list":
            jobs = sess.bg_tasks.list_jobs()
            if not jobs:
                sess.renderer.render_notice("No background !command jobs.")
                return "continue"
            for job in jobs:
                code_str = f" exit={job.exit_code}" if job.exit_code is not None else ""
                sess.renderer.render_notice(
                    f"#{job.job_id} [{job.status}{code_str}] {job.command}",
                    style="cyan" if job.status == "running" else "green",
                )
            return "continue"
        if sub in ("show", "kill") and len(args) >= 2 and args[1].lstrip("#").isdigit():
            jid = int(args[1].lstrip("#"))
            found_job = sess.bg_tasks.get(jid)
            if found_job is None:
                sess.renderer.render_error(f"No background job #{jid}.")
                return "continue"
            if sub == "kill":
                await sess.bg_tasks.kill(jid)
                sess.renderer.render_notice(
                    f"Killed job #{jid} ({found_job.command}).", style="yellow"
                )
                return "continue"
            detail = "\n".join(found_job.output_lines) or "(no output captured)"
            sess.renderer.render_shell_result(
                f"Job #{jid} ({found_job.status}): {found_job.command}",
                detail,
                exit_code=found_job.exit_code,
            )
            return "continue"
        sess.renderer.render_error("Usage: /jobs [list | show <id> | kill <id>]")
        return "continue"
    if name == "stream":
        return handle_stream_command(sess, args)
    if name == "expand":
        if args:
            raw_idx = args[0].lstrip("#").strip()
            if not raw_idx.isdigit():
                sess.renderer.render_error("Usage: /expand [n]")
                return "continue"
            sess.renderer.show_expanded(int(raw_idx))
            return "continue"
        items = sess.renderer.list_expandable()
        if not items:
            sess.renderer.render_notice("Nothing to expand yet.")
            return "continue"
        picked = await sess.ui.pick_option(
            "Expand Stored Detail",
            [PickerOption(str(i), f"#{i} · {title}") for i, title in reversed(items)],
        )
        if picked is not None:
            sess.renderer.show_expanded(int(picked.value))
        return "continue"
    if name == "edit-prompt":
        with sess.quiet_screen():
            edited = await asyncio.to_thread(sess.edit_draft_in_editor, raw_arg)
        if not edited.strip():
            sess.renderer.render_notice("Empty prompt; nothing sent.")
            return "continue"
        sess.renderer.render_user_prompt(edited)
        return await sess.dispatch_user_input(edited)
    return None
