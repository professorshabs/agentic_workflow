import argparse
import asyncio
import contextlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from atlas import __version__
from atlas.changes import changed_specs
from atlas.deploy_check import run_deploy_check
from atlas.harnesses import run_doctor
from atlas.local_bootstrap import ensure_local_brain, stop_local_brain
from atlas.local_models import (
    DEFAULT_LM_STUDIO_URL,
    DEFAULT_OLLAMA_URL,
    local_resolution_kwargs,
    resolve_local_model,
)
from atlas.pipeline.build import default_app_dir
from atlas.pipeline.clarify import load_answers_file
from atlas.pipeline.verify import (
    check_e2e_tests,
    check_product_contract,
    check_requirement_coverage,
    check_test_hygiene,
    e2e_file_hashes,
    verify_app,
)
from atlas.router import ModelRouter, resolve_chat_config
from atlas.runner import _load_resumed_artifacts, run_build, run_plan
from atlas.schemas import TokenUsageSummary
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
from atlas.telemetry import (
    DEFAULT_LEDGER,
    append_ledger,
    ledger_entry,
    ledger_totals,
    read_ledger,
    render_ledger_report_md,
    render_token_report_md,
    summarize_usage,
)

logger = logging.getLogger("atlas")


def _live_ui(args: argparse.Namespace, enabled: bool) -> contextlib.AbstractContextManager[object]:
    """The live workflow UI around a run, or a no-op context when it is off."""
    if not enabled:
        return contextlib.nullcontext()
    from atlas.ui import LiveWorkflowUI

    return LiveWorkflowUI(
        port=args.ui_port,
        open_browser=not args.no_open,
        keep_open=bool(getattr(args, "ui_keep_open", False)),
    )


def _find_latest_run(runs_root: Path) -> Path:
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_root}")
    candidates = sorted(
        (
            d
            for d in runs_root.iterdir()
            if d.is_dir() and ((d / "tokens.json").is_file() or (d / "manifest.json").is_file())
        ),
        key=lambda p: p.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No run directories found in {runs_root}")
    return candidates[0]


def _load_token_summary(run_dir: Path) -> TokenUsageSummary:
    tokens_path = run_dir / "tokens.json"
    if tokens_path.is_file():
        return TokenUsageSummary.model_validate_json(tokens_path.read_text(encoding="utf-8"))
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return summarize_usage(manifest.get("model_calls", []))
    raise FileNotFoundError(f"Neither tokens.json nor manifest.json found in {run_dir}")


def _add_ledger_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--ledger",
        type=Path,
        default=Path(DEFAULT_LEDGER),
        help=f"append this run's token totals to a project ledger (default: {DEFAULT_LEDGER})",
    )
    p.add_argument("--no-ledger", action="store_true", help="do not write to the ledger")


def _add_clarify_and_e2e_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--clarify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="prompt interactively for researcher/spec clarifying questions (default: TTY auto)",
    )
    p.add_argument(
        "--answers",
        type=Path,
        default=None,
        help="JSON file mapping clarifying question text or 1-based index to answers",
    )
    p.add_argument(
        "--e2e-tests",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="generate authoritative black-box E2E product tests before build",
    )


def _verify_app_dir(from_run: Path | None) -> Path:
    """Product folder for `atlas verify`: the one the run built, else `app`."""
    if from_run is not None:
        try:
            manifest = json.loads((from_run / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
        recorded = manifest.get("app_dir") if isinstance(manifest, dict) else None
        if isinstance(recorded, str) and recorded.strip():
            return Path(recorded)
    return Path("app")


async def _confirm_on_tty(message: str) -> bool:
    """Yes/no question for terminal runs (e.g. before unloading a model Atlas didn't load)."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        answer = await asyncio.to_thread(input, f"{message} [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="atlas")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_last",
        action="store_true",
        help="resume the most recent interactive chat session for this folder",
    )
    parser.add_argument(
        "-r",
        "--resume",
        dest="resume",
        nargs="?",
        const="__PICK__",
        default=None,
        help="resume an interactive chat session by UUID (or pick interactively)",
    )
    parser.add_argument(
        "--conversation",
        dest="conversation_id",
        default=None,
        help="alias for --resume <session-id>",
    )
    parser.add_argument(
        "--model",
        dest="chat_model",
        default=None,
        help="chat driver (gemma, sonnet, opus, neon-medium, neon-high, or OpenRouter model)",
    )
    parser.add_argument(
        "--config",
        dest="top_config",
        type=Path,
        default=None,
        help="config path for interactive chat mode",
    )
    parser.add_argument(
        "--no-local-start",
        dest="top_no_local_start",
        action="store_true",
        help="skip automatic LM Studio / Ollama startup in chat mode",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        dest="one_shot_prompt",
        default=None,
        help="run a single non-interactive DIY prompt and exit",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    chat_parser = sub.add_parser(
        "chat", help="start or resume an interactive DIY chat & spec-build session"
    )
    chat_parser.add_argument("--model", dest="chat_model", default=None)
    chat_parser.add_argument("--config", type=Path, default=None)
    chat_parser.add_argument("--no-local-start", action="store_true")
    chat_parser.add_argument("-c", "--continue", dest="continue_last", action="store_true")
    chat_parser.add_argument("-r", "--resume", nargs="?", const="__PICK__", default=None)
    chat_parser.add_argument("--conversation", dest="conversation_id", default=None)
    chat_parser.add_argument("-p", "--prompt", dest="one_shot_prompt", default=None)

    plan_parser = sub.add_parser("plan", help="specification -> research -> plan")
    plan_parser.add_argument("spec", type=Path)
    plan_parser.add_argument("--out", type=Path, default=Path("runs"))
    plan_parser.add_argument("--config", type=Path, default=None)
    plan_parser.add_argument("--verbose", action="store_true")
    plan_parser.add_argument(
        "-q", "--quiet", action="store_true", help="suppress step-by-step progress output"
    )
    _add_ledger_args(plan_parser)
    _add_clarify_and_e2e_args(plan_parser)
    plan_parser.add_argument(
        "--ui",
        action="store_true",
        help="open the live workflow UI in your browser during planning",
    )
    plan_parser.add_argument(
        "--ui-port", type=int, default=0, help="port for the workflow UI (default: any free)"
    )
    plan_parser.add_argument(
        "--no-open",
        action="store_true",
        help="start the workflow UI but only print its URL instead of opening a browser",
    )
    plan_parser.add_argument(
        "--ui-keep-open",
        action="store_true",
        help="keep the workflow UI server open after completion until Ctrl+C",
    )

    build_parser = sub.add_parser(
        "build",
        aliases=["run"],
        help="specification -> (plan) -> build app -> test/verify -> token report",
    )
    build_parser.add_argument("spec", type=Path)
    build_parser.add_argument(
        "--app-dir",
        type=Path,
        default=None,
        help="output directory for the built product (default: app/<spec-name>)",
    )
    build_parser.add_argument("--out", type=Path, default=Path("runs"))
    build_parser.add_argument("--config", type=Path, default=None)
    build_parser.add_argument("--skip-research", action="store_true")
    build_parser.add_argument("--clean", action="store_true")
    build_parser.add_argument("--max-fix-rounds", type=int, default=None)
    build_parser.add_argument("--report-out", type=Path, default=None)
    build_parser.add_argument(
        "--local-model",
        type=str,
        default=None,
        help="override explicit local model for workspace builder",
    )
    build_parser.add_argument(
        "--no-local-start",
        action="store_true",
        help="skip automatic LM Studio / Ollama startup before building",
    )
    build_parser.add_argument(
        "--from-run",
        type=Path,
        default=None,
        help="reuse parsed spec, clarifications, plan, and E2E tests from an earlier run dir",
    )
    build_parser.add_argument("--verbose", action="store_true")
    build_parser.add_argument(
        "-q", "--quiet", action="store_true", help="suppress step-by-step progress output"
    )
    _add_ledger_args(build_parser)
    _add_clarify_and_e2e_args(build_parser)
    build_parser.add_argument(
        "--ui",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="live workflow UI in your browser (default: on in an interactive terminal, "
        "off in CI and pipes)",
    )
    build_parser.add_argument(
        "--ui-port", type=int, default=0, help="port for the workflow UI (default: any free)"
    )
    build_parser.add_argument(
        "--no-open",
        action="store_true",
        help="start the workflow UI but only print its URL instead of opening a browser",
    )
    build_parser.add_argument(
        "--ui-keep-open",
        action="store_true",
        help="keep the workflow UI server open after completion until Ctrl+C",
    )

    ui_parser = sub.add_parser(
        "ui", help="open the workflow UI for a past or running run (replay from runs/<run-id>)"
    )
    ui_parser.add_argument(
        "run_dir", type=Path, nargs="?", default=None, help="run folder (default: newest)"
    )
    ui_parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    ui_parser.add_argument("--port", type=int, default=0)
    ui_parser.add_argument("--no-open", action="store_true", help="only print the URL")

    verify_parser = sub.add_parser(
        "verify", help="detect stack and run test/lint/build verification checks"
    )
    verify_parser.add_argument(
        "--app-dir",
        type=Path,
        default=None,
        help="product folder to verify (default: the run's folder with --from-run, else app)",
    )
    verify_parser.add_argument("--timeout", type=float, default=180.0)
    verify_parser.add_argument(
        "--product-contract",
        action="store_true",
        help="also run the README/DEPLOYMENT/test-suite product contract check",
    )
    verify_parser.add_argument(
        "--test-hygiene",
        action="store_true",
        help="also fail on skipped, empty or constant-only tests (`assert True`)",
    )
    verify_parser.add_argument(
        "--from-run",
        type=Path,
        default=None,
        help="run folder whose spec.json and e2e_tests.json enforce coverage and E2E integrity",
    )
    verify_parser.add_argument("--json", action="store_true")

    deploy_parser = sub.add_parser(
        "deploy-check",
        help="check a product is safe to containerize: Dockerfile hygiene, secret scan, smoke run",
    )
    deploy_parser.add_argument("product_dir", type=Path, help="product folder, e.g. app/<spec>")
    deploy_parser.add_argument(
        "--build", action="store_true", help="also build the image and run it once (needs docker)"
    )
    deploy_parser.add_argument("--image", default=None, help="image name:tag to build")
    deploy_parser.add_argument(
        "--smoke-arg",
        action="append",
        default=None,
        help="argument for the smoke run of a CLI image (repeatable; default: --help)",
    )
    deploy_parser.add_argument("--json", action="store_true")

    tokens_parser = sub.add_parser("tokens", help="show token usage and cost for a run")
    tokens_parser.add_argument("run_dir", type=Path, nargs="?", default=None)
    tokens_parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    tokens_parser.add_argument("--json", action="store_true")
    tokens_parser.add_argument(
        "--all", action="store_true", help="every recorded run, from the project ledger"
    )
    tokens_parser.add_argument("--ledger", type=Path, default=Path(DEFAULT_LEDGER))
    tokens_parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="show token usage for an interactive chat session UUID",
    )

    changes_parser = sub.add_parser(
        "changed-specs", help="list specs added or changed between two commits (used by CI)"
    )
    changes_parser.add_argument("--before", required=True)
    changes_parser.add_argument("--after", default="HEAD")
    changes_parser.add_argument("--repo", type=Path, default=Path("."))

    app_dir_parser = sub.add_parser(
        "app-dir", help="print default output directory for a spec (app/<spec-name>)"
    )
    app_dir_parser.add_argument("spec", type=Path)
    app_dir_parser.add_argument("--app-root", type=Path, default=Path("app"))

    val_parser = sub.add_parser("validate-config", help="validate config/models.yaml")
    val_parser.add_argument("--config", type=Path, default=None)

    doctor_parser = sub.add_parser(
        "doctor", help="check harness CLIs, live auth status, local daemons, and skills"
    )
    doctor_parser.add_argument("--config", type=Path, default=None)
    doctor_parser.add_argument("--live", action="store_true", help="run live local smoke check")
    doctor_parser.add_argument("--json", action="store_true")
    doctor_parser.add_argument(
        "--conformance",
        action="store_true",
        help="run five live probes against each configured harness (uses your subscriptions)",
    )

    detect_parser = sub.add_parser(
        "detect-local", help="probe local Ollama / LM Studio models and verify readiness"
    )
    detect_parser.add_argument("--config", type=Path, default=None)
    detect_parser.add_argument("--local-model", type=str, default=None)
    detect_parser.add_argument("--no-smoke-check", action="store_true")
    detect_parser.add_argument(
        "--ensure", action="store_true", help="auto-start LM Studio or Ollama"
    )
    detect_parser.add_argument("--json", action="store_true")

    sub.add_parser(
        "stop-local", help="stop or unload any local model server started by Atlas"
    )

    qdrant_parser = sub.add_parser(
        "qdrant", help="list or search local Qdrant vector collections"
    )
    qdrant_parser.add_argument("query", nargs="*", help="search query text")
    qdrant_parser.add_argument(
        "--collections", action="store_true", help="list live Qdrant collections"
    )
    qdrant_parser.add_argument("--collection", type=str, default=None)
    qdrant_parser.add_argument("--doc-type", type=str, default=None)
    qdrant_parser.add_argument("--client", type=str, default=None)
    qdrant_parser.add_argument("--limit", type=int, default=None)
    qdrant_parser.add_argument("--config", type=Path, default=None)

    brain_parser = sub.add_parser(
        "brain", help="search or read the Obsidian shared brain/wiki (open_brain)"
    )
    brain_parser.add_argument("query", nargs="*", help="search query text")
    brain_parser.add_argument(
        "--scope",
        choices=["all", "wiki", "machine", "human"],
        default="all",
    )
    brain_parser.add_argument(
        "--read", dest="read_path", type=str, default=None, help="read a relative note path"
    )
    brain_parser.add_argument("--start-line", type=int, default=1)
    brain_parser.add_argument("--end-line", type=int, default=200)
    brain_parser.add_argument("--limit", type=int, default=None)
    brain_parser.add_argument("--config", type=Path, default=None)

    gen_skill_parser = sub.add_parser(
        "generate-skill",
        aliases=["generate_skill"],
        help="generate an Agent Skill from a PDF, Markdown folder, or library short name",
    )
    gen_skill_parser.add_argument(
        "source",
        type=str,
        help="PDF path, Markdown/TXT file or folder, or short name in skill_gen.library_dirs",
    )
    gen_skill_parser.add_argument("--name", type=str, default=None, help="override skill slug")
    gen_skill_parser.add_argument("--out", type=Path, default=None, help="override output dir")
    gen_skill_parser.add_argument("--config", type=Path, default=None, help="YAML config path")
    sel_group = gen_skill_parser.add_mutually_exclusive_group()
    sel_group.add_argument(
        "--pages",
        type=str,
        default=None,
        help="PDF page range(s), e.g. 120-340 or 10-20,35",
    )
    sel_group.add_argument(
        "--sections",
        type=str,
        default=None,
        help="1-based unit numbers from preview, e.g. 2,4-6",
    )
    gen_skill_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="extract, detect structure, chunk, and print preview without calling models",
    )
    gen_skill_parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="skip interactive confirmation before model stages",
    )
    gen_skill_parser.add_argument(
        "--from-run",
        type=Path,
        default=None,
        help="resume model stages from an existing runs/<run-id> directory",
    )
    _add_ledger_args(gen_skill_parser)

    args = parser.parse_args()
    verbose = bool(getattr(args, "verbose", False))
    quiet = bool(getattr(args, "quiet", False))
    if verbose:
        log_level = logging.DEBUG
        log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    elif quiet:
        log_level = logging.WARNING
        log_format = "[%(asctime)s] %(levelname)s: %(message)s"
    else:
        log_level = logging.INFO
        log_format = "[%(asctime)s] %(message)s"
    logging.basicConfig(level=log_level, format=log_format, datefmt="%H:%M:%S")
    logging.getLogger("atlas").setLevel(log_level)
    for handler in logging.getLogger().handlers:
        if getattr(handler, "_atlas_cli", False) or (
            type(handler) is logging.StreamHandler
            and getattr(handler, "stream", None) is sys.stderr
        ):
            handler._atlas_cli = True  # type: ignore[attr-defined]
            handler.setLevel(log_level)
            handler.setFormatter(logging.Formatter(log_format, datefmt="%H:%M:%S"))
    # LiteLLM attaches StreamHandlers writing to sys.stdout; clear them so logs only go
    # through root stderr, and mute third-party HTTP/LLM INFO chatter unless --verbose.
    for name in (
        "LiteLLM",
        "LiteLLM Router",
        "LiteLLM Proxy",
        "litellm",
        "httpx",
        "httpcore",
        "openai",
        "anthropic",
    ):
        third_party = logging.getLogger(name)
        if name.lower().startswith("litellm"):
            third_party.handlers.clear()
            third_party.propagate = True
        third_party.setLevel(logging.DEBUG if verbose else logging.WARNING)

    show_ui = False
    if args.cmd in ("build", "run"):
        from atlas.ui import ui_enabled

        show_ui = ui_enabled(args.ui)
    elif args.cmd == "plan":
        show_ui = bool(args.ui)
    if show_ui and quiet:
        # The terminal stays quiet (its handler is at WARNING); the browser log still
        # needs the INFO progress lines.
        logging.getLogger("atlas").setLevel(logging.INFO)

    try:
        has_chat_flags = bool(
            getattr(args, "continue_last", False)
            or getattr(args, "resume", None) is not None
            or getattr(args, "conversation_id", None) is not None
            or getattr(args, "one_shot_prompt", None) is not None
            or getattr(args, "chat_model", None) is not None
        )
        if args.cmd == "chat" or args.cmd is None:
            if args.cmd is None and not has_chat_flags and not (
                sys.stdin.isatty() and sys.stdout.isatty()
            ):
                parser.print_help()
                sys.exit(2)
            from atlas.tui import run_headless_prompt, run_tui

            resume_target = getattr(args, "resume", None) or getattr(
                args, "conversation_id", None
            )
            cfg_arg = getattr(args, "config", None) or getattr(args, "top_config", None)
            no_local = bool(
                getattr(args, "no_local_start", False)
                or getattr(args, "top_no_local_start", False)
            )
            one_shot = getattr(args, "one_shot_prompt", None)
            if one_shot is not None:
                code = run_headless_prompt(
                    one_shot,
                    config_path=cfg_arg,
                    driver=getattr(args, "chat_model", None),
                    resume_id=resume_target,
                    continue_last=bool(getattr(args, "continue_last", False)),
                    no_local_start=no_local,
                )
            else:
                try:
                    code = run_tui(
                        config_path=cfg_arg,
                        driver=getattr(args, "chat_model", None),
                        resume_id=resume_target,
                        continue_last=bool(getattr(args, "continue_last", False)),
                        no_local_start=no_local,
                    )
                except KeyboardInterrupt:
                    # Ctrl+C before the chat loop is up (e.g. during local start-up).
                    print(file=sys.stderr)
                    code = 130
            sys.exit(code)
        elif args.cmd == "stop-local":
            for msg in asyncio.run(stop_local_brain()):
                print(msg)
        elif args.cmd == "qdrant":
            from atlas.knowledge import (
                KnowledgeConfig,
                format_qdrant_collections,
                format_qdrant_results,
                list_qdrant_collections,
                search_qdrant,
            )

            router = ModelRouter(resolve_chat_config(args.config))
            kcfg = KnowledgeConfig.from_dict(router.knowledge_config())
            query_txt = " ".join(args.query or []).strip()
            if args.collections or not query_txt:
                infos = asyncio.run(list_qdrant_collections(kcfg))
                print(format_qdrant_collections(infos))
            else:
                qdrant_res = asyncio.run(
                    search_qdrant(
                        query_txt,
                        kcfg,
                        collection=args.collection,
                        limit=args.limit,
                        doc_type=args.doc_type,
                        client_name=args.client,
                    )
                )
                print(format_qdrant_results(qdrant_res))
        elif args.cmd == "brain":
            from atlas.knowledge import (
                KnowledgeConfig,
                format_brain_results,
                read_brain_note,
                search_brain,
            )

            router = ModelRouter(resolve_chat_config(args.config))
            kcfg = KnowledgeConfig.from_dict(router.knowledge_config())
            if args.read_path:
                print(
                    read_brain_note(
                        args.read_path,
                        kcfg,
                        start_line=args.start_line,
                        end_line=args.end_line,
                    )
                )
            else:
                query_txt = " ".join(args.query or []).strip()
                if not query_txt:
                    brain_parser.print_help()
                    sys.exit(2)
                bres = search_brain(
                    query_txt, kcfg, scope=args.scope, limit=args.limit
                )
                print(format_brain_results(bres))
        elif args.cmd == "plan":
            interactive_clarify = (
                sys.stdin.isatty() if args.clarify is None else bool(args.clarify)
            )
            clarification_answers = load_answers_file(args.answers) if args.answers else None
            # The summary prints inside the block so `--ui-keep-open` shows it before waiting.
            with _live_ui(args, show_ui):
                out = asyncio.run(
                    run_plan(
                        args.spec,
                        args.out,
                        args.config,
                        ledger_path=None if args.no_ledger else args.ledger,
                        interactive_clarify=interactive_clarify,
                        clarification_answers=clarification_answers,
                        generate_e2e=args.e2e_tests,
                    )
                )
                summary = _load_token_summary(out)
                print(f"Plan written to {out / 'plan.md'}")
                print(
                    f"Tokens: {summary.total_tokens} total "
                    f"(prompt={summary.prompt_tokens}, completion={summary.completion_tokens}, "
                    f"calls={summary.total_calls})"
                )
        elif args.cmd in ("build", "run"):
            app_dir = (
                args.app_dir if args.app_dir is not None else default_app_dir(args.spec)
            )
            interactive_clarify = (
                sys.stdin.isatty() if args.clarify is None else bool(args.clarify)
            )
            clarification_answers = load_answers_file(args.answers) if args.answers else None
            if (
                sys.stdin.isatty()
                and sys.stdout.isatty()
                and not getattr(args, "no_local_start", False)
            ):
                try:
                    boot_router = ModelRouter(args.config)
                    bcfg = boot_router.backend_for("builder")
                    lb_cfg = boot_router.chat_config().get("local_bootstrap") or {}
                    lb_enabled = (
                        bool(lb_cfg.get("enabled", True))
                        if isinstance(lb_cfg, dict)
                        else True
                    )
                    if bcfg.get("type") == "local_harness" and lb_enabled:
                        asyncio.run(
                            ensure_local_brain(
                                bcfg,
                                lb_cfg if isinstance(lb_cfg, dict) else None,
                                on_status=lambda m: print(m, file=sys.stderr),
                                confirm_unload_fn=_confirm_on_tty,
                            )
                        )
                except Exception as exc:
                    logger.debug("Local bootstrap preflight skipped: %s", exc)
            with _live_ui(args, show_ui):
                out = asyncio.run(
                    run_build(
                        args.spec,
                        args.out,
                        app_dir,
                        config_path=args.config,
                        skip_research=args.skip_research,
                        clean_app_dir=args.clean,
                        max_fix_rounds=args.max_fix_rounds,
                        report_out=args.report_out,
                        ledger_path=None if args.no_ledger else args.ledger,
                        local_model=args.local_model,
                        interactive_clarify=interactive_clarify,
                        clarification_answers=clarification_answers,
                        generate_e2e=args.e2e_tests,
                        from_run=args.from_run,
                    )
                )
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                summary = _load_token_summary(out)
                print(f"Build status: {manifest['status']}")
                print(f"Product written to {app_dir}")
                print(f"Report written to {out / 'report.md'}")
                print(
                    f"Tokens: {summary.total_tokens} total "
                    f"(prompt={summary.prompt_tokens}, completion={summary.completion_tokens}, "
                    f"calls={summary.total_calls})"
                )
            if manifest.get("status") != "verified":
                sys.exit(1)
        elif args.cmd == "ui":
            from atlas.ui import serve_replay
            from atlas.ui.server import latest_run_dir

            run_dir = args.run_dir if args.run_dir is not None else latest_run_dir(args.runs_root)
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Run folder not found: {run_dir}")
            serve_replay(run_dir, port=args.port, open_browser=not args.no_open)
        elif args.cmd == "verify":
            if args.app_dir is None:
                args.app_dir = _verify_app_dir(args.from_run)
            resumed = _load_resumed_artifacts(args.from_run) if args.from_run is not None else None
            protected = (
                sorted(e2e_file_hashes(resumed[4].files))
                if resumed is not None and resumed[4] is not None
                else None
            )
            if protected:
                stack, checks = asyncio.run(
                    verify_app(args.app_dir, timeout_seconds=args.timeout, lint_exclude=protected)
                )
            else:
                stack, checks = asyncio.run(verify_app(args.app_dir, timeout_seconds=args.timeout))
            if resumed is not None:
                spec, _, _, _, e2e_suite = resumed
                functional_ids = [r.id for r in spec.requirements if r.kind == "functional"]
                if functional_ids:
                    checks.append(check_requirement_coverage(args.app_dir, functional_ids))
                if e2e_suite is not None:
                    checks.append(
                        check_e2e_tests(
                            args.app_dir,
                            [f.path for f in e2e_suite.files],
                            verifiable=e2e_suite.verifiable,
                            unverifiable_reason=e2e_suite.unverifiable_reason,
                            expected_hashes=e2e_file_hashes(e2e_suite.files),
                        )
                    )
            if args.product_contract:
                checks.append(check_product_contract(args.app_dir))
            if args.test_hygiene:
                checks.append(check_test_hygiene(args.app_dir, exclude=protected or ()))
            passed = bool(checks) and all(c.passed for c in checks)
            if args.json:
                print(
                    json.dumps(
                        {
                            "stack": stack,
                            "passed": passed,
                            "checks": [c.model_dump(mode="json") for c in checks],
                        },
                        indent=2,
                    )
                )
            else:
                print(f"App folder: {args.app_dir}")
                print(f"Stack: {stack}")
                for chk in checks:
                    badge = "PASS" if chk.passed else "FAIL"
                    print(f"[{badge}] {chk.name}: {chk.command} (exit={chk.exit_code})")
                    if not chk.passed and (chk.stderr or chk.stdout):
                        print(chk.stderr or chk.stdout)
            if not passed:
                sys.exit(1)
        elif args.cmd == "tokens" and args.session:
            from atlas.tui.session import SessionStore

            meta, _ = SessionStore().load_session(args.session)
            if args.json:
                print(meta.model_dump_json(indent=2))
            else:
                print(f"Session: {meta.session_id} ({meta.driver})")
                print(
                    f"Tokens: {meta.total_tokens} total "
                    f"(prompt={meta.prompt_tokens}, completion={meta.completion_tokens}, "
                    f"calls={meta.total_calls})"
                )
                if meta.cost_usd is not None:
                    print(f"Billed cost: ${meta.cost_usd:.6f}")
                if meta.api_cost_usd is not None:
                    print(f"API-equivalent est.: ~${meta.api_cost_usd:.4f}")
        elif args.cmd == "tokens" and args.all:
            entries = read_ledger(args.ledger)
            if args.json:
                print(json.dumps(ledger_totals(entries), indent=2))
            else:
                print(render_ledger_report_md(entries))
        elif args.cmd == "changed-specs":
            for path in changed_specs(args.repo, args.before, args.after):
                print(path)
        elif args.cmd == "app-dir":
            print(default_app_dir(args.spec, args.app_root).as_posix())
        elif args.cmd == "tokens":
            target_dir = (
                args.run_dir if args.run_dir is not None else _find_latest_run(args.runs_root)
            )
            summary = _load_token_summary(target_dir)
            if args.json:
                print(summary.model_dump_json(indent=2))
            else:
                print(render_token_report_md(summary))
        elif args.cmd == "validate-config":
            router = ModelRouter(args.config)
            print(f"Config valid: {router.path}")
            for warning in router.deprecated_model_warnings():
                print(f"  warning: {warning}")
            for warning in router.skill_gen_warnings():
                print(f"  warning: {warning}")
        elif args.cmd == "deploy-check":
            if not args.product_dir.is_dir():
                raise FileNotFoundError(f"Product folder not found: {args.product_dir}")
            deploy_report = run_deploy_check(
                args.product_dir,
                build=args.build,
                image=args.image,
                smoke_args=args.smoke_arg or ["--help"],
            )
            if args.json:
                print(json.dumps(deploy_report, indent=2))
            else:
                if deploy_report["passed"]:
                    print(f"Deploy check passed: {deploy_report['product_dir']}")
                else:
                    print(f"Deploy check FAILED: {deploy_report['product_dir']}")
                for label, key in (
                    ("problem", "problems"),
                    ("secret", "secrets"),
                    ("build", "build"),
                    ("warning", "warnings"),
                ):
                    for item in deploy_report.get(key) or []:
                        print(f"  [{label}] {item}")
            if not deploy_report["passed"]:
                sys.exit(1)
        elif args.cmd == "doctor":
            cfg_path = resolve_chat_config(args.config or getattr(args, "top_config", None))
            router = ModelRouter(cfg_path)
            doctor_kwargs: dict[str, Any] = {"live": args.live}
            if args.conformance:
                doctor_kwargs["conformance"] = True
            report = asyncio.run(run_doctor(router, **doctor_kwargs))
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(f"Config: {router.path}")
                print(f"Overall healthy: {report['healthy']}")
                for chk in report["checks"]:
                    ok = bool(chk.get("available")) and bool(chk.get("authenticated", True))
                    if chk["provider"] == "local_model_daemon":
                        ok = bool(chk.get("ready"))
                    badge = "OK" if ok else "FAIL"
                    ver = f" ({chk['version']})" if chk.get("version") else ""
                    auth_label = f" [auth={chk['auth_mode']}]" if chk.get("auth_mode") else ""
                    print(f"[{badge}] {chk['provider']}{ver}{auth_label}: {chk.get('details', '')}")
                    if chk.get("auth_source"):
                        print(f"       using {chk['auth_source']}")
                    if chk.get("env_override_warning"):
                        print(f"       WARNING: {chk['env_override_warning']}")
                    if not ok and chk.get("login_hint"):
                        print(f"       hint: {chk['login_hint']}")
                    if "role_isolation" in chk:
                        print(
                            "       role calls isolated with "
                            f"{chk['role_isolation']} (no CLAUDE.md, plugins, hooks)"
                            if chk["role_isolation"]
                            else "       WARNING: this Claude Code has no --safe-mode; role "
                            "calls can read CLAUDE.md files and your plugins. Update it."
                        )
                for name, probes in (report.get("conformance") or {}).items():
                    print(f"Conformance: {name}")
                    for probe in probes:
                        mark = "PASS" if probe["passed"] else "FAIL"
                        print(
                            f"  [{mark}] {probe['probe']} ({probe['latency_ms']:.0f} ms) "
                            f"{probe['detail']}"
                        )
                whoami = report.get("whoami") or []
                if whoami:
                    print("Credentials in this shell (masked):")
                    for item in whoami:
                        print(f"  {item['source']}")
                skills_info = report.get("skills") or {}
                if skills_info.get("configured"):
                    resolved = ", ".join(skills_info.get("resolved") or []) or "(none)"
                    print(f"Skills allowlist resolved: {resolved}")
                term = report.get("terminal") or {}
                if term:
                    term_name = term.get("term_program") or term.get("term") or "unknown"
                    print(
                        f"Terminal: {term_name} · {term.get('color_depth')} · "
                        f"clipboard={term.get('clipboard')} · editor={term.get('editor')}"
                    )
                    for hint in term.get("hints") or []:
                        print(f"  hint: {hint}")
            if not report["healthy"]:
                sys.exit(1)
        elif args.cmd == "detect-local":
            router = ModelRouter(args.config)
            builder_cfg = router.backend_for("builder")
            if getattr(args, "ensure", False):
                boot = asyncio.run(
                    ensure_local_brain(
                        builder_cfg,
                        router.chat_config().get("local_bootstrap"),
                        require_smoke_check=not args.no_smoke_check,
                        on_status=None if args.json else print,
                        confirm_unload_fn=None if args.json else _confirm_on_tty,
                    )
                )
                if args.json:
                    print(boot.model_dump_json(indent=2))
                elif not boot.ready:
                    print(boot.reason)
                if not boot.ready:
                    sys.exit(1)
                return
            explicit = args.local_model or builder_cfg.get("local_model")
            providers = builder_cfg.get("local_providers") or {
                "ollama": DEFAULT_OLLAMA_URL,
                "lm_studio": DEFAULT_LM_STUDIO_URL,
            }
            res = asyncio.run(
                resolve_local_model(
                    explicit_model=str(explicit) if explicit else None,
                    providers=providers,
                    require_tool_smoke_check=not args.no_smoke_check,
                    **local_resolution_kwargs(builder_cfg),
                )
            )
            if args.json:
                print(res.model_dump_json(indent=2))
            else:
                print(res.reason)
                for cand in res.candidates:
                    size_label = (
                        f"{cand.parameter_size_b:g}B" if cand.parameter_size_b else "?B"
                    )
                    flags = []
                    if cand.loaded:
                        flags.append("loaded")
                    if cand.tool_smoke_passed is True:
                        flags.append("smoke=ok")
                    elif cand.tool_smoke_passed is False:
                        flags.append("smoke=fail")
                    if res.selected and res.selected.name == cand.name:
                        flags.append("SELECTED")
                    suffix = f" [{', '.join(flags)}]" if flags else ""
                    print(f"  - {cand.provider}: {cand.name} ({size_label}){suffix}")
                for name, why in res.rejected.items():
                    print(f"  rejected {name}: {why}")
            if res.selected is None:
                sys.exit(1)
        elif args.cmd in ("generate-skill", "generate_skill"):
            cfg_path = resolve_chat_config(args.config or getattr(args, "top_config", None))
            router = ModelRouter(cfg_path)
            preview_report = build_preview(
                args.source,
                router_cfg=router.cfg,
                config_path=router.path,
                skills_cfg=router.skills_config(),
                name_override=args.name,
                out_dir=args.out,
                pages=args.pages,
                sections=args.sections,
                from_run=args.from_run,
            )
            print(format_preview(preview_report))
            if preview_report.blocking_errors:
                sys.exit(1)
            if args.dry_run:
                return
            if not args.yes and not asyncio.run(
                _confirm_on_tty(f"Generate skill '{preview_report.suggested_slug}'?")
            ):
                print("Cancelled.")
                return
            started_at = datetime.now(UTC).isoformat()
            result = asyncio.run(
                run_skill_gen_pipeline(
                    preview_report,
                    router=router,
                    from_run=args.from_run,
                    on_progress=print,
                )
            )
            sg_cfg, _ = load_skill_gen_config(router.cfg)
            src_res = resolve_source(args.source, sg_cfg.library_dirs)
            src_resolved = src_res.path or Path(args.source)
            installed_dir, val_report = install_skill(
                result,
                destination=Path(preview_report.destination),
                skills_cfg=router.skills_config(),
                source_path=src_resolved,
                skill_gen_cfg=sg_cfg,
            )
            for warn in val_report.warnings:
                print(f"WARN [{warn.code}] {warn.path}: {warn.message}")

            usage_obj = TokenUsageSummary.model_validate(
                result.usage_summary or summarize_usage([])
            )
            if not args.no_ledger:
                entry = ledger_entry(
                    run_id=Path(result.run_dir).name,
                    mode="generate-skill",
                    # The source as given (folder or file), not the folder's first file.
                    spec_path=source_display_path(src_resolved.resolve(), src_res.library_root),
                    status="installed" if val_report.passed else "validation_failed",
                    summary=usage_obj,
                    created_at=started_at,
                    completed_at=datetime.now(UTC).isoformat(),
                )
                append_ledger(args.ledger, entry)

            if not val_report.passed:
                for err in val_report.errors:
                    print(
                        f"ERROR [{err.code}] {err.path}: {err.message}",
                        file=sys.stderr,
                    )
                sys.exit(1)

            chat_skills = list((router.skills_config().get("by_role") or {}).get("chat") or [])
            print(
                f"Installed skill: {installed_dir} "
                f"(run: {result.run_dir}; chunks: {result.resumed_chunks} resumed, "
                f"{result.new_chunks} distilled; billed=${result.spend.billed_cost_usd:.4f}, "
                f"api_eq=${result.spend.api_equivalent_cost_usd:.4f})"
            )
            print("\nAdd these lines to config/harness.yaml to enable in chat:")
            print(
                format_activation_yaml(
                    preview_report.suggested_slug, existing_chat_skills=chat_skills
                )
            )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
