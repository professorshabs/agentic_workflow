import argparse
import asyncio
import importlib
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from atlas import __version__

DEFAULT_LEDGER = "usage/ledger.jsonl"

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "run_doctor": ("atlas.harnesses", "run_doctor"),
    "ensure_local_brain": ("atlas.local_bootstrap", "ensure_local_brain"),
    "stop_local_brain": ("atlas.local_bootstrap", "stop_local_brain"),
    "DEFAULT_LM_STUDIO_URL": ("atlas.local_models", "DEFAULT_LM_STUDIO_URL"),
    "DEFAULT_OLLAMA_URL": ("atlas.local_models", "DEFAULT_OLLAMA_URL"),
    "local_resolution_kwargs": ("atlas.local_models", "local_resolution_kwargs"),
    "resolve_local_model": ("atlas.local_models", "resolve_local_model"),
    "ModelRouter": ("atlas.router", "ModelRouter"),
    "resolve_chat_config": ("atlas.config_loader", "resolve_chat_config"),
    "TokenUsageSummary": ("atlas.schemas", "TokenUsageSummary"),
    "build_preview": ("atlas.skill_gen", "build_preview"),
    "format_activation_yaml": ("atlas.skill_gen", "format_activation_yaml"),
    "format_preview": ("atlas.skill_gen", "format_preview"),
    "install_skill": ("atlas.skill_gen", "install_skill"),
    "load_skill_gen_config": ("atlas.skill_gen", "load_skill_gen_config"),
    "resolve_source": ("atlas.skill_gen", "resolve_source"),
    "run_skill_gen_pipeline": ("atlas.skill_gen", "run_skill_gen_pipeline"),
    "source_display_path": ("atlas.skill_gen", "source_display_path"),
    "append_ledger": ("atlas.telemetry", "append_ledger"),
    "filter_ledger_by_workspace": ("atlas.telemetry", "filter_ledger_by_workspace"),
    "ledger_entry": ("atlas.telemetry", "ledger_entry"),
    "ledger_totals": ("atlas.telemetry", "ledger_totals"),
    "read_ledger": ("atlas.telemetry", "read_ledger"),
    "render_ledger_report_md": ("atlas.telemetry", "render_ledger_report_md"),
    "render_token_report_md": ("atlas.telemetry", "render_token_report_md"),
    "summarize_usage": ("atlas.telemetry", "summarize_usage"),
    "default_ledger_path": ("atlas.state_paths", "default_ledger_path"),
    "check_product_contract": ("atlas.verify", "check_product_contract"),
    "check_test_hygiene": ("atlas.verify", "check_test_hygiene"),
    "verify_app": ("atlas.verify", "verify_app"),
    "update_atlas": ("atlas.installer", "update_atlas"),
    "uninstall_atlas": ("atlas.installer", "uninstall_atlas"),
    "default_atlas_home": ("atlas.installer", "default_atlas_home"),
    "install_skill_pack": ("atlas.skill_packs", "install_skill_pack"),
    "update_skill_pack": ("atlas.skill_packs", "update_skill_pack"),
    "remove_skill_pack": ("atlas.skill_packs", "remove_skill_pack"),
    "sync_skill_packs": ("atlas.skill_packs", "sync_skill_packs"),
    "export_skill_pack": ("atlas.skill_packs", "export_skill_pack"),
    "read_packs_manifest": ("atlas.skill_packs", "read_packs_manifest"),
    "discover_skills": ("atlas.skills", "discover_skills"),
    "check_skill_requires": ("atlas.skills", "check_skill_requires"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_ATTRS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def _cli_attr(name: str) -> Any:
    """Resolve an attribute via this module so test monkeypatches on `atlas.cli.*` apply."""
    return getattr(sys.modules[__name__], name)

logger = logging.getLogger("atlas")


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


def _load_token_summary(run_dir: Path) -> Any:
    summary_cls = _cli_attr("TokenUsageSummary")
    tokens_path = run_dir / "tokens.json"
    if tokens_path.is_file():
        return summary_cls.model_validate_json(tokens_path.read_text(encoding="utf-8"))
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return _cli_attr("summarize_usage")(manifest.get("model_calls", []))
    raise FileNotFoundError(f"Neither tokens.json nor manifest.json found in {run_dir}")


def _add_ledger_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help=(
            "append this run's token totals to a ledger file "
            "(default: ~/.atlas/usage/ledger.jsonl)"
        ),
    )
    p.add_argument("--no-ledger", action="store_true", help="do not write to the ledger")


async def _confirm_on_tty(message: str) -> bool:
    """Yes/no question for terminal runs (e.g. before unloading a model Atlas didn't load)."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        answer = await asyncio.to_thread(input, f"{message} [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


def _find_checkout_dotenv(module_file: Path) -> Path | None:
    """`.env` of the Atlas source checkout that `module_file` (`src/atlas/cli.py`) lives in."""
    root = module_file.resolve().parents[2]
    if not ((root / "pyproject.toml").is_file() and (root / "src" / "atlas").is_dir()):
        return None  # an installed copy (site-packages / ~/.atlas/runtime): no checkout
    env = root / ".env"
    return env if env.is_file() else None


def _checkout_dotenv_path() -> Path | None:
    return _find_checkout_dotenv(Path(__file__))


def _load_env_files() -> None:
    """Shell environment, then the Atlas checkout's `.env`, then `~/.atlas/.env`.

    Never the `.env` of the folder Atlas runs in: that belongs to the project being worked
    on (often a cloned repository), and values such as `ANTHROPIC_BASE_URL` or `HTTPS_PROXY`
    would redirect Atlas's and the harnesses' requests, credentials included.
    """
    for env_file in (_checkout_dotenv_path(), Path.home() / ".atlas" / ".env"):
        if env_file is not None and env_file.is_file():
            load_dotenv(env_file, override=False)


def main() -> None:
    _load_env_files()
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
        help=(
            "chat driver (gemma, any Claude Code model like sonnet/opus/haiku/fable, "
            "any AGY model like neon-medium/neon-high/carbon/hydrogen/orchestrator, "
            "or an OpenRouter model as openrouter/<id>)"
        ),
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
    parser.add_argument(
        "--output-format",
        dest="output_format",
        choices=["text", "json", "stream-json"],
        default="text",
        help="output format for non-interactive -p prompts (default: text)",
    )
    parser.add_argument(
        "--worktree",
        dest="worktree",
        action="store_true",
        help="run chat session inside an isolated git worktree",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    chat_parser = sub.add_parser(
        "chat", help="start or resume an interactive Lungisi (Atlas) CLI session"
    )
    chat_parser.add_argument("--model", dest="chat_model", default=None)
    chat_parser.add_argument("--config", type=Path, default=None)
    chat_parser.add_argument("--no-local-start", action="store_true")
    chat_parser.add_argument("-c", "--continue", dest="continue_last", action="store_true")
    chat_parser.add_argument("-r", "--resume", nargs="?", const="__PICK__", default=None)
    chat_parser.add_argument("--conversation", dest="conversation_id", default=None)
    chat_parser.add_argument("-p", "--prompt", dest="one_shot_prompt", default=None)
    chat_parser.add_argument(
        "--output-format",
        dest="output_format",
        choices=["text", "json", "stream-json"],
        default="text",
        help="output format for non-interactive -p prompts (default: text)",
    )
    chat_parser.add_argument(
        "--worktree",
        dest="worktree",
        action="store_true",
        help="run chat session inside an isolated git worktree",
    )

    verify_parser = sub.add_parser(
        "verify", help="detect stack and run test/lint/build verification checks"
    )
    verify_parser.add_argument(
        "--app-dir",
        type=Path,
        default=Path("."),
        help="project folder to verify (default: current directory)",
    )
    verify_parser.add_argument("--timeout", type=float, default=180.0)
    verify_parser.add_argument(
        "--product-contract",
        action="store_true",
        help="also run the README/test-suite standalone contract check",
    )
    verify_parser.add_argument(
        "--test-hygiene",
        action="store_true",
        help="also fail on skipped, empty or constant-only tests (`assert True`)",
    )
    verify_parser.add_argument("--json", action="store_true")

    tokens_parser = sub.add_parser("tokens", help="show token usage and cost for a run or session")
    tokens_parser.add_argument("run_dir", type=Path, nargs="?", default=None)
    tokens_parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    tokens_parser.add_argument("--json", action="store_true")
    tokens_parser.add_argument(
        "--all", action="store_true", help="every recorded run, from the usage ledger"
    )
    tokens_parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="path to a ledger JSONL file (default: ~/.atlas/usage/ledger.jsonl)",
    )
    tokens_parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="filter `--all` ledger entries to a single workspace folder",
    )
    tokens_parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="show token usage for an interactive chat session UUID",
    )

    val_parser = sub.add_parser(
        "validate-config", help="validate config/models.yaml or harness.yaml"
    )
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
    doctor_parser.add_argument(
        "--reap",
        action="store_true",
        help="terminate any stale background harness process groups recorded by prior runs",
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

    skills_parser = sub.add_parser(
        "skills", help="install, sync, update, list, remove, or export portable skill packs"
    )
    skills_sub = skills_parser.add_subparsers(dest="skills_cmd", required=True)
    sk_inst = skills_sub.add_parser("install", help="install a skill pack from git or local path")
    sk_inst.add_argument("source", help="owner/repo[@ref], git URL, or local directory")
    sk_inst.add_argument("--ref", default=None, help="git tag, branch, or commit SHA")
    sk_inst.add_argument("--name", default=None, help="local pack name override")

    sk_sync = skills_sub.add_parser("sync", help="sync pinned packs listed in skills.packs")
    sk_sync.add_argument("--config", type=Path, default=None)

    sk_list = skills_sub.add_parser("list", help="list installed packs and discovered skills")
    sk_list.add_argument("--config", type=Path, default=None)
    sk_list.add_argument("--json", action="store_true")

    sk_upd = skills_sub.add_parser("update", help="update an installed pack to a pinned ref")
    sk_upd.add_argument("name", help="installed pack name")
    sk_upd_grp = sk_upd.add_mutually_exclusive_group()
    sk_upd_grp.add_argument("--ref", default=None, help="target git tag, branch, or commit SHA")
    sk_upd_grp.add_argument(
        "--latest", action="store_true", help="update to the remote default branch"
    )

    sk_rm = skills_sub.add_parser("remove", help="remove an installed skill pack")
    sk_rm.add_argument("name", help="installed pack name")

    sk_exp = skills_sub.add_parser("export", help="export a skills folder as a plugin repo")
    sk_exp.add_argument("src_dir", type=Path, help="source skills folder (left untouched)")
    sk_exp.add_argument("--out", dest="out_dir", type=Path, required=True, help="output directory")
    sk_exp.add_argument("--name", default="atlas-skills", help="plugin/package name")
    sk_exp.add_argument("--version", default="0.1.0", help="plugin version string")
    sk_exp.add_argument(
        "--include-external",
        action="store_true",
        help="also bundle symlinks pointing into external plugin folders",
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

    update_parser = sub.add_parser(
        "update", help="update standalone Atlas / Lungisi runtime from GitHub Releases"
    )
    update_parser.add_argument("--version", type=str, default=None, help="target tag (e.g. v0.2.1)")
    update_parser.add_argument(
        "--channel", choices=["stable", "nightly"], default=None
    )
    update_parser.add_argument("--repo", type=str, default=None, help="GitHub owner/repo")

    uninstall_parser = sub.add_parser(
        "uninstall", help="remove standalone Atlas / Lungisi binaries and runtime"
    )
    uninstall_parser.add_argument(
        "--purge",
        action="store_true",
        help="also delete ~/.atlas sessions, usage ledger, config, and .env",
    )
    uninstall_parser.add_argument("--yes", "-y", action="store_true", help="skip confirmation")
    uninstall_parser.add_argument("--bin-dir", type=Path, default=None)

    sub.add_parser("_approval-mcp", help=argparse.SUPPRESS)

    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # LiteLLM attaches StreamHandlers writing to sys.stdout; clear them so logs only go
    # through root stderr, and mute third-party HTTP/LLM INFO chatter.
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
        third_party.setLevel(logging.WARNING)

    try:
        has_chat_flags = bool(
            getattr(args, "continue_last", False)
            or getattr(args, "resume", None) is not None
            or getattr(args, "conversation_id", None) is not None
            or getattr(args, "one_shot_prompt", None) is not None
            or getattr(args, "chat_model", None) is not None
            or bool(getattr(args, "worktree", False))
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
            wt_flag = bool(getattr(args, "worktree", False))
            if one_shot is not None:
                code = run_headless_prompt(
                    one_shot,
                    config_path=cfg_arg,
                    driver=getattr(args, "chat_model", None),
                    resume_id=resume_target,
                    continue_last=bool(getattr(args, "continue_last", False)),
                    no_local_start=no_local,
                    output_format=str(getattr(args, "output_format", "text") or "text"),
                    use_worktree=wt_flag,
                )
            else:
                try:
                    code = run_tui(
                        config_path=cfg_arg,
                        driver=getattr(args, "chat_model", None),
                        resume_id=resume_target,
                        continue_last=bool(getattr(args, "continue_last", False)),
                        no_local_start=no_local,
                        use_worktree=wt_flag,
                    )
                except KeyboardInterrupt:
                    # Ctrl+C before the chat loop is up (e.g. during local start-up).
                    print(file=sys.stderr)
                    code = 130
            sys.exit(code)
        elif args.cmd == "stop-local":
            for msg in asyncio.run(_cli_attr("stop_local_brain")()):
                print(msg)
        elif args.cmd == "qdrant":
            from atlas.knowledge import (
                KnowledgeConfig,
                format_qdrant_collections,
                format_qdrant_results,
                list_qdrant_collections,
                search_qdrant,
            )

            router = _cli_attr("ModelRouter")(_cli_attr("resolve_chat_config")(args.config))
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

            router = _cli_attr("ModelRouter")(_cli_attr("resolve_chat_config")(args.config))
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
        elif args.cmd == "verify":
            stack, checks = asyncio.run(
                _cli_attr("verify_app")(args.app_dir, timeout_seconds=args.timeout)
            )
            if args.product_contract:
                checks.append(_cli_attr("check_product_contract")(args.app_dir))
            if args.test_hygiene:
                checks.append(_cli_attr("check_test_hygiene")(args.app_dir))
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
            ledger_path = (
                args.ledger if args.ledger is not None else _cli_attr("default_ledger_path")()
            )
            entries = _cli_attr("read_ledger")(ledger_path)
            has_env_ledger = bool(os.environ.get("ATLAS_LEDGER_FILE", "").strip())
            used_legacy = False
            if args.ledger is None and not has_env_ledger and not entries:
                legacy_root = (args.project if args.project is not None else Path.cwd()).resolve()
                legacy_path = legacy_root / DEFAULT_LEDGER
                if (
                    not legacy_path.is_symlink()
                    and not legacy_path.parent.is_symlink()
                    and legacy_path.is_file()
                ):
                    try:
                        if legacy_path.resolve().is_relative_to(legacy_root):
                            entries = _cli_attr("read_ledger")(legacy_path)
                            used_legacy = bool(entries)
                    except OSError:
                        pass
            if args.project is not None and not used_legacy:
                entries = _cli_attr("filter_ledger_by_workspace")(entries, args.project)
            if args.json:
                print(json.dumps(_cli_attr("ledger_totals")(entries), indent=2))
            else:
                print(_cli_attr("render_ledger_report_md")(entries))
        elif args.cmd == "tokens":
            target_dir = (
                args.run_dir if args.run_dir is not None else _find_latest_run(args.runs_root)
            )
            summary = _load_token_summary(target_dir)
            if args.json:
                print(summary.model_dump_json(indent=2))
            else:
                print(_cli_attr("render_token_report_md")(summary))
        elif args.cmd == "validate-config":
            router = _cli_attr("ModelRouter")(args.config)
            print(f"Config valid: {router.path}")
            for warning in router.deprecated_model_warnings():
                print(f"  warning: {warning}")
            for warning in router.skill_gen_warnings():
                print(f"  warning: {warning}")
        elif args.cmd == "doctor":
            if getattr(args, "reap", False):
                from atlas.harnesses.process_group import reap_stale_pids

                reaped_count = reap_stale_pids()
                if not args.json:
                    print(f"Reaped stale harness process groups: {reaped_count}")
            cfg_path = _cli_attr("resolve_chat_config")(
                args.config or getattr(args, "top_config", None)
            )
            router = _cli_attr("ModelRouter")(cfg_path)
            doctor_kwargs: dict[str, Any] = {"live": args.live}
            if args.conformance:
                doctor_kwargs["conformance"] = True
            report = asyncio.run(_cli_attr("run_doctor")(router, **doctor_kwargs))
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
                    if chk.get("version_warning"):
                        print(f"       WARNING: {chk['version_warning']}")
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
                    for ps in skills_info.get("packs_status") or []:
                        if ps.get("status") != "synced":
                            print(
                                f"  WARNING skill pack '{ps.get('name')}': {ps.get('status')}"
                            )
                    for sk, miss in (skills_info.get("missing_requires") or {}).items():
                        print(f"  WARNING skill '{sk}' missing: {', '.join(miss)}")
                term = report.get("terminal") or {}
                if term:
                    term_name = term.get("term_program") or term.get("term") or "unknown"
                    print(
                        f"Terminal: {term_name} · {term.get('color_depth')} · "
                        f"clipboard={term.get('clipboard')} · editor={term.get('editor')}"
                    )
                    for hint in term.get("hints") or []:
                        print(f"  hint: {hint}")
                usage_windows = report.get("usage_windows") or []
                if usage_windows:
                    print("Usage windows:")
                    for win in usage_windows:
                        reset = f" (resets {win['resets_at']})" if win.get("resets_at") else ""
                        print(f"  {win['provider']}:{win['label']} {win['pct']:.1f}%{reset}")
            if not report["healthy"]:
                sys.exit(1)
        elif args.cmd == "detect-local":
            router = _cli_attr("ModelRouter")(args.config)
            builder_cfg = router.backend_for("builder")
            if getattr(args, "ensure", False):
                boot = asyncio.run(
                    _cli_attr("ensure_local_brain")(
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
                "ollama": _cli_attr("DEFAULT_OLLAMA_URL"),
                "lm_studio": _cli_attr("DEFAULT_LM_STUDIO_URL"),
            }
            res = asyncio.run(
                _cli_attr("resolve_local_model")(
                    explicit_model=str(explicit) if explicit else None,
                    providers=providers,
                    require_tool_smoke_check=not args.no_smoke_check,
                    **_cli_attr("local_resolution_kwargs")(builder_cfg),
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
            cfg_path = _cli_attr("resolve_chat_config")(
                args.config or getattr(args, "top_config", None)
            )
            router = _cli_attr("ModelRouter")(cfg_path)
            preview_report = _cli_attr("build_preview")(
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
            print(_cli_attr("format_preview")(preview_report))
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
                _cli_attr("run_skill_gen_pipeline")(
                    preview_report,
                    router=router,
                    from_run=args.from_run,
                    on_progress=print,
                )
            )
            sg_cfg, _ = _cli_attr("load_skill_gen_config")(router.cfg)
            src_res = _cli_attr("resolve_source")(args.source, sg_cfg.library_dirs)
            src_resolved = src_res.path or Path(args.source)
            installed_dir, val_report = _cli_attr("install_skill")(
                result,
                destination=Path(preview_report.destination),
                skills_cfg=router.skills_config(),
                source_path=src_resolved,
                skill_gen_cfg=sg_cfg,
            )
            for warn in val_report.warnings:
                print(f"WARN [{warn.code}] {warn.path}: {warn.message}")

            usage_obj = _cli_attr("TokenUsageSummary").model_validate(
                result.usage_summary or _cli_attr("summarize_usage")([])
            )
            if not args.no_ledger:
                ledger_path = (
                    args.ledger if args.ledger is not None else _cli_attr("default_ledger_path")()
                )
                entry = _cli_attr("ledger_entry")(
                    run_id=Path(result.run_dir).name,
                    mode="generate-skill",
                    # The source as given (folder or file), not the folder's first file.
                    spec_path=_cli_attr("source_display_path")(
                        src_resolved.resolve(), src_res.library_root
                    ),
                    status="installed" if val_report.passed else "validation_failed",
                    summary=usage_obj,
                    created_at=started_at,
                    completed_at=datetime.now(UTC).isoformat(),
                    workspace=str(Path.cwd().resolve()),
                )
                _cli_attr("append_ledger")(ledger_path, entry)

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
                _cli_attr("format_activation_yaml")(
                    preview_report.suggested_slug, existing_chat_skills=chat_skills
                )
            )
        elif args.cmd == "skills":
            if args.skills_cmd == "install":
                rec = _cli_attr("install_skill_pack")(
                    args.source, ref=args.ref, name=args.name
                )
                print(
                    f"Installed skill pack '{rec['name']}' "
                    f"(version={rec.get('version') or 'n/a'}, skills={len(rec['skills'])})"
                )
            elif args.skills_cmd == "sync":
                cfg_path = _cli_attr("resolve_chat_config")(args.config)
                router = _cli_attr("ModelRouter")(cfg_path)
                packs_cfg = list(router.skills_config().get("packs") or [])
                if not packs_cfg:
                    print("No skills.packs configured.")
                else:
                    for row in _cli_attr("sync_skill_packs")(packs_cfg):
                        print(f"[{row['status']}] {row['name']} (ref={row.get('ref') or 'HEAD'})")
            elif args.skills_cmd == "list":
                cfg_path = _cli_attr("resolve_chat_config")(args.config)
                router = _cli_attr("ModelRouter")(cfg_path)
                scfg = router.skills_config()
                packs = _cli_attr("read_packs_manifest")()
                sources = list(scfg.get("sources") or ["~/.atlas/skills"])
                allow = list(scfg["allowlist"]) if "allowlist" in scfg else None
                discovered = _cli_attr("discover_skills")(sources, allowlist=allow)
                missing_req = _cli_attr("check_skill_requires")(discovered)
                if args.json:
                    print(
                        json.dumps(
                            {
                                "packs": packs,
                                "skills": sorted(discovered.keys()),
                                "missing_requires": missing_req,
                            },
                            indent=2,
                        )
                    )
                else:
                    if not packs:
                        print("No managed skill packs installed.")
                    for pname, prec in sorted(packs.items()):
                        count = len(prec.get("skills", []))
                        print(
                            f"- {pname}: ref={prec.get('ref') or 'HEAD'} "
                            f"ver={prec.get('version') or 'n/a'} skills={count}"
                        )
                    if discovered:
                        names_str = ", ".join(sorted(discovered))
                        print(f"Discovered skills ({len(discovered)}): {names_str}")
                    for sk, miss in sorted(missing_req.items()):
                        print(f"  missing for '{sk}': {', '.join(miss)}")
            elif args.skills_cmd == "update":
                rec = _cli_attr("update_skill_pack")(
                    args.name, ref=args.ref, latest=args.latest
                )
                sha = (rec.get("commit") or "")[:8]
                print(
                    f"Updated skill pack '{rec['name']}' "
                    f"(version={rec.get('version') or 'n/a'}, commit={sha})"
                )
            elif args.skills_cmd == "remove":
                removed_ok = _cli_attr("remove_skill_pack")(args.name)
                print(
                    f"Removed skill pack '{args.name}'."
                    if removed_ok
                    else f"Skill pack '{args.name}' is not installed."
                )
            elif args.skills_cmd == "export":
                summary = _cli_attr("export_skill_pack")(
                    args.src_dir,
                    args.out_dir,
                    name=args.name,
                    version=args.version,
                    include_external=args.include_external,
                )
                print(
                    f"Exported {len(summary['exported'])} skill(s) to {summary['out_dir']} "
                    f"(skipped external: {len(summary['skipped_external'])})."
                )
                skipped_sensitive = summary.get("skipped_sensitive") or []
                if skipped_sensitive:
                    print(
                        f"Skipped sensitive path(s) ({len(skipped_sensitive)}): "
                        + ", ".join(skipped_sensitive)
                    )
                print(f"Publish with:\n  {summary['publish_hint']}")
        elif args.cmd == "update":
            manifest = _cli_attr("update_atlas")(
                version=args.version, channel=args.channel, repo=args.repo
            )
            if manifest.get("unchanged"):
                print(f"Atlas {manifest['version']} is already installed; nothing to do.")
            else:
                print(
                    f"Updated Atlas to {manifest['version']} ({manifest['method']}) "
                    f"in {manifest['bin_dir']}"
                )
        elif args.cmd == "uninstall":
            if args.purge and not args.yes:
                target_home = _cli_attr("default_atlas_home")()
                if not asyncio.run(
                    _confirm_on_tty(
                        f"Delete Atlas home '{target_home}' including sessions and config?"
                    )
                ):
                    print(
                        "Cancelled. Pass --yes to confirm --purge non-interactively.",
                        file=sys.stderr,
                    )
                    sys.exit(1)
            removed = _cli_attr("uninstall_atlas")(bin_dir=args.bin_dir, purge=args.purge)
            if not removed:
                print("Nothing to uninstall.")
            else:
                for path in removed:
                    print(f"Removed {path}")
        elif args.cmd == "_approval-mcp":
            from atlas.harnesses.approval_mcp import main as _approval_mcp_main

            _approval_mcp_main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
