"""Tests for #5 UX polish (`AskUserQuestion`, color quantization) and `DEFAULT_AGY_MAX_RULES`."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.styles import Style
from rich.console import Console

from atlas.engine.policy import (
    DEFAULT_AGY_MAX_RULES,
    agy_sensitive_read_deny_rules,
    make_harness_approver,
)
from atlas.harnesses.approval_bridge import ApprovalBridge, ApprovalDecision, ApprovalRequest
from atlas.harnesses.approval_mcp import ask_atlas
from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import (
    BUILTIN_THEMES,
    BrandIdentity,
    ColorDepth,
    detect_color_depth,
    quantize_color,
    quantize_rich_markup,
    quantize_theme,
    resolve_theme,
    rich_color_to_ptk,
)
from atlas.tui.pickers import picker_accent_style
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.ui_helpers import build_prompt_spec
from atlas.tui.ui_port import ScriptedUI


def _make_session(
    tmp_path: Path, *, ui: ScriptedUI, color_system: str | None = "truecolor"
) -> AtlasInteractiveSession:
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    if not cfg.exists():
        cfg.write_text(
            "roles:\n  parser: [m]\n  builder: [m]\n"
            "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
            encoding="utf-8",
        )
    store = SessionStore(tmp_path / "sessions")
    meta = store.create_session(cwd=repo, driver="gemma", permissions="ask")
    console = Console(
        file=StringIO(),
        width=100,
        force_terminal=color_system is not None,
        no_color=color_system is None,
        color_system=color_system,  # type: ignore[arg-type]
    )
    return AtlasInteractiveSession(
        workspace=repo,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
        ui=ui,
    )


# ---------------------------------------------------------------------------
# 1. AskUserQuestion interactive picker + ApprovalBridge updatedInput
# ---------------------------------------------------------------------------


async def test_ask_user_question_single_select_round_trip_via_approval_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = ScriptedUI(picks=["PostgreSQL"])
    sess = _make_session(tmp_path, ui=ui)
    handler = make_harness_approver(sess._make_toolkit(), who="Sonnet")
    q_input = {
        "questions": [
            {
                "header": "Database",
                "question": "Which database should we use?",
                "options": [
                    {"label": "SQLite", "description": "Single local file"},
                    {"label": "PostgreSQL", "description": "Full server"},
                ],
                "multiSelect": False,
            }
        ]
    }
    async with ApprovalBridge(handler) as bridge:
        monkeypatch.setenv("ATLAS_APPROVAL_SOCKET", str(bridge.socket_path))
        monkeypatch.setenv("ATLAS_APPROVAL_TOKEN", bridge.token)
        answer = await asyncio.to_thread(
            ask_atlas, {"tool_name": "AskUserQuestion", "input": q_input, "tool_use_id": "tu-1"}
        )
    assert answer["behavior"] == "allow"
    assert answer["updatedInput"]["questions"] == q_input["questions"]
    assert answer["updatedInput"]["answers"] == {"Which database should we use?": "PostgreSQL"}


async def test_ask_user_question_other_multiselect_and_freetext(tmp_path: Path) -> None:
    ui = ScriptedUI(
        picks=["__atlas_other__"],
        answers=["DuckDB", "Explain trade-offs first"],
        multi_picks=[["Lint", "Tests"]],
    )
    sess = _make_session(tmp_path, ui=ui)
    handler = make_harness_approver(sess._make_toolkit(), who="Sonnet")
    req = ApprovalRequest(
        tool_name="AskUserQuestion",
        input={
            "questions": [
                {
                    "header": "DB",
                    "question": "Pick a database",
                    "options": [{"label": "SQLite"}],
                    "multiSelect": False,
                },
                {
                    "header": "Checks",
                    "question": "Which checks?",
                    "options": [{"label": "Lint"}, {"label": "Tests"}, {"label": "Build"}],
                    "multiSelect": True,
                },
                {"question": "Any extra instructions?"},
            ]
        },
    )
    dec = await handler(req)
    assert dec.allow is True
    assert dec.updated_input is not None
    assert dec.updated_input["answers"] == {
        "Pick a database": "DuckDB",
        "Which checks?": "Lint, Tests",
        "Any extra instructions?": "Explain trade-offs first",
    }


async def test_ask_user_question_cancel_headless_malformed_and_missing_hook(
    tmp_path: Path,
) -> None:
    # Cancelled by user
    sess_cancel = _make_session(tmp_path, ui=ScriptedUI(picks=[None]))
    handler_cancel = make_harness_approver(sess_cancel._make_toolkit(), who="Sonnet")
    q = {"questions": [{"question": "Continue?", "options": [{"label": "Yes"}]}]}
    dec_cancel = await handler_cancel(ApprovalRequest("AskUserQuestion", q))
    assert dec_cancel.allow is False and "cancelled" in dec_cancel.message.lower()

    # Headless / non-interactive
    sess_hl = _make_session(tmp_path, ui=ScriptedUI(interactive=False))
    handler_hl = make_harness_approver(sess_hl._make_toolkit(), who="Sonnet")
    dec_hl = await handler_hl(ApprovalRequest("AskUserQuestion", q))
    assert dec_hl.allow is False

    # Malformed input (including non-strings, string bool, and duplicate trimmed questions)
    for bad in (
        {},
        {"questions": []},
        {"questions": [{"question": ""}]},
        {"questions": "nope"},
        {"questions": [{"question": 123}]},
        {"questions": [{"question": "Q?", "multiSelect": "false"}]},
        {"questions": [{"question": "Q?", "options": [{"label": 1}]}]},
        {"questions": [{"question": "Same"}, {"question": "  Same  "}]},
    ):
        dec_bad = await handler_cancel(ApprovalRequest("AskUserQuestion", bad))
        assert dec_bad.allow is False and "questions" in dec_bad.message.lower()

    # Whitespace-trimmed question keys match updatedInput["questions"]
    sess_trim = _make_session(tmp_path, ui=ScriptedUI(answers=["trimmed ok"]))
    handler_trim = make_harness_approver(sess_trim._make_toolkit(), who="Sonnet")
    dec_trim = await handler_trim(
        ApprovalRequest("AskUserQuestion", {"questions": [{"question": "  Trim me?  "}]})
    )
    assert dec_trim.allow is True and dec_trim.updated_input is not None
    assert dec_trim.updated_input["questions"][0]["question"] == "Trim me?"
    assert dec_trim.updated_input["answers"] == {"Trim me?": "trimmed ok"}

    # Minimal ApprovalTarget without ask_user_questions
    class _MinimalTarget:
        permission_mode = "ask"
        workspace = tmp_path
        commands_run: list[str] = []

        def resolve_edit_target(self, raw_path: str) -> tuple[Path, Path, str]:
            raise ValueError(raw_path)

        async def confirm_action(self, action: str, title: str, preview: str) -> bool:
            return False

        async def confirm_command(self, cmd: str, *, title: str | None = None) -> bool:
            return False

        async def confirm_web(self, title: str, target: str) -> bool:
            return False

        def record_mutation(self, label: str) -> None:
            return None

    dec_missing = await make_harness_approver(_MinimalTarget(), who="Sonnet")(
        ApprovalRequest("AskUserQuestion", q)
    )
    assert dec_missing.allow is False and "cannot display" in dec_missing.message.lower()


async def test_ask_user_question_open_prompt_pauses_bridge_timer() -> None:
    gate = asyncio.Event()

    async def slow_handler(_req: ApprovalRequest) -> ApprovalDecision:
        await gate.wait()
        return ApprovalDecision(True, updated_input={"answers": {"q": "a"}})

    async with ApprovalBridge(slow_handler) as bridge:
        task = asyncio.create_task(bridge._decide(ApprovalRequest("AskUserQuestion", {})))
        await asyncio.sleep(0.08)
        paused = bridge.paused_seconds()
        assert paused >= 0.05
        gate.set()
        dec = await task
        assert dec.allow is True and dec.updated_input == {"answers": {"q": "a"}}
        assert bridge.waiting_seconds >= 0.05


# ---------------------------------------------------------------------------
# 2. Terminal color depth detection & quantization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"NO_COLOR": "1", "COLORTERM": "truecolor"}, "none"),
        ({"TERM": "dumb", "COLORTERM": "truecolor"}, "none"),
        ({"COLORTERM": "truecolor"}, "truecolor"),
        ({"COLORTERM": "24bit"}, "truecolor"),
        ({"TERM_PROGRAM": "Apple_Terminal", "TERM": "xterm-256color"}, "256"),
        (
            {"TERM_PROGRAM": "Apple_Terminal", "COLORTERM": "truecolor", "TERM": "xterm-256color"},
            "256",
        ),
        ({"TERM_PROGRAM": "Ghostty"}, "truecolor"),
        ({"KITTY_WINDOW_ID": "1"}, "truecolor"),
        ({"KITTY_WINDOW_ID": "1", "TERM": "tmux-256color"}, "256"),
        ({"TERM": "xterm-256color"}, "256"),
        ({"TERM": "xterm-direct"}, "truecolor"),
        ({"TERM": "xterm"}, "16"),
    ],
)
def test_detect_color_depth(env: dict[str, str], expected: ColorDepth) -> None:
    assert detect_color_depth(env) == expected


def test_quantize_color_theme_markup_and_ptk_styles() -> None:
    samples = ("#4ca32a", "#d99b38", "#3b82f6", "#111111")
    depths: tuple[ColorDepth, ...] = ("truecolor", "256", "16", "none")

    for hex_color in samples:
        assert quantize_color(hex_color, "truecolor") == hex_color
        c256 = quantize_color(hex_color, "256")
        assert c256.startswith("color(") and c256.endswith(")")
        idx = int(c256[6:-1])
        assert 16 <= idx <= 255
        c16 = quantize_color(hex_color, "16")
        assert c16 and not c16.startswith("#")
        assert quantize_color(hex_color, "none") == ""

    # Named ANSI colors pass through untouched (except `none`)
    assert quantize_color("green", "256") == "green"
    assert quantize_color("yellow", "16") == "yellow"
    assert quantize_color("green", "none") == ""
    # Hue-first ANSI-16 mapping keeps Lungisi green `#4ca32a` as `green` (not `yellow`)
    assert quantize_color("#4ca32a", "16") == "green"

    # Quantized Rich tokens convert cleanly for prompt_toolkit without raising
    brand = BrandIdentity()
    for depth in depths:
        q_theme = quantize_theme(BUILTIN_THEMES["lungisi-dark"], depth)
        accent_style = picker_accent_style(q_theme)
        Style.from_dict({"picked": accent_style})
        _, prompt_style = build_prompt_spec(brand, interactive_color=True, theme=q_theme)
        assert prompt_style is not None
        assert rich_color_to_ptk("bright_green") == "ansibrightgreen"
        assert rich_color_to_ptk("color(7)") == "ansiwhite"
        assert rich_color_to_ptk("color(15)") == "ansibrightwhite"
        if depth == "none":
            assert q_theme.code_theme == "none"
            assert q_theme.accent_primary == ""

    row = "[#d89632]▄[/][#4ca32a on #1e5210]▀[/]"
    assert quantize_rich_markup(row, "truecolor") == row
    assert "#" not in quantize_rich_markup(row, "256") and "color(" in quantize_rich_markup(
        row, "256"
    )
    assert "#" not in quantize_rich_markup(row, "16") and "color(" not in quantize_rich_markup(
        row, "16"
    )
    assert quantize_rich_markup(row, "none") == "▄▀"

    # resolve_theme honors explicit color_depth while keeping default unquantized
    assert resolve_theme("lungisi-dark").accent_primary == "#4ca32a"
    assert resolve_theme("lungisi-dark", color_depth="256").accent_primary.startswith("color(")


def test_renderer_clamps_color_depth_and_renders_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setenv("TERM", "xterm-256color")

    brand = BrandIdentity()
    for console_sys, expected_depth in (
        ("truecolor", "truecolor"),
        ("256", "256"),
        ("standard", "16"),
    ):
        con = Console(
            file=StringIO(),
            width=80,
            force_terminal=True,
            color_system=console_sys,  # type: ignore[arg-type]
        )
        ren = TUIRenderer(brand, con)
        assert ren.color_depth == expected_depth
        ren.render_banner(
            driver_label="Sonnet",
            config_path="config/harness.yaml",
            cwd=Path("/tmp/demo"),
            permissions="ask",
            supervisors_label="on request",
            session_id="abc12345",
        )
        assert "Lungisi" in con.file.getvalue()


async def test_slash_theme_reports_color_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
    monkeypatch.delenv("COLORTERM", raising=False)
    sess = _make_session(tmp_path, ui=ScriptedUI(), color_system="256")
    await sess.handle_slash("theme", ["lungisi-dark"], "lungisi-dark")
    out = sess.renderer.console.file.getvalue()
    assert "depth=256" in out


# ---------------------------------------------------------------------------
# 3. DEFAULT_AGY_MAX_RULES == 1000
# ---------------------------------------------------------------------------


def test_default_agy_max_rules_avoids_collapsing_150_multi_env_apps(tmp_path: Path) -> None:
    assert DEFAULT_AGY_MAX_RULES == 1000
    ws = tmp_path / "monorepo"
    for i in range(150):
        app_dir = ws / f"app_{i:03d}"
        app_dir.mkdir(parents=True)
        (app_dir / ".env").write_text(f"KEY={i}\n", encoding="utf-8")
        (app_dir / ".env.local").write_text(f"LOCAL={i}\n", encoding="utf-8")
        (app_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")

    warnings: list[str] = []
    rules = agy_sensitive_read_deny_rules(ws, on_warning=warnings.append)
    # All 300 .env* files get individual deny rules without collapsing any app dir
    assert len(rules) == 300
    assert warnings == []
    assert all(r.endswith(".env)") or r.endswith(".env.local)") for r in rules)
    # JSON-serializable check
    assert len(json.loads(json.dumps(rules))) == 300
