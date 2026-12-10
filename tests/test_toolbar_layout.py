"""The bar under the prompt is laid out like agy's footer: the folder and Atlas's badges on the
left, and mode · model · effort on their own at the right ("auto · Gemini 4 Neon · high").
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rich.console import Console

from atlas.router import ModelRouter
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.tui.ui_helpers import format_bottom_toolbar


def _bar(**kw: Any) -> str:
    args: dict[str, Any] = {
        "permissions": "ask",
        "plan_next": False,
        "driver": "sonnet",
        "ctx_pct": 3,
        "branch": None,
        "stashed": False,
        "bg_count": 0,
        "multiline": False,
        "width": 100,
        "use_unicode": True,
        "folder": "tmp",
        "trusted": True,
        "effort": "medium",
    }
    args.update(kw)
    return format_bottom_toolbar(**args)


def _split(line: str) -> tuple[str, str]:
    """The left group and the right group, separated by a run of padding."""
    left, right = re.split(r" {3,}", line.strip(), maxsplit=1)
    return left, right


def test_mode_model_and_effort_sit_on_their_own_at_the_right() -> None:
    line = _bar()
    left, right = _split(line)
    assert right == "ask · sonnet · medium"
    assert left.startswith("tmp (trusted)")
    assert "3% ctx" in left and "? shortcuts" in left
    assert "medium" not in left and "sonnet" not in left
    assert len(line) == 99  # flush right, one column spare so the terminal never wraps


def test_agy_shows_its_own_level_like_agy_does() -> None:
    _left, right = _split(_bar(permissions="auto-edit", driver="Gemini 4 Neon", effort="high"))
    assert right == "auto-edit · Gemini 4 Neon · high"


def test_models_without_levels_show_mode_and_model_only() -> None:
    _left, right = _split(_bar(driver="gemma", effort=None))
    assert right == "ask · gemma"


def test_plan_next_is_the_mode_shown() -> None:
    _left, right = _split(_bar(plan_next=True))
    assert right == "plan (next) · sonnet · medium"


def test_a_user_status_line_follows_the_badges_and_the_right_group_stays() -> None:
    line = _bar(width=140, status_line_override="cpu 12%")
    left, right = _split(line)
    assert left.endswith("? shortcuts · cpu 12%")
    assert right == "ask · sonnet · medium"


def test_narrow_terminals_keep_model_and_effort() -> None:
    line = _bar(width=48, branch="very-long-branch-name", stashed=True, bg_count=1)
    assert len(line) <= 48
    assert "sonnet" in line and "medium" in line and "ask" in line


def test_plain_terminals_use_bars() -> None:
    _left, right = _split(_bar(use_unicode=False))
    assert right == "ask | sonnet | medium"


def test_the_session_toolbar_ends_with_mode_model_effort(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="sonnet", permissions="ask")
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), Console(width=120)),
    )
    line = re.sub(r" [·|] ", " · ", sess._prompt_toolbar_text().splitlines()[-1])
    assert line.rstrip().endswith("ask · Claude Sonnet 5.5 · medium")
    assert line.lstrip().startswith("proj")
