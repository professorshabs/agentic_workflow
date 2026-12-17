"""Leftovers of the 2026-12-14 remediation plan (Neon), closed on 2026-12-17.

- Task 1.4: the check lint reports a real environment and missing credentials separately.
- Phase 7 follow-ups (2026-12-15 review): `switch_model` rejects an unknown effort before
  changing anything; `ScriptedUI` answers picks with the production picker's own parser and
  fails a test that runs out of scripted answers (unless `strict=False`).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.tui.pickers import PickerOption, select_option
from atlas.tui.plan_check_lint import lint_check_command_split
from atlas.tui.ui_port import ScriptedUI


def test_lint_reports_a_real_environment_and_missing_credentials_together() -> None:
    blocking, advisory = lint_check_command_split("DEPLOY_ENV=prod aws s3 ls")
    assert advisory == []
    assert len(blocking) == 2
    assert any("real environment" in issue for issue in blocking)
    assert any("credentials" in issue for issue in blocking)
    # One problem still gives one message.
    assert len(lint_check_command_split("DEPLOY_ENV=prod pytest tests/e2e")[0]) == 1
    assert len(lint_check_command_split("AWS_PROFILE=dev aws s3 ls")[0]) == 1


def _session(tmp_path: Path) -> Any:
    from atlas.router import ModelRouter
    from atlas.tui import app as app_mod
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

    ws = tmp_path / "repo"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="sonnet", permissions="ask")
    return app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(
            BrandIdentity(), Console(file=io.StringIO(), no_color=True, width=160)
        ),
    )


async def test_switch_model_with_an_unknown_effort_changes_nothing(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    before = (sess.meta.driver, sess.meta.effort)
    assert await sess.switch_model("opus", effort="ultra", validate=False) is False
    assert (sess.meta.driver, sess.meta.effort) == before
    out = sess.renderer.console.file.getvalue()
    assert "Effort is one of" in out and "Switched" not in out

    assert await sess.switch_model("opus", effort="high", validate=False) is True
    assert (sess.meta.driver, sess.meta.effort) == ("opus", "high")


_OPTIONS = [PickerOption(f"v{i}", f"Label {i}") for i in range(1, 26)] + [PickerOption("y", "Why")]
_SHORTCUTS = {"y": "missing", "n": "v3"}


@pytest.mark.parametrize(
    "reply", ["1", "20", "21", "26", "0", "v7", "LABEL 9", "n", "y", "nope", ""]
)
async def test_scripted_ui_parses_picks_exactly_like_the_real_picker(reply: str) -> None:
    async def ask(_prompt: str) -> str:
        return reply

    real = await select_option(
        "Pick",
        _OPTIONS,
        console=Console(file=io.StringIO()),
        ask_fn=ask,
        interactive=False,
        shortcuts=_SHORTCUTS,
    )
    scripted = await ScriptedUI(picks=[reply]).pick_option("Pick", _OPTIONS, shortcuts=_SHORTCUTS)
    assert (scripted.value if scripted else None) == (real.value if real else None)


async def test_strict_scripted_ui_fails_when_it_runs_out_of_answers() -> None:
    ui = ScriptedUI(confirms=[True])  # strict by default
    assert await ui.confirm_yes_no("first?") is True
    with pytest.raises(AssertionError, match="second"):
        await ui.confirm_yes_no("second?")
    with pytest.raises(AssertionError, match="name"):
        await ScriptedUI().ask("name?")
    with pytest.raises(AssertionError, match="Pick"):
        await ScriptedUI().pick_option("Pick", _OPTIONS)
    # `strict=False`: an empty queue answers with the default.
    assert await ScriptedUI(strict=False).confirm_yes_no("q") is False
