"""`/model`, `--model` and saved sessions only take models Atlas can run.

Before: `/model so` switched the chat model to "so", which was then sent to LiteLLM as an
OpenRouter id and failed with "LLM Provider NOT provided" on the next message.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from atlas.router import ModelRouter
from atlas.tui import app as app_module
from atlas.tui.app import AtlasInteractiveSession, _prepare_session
from atlas.tui.branding import BrandIdentity
from atlas.tui.models import AGY_FALLBACK_MODELS, unknown_model_message
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
    "chat:\n  driver: sonnet\n"
)


@pytest.fixture(autouse=True)
def _no_agy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Never run the real `agy models`; count the look-ups."""
    calls: list[int] = []

    async def _discover(*_a: Any, **_kw: Any) -> list[Any]:
        calls.append(1)
        return list(AGY_FALLBACK_MODELS)

    monkeypatch.setattr(app_module, "discover_available_harness_models", _discover)
    return calls


# -- the rule ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "gemma",
        "sonnet",
        "opus",
        "neon",
        "neon-high",
        "carbon-low",
        "gemini-4-neon-medium",
        "claude-opus-5-5-high",
        "claude-sonnet-4-6",
        "claude:my-model",
        "agy:some-model",
        "openrouter/anthropic/claude-sonnet-5.5",
    ],
)
def test_known_models_are_accepted(name: str) -> None:
    assert unknown_model_message(name) is None


def test_an_unknown_name_is_refused_with_a_suggestion() -> None:
    msg = unknown_model_message("so")
    assert msg is not None
    assert "`so`" in msg
    assert "sonnet" in msg


def test_a_typo_suggests_the_close_name() -> None:
    msg = unknown_model_message("sonet")
    assert msg is not None and "sonnet" in msg


@pytest.mark.parametrize("name", ["", "  ", "openrouter/", "acp:nope"])
def test_empty_or_incomplete_names_are_refused(name: str) -> None:
    assert unknown_model_message(name) is not None


def test_a_provider_path_without_openrouter_points_at_openrouter() -> None:
    msg = unknown_model_message("anthropic/claude-sonnet-5.5")
    assert msg is not None
    assert "openrouter/anthropic/claude-sonnet-5.5" in msg


def test_an_agy_model_from_agy_models_is_accepted() -> None:
    assert unknown_model_message("gpt-oss-120b", extra_agy_models=["gpt-oss-120b"]) is None


# -- /model -----------------------------------------------------------------------------------


def _session(tmp_path: Path, driver: str = "sonnet") -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(CFG, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver=driver, permissions="ask")
    console = Console(record=True, width=200)
    sess = AtlasInteractiveSession(
        workspace=ws, router=ModelRouter(cfg_path), store=store, meta=meta,
        brand=BrandIdentity(), renderer=TUIRenderer(BrandIdentity(), console),
    )
    sess._interactive = False
    return sess, console


async def test_slash_model_refuses_an_unknown_name(tmp_path: Path) -> None:
    sess, console = _session(tmp_path)
    assert await sess.handle_slash("model", ["so"], "so") == "continue"
    out = console.export_text()
    assert "Switched chat driver" not in out
    assert "no model called `so`" in out
    assert "sonnet" in out
    assert sess.meta.driver == "sonnet"
    saved, _ = sess.store.load_session(sess.meta.session_id)
    assert saved.driver == "sonnet"


async def test_slash_model_still_switches_to_a_known_name(tmp_path: Path) -> None:
    sess, console = _session(tmp_path)
    await sess.handle_slash("model", ["opus"], "opus")
    assert sess.meta.driver == "opus"
    assert "Switched chat driver to 'Claude Opus 5.5'" in console.export_text()


async def test_slash_model_checks_agy_models_before_refusing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_agy: list[int]
) -> None:
    """A name that only `agy models` lists is looked up once before it is refused."""
    from atlas.tui import models as models_module

    monkeypatch.setattr(models_module, "_DISCOVERED_AGY_CACHE", None)
    sess, _console = _session(tmp_path)
    await sess.handle_slash("model", ["so"], "so")
    assert _no_agy == [1]


async def test_slash_model_accepts_gemma_in_any_case(tmp_path: Path) -> None:
    sess, _console = _session(tmp_path)
    sess.bootstrap_result = type("B", (), {"ready": True})()  # LM Studio already up
    await sess.handle_slash("model", ["Gemma"], "Gemma")
    assert sess.meta.driver == "gemma"


# -- --model and saved sessions ---------------------------------------------------------------


async def _prepare(tmp_path: Path, **kw: Any) -> Any:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(CFG, encoding="utf-8")
    store = kw.pop("store", None) or SessionStore(root=tmp_path / "sessions")
    console = Console(record=True, width=200)
    result = await _prepare_session(
        workspace=ws.resolve(),
        config_path=cfg_path,
        driver_override=kw.pop("driver_override", None),
        resume_id=kw.pop("resume_id", None),
        continue_last=kw.pop("continue_last", False),
        no_local_start=True,
        renderer=TUIRenderer(BrandIdentity(), console),
        store=store,
    )
    return result, console


async def test_cli_model_flag_refuses_an_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no model called `so`"):
        await _prepare(tmp_path, driver_override="so")


async def test_cli_model_flag_accepts_a_known_name(tmp_path: Path) -> None:
    (_router, meta, _entries, _boot), _console = await _prepare(tmp_path, driver_override="opus")
    assert meta.driver == "opus"


async def test_a_saved_session_with_an_unknown_model_falls_back(tmp_path: Path) -> None:
    """The session saved with `so` before this fix resumes on the configured model."""
    store = SessionStore(root=tmp_path / "sessions")
    ws = (tmp_path / "ws")
    ws.mkdir()
    old = store.create_session(cwd=ws.resolve(), driver="so", permissions="ask")
    (_router, meta, _entries, _boot), console = await _prepare(
        tmp_path, store=store, resume_id=old.session_id
    )
    assert meta.driver == "sonnet"  # chat.driver in the config
    out = console.export_text()
    assert "`so`" in out and "sonnet" in out


async def test_config_chat_driver_normalizes_gemma_case(tmp_path: Path) -> None:
    """`chat.driver: Gemma` in YAML normalizes to lowercase `gemma` just like `--model Gemma`."""
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(CFG.replace("driver: sonnet", "driver: Gemma"), encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    console = Console(record=True, width=200)
    _router, meta, _entries, _boot = await _prepare_session(
        workspace=ws.resolve(),
        config_path=cfg_path,
        driver_override=None,
        resume_id=None,
        continue_last=False,
        no_local_start=True,
        renderer=TUIRenderer(BrandIdentity(), console),
        store=store,
    )
    assert meta.driver == "gemma"

    # A resumed session previously saved with `"Gemma"` is normalized too.
    old = store.create_session(cwd=ws.resolve(), driver="Gemma", permissions="ask")
    _router2, resumed, _entries2, _boot2 = await _prepare_session(
        workspace=ws.resolve(),
        config_path=cfg_path,
        driver_override=None,
        resume_id=old.session_id,
        continue_last=False,
        no_local_start=True,
        renderer=TUIRenderer(BrandIdentity(), console),
        store=store,
    )
    assert resumed.driver == "gemma"
