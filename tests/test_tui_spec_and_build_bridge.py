"""Offline tests for `@specs/` resolution, Sonnet spec drafting, and `/build` bridge."""

from __future__ import annotations

import json
import threading

import pytest

from atlas.harnesses.base import HarnessError, HarnessInvocationResult
from atlas.pipeline.clarify import ClarificationCancelledError, clarify_with_user
from atlas.schemas import ClarificationItem
from atlas.tui import build_view
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer
from atlas.tui.spec_writer import (
    GeneratedSpec,
    draft_spec_with_harness,
    next_available_spec_path,
    resolve_existing_spec,
    validate_spec_markdown,
    write_spec_file,
)

VALID_SPEC_MD = """# Bookmark Manager

A lightweight local CLI bookmark manager.

## Users and use cases
- Developers saving and searching CLI links.

## Functional requirements
1. Add bookmarks with URL and tags.
2. Search bookmarks offline.

## Constraints
- Python 3.11+, SQLite stdlib only.

## Acceptance criteria
- [ ] `pytest` passes offline.

## Out of scope
- Cloud sync.
"""


def test_resolve_existing_spec_enforces_specs_containment(tmp_path):
    specs = tmp_path / "specs"
    specs.mkdir()
    target = specs / "demo.md"
    target.write_text("# Demo\n", encoding="utf-8")
    outside = tmp_path / "secret.md"
    outside.write_text("# Secret\n", encoding="utf-8")

    assert resolve_existing_spec(tmp_path, "@specs/demo.md") == target.resolve()
    assert resolve_existing_spec(tmp_path, "demo") == target.resolve()

    with pytest.raises(ValueError, match="escapes"):
        resolve_existing_spec(tmp_path, "@specs/../secret.md")


def test_validate_spec_markdown_and_no_overwrite(tmp_path):
    assert validate_spec_markdown(VALID_SPEC_MD) == []
    missing = validate_spec_markdown("# Tiny\nJust some text\n")
    assert "functional requirements" in missing

    p1 = tmp_path / "specs" / "app.md"
    write_spec_file(p1, VALID_SPEC_MD)
    with pytest.raises(FileExistsError):
        write_spec_file(p1, VALID_SPEC_MD, overwrite=False)

    alt = next_available_spec_path(tmp_path, "app")
    assert alt.name == "app-v2.md"


class _FakeSpecClaude:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def run_structured(self, **kwargs) -> HarnessInvocationResult:
        del kwargs
        if self.fail:
            raise HarnessError("claude unavailable")
        spec = GeneratedSpec(slug="bookmark-cli", title="Bookmark CLI", markdown=VALID_SPEC_MD)
        return HarnessInvocationResult(
            text=spec.model_dump_json(),
            used_model="sonnet",
            harness="claude_code",
            auth_mode="subscription",
            cost_source="subscription",
        )


class _FakeSpecAgy:
    async def run_structured(self, **kwargs) -> HarnessInvocationResult:
        del kwargs
        spec = GeneratedSpec(slug="bookmark-cli", title="Bookmark CLI", markdown=VALID_SPEC_MD)
        return HarnessInvocationResult(
            text=spec.model_dump_json(),
            used_model="gemini-4-neon-medium",
            harness="agy",
            auth_mode="cached_login",
        )


async def test_draft_spec_sonnet_primary_and_neon_medium_fallback(tmp_path):
    (tmp_path / "specs").mkdir()
    spec, inv, notice = await draft_spec_with_harness(
        description="Build bookmark CLI",
        workspace=tmp_path,
        claude_adapter=_FakeSpecClaude(),  # type: ignore[arg-type]
        agy_adapter=_FakeSpecAgy(),  # type: ignore[arg-type]
    )
    assert notice is None
    assert inv.harness == "claude_code"
    assert spec.slug == "bookmark-cli"

    spec2, inv2, notice2 = await draft_spec_with_harness(
        description="Build bookmark CLI",
        workspace=tmp_path,
        claude_adapter=_FakeSpecClaude(fail=True),  # type: ignore[arg-type]
        agy_adapter=_FakeSpecAgy(),  # type: ignore[arg-type]
    )
    assert notice2 is not None and "Neon Medium fallback" in notice2
    assert inv2.harness == "agy"
    assert spec2.slug == "bookmark-cli"


def test_clarify_propagates_cancellation():
    items = [ClarificationItem(question="DB choice?", source="spec")]

    def cancel_ask(_msg: str) -> str:
        raise ClarificationCancelledError("user cancelled")

    with pytest.raises(ClarificationCancelledError):
        clarify_with_user(items, ask_fn=cancel_ask, interactive=True)


async def test_build_view_bridges_clarify_and_cancel(monkeypatch, tmp_path):
    spec = tmp_path / "specs" / "demo.md"
    spec.parent.mkdir()
    spec.write_text(VALID_SPEC_MD, encoding="utf-8")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )

    async def fake_run_build(spec_path, runs_out, app_dir, **kwargs):
        del spec_path, app_dir
        ask_fn = kwargs["ask_fn"]
        ans = ask_fn("Which DB?")
        assert ans == "sqlite"
        rdir = runs_out / "run-1"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "manifest.json").write_text(json.dumps({"status": "verified"}), encoding="utf-8")
        return rdir

    monkeypatch.setattr(build_view, "run_build", fake_run_build)
    renderer = TUIRenderer(BrandIdentity())
    async def answer_sqlite(_q: str) -> str:
        return "sqlite"

    async def never_cancel() -> bool:
        return False

    async def always_cancel() -> bool:
        return True

    rdir, _, status = await build_view.run_build_from_chat(
        spec_path=spec,
        config_path=cfg,
        workspace=tmp_path,
        renderer=renderer,
        ask_fn=answer_sqlite,
        confirm_cancel_fn=never_cancel,
    )
    assert status == "verified"
    assert rdir is not None and rdir.name == "run-1"

    # Cancellation path via ask_fn KeyboardInterrupt
    async def fake_run_build_cancel(spec_path, runs_out, app_dir, **kwargs):
        del spec_path, runs_out, app_dir
        kwargs["ask_fn"]("Which DB?")
        return tmp_path / "never"

    monkeypatch.setattr(build_view, "run_build", fake_run_build_cancel)

    async def raise_interrupt(_q: str) -> str:
        raise KeyboardInterrupt()

    rdir2, _, status2 = await build_view.run_build_from_chat(
        spec_path=spec,
        config_path=cfg,
        workspace=tmp_path,
        renderer=renderer,
        ask_fn=raise_interrupt,
        confirm_cancel_fn=always_cancel,
    )
    assert rdir2 is None and status2 == "cancelled"


_UNUSED_THREADING = threading
