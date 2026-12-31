"""Test-wide isolation from the developer's real credentials.

LiteLLM calls ``load_dotenv()`` when it is imported in its default ``DEV`` mode, which pulled
the repo's real ``.env`` (OpenRouter / Anthropic / Gemini keys) into the test process: a test
that forgot to mock a provider could then spend real money, and adapter tests behaved
differently depending on import order. Production mode skips that load, and every test
starts with provider credentials removed (tests that need one set a fake value).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ["LITELLM_MODE"] = "PRODUCTION"

_CREDENTIAL_PREFIXES = (
    "OPENROUTER_",
    "ANTHROPIC_",
    "OPENAI_",
    "GEMINI_",
    "GOOGLE_API_KEY",
    "ANTIGRAVITY_",
    "CLAUDE_CODE_OAUTH_TOKEN",
)
_CREDENTIAL_MARKERS = ("_API_KEY", "_TOKEN", "_SECRET")


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(_CREDENTIAL_PREFIXES) or any(m in key for m in _CREDENTIAL_MARKERS):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _private_trust_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read or change the developer's real `~/.atlas/` state in tests."""
    atlas_home = tmp_path / ".atlas-home"
    monkeypatch.setenv("ATLAS_HOME", str(atlas_home))
    monkeypatch.delenv("ATLAS_LEDGER_FILE", raising=False)
    monkeypatch.delenv("ATLAS_COPY_FILE", raising=False)
    monkeypatch.setenv("ATLAS_TRUST_FILE", str(tmp_path / "trusted-folders.json"))


@pytest.fixture(autouse=True)
def _no_checkout_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """`atlas.cli.main()` must never load the developer's real `.env` (real keys) in a test."""
    import atlas.cli

    monkeypatch.setattr(atlas.cli, "_checkout_dotenv_path", lambda: None)


@pytest.fixture(autouse=True)
def _isolate_pid_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep test PID tracking, caches, and binary fallback isolated from host state."""
    from atlas.harnesses.quota_guard import DEFAULT_QUOTA_GUARD
    from atlas.knowledge import clear_knowledge_caches

    monkeypatch.setenv("ATLAS_PID_REGISTRY", str(tmp_path / "harness-pids.jsonl"))
    monkeypatch.setenv("ATLAS_DISABLE_BINARY_FALLBACK", "1")
    DEFAULT_QUOTA_GUARD.clear()
    clear_knowledge_caches()


@pytest.fixture(autouse=True)
def _no_real_claude_live_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test never starts the real `claude` through the live Claude Code session.

    Chat turns in a trusted folder, a worktree or a `/plan` sandbox go through
    `ClaudeLiveSessionManager`: a test stubs its `run_turn` or passes its own `spawn_fn` (the
    opt-in real-CLI contract test does too), so the owner's `claude` login is never used.
    """
    from atlas.harnesses import claude_live

    async def refuse(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError(
            "A test tried to start the real `claude` (live session): stub "
            "ClaudeLiveSessionManager.run_turn or pass spawn_fn."
        )

    monkeypatch.setattr(claude_live, "_spawn_live_process", refuse)


@pytest.fixture(autouse=True)
def _no_real_acp_live_process(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test never starts the real `agy acp` through the live ACP session unless opted in."""
    if os.getenv("ATLAS_ACP_CONTRACT") == "1" and getattr(
        request.function, "_allow_live_acp_spawn", False
    ):
        return
    from atlas.harnesses import acp_live

    async def refuse(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError(
            "A test tried to start the real `agy acp` (live session): stub "
            "ACPLiveSessionManager.run_turn or pass spawn_fn."
        )

    monkeypatch.setattr(acp_live, "_spawn_acp_live_process", refuse)
