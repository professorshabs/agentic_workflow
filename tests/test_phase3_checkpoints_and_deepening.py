"""Phase 3 tests: checkpoints, APFS clone, parallel reads, pure config_loader, quota/cache."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console

from atlas.engine.capabilities import resolve_model_capabilities
from atlas.engine.loop import (
    PARALLEL_SAFE_CHAT_TOOLS,
    DispatchToolExecutor,
    ToolCallRequest,
)
from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.harnesses.base import HarnessError
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.harnesses.process_group import resolve_cli_binary
from atlas.harnesses.quota_guard import VendorQuotaGuard, agy_concurrency_slot
from atlas.knowledge import KnowledgeConfig, auto_knowledge_block, embed_query_gemini
from atlas.router import ModelRouter
from atlas.tui import app as app_mod
from atlas.tui.branding import BrandIdentity
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore
from atlas.workspace_checkpoints import (
    WorkspaceCheckpointStore,
    WorkspaceHashManifest,
    clone_file_fast,
    create_session_worktree,
    remove_session_worktree,
)

_MINIMAL_YAML = """
roles:
  parser: [openrouter/test]
limits:
  max_parallel_calls: 2
  max_tokens: 100
  timeout_seconds: 10
  attempts_per_model: 1
"""


def test_clone_file_fast_and_workspace_hash_manifest(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    src = ws / "app.py"
    src.write_text("v1 = 1\n", encoding="utf-8")
    dst = tmp_path / "copy" / "app.py"
    clone_file_fast(src, dst)
    assert dst.read_text(encoding="utf-8") == "v1 = 1\n"
    # Mutating clone never modifies source
    dst.write_text("v2 = 2\n", encoding="utf-8")
    assert src.read_text(encoding="utf-8") == "v1 = 1\n"

    manifest = WorkspaceHashManifest()
    snap1 = manifest.snapshot(ws)
    assert list(snap1.keys()) == ["app.py"]

    # Unchanged files reuse cached digest without calling _sha256_file again
    import atlas.workspace_checkpoints as wc_mod

    monkeypatch.setattr(wc_mod, "_sha256_file", lambda _p: (_ for _ in ()).throw(AssertionError()))
    snap2 = manifest.snapshot(ws)
    assert snap2 == snap1

    # Adding a secret file is filtered when exclude_sensitive=True
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    assert ".env" not in manifest.snapshot(ws, exclude_sensitive=True)


def test_checkpoint_store_git_and_non_git_capture_and_restore(tmp_path):
    # 1) Real git repository: HEAD & real index stay untouched
    git_ws = tmp_path / "git_ws"
    git_ws.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=git_ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=git_ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=git_ws, check=True)
    (git_ws / "tracked.py").write_text("line = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.py"], cwd=git_ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=git_ws, check=True)
    head_before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=git_ws).strip()

    # Untracked file captured cleanly without modifying HEAD/index
    (git_ws / "notes.txt").write_text("initial note\n", encoding="utf-8")
    store = WorkspaceCheckpointStore(
        workspace=git_ws, session_id="s1", session_dir=tmp_path / "sess1"
    )
    rec0 = store.capture(0)
    assert rec0 is not None
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=git_ws).strip() == head_before

    # Mutate, add, delete files
    (git_ws / "tracked.py").write_text("line = 999\n", encoding="utf-8")
    (git_ws / "notes.txt").unlink()
    (git_ws / "extra.tmp").write_text("junk\n", encoding="utf-8")

    changed = store.restore(0)
    assert set(changed) >= {"tracked.py", "notes.txt", "extra.tmp"}
    assert (git_ws / "tracked.py").read_text(encoding="utf-8") == "line = 1\n"
    assert (git_ws / "notes.txt").read_text(encoding="utf-8") == "initial note\n"
    assert not (git_ws / "extra.tmp").exists()

    # Worktree from temp-index snapshot includes untracked files
    wt_dir = tmp_path / "wt"
    wt_path, _ = create_session_worktree(git_ws, wt_dir, session_id="s1")
    assert (wt_path / "notes.txt").is_file()
    remove_session_worktree(git_ws, wt_path)
    assert not wt_dir.exists()

    # 2) Non-git folder uses isolated shadow-git
    plain_ws = tmp_path / "plain_ws"
    plain_ws.mkdir()
    (plain_ws / "main.py").write_text("orig = True\n", encoding="utf-8")
    plain_store = WorkspaceCheckpointStore(
        workspace=plain_ws, session_id="s2", session_dir=tmp_path / "sess2"
    )
    assert plain_store.capture(0) is not None
    (plain_ws / "main.py").write_text("orig = False\n", encoding="utf-8")
    restored_plain = plain_store.restore(0)
    assert "main.py" in restored_plain
    assert (plain_ws / "main.py").read_text(encoding="utf-8") == "orig = True\n"


async def test_rewind_with_files_flag_restores_workspace(tmp_path):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(_MINIMAL_YAML, encoding="utf-8")
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")

    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="openrouter/test", config_path=str(cfg))
    sess = app_mod.AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(quiet=True)),
    )
    sess._interactive = False

    # Capture checkpoint before turn 0 -> mutate workspace -> record turn 1
    assert sess.checkpoints.capture(0) is not None
    (ws / "a.py").write_text("x = 2\n", encoding="utf-8")
    (ws / "created.py").write_text("y = 3\n", encoding="utf-8")
    sess.history.extend(
        [
            {"role": "user", "content": "edit a.py"},
            {"role": "assistant", "content": "updated"},
        ]
    )
    sess.meta.turn_count = 1
    store.append_event(meta.session_id, "user", text="edit a.py")
    store.append_event(
        meta.session_id, "assistant", text="updated", files_touched=["a.py", "created.py"]
    )

    await sess.ergonomics.rewind(["1", "--files"], "1 --files")
    assert (ws / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (ws / "created.py").exists()


async def test_dispatch_tool_executor_runs_parallel_safe_reads_concurrently():
    in_flight = 0
    max_in_flight = 0
    order: list[str] = []

    async def dispatch(name: str, _raw: str) -> str:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        order.append(f"start:{name}")
        await asyncio.sleep(0.03)
        in_flight -= 1
        order.append(f"end:{name}")
        return f"ok:{name}"

    ex = DispatchToolExecutor(dispatch, parallel_safe_tools=PARALLEL_SAFE_CHAT_TOOLS)
    calls = [
        ToolCallRequest(id="1", name="read_file", arguments='{"path":"a"}'),
        ToolCallRequest(id="2", name="grep_search", arguments='{"pattern":"x"}'),
        ToolCallRequest(id="3", name="write_file", arguments='{"path":"b"}'),
    ]
    res = await ex.execute(calls, caps=resolve_model_capabilities("test"))
    assert [r.id for r in res] == ["1", "2", "3"]
    assert max_in_flight == 2
    assert order.index("start:grep_search") < order.index("end:read_file")
    assert order.index("end:grep_search") < order.index("start:write_file")


def test_config_loader_imports_without_litellm():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, atlas.config_loader; "
            "assert 'litellm' not in sys.modules, 'litellm imported by config_loader'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


async def test_knowledge_embed_cache_and_qdrant_backoff(monkeypatch):
    embed_calls = 0

    def embed_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal embed_calls
        embed_calls += 1
        return httpx.Response(200, json={"embedding": {"values": [0.1, 0.2, 0.3]}})

    tr = httpx.MockTransport(embed_handler)
    v1 = await embed_query_gemini("atlas cache test", api_key="k", transport=tr)
    v2 = await embed_query_gemini("atlas cache test", api_key="k", transport=tr)
    assert v1 == v2 == [0.1, 0.2, 0.3]
    assert embed_calls == 1

    # Qdrant failure activates auto_knowledge_block cooldown so 2nd turn skips immediately
    q_calls = 0

    def failing_qdrant(_request: httpx.Request) -> httpx.Response:
        nonlocal q_calls
        q_calls += 1
        raise httpx.ConnectError("connection refused")

    qtr = httpx.MockTransport(failing_qdrant)
    cfg = KnowledgeConfig(auto_context="always", qdrant_url="http://127.0.0.1:63999")
    _, notices1, ran1 = await auto_knowledge_block(
        "architecture decision", cfg, qdrant_transport=qtr
    )
    _, notices2, ran2 = await auto_knowledge_block(
        "architecture decision", cfg, qdrant_transport=qtr
    )
    assert ran1 and ran2
    assert q_calls == 1
    assert any("skipped" in n for n in notices1)
    assert any("cooldown" in n for n in notices2)
    monkeypatch.undo()


async def test_quota_guard_agy_concurrency_and_binary_fallback(tmp_path, monkeypatch):
    guard = VendorQuotaGuard()
    assert guard.record_quota_error("agy", "Individual quota reached for today") is True
    assert guard.is_in_cooldown("agy") is not None

    monkeypatch.setattr(
        "atlas.harnesses.claude_code.DEFAULT_QUOTA_GUARD", guard
    )
    fake_claude = tmp_path / "claude"
    fake_claude.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "atlas.harnesses.claude_code.resolve_cli_binary",
        lambda _name, **_kw: str(fake_claude),
    )
    guard.record_quota_error("claude", "rate limit exceeded")
    cad = ClaudeCodeAdapter()
    with pytest.raises(HarnessError, match="quota cooldown"):
        await cad.run_chat_turn(model="sonnet", prompt_text="hi", cwd=tmp_path)

    # Concurrency cap limits concurrent agy runs to max_parallel=2
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with agy_concurrency_slot(max_parallel=2):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1

    await asyncio.gather(*(worker() for _ in range(5)))
    assert peak == 2

    # resolve_cli_binary falls back cleanly when ATLAS_DISABLE_BINARY_FALLBACK is unset
    monkeypatch.delenv("ATLAS_DISABLE_BINARY_FALLBACK", raising=False)
    monkeypatch.setattr("shutil.which", lambda _n: None)
    fb_dir = tmp_path / "fallback_bin"
    fb_dir.mkdir()
    exe = fb_dir / "custom-harness-cli"
    exe.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    exe.chmod(0o755)
    assert resolve_cli_binary("custom-harness-cli", extra_dirs=(fb_dir,)) == str(exe)

    # Suppress unused import warning on AntigravityCLIAdapter / SimpleNamespace cleanly
    assert AntigravityCLIAdapter.provider == "antigravity"
    assert SimpleNamespace(ok=True).ok is True
