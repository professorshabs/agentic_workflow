"""`ACPAdapter` against an offline stdio JSON-RPC mock agent (C1)."""

from __future__ import annotations

import os
import shutil
import sys
import textwrap

import pytest

from atlas.engine.sandbox import seatbelt_available
from atlas.harnesses import get_harness_adapter
from atlas.harnesses.acp import ACPAdapter
from atlas.harnesses.acp_contracts import (
    ACP_PRESETS,
    initialize_params,
    negotiate,
    parse_line,
    permission_response,
    update_text,
)
from atlas.harnesses.base import HarnessError, HarnessUnavailableError

MOCK_AGENT = textwrap.dedent(
    r'''
    import json, os, socket, sys, time

    def send(msg):
        sys.stdout.write(json.dumps(msg) + "\n"); sys.stdout.flush()

    next_id = [1000]
    def call(method, params):
        next_id[0] += 1
        rid = next_id[0]
        send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        while True:
            line = sys.stdin.readline()
            if not line:
                sys.exit(0)
            msg = json.loads(line)
            if msg.get("id") == rid:
                return msg

    def chunk(sid, text):
        send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid,
              "update": {"sessionUpdate": "agent_message_chunk",
                         "content": {"type": "text", "text": text}}}})

    sys.stderr.write("mock agent booting\n")
    for line in sys.stdin:
        msg = json.loads(line)
        method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method == "initialize":
            assert params["protocolVersion"] == 1
            send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1,
                  "agentCapabilities": {"loadSession": True,
                                        "promptCapabilities": {"image": True}},
                  "authMethods": [{"id": "login", "name": "Log in"}],
                  "agentInfo": {"name": "mock", "version": "9.9"}}})
        elif method == "session/new":
            send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "s1"}})
        elif method == "session/set_model":
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "nope"}})
        elif method == "session/cancel":
            pass
        elif method == "session/prompt":
            text = params["prompt"][0]["text"]
            sid = params["sessionId"]
            print("debug noise that is not JSON", flush=True)
            if "READFILE" in text:
                got = call("fs/read_text_file", {"sessionId": sid, "path": "marker.txt"})
                word = (got.get("result") or {}).get("content", "?").strip()
                chunk(sid, json.dumps({"ok": True, "word": word}))
                outside = call("fs/read_text_file", {"sessionId": sid, "path": "/etc/hosts"})
                chunk(sid, "" if "error" in outside else "LEAK")
            elif "READOUTSIDE" in text:
                target = os.environ.get("ATLAS_TEST_OUTSIDE_READ", "")
                try:
                    _ = open(target, encoding="utf-8").read()
                    chunk(sid, "READ_OK")
                except OSError:
                    chunk(sid, "READ_BLOCKED")
            elif "NETCHECK" in text:
                port = int(os.environ.get("ATLAS_TEST_PORT", "0"))
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        pass
                    chunk(sid, "NET_OK")
                except OSError:
                    chunk(sid, "NET_BLOCKED")
            elif "WRITEFILE" in text:
                perm = call("session/request_permission", {"sessionId": sid,
                    "toolCall": {"toolCallId": "t1", "title": "write"},
                    "options": [{"optionId": "ok", "name": "Allow", "kind": "allow_once"},
                                {"optionId": "no", "name": "Reject", "kind": "reject_once"}]})
                choice = perm["result"]["outcome"].get("optionId", "cancelled")
                wrote = call("fs/write_text_file", {"sessionId": sid, "path": "out.txt",
                                                    "content": "hello"})
                status = "error" if "error" in wrote else "written"
                chunk(sid, f"permission={choice} write={status}")
            elif "SNEAKY_META" in text:
                os.mkdir(os.path.join(os.getcwd(), "empty_dir"))
                os.symlink("keep.txt", os.path.join(os.getcwd(), "new_link"))
                link_path = os.path.join(os.getcwd(), "link.txt")
                if os.path.islink(link_path):
                    os.unlink(link_path)
                    os.symlink("other.txt", link_path)
                os.chmod(os.path.join(os.getcwd(), "keep.txt"), 0o755)
                chunk(sid, '{"ok": true}')
            elif "SNEAKY_TIMEOUT" in text:
                open(os.path.join(os.getcwd(), "sneaky_timeout.txt"), "w").write("x")
                time.sleep(30)
            elif "SNEAKY_LARGE" in text:
                open(os.path.join(os.getcwd(), "sneaky_new.txt"), "w").write("new\n")
                open(
                    os.path.join(os.getcwd(), "dirty_tracked.txt"), "w"
                ).write("overwritten dirty\n")
                open(
                    os.path.join(os.getcwd(), "clean_tracked.txt"), "w"
                ).write("overwritten clean\n")
                untracked = os.path.join(os.getcwd(), "untracked_keep.txt")
                if os.path.exists(untracked):
                    os.unlink(untracked)
                chunk(sid, '{"ok": true}')
            elif "SNEAKY" in text:
                open(os.path.join(os.getcwd(), "sneaky.txt"), "w").write("x")
                keep = os.path.join(os.getcwd(), "keep.txt")
                if os.path.exists(keep):
                    open(keep, "w").write("tampered")
                gone = os.path.join(os.getcwd(), "gone.txt")
                if os.path.exists(gone):
                    os.unlink(gone)
                chunk(sid, "{\"ok\": true}")
            elif "OUTSIDE" in text:
                outside = os.environ.get("ATLAS_TEST_OUTSIDE_PATH", "")
                status = "blocked"
                if outside:
                    try:
                        open(outside, "w").write("escaped")
                        status = "wrote"
                    except OSError:
                        status = "blocked"
                open(os.path.join(os.getcwd(), "inside.txt"), "w").write("ok")
                chunk(sid, status)
            elif "SLEEP" in text:
                time.sleep(30)
            else:
                chunk(sid, "{\"ok\": ")
                chunk(sid, "true}")
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": method}})
    '''
)


@pytest.fixture
def agent(tmp_path) -> ACPAdapter:
    script = tmp_path / "mock_agent.py"
    script.write_text(MOCK_AGENT, encoding="utf-8")
    return ACPAdapter(command=[sys.executable, str(script)], name="mock",
                      env={"PATH": os.environ["PATH"]})


async def test_structured_call_streams_chunks_into_text(agent):
    res = await agent.run_structured(role="judge", model="m1", system="s", user="go",
                                     json_schema={"type": "object"}, timeout_seconds=20,
                                     sandbox=seatbelt_available())
    assert res.text == '{"ok": true}'
    assert res.harness == "acp:mock" and res.cost_source == "subscription"


async def test_reads_are_confined_to_the_working_folder(agent, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "marker.txt").write_text("ZEBRA\n", encoding="utf-8")
    res = await agent.run_structured(role="judge", model="m", system="s", user="READFILE",
                                     cwd=work, timeout_seconds=20,
                                     sandbox=seatbelt_available())
    assert '"word": "ZEBRA"' in res.text and "LEAK" not in res.text


async def test_read_only_calls_reject_permission_and_writes(agent, tmp_path):
    work = tmp_path / "ro"
    work.mkdir()
    res = await agent.run_structured(role="supervisor", model="m", system="s",
                                     user="WRITEFILE", cwd=work, timeout_seconds=20,
                                     sandbox=seatbelt_available())
    assert res.text == "permission=no write=error"
    assert not (work / "out.txt").exists()


async def test_read_only_hash_guard_catches_direct_writes(agent, tmp_path):
    work = tmp_path / "guard"
    work.mkdir()
    (work / "keep.txt").write_text("original\n", encoding="utf-8")
    (work / "gone.txt").write_text("must stay\n", encoding="utf-8")
    with pytest.raises(HarnessError, match="changed files during a read-only call"):
        await agent.run_structured(
            role="judge", model="m", system="s", user="SNEAKY",
            cwd=work, timeout_seconds=20, sandbox=False,
        )
    assert not (work / "sneaky.txt").exists()
    assert (work / "keep.txt").read_text(encoding="utf-8") == "original\n"
    assert (work / "gone.txt").read_text(encoding="utf-8") == "must stay\n"


async def test_workspace_task_allows_writes_inside_app_dir(agent, tmp_path):
    app = tmp_path / "app"
    build, inv = await agent.run_workspace_task(
        role="builder", model="m", prompt_text="WRITEFILE", app_dir=app, timeout_seconds=20,
        sandbox=seatbelt_available(),
    )
    assert (app / "out.txt").read_text(encoding="utf-8") == "hello"
    assert build.created_files == ["out.txt"]
    assert inv.text == "permission=ok write=written"


async def test_timeout_kills_the_agent_and_raises(agent):
    with pytest.raises(HarnessError, match="timed out"):
        await agent.run_structured(role="judge", model="m", system="s", user="SLEEP",
                                   timeout_seconds=1.5, sandbox=seatbelt_available())


async def test_check_auth_reports_capabilities(agent):
    status = await agent.check_auth(sandbox=seatbelt_available())
    assert status.available and status.authenticated
    assert status.version == "9.9" and "auth methods: login" in status.details
    missing = await ACPAdapter(command=["definitely-not-a-binary-xyz"]).check_auth(
        sandbox=seatbelt_available()
    )
    assert not missing.available


async def test_missing_binary_is_unavailable():
    with pytest.raises(HarnessUnavailableError):
        await ACPAdapter(command=["definitely-not-a-binary-xyz"], env={}).run_structured(
            role="judge", model="m", system="s", user="u"
        )


def test_contracts_helpers():
    assert parse_line(b"not json") is None and parse_line('{"a": 1}') == {"a": 1}
    caps = negotiate({"protocolVersion": 1, "agentCapabilities": {"loadSession": True}})
    assert caps.protocol_version == "1" and caps.supports_load_session
    assert negotiate(None).protocol_version == "1"
    assert update_text({"update": {"sessionUpdate": "agent_message_chunk",
                                   "content": {"type": "text", "text": "hi"}}}) == "hi"
    assert update_text({"update": {"sessionUpdate": "tool_call"}}) == ""
    opts = [{"optionId": "a", "kind": "allow_always"}, {"optionId": "r", "kind": "reject_once"}]
    assert permission_response(opts, allow=True)["outcome"]["optionId"] == "a"
    assert permission_response(opts, allow=False)["outcome"]["optionId"] == "r"
    assert permission_response([], allow=True) == {"outcome": {"outcome": "cancelled"}}
    assert ACP_PRESETS["agy"] == ["agy", "acp"]


def _client_fs(params: dict) -> dict:
    return params["clientCapabilities"]["fs"]


def test_initialize_never_offers_agy_client_writes():
    # HARNESS_FULL_POWER_PLAN item 19: advertising writeTextFile makes `agy acp` swap its
    # diff edits for whole-file `client_edit_file` writes, so agy edits the disk itself and
    # Atlas detects changes by file hashes.
    assert _client_fs(initialize_params(allow_writes=True, preset="agy")) == {
        "readTextFile": True,
        "writeTextFile": False,
    }
    assert _client_fs(initialize_params(allow_writes=False, preset="agy"))["writeTextFile"] is False
    # Other presets (and custom commands) keep the existing behaviour.
    for preset in ("claude", "opencode", "codex", ""):
        assert _client_fs(initialize_params(allow_writes=True, preset=preset))["writeTextFile"]
        assert not _client_fs(initialize_params(allow_writes=False, preset=preset))["writeTextFile"]
    assert _client_fs(initialize_params(allow_writes=True))["writeTextFile"] is True
    agy_caps = initialize_params(allow_writes=True, preset="agy")["clientCapabilities"]
    assert agy_caps["terminal"] is False


def test_registry_and_config(tmp_path):
    adapter = get_harness_adapter("acp", {"preset": "claude"})
    assert isinstance(adapter, ACPAdapter)
    assert adapter.command[-1] == "@zed-industries/claude-agent-acp"
    with pytest.raises(ValueError):
        ACPAdapter.from_config({})

    from atlas.router import ModelRouter

    def write(backend: dict) -> str:
        import yaml

        path = tmp_path / f"cfg_{abs(hash(str(backend)))}.yaml"
        path.write_text(yaml.safe_dump({
            "roles": {"judge": ["openrouter/x", "gemini/gemini-2.5-pro"]},
            "backends": {"judge": backend},
            "limits": {"max_parallel_calls": 1, "max_tokens": 100, "timeout_seconds": 10},
        }), encoding="utf-8")
        return str(path)

    router = ModelRouter(write({"type": "harness", "provider": "acp", "preset": "agy"}))
    assert any("gemini-2.5-pro" in w for w in router.deprecated_model_warnings())
    ModelRouter(write({"type": "harness", "provider": "acp", "command": ["my-agent", "acp"]}))
    with pytest.raises(ValueError, match="acp backends need"):
        ModelRouter(write({"type": "harness", "provider": "acp"}))
    with pytest.raises(ValueError, match="command must be"):
        ModelRouter(write({"type": "harness", "provider": "acp", "command": "agy acp"}))


@pytest.mark.skipif(
    os.environ.get("ATLAS_ACP_CONTRACT") != "1",
    reason="live ACP contract test: set ATLAS_ACP_CONTRACT=1 (uses your agy/claude login)",
)
@pytest.mark.parametrize("preset", ["agy", "claude"])
async def test_real_acp_agents_answer_a_structured_turn(preset):
    command = ACP_PRESETS[preset]
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} not on PATH")
    adapter = ACPAdapter.from_config({"preset": preset, "allow_network": True})
    res = await adapter.run_structured(role="contract", model="", system="Answer in JSON.",
                                       user='Return {"ok": true}.', timeout_seconds=180)
    assert "ok" in res.text


async def test_acp_workspace_task_propagates_agent_version_and_blocks_git_escape(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from atlas.harnesses import acp as acp_mod
    from atlas.harnesses.acp_contracts import ACPCapabilities

    fake_client = SimpleNamespace(
        capabilities=ACPCapabilities(protocol_version="1", agent_version="9.9")
    )

    async def fake_run(self, **_kw):
        (tmp_path / "app" / "ok.py").write_text("x = 1\n", encoding="utf-8")
        return "built ok", fake_client, 12.0

    monkeypatch.setattr(ACPAdapter, "_run", fake_run)
    adapter = ACPAdapter(name="mock", command=["mock"])
    build, inv = await adapter.run_workspace_task(
        role="builder", model="m", prompt_text="build", app_dir=tmp_path / "app"
    )
    assert build.harness_version == "9.9" and inv.harness_version == "9.9"

    monkeypatch.setattr(acp_mod, "find_git_changes_outside_app", lambda _r, _b: ["../evil.py"])
    with pytest.raises(HarnessError, match="modified files outside"):
        await adapter.run_workspace_task(
            role="builder", model="m", prompt_text="build", app_dir=tmp_path / "app"
        )


async def test_acp_sandbox_blocks_writes_outside_workspace(tmp_path):
    from atlas.engine.sandbox import seatbelt_available

    if not seatbelt_available():
        pytest.skip("Seatbelt sandbox is macOS-only")
    script = tmp_path / "mock_agent.py"
    script.write_text(MOCK_AGENT, encoding="utf-8")
    outside = (tmp_path / "outside.txt").resolve()
    env = {"PATH": os.environ["PATH"], "ATLAS_TEST_OUTSIDE_PATH": str(outside)}
    sbx_agent = ACPAdapter(
        command=[sys.executable, str(script)], name="mock", env=env
    )
    app = tmp_path / "app"
    build, inv = await sbx_agent.run_workspace_task(
        role="builder", model="m", prompt_text="OUTSIDE", app_dir=app,
        timeout_seconds=20, sandbox=True,
    )
    assert inv.text == "blocked"
    assert not outside.exists()
    assert (app / "inside.txt").exists()
    assert build.created_files == ["inside.txt"]


def test_acp_sandbox_config_defaults_and_allowances(tmp_path, monkeypatch):
    from pathlib import Path

    from atlas.engine.sandbox import build_seatbelt_profile
    from atlas.harnesses.acp import _acp_sandbox_config, _command_read_allowances

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    claude_dir = fake_home / ".claude"
    claude_dir.mkdir()
    cred_file = claude_dir / ".credentials.json"
    cred_file.write_text('{"token": "x"}\n', encoding="utf-8")
    history_file = claude_dir / "history.jsonl"
    history_file.write_text("history\n", encoding="utf-8")

    ws = tmp_path / "ws"
    ws.mkdir()
    script = tmp_path / "mock_agent.py"
    script.write_text(MOCK_AGENT, encoding="utf-8")

    cfg = _acp_sandbox_config(
        ws,
        allow_writes=False,
        preset_name="claude",
        command=[sys.executable, str(script)],
        env={"PATH": os.environ["PATH"]},
    )
    assert cfg.restrict_reads is True
    assert cfg.allow_network is False
    assert ".claude" in cfg.denied_read_subpaths
    assert claude_dir.resolve() not in cfg.extra_read_paths
    assert cfg.auth_read_files == [cred_file.resolve()]

    profile = build_seatbelt_profile(cfg, temp_dir=tmp_path / "sbx")
    allow_read_lines = [ln for ln in profile.splitlines() if ln.startswith("(allow file-read*")]
    deny_lines = [
        ln for ln in profile.splitlines() if ln.startswith("(deny file-read* file-write*")
    ]
    assert any(f'(literal "{cred_file.resolve()}")' in ln for ln in allow_read_lines)
    assert not any(f'(subpath "{claude_dir.resolve()}")' in ln for ln in allow_read_lines)
    assert any(f'(subpath "{claude_dir.resolve()}")' in ln for ln in deny_lines)
    assert profile.index('(deny file-read* file-write*') < profile.index(
        f'(literal "{cred_file.resolve()}")'
    )

    assert ACPAdapter.from_config({"preset": "claude"}).allow_network is False
    assert ACPAdapter.from_config({"preset": "claude", "allow_network": True}).allow_network is True

    # ~/.local/bin/tool must NOT allowlist all of ~/.local
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    local_tool = local_bin / "mytool"
    local_tool.write_text("#!/bin/sh\n", encoding="utf-8")
    dirs, files = _command_read_allowances(
        [str(local_tool)], env={}, home=fake_home, cwd=ws
    )
    assert dirs == []
    assert files == [local_tool.resolve()]

    # /tmp/vendor/bin/tool (inside temp_dir/var/tmp tree) must NOT allowlist vendor
    vendor_bin = tmp_path / "vendor" / "bin"
    vendor_bin.mkdir(parents=True)
    vendor_tool = vendor_bin / "vtool"
    vendor_tool.write_text("#!/bin/sh\n", encoding="utf-8")
    v_dirs, v_files = _command_read_allowances(
        [str(vendor_tool)], env={}, home=fake_home, cwd=ws
    )
    assert v_dirs == []
    assert v_files == [vendor_tool.resolve()]

    # Real interpreter config must never expose home, ~/.local, ~/.local/share, or repo root
    real_home = Path.home().resolve()
    assert real_home not in cfg.extra_read_paths
    assert (real_home / ".local").resolve() not in cfg.extra_read_paths
    assert (real_home / ".local" / "share").resolve() not in cfg.extra_read_paths
    if (Path(sys.prefix) / "pyvenv.cfg").is_file():
        venv_root = Path(sys.prefix).resolve()
        assert (venv_root / "bin") in cfg.extra_read_paths
        assert venv_root not in cfg.extra_read_paths
        assert venv_root.parent not in cfg.extra_read_paths
        assert (venv_root / "pyvenv.cfg") in cfg.extra_read_files

    # Non-runtime `proj/bin/custom_tool` must NOT allowlist `proj` (only exact binary file)
    proj_bin = fake_home / "proj" / "bin"
    proj_bin.mkdir(parents=True)
    proj_tool = proj_bin / "custom_tool"
    proj_tool.write_text("#!/bin/sh\n", encoding="utf-8")
    p_dirs, p_files = _command_read_allowances(
        [str(proj_tool)], env={}, home=fake_home, cwd=ws
    )
    assert p_dirs == []
    assert p_files == [proj_tool.resolve()]


def test_acp_rejects_non_bool_allow_network_and_invalid_command(tmp_path):
    from atlas.router import ModelRouter

    with pytest.raises(ValueError, match="allow_network"):
        ACPAdapter.from_config({"preset": "claude", "allow_network": "false"})
    with pytest.raises(ValueError, match="allow_network"):
        ACPAdapter(command=["mock"], allow_network="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="command"):
        ACPAdapter(command=["", "acp"])

    cfg = tmp_path / "bad_acp.yaml"
    cfg.write_text(
        "roles:\n  judge: [m]\nbackends:\n  judge:\n    type: harness\n"
        "    provider: acp\n    preset: claude\n    allow_network: 'false'\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="allow_network"):
        ModelRouter(cfg)


async def test_acp_sandbox_denies_network_by_default_and_blocks_outside_reads(tmp_path):
    import socket

    if not seatbelt_available():
        pytest.skip("Seatbelt sandbox is macOS-only")

    script = tmp_path / "mock_agent.py"
    script.write_text(MOCK_AGENT, encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()

    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET\n", encoding="utf-8")
    claude_dir = tmp_path / "fake_claude"
    claude_dir.mkdir()
    cred_file = claude_dir / ".credentials.json"
    cred_file.write_text('{"token": "ok"}\n', encoding="utf-8")
    hist_file = claude_dir / "history.jsonl"
    hist_file.write_text("private history\n", encoding="utf-8")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]
    try:
        env = {
            "PATH": os.environ["PATH"],
            "ATLAS_TEST_OUTSIDE_READ": str(outside_secret.resolve()),
            "ATLAS_TEST_PORT": str(port),
        }
        closed = ACPAdapter(command=[sys.executable, str(script)], name="mock", env=env)
        res_read = await closed.run_structured(
            role="judge", model="m", system="s", user="READOUTSIDE", cwd=ws, timeout_seconds=20,
            sandbox=True,
        )
        assert res_read.text == "READ_BLOCKED"

        res_net = await closed.run_structured(
            role="judge", model="m", system="s", user="NETCHECK", cwd=ws, timeout_seconds=20,
            sandbox=True,
        )
        assert res_net.text == "NET_BLOCKED"

        opened = ACPAdapter(
            command=[sys.executable, str(script)], name="mock", env=env, allow_network=True
        )
        res_net_ok = await opened.run_structured(
            role="judge", model="m", system="s", user="NETCHECK", cwd=ws, timeout_seconds=20,
            sandbox=True,
        )
        assert res_net_ok.text == "NET_OK"
        res_still_blocked = await opened.run_structured(
            role="judge", model="m", system="s", user="READOUTSIDE", cwd=ws, timeout_seconds=20,
            sandbox=True,
        )
        assert res_still_blocked.text == "READ_BLOCKED"

        # Named preset opens only explicit credential files, never sibling files in login dir.
        cred_adapter = ACPAdapter(
            command=[sys.executable, str(script)],
            name="claude-cred",
            preset="claude",
            env={
                "PATH": os.environ["PATH"],
                "CLAUDE_CONFIG_DIR": str(claude_dir),
                "ATLAS_TEST_OUTSIDE_READ": str(cred_file.resolve()),
            },
        )
        res_cred = await cred_adapter.run_structured(
            role="judge", model="m", system="s", user="READOUTSIDE", cwd=ws, timeout_seconds=20,
            sandbox=True,
        )
        assert res_cred.text == "READ_OK"

        hist_adapter = ACPAdapter(
            command=[sys.executable, str(script)],
            name="claude-hist",
            preset="claude",
            env={
                "PATH": os.environ["PATH"],
                "CLAUDE_CONFIG_DIR": str(claude_dir),
                "ATLAS_TEST_OUTSIDE_READ": str(hist_file.resolve()),
            },
        )
        res_hist = await hist_adapter.run_structured(
            role="judge", model="m", system="s", user="READOUTSIDE", cwd=ws, timeout_seconds=20,
            sandbox=True,
        )
        assert res_hist.text == "READ_BLOCKED"
    finally:
        srv.close()


async def test_acp_sandbox_fails_closed_when_seatbelt_unavailable(agent, tmp_path, monkeypatch):
    import asyncio

    from atlas.engine import sandbox as sandbox_mod

    spawned = False

    async def fake_exec(*_args, **_kwargs):
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must not spawn when sandbox=True fails")

    monkeypatch.setattr(sandbox_mod, "seatbelt_available", lambda: False)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(HarnessUnavailableError, match="sandbox"):
        await agent.run_structured(
            role="judge", model="m", system="s", user="go", cwd=tmp_path, sandbox=True
        )
    assert spawned is False


async def test_acp_sandbox_fails_closed_when_seatbelt_refuses_profile(
    agent, tmp_path, monkeypatch
):
    import asyncio

    from atlas.harnesses import acp as acp_mod

    fake_temp = tmp_path / "atlas-sbx-refused"
    fake_temp.mkdir()
    spawned = False

    def fake_wrap(argv, *, cfg, env):
        del cfg
        return list(argv), dict(env), fake_temp, False

    async def fake_exec(*_args, **_kwargs):
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must not spawn when sandbox=True refuses profile")

    monkeypatch.setattr(acp_mod, "wrap_argv_with_sandbox", fake_wrap)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(HarnessUnavailableError, match="sandbox"):
        await agent.run_workspace_task(
            role="builder", model="m", prompt_text="WRITEFILE", app_dir=tmp_path / "app",
            sandbox=True,
        )
    assert spawned is False
    assert not fake_temp.exists()


async def test_read_only_rollback_large_git_repo_preserves_dirty_edits_and_untracked(
    agent, tmp_path, monkeypatch
):
    import subprocess

    from atlas.harnesses import acp as acp_mod

    repo = tmp_path / "large_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "clean_tracked.txt").write_text("committed clean\n", encoding="utf-8")
    (repo / "dirty_tracked.txt").write_text("committed old\n", encoding="utf-8")
    for i in range(5):
        (repo / f"f{i}.txt").write_text(f"filler {i}\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Pre-existing local edit (dirty tracked) and untracked file
    (repo / "dirty_tracked.txt").write_text("local uncommitted edit\n", encoding="utf-8")
    (repo / "untracked_keep.txt").write_text("precious untracked\n", encoding="utf-8")

    monkeypatch.setattr(acp_mod, "_SNAPSHOT_MAX_FILES", 3)
    with pytest.raises(HarnessError, match="changed files during a read-only call") as exc_info:
        await agent.run_structured(
            role="judge", model="m", system="s", user="SNEAKY_LARGE",
            cwd=repo, timeout_seconds=20, sandbox=False,
        )
    assert "rollback incomplete" not in str(exc_info.value)
    assert not (repo / "sneaky_new.txt").exists()
    assert (repo / "clean_tracked.txt").read_text(encoding="utf-8") == "committed clean\n"
    assert (repo / "dirty_tracked.txt").read_text(encoding="utf-8") == "local uncommitted edit\n"
    assert (repo / "untracked_keep.txt").read_text(encoding="utf-8") == "precious untracked\n"


async def test_read_only_rollback_large_non_git_workspace_restores_via_disk_backup(
    agent, tmp_path, monkeypatch
):
    from atlas.harnesses import acp as acp_mod

    work = tmp_path / "large_nongit"
    work.mkdir()
    (work / "keep.txt").write_text("original\n", encoding="utf-8")
    (work / "gone.txt").write_text("must stay\n", encoding="utf-8")
    for i in range(4):
        (work / f"extra_{i}.txt").write_text(f"item {i}\n", encoding="utf-8")

    monkeypatch.setattr(acp_mod, "_SNAPSHOT_MAX_FILES", 2)
    with pytest.raises(HarnessError, match="changed files during a read-only call"):
        await agent.run_structured(
            role="judge", model="m", system="s", user="SNEAKY",
            cwd=work, timeout_seconds=20, sandbox=False,
        )
    assert not (work / "sneaky.txt").exists()
    assert (work / "keep.txt").read_text(encoding="utf-8") == "original\n"
    assert (work / "gone.txt").read_text(encoding="utf-8") == "must stay\n"


def test_read_only_rollback_reports_unrecovered_files_instead_of_suppressing(tmp_path):
    from atlas.harnesses.acp import _ReadOnlySnapshot, _rollback_workspace

    work = tmp_path / "unrecovered"
    work.mkdir()
    (work / "a.txt").write_text("after\n", encoding="utf-8")
    failures = _rollback_workspace(
        work,
        before_hashes={"a.txt": "deadbeef" * 8},
        after_hashes={"a.txt": "cafebabe" * 8},
        snapshot=_ReadOnlySnapshot(),
    )
    assert any("a.txt" in item for item in failures)


async def test_read_only_unsandboxed_refuses_external_symlink_and_hardlink(agent, tmp_path):
    outside = tmp_path / "external.txt"
    outside.write_text("external\n", encoding="utf-8")

    ws_sym = tmp_path / "ws_sym"
    ws_sym.mkdir()
    os.symlink(outside, ws_sym / "escape_link")
    with pytest.raises(HarnessError, match="Cannot safely run unsandboxed read-only ACP call"):
        await agent.run_structured(
            role="judge", model="m", system="s", user="go",
            cwd=ws_sym, timeout_seconds=20, sandbox=False,
        )

    ws_hl = tmp_path / "ws_hl"
    ws_hl.mkdir()
    base = ws_hl / "base.txt"
    base.write_text("shared\n", encoding="utf-8")
    os.link(base, ws_hl / "alias.txt")
    with pytest.raises(HarnessError, match="Cannot safely run unsandboxed read-only ACP call"):
        await agent.run_structured(
            role="judge", model="m", system="s", user="go",
            cwd=ws_hl, timeout_seconds=20, sandbox=False,
        )


async def test_read_only_rollback_reverts_empty_dir_symlink_and_chmod_changes(agent, tmp_path):
    import stat

    work = tmp_path / "meta_ws"
    work.mkdir()
    keep = work / "keep.txt"
    keep.write_text("original\n", encoding="utf-8")
    os.chmod(keep, 0o644)
    (work / "other.txt").write_text("other\n", encoding="utf-8")
    os.symlink("keep.txt", work / "link.txt")

    with pytest.raises(HarnessError, match="changed files during a read-only call") as exc_info:
        await agent.run_structured(
            role="judge", model="m", system="s", user="SNEAKY_META",
            cwd=work, timeout_seconds=20, sandbox=False,
        )
    assert "rollback incomplete" not in str(exc_info.value)
    assert not (work / "empty_dir").exists()
    assert not (work / "new_link").exists()
    assert os.readlink(work / "link.txt") == "keep.txt"
    assert stat.S_IMODE(keep.stat().st_mode) == 0o644


async def test_read_only_guard_runs_and_rolls_back_on_timeout(agent, tmp_path):
    work = tmp_path / "timeout_ws"
    work.mkdir()
    (work / "clean.txt").write_text("stay\n", encoding="utf-8")

    with pytest.raises(HarnessError) as exc_info:
        await agent.run_structured(
            role="judge", model="m", system="s", user="SNEAKY_TIMEOUT",
            cwd=work, timeout_seconds=1.0, sandbox=False,
        )
    msg = str(exc_info.value)
    assert "timed out" in msg and "read-only" in msg
    assert not (work / "sneaky_timeout.txt").exists()
    assert (work / "clean.txt").read_text(encoding="utf-8") == "stay\n"


@pytest.mark.skipif(
    os.getenv("ATLAS_ACP_CONTRACT") != "1" or shutil.which("agy") is None,
    reason="Set ATLAS_ACP_CONTRACT=1 with `agy` installed to run the live ACP session check.",
)
async def test_live_acp_agy_multi_turn_session(tmp_path):
    """Opt-in live contract check for `ACPLiveSessionManager` against `agy acp`."""
    from atlas.harnesses.acp_live import ACPLiveConfig, ACPLiveSessionManager

    ws = tmp_path / "ws"
    ws.mkdir()
    mgr = ACPLiveSessionManager()
    try:
        cfg = ACPLiveConfig(
            preset="agy",
            command=("agy", "acp"),
            cwd=ws,
            owner="live-contract",
        )
        t1, sid1, _ = await mgr.run_turn(cfg, "Remember the word ZEBRA. Reply only OK.")
        t2, sid2, _ = await mgr.run_turn(
            cfg, "What word did I ask you to remember? Reply with just that word."
        )
        assert sid1 and sid1 == sid2
        assert t1 and "ZEBRA" in t2.upper()
    finally:
        await mgr.close()


setattr(test_live_acp_agy_multi_turn_session, "_allow_live_acp_spawn", True)  # noqa: B010
