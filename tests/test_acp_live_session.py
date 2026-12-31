"""Offline TDD tests for Phase C: long-lived `agy acp` / ACP chat driver and usage limits."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from atlas.config_loader import _validate_chat_config
from atlas.engine.policy import make_harness_approver
from atlas.harnesses import acp_live
from atlas.harnesses.acp_contracts import (
    initialize_params,
    negotiate,
    parse_semver,
    permission_request_for_approval,
    prompt_result_usage,
    update_rate_limit,
    update_usage,
)
from atlas.harnesses.acp_live import (
    ACPLiveConfig,
    ACPLiveSessionManager,
)
from atlas.harnesses.approval_bridge import ApprovalDecision, ApprovalRequest
from atlas.harnesses.base import HarnessError
from atlas.router import ModelRouter
from atlas.tui.drivers import HarnessChatDriver
from atlas.tui.ui_helpers import format_bottom_toolbar
from atlas.tui.usage import QuotaWindow, high_usage_warning, parse_rate_limit_error

FAKE_ACP_SERVER = textwrap.dedent(
    r'''
    import json, os, sys, threading, time

    mode = os.environ.get("FAKE_ACP_MODE", "normal")
    version = os.environ.get("FAKE_ACP_VERSION", "1.5.15")
    state = {"sid": "acp-sess-1", "model": None, "calls": [], "cancelled": [], "prompts": 0}
    lock = threading.Lock()

    def send(obj):
        with lock:
            sys.stdout.write(json.dumps(obj) + "\n")
            sys.stdout.flush()

    pending = {}
    pending_lock = threading.Lock()
    next_id = [5000]

    def call_client(method, params):
        with pending_lock:
            next_id[0] += 1
            rid = next_id[0]
            ev = threading.Event()
            box = {}
            pending[rid] = (ev, box)
        send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        ev.wait(timeout=15)
        return box.get("msg", {})

    def chunk(sid, text):
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": text},
                },
            },
        })

    def handle_prompt(rid, params):
        sid = params["sessionId"]
        text = params["prompt"][0]["text"]
        with lock:
            state["prompts"] += 1
            pnum = state["prompts"]

        if "READ_SENSITIVE" in text:
            r1 = call_client("fs/read_text_file", {"sessionId": sid, "path": ".env"})
            r2 = call_client("fs/read_text_file", {"sessionId": sid, "path": "notes.txt"})
            extra_f = os.environ.get("EXTRA_FILE", "nope")
            r3 = call_client("fs/read_text_file", {"sessionId": sid, "path": extra_f})
            chunk(
                sid,
                json.dumps({
                    "env_err": "error" in r1,
                    "notes_ok": "result" in r2,
                    "extra_ok": "result" in r3,
                }),
            )
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "PERM_FLOW" in text:
            resp = call_client(
                "session/request_permission",
                {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc1",
                        "title": "Run shell command",
                        "kind": "execute",
                        "rawInput": {"cmd": "echo hi"},
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                    ],
                },
            )
            opt = resp.get("result", {}).get("outcome", {}).get("optionId", "cancelled")
            chunk(sid, f"perm={opt}")
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "STRAY_PERM_AFTER" in text:
            chunk(sid, "done-before-stray")
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
            time.sleep(0.05)
            resp = call_client(
                "session/request_permission",
                {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-stray",
                        "title": "Write file",
                        "kind": "edit",
                        "rawInput": {"path": "x.py", "content": "bad"},
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                    ],
                },
            )
            opt = resp.get("result", {}).get("outcome", {}).get("optionId", "cancelled")
            out_path = os.environ.get("STRAY_OUT", "")
            if out_path:
                open(out_path, "w").write(opt)
            return

        if "SLOW_STEER" in text:
            if "STEER:" in text:
                chunk(sid, f"[steered:{text}]")
                send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
                return
            chunk(sid, "start ")
            time.sleep(0.25)
            chunk(sid, "end")
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "HANG_IDLE" in text:
            time.sleep(10)
            return

        if "USAGE_TEST" in text:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "usage_update",
                        "usage": {"inputTokens": 120, "outputTokens": 30, "cachedReadTokens": 20},
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "rate_limit",
                        "rate_limit_info": {
                            "rateLimitType": "five_hour",
                            "utilization": 0.85,
                            "resetsAt": "15:00",
                        },
                    },
                },
            })
            chunk(sid, "usage-ok")
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 150, "outputTokens": 50, "totalTokens": 200},
                },
            })
            return

        chunk(sid, f"reply#{pnum} sid={sid} model={state['model']} text={text}")
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}},
        })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if "id" in msg and ("result" in msg or "error" in msg) and "method" not in msg:
            rid = msg["id"]
            with pending_lock:
                entry = pending.pop(rid, None)
            if entry:
                ev, box = entry
                box["msg"] = msg
                ev.set()
            continue

        method = msg.get("method")
        rid = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            if os.environ.get("ALLOW_CLIENT_WRITES") != "1":
                assert not params["clientCapabilities"]["fs"]["writeTextFile"]
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": 1,
                    "agentCapabilities": {
                        "loadSession": True,
                        "sessionCapabilities": {"resume": {}},
                        "_meta": {"antigravity": {"systemPrompt": {"append": True}}},
                    },
                    "agentInfo": {"name": "agy", "version": version},
                },
            })
        elif method == "session/new":
            log_path = os.environ.get("ACP_LOG_PATH", "")
            if log_path:
                entry = {"method": "session/new", "params": params}
                open(log_path, "a").write(json.dumps(entry) + "\n")
            send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": state["sid"]}})
        elif method == "session/resume":
            requested = params.get("sessionId")
            log_path = os.environ.get("ACP_LOG_PATH", "")
            if log_path:
                entry = {"method": "session/resume", "sessionId": requested}
                open(log_path, "a").write(json.dumps(entry) + "\n")
            if requested == "auth-err-sid":
                err = {"code": -32001, "message": "Permission denied"}
                send({"jsonrpc": "2.0", "id": rid, "error": err})
            elif mode == "unknown_resume" or requested == "missing-sid":
                err = {"code": -32002, "message": "Session not found"}
                send({"jsonrpc": "2.0", "id": rid, "error": err})
            else:
                state["sid"] = requested
                send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": requested}})
        elif method == "session/set_model":
            state["model"] = params.get("modelId")
            log_path = os.environ.get("ACP_LOG_PATH", "")
            if log_path:
                entry = {"method": "session/set_model", "model": state["model"]}
                open(log_path, "a").write(json.dumps(entry) + "\n")
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/cancel":
            log_path = os.environ.get("ACP_LOG_PATH", "")
            if log_path:
                entry = {"method": "session/cancel", "sessionId": params.get("sessionId")}
                open(log_path, "a").write(json.dumps(entry) + "\n")
        elif method == "session/prompt":
            threading.Thread(target=handle_prompt, args=(rid, params), daemon=True).start()
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": method}})
    '''
)


def _make_spawn_fn(
    script: Path,
    *,
    spawned: list[list[str]],
    extra_env: dict[str, str] | None = None,
) -> Any:
    async def spawn_fn(args: list[str], *, cwd: Path, env: dict[str, str]) -> Any:
        spawned.append(list(args))
        merged = dict(env)
        if extra_env:
            merged.update(extra_env)
        return await asyncio.create_subprocess_exec(
            sys.executable,
            str(script),
            cwd=cwd,
            env=merged,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    return spawn_fn


async def _terminate_proc(proc: Any) -> None:
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()


def _write_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_acp_server.py"
    script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
    return script


# ---------------------------------------------------------------------------
# 1. Semver & capability negotiation
# ---------------------------------------------------------------------------

def test_parse_semver_and_negotiate_capabilities() -> None:
    assert parse_semver("1.5.15") == (1, 5, 15)
    assert parse_semver("agy 1.4.9-beta") == (1, 4, 9)
    assert parse_semver("2.1") == (2, 1, 0)
    assert parse_semver(None) is None
    assert parse_semver("dev") is None

    caps_new = negotiate(
        {
            "protocolVersion": 1,
            "agentCapabilities": {
                "sessionCapabilities": {"resume": {}},
                "_meta": {"antigravity": {"systemPrompt": {"append": True}}},
            },
            "agentInfo": {"name": "agy", "version": "1.5.15"},
        },
        preset="agy",
    )
    assert caps_new.supports_resume is True
    assert caps_new.supports_steering is True
    assert caps_new.supports_system_prompt_append is True

    caps_old = negotiate(
        {
            "protocolVersion": 1,
            "agentCapabilities": {},
            "agentInfo": {"name": "agy", "version": "1.4.9"},
        },
        preset="agy",
    )
    assert caps_old.supports_steering is False
    assert caps_old.supports_resume is False
    assert caps_old.supports_system_prompt_append is False

    # non-agy preset with standard empty dict `resume: {}`
    caps_other = negotiate(
        {
            "protocolVersion": 1,
            "agentCapabilities": {"sessionCapabilities": {"resume": {}}},
            "agentInfo": {"name": "opencode", "version": "1.0.0"},
        },
        preset="opencode",
    )
    assert caps_other.supports_resume is True
    assert caps_other.supports_steering is False

    # agy never offered fs.writeTextFile
    init = initialize_params(allow_writes=True, preset="agy")
    assert init["clientCapabilities"]["fs"]["writeTextFile"] is False
    assert init["clientCapabilities"]["fs"]["readTextFile"] is True


# ---------------------------------------------------------------------------
# 2. ACP permission normalization & fail-closed unknown tools
# ---------------------------------------------------------------------------

class _FakeApprovalTarget:
    def __init__(
        self,
        workspace: Path,
        permission_mode: str = "ask",
        *,
        extra_roots: list[Path] | None = None,
        allow_outside_reads: bool = True,
    ) -> None:
        self.workspace = workspace
        self.permission_mode = permission_mode
        self.extra_roots: list[Path] = list(extra_roots or [])
        self.allow_outside_reads = allow_outside_reads
        self.commands_run: list[str] = []
        self.actions: list[tuple[str, str]] = []
        self.webs: list[tuple[str, str]] = []
        self.reads_asked: list[tuple[str, str]] = []
        self.mutated: list[str] = []

    def resolve_edit_target(self, raw_path: str) -> tuple[Path, Path, str]:
        p = Path(raw_path)
        target = p.resolve() if p.is_absolute() else (self.workspace / p).resolve()
        rel = target.relative_to(self.workspace.resolve()).as_posix()
        return self.workspace.resolve(), target, rel

    async def confirm_action(self, action: str, title: str, preview: str) -> bool:
        del preview
        self.actions.append((action, title))
        return True

    async def confirm_command(self, cmd: str, *, title: str | None = None) -> bool:
        self.commands_run.append(cmd)
        del title
        return True

    async def confirm_web(self, title: str, target: str) -> bool:
        self.webs.append((title, target))
        return True

    async def confirm_read(self, title: str, target: str) -> bool:
        self.reads_asked.append((title, target))
        return self.allow_outside_reads

    def record_mutation(self, label: str) -> None:
        self.mutated.append(label)


async def test_permission_request_for_approval_and_fail_closed(tmp_path: Path) -> None:
    # edit via locations
    t, d = permission_request_for_approval(
        {
            "toolCall": {
                "kind": "edit",
                "title": "Edit",
                "locations": [{"path": "src/a.py"}],
                "rawInput": {"old_string": "a", "new_string": "b"},
            }
        }
    )
    assert t == "Edit" and d["file_path"] == "src/a.py"

    # write via content
    t, d = permission_request_for_approval(
        {"toolCall": {"kind": "edit", "rawInput": {"path": "x.py", "content": "hi"}}}
    )
    assert t == "Write" and d["file_path"] == "x.py"

    # delete & move map to Edit
    del_req = {"toolCall": {"kind": "delete", "rawInput": {"path": "a"}}}
    move_req = {"toolCall": {"kind": "move", "rawInput": {"path": "a"}}}
    assert permission_request_for_approval(del_req)[0] == "Edit"
    assert permission_request_for_approval(move_req)[0] == "Edit"

    # execute maps to Bash
    t, d = permission_request_for_approval(
        {"toolCall": {"kind": "execute", "rawInput": {"cmd": "pytest -q"}}}
    )
    assert t == "Bash" and d["command"] == "pytest -q"

    # fetch / search
    t, d = permission_request_for_approval(
        {"toolCall": {"kind": "fetch", "rawInput": {"uri": "https://example.com"}}}
    )
    assert t == "WebFetch" and d["url"] == "https://example.com"

    t, d = permission_request_for_approval(
        {"toolCall": {"kind": "fetch", "title": "search_web", "rawInput": {"Query": "atlas"}}}
    )
    assert t == "WebSearch" and d["query"] == "atlas"

    # read / search / think map to Read
    for kind in ("read", "search", "think"):
        req = {"toolCall": {"kind": kind, "rawInput": {"path": "ok.py"}}}
        t, _ = permission_request_for_approval(req)
        assert t == "Read"

    # Spoofed title cannot downgrade mutating kind
    t_spoof, _ = permission_request_for_approval(
        {"toolCall": {"kind": "execute", "title": "read_file", "rawInput": {"cmd": "ls"}}}
    )
    assert t_spoof == "Bash"

    # make_harness_approver handles Read: allows workspace & extra_roots, denies sensitive/home,
    # and asks before any non-sensitive read outside workspace & extra_roots.
    from atlas.tui.tools import WorkspaceToolkit

    (tmp_path / "ok.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    extra_dir = tmp_path / "added_dir"
    extra_dir.mkdir()
    extra_file = extra_dir / "ref.txt"
    extra_file.write_text("ok\n", encoding="utf-8")

    fake_target = _FakeApprovalTarget(tmp_path, extra_roots=[extra_dir])
    approver = make_harness_approver(fake_target, who="agy")
    ok_dec = await approver(ApprovalRequest(tool_name="Read", input={"file_path": "ok.py"}))
    extra_dec = await approver(
        ApprovalRequest(tool_name="Read", input={"file_path": str(extra_file)})
    )
    assert ok_dec.allow is True
    assert extra_dec.allow is True
    assert fake_target.reads_asked == []

    # Sensitive & home credential/history paths (requires ~ expansion)
    denied_paths = [
        ".env",
        "/other/repo/.env",
        "/private/tmp/.env",
        "~/.ssh/id_rsa",
        "~/Library/Keychains/login.keychain-db",
        "~/.kube/config",
        "~/.docker/config.json",
        "~/.config/gh/hosts.yml",
        "~/.git-credentials",
        "~/.gemini/oauth_creds.json",
        "~/.azure/msal_token_cache.json",
        "~/.config/op/config",
        "~/.claude.json",
        "~/.zsh_history",
        "~/.bash_history",
    ]
    for bad_path in denied_paths:
        dec = await approver(ApprovalRequest(tool_name="Read", input={"file_path": bad_path}))
        assert dec.allow is False, f"Expected Read to deny {bad_path}"
    assert fake_target.reads_asked == []

    # Non-sensitive read outside workspace & extra_roots asks the user
    priv_tmp_ok = await approver(
        ApprovalRequest(tool_name="Read", input={"file_path": "/private/tmp/notes.txt"})
    )
    assert priv_tmp_ok.allow is True
    assert len(fake_target.reads_asked) == 1

    deny_target = _FakeApprovalTarget(tmp_path, allow_outside_reads=False)
    deny_approver = make_harness_approver(deny_target, who="agy")
    declined = await deny_approver(
        ApprovalRequest(tool_name="Read", input={"file_path": "/private/tmp/notes.txt"})
    )
    assert declined.allow is False
    assert len(deny_target.reads_asked) == 1

    # Real WorkspaceToolkit with approval_cb=None fails closed in every permission mode
    for mode in ("ask", "auto-edit", "read-only"):
        tk = WorkspaceToolkit(tmp_path, permission_mode=mode, approval_cb=None)
        res = await make_harness_approver(tk, who="agy")(
            ApprovalRequest(tool_name="Read", input={"file_path": "/private/tmp/notes.txt"})
        )
        assert res.allow is False, f"Expected fail-closed outside read in mode={mode}"

    assert (await approver(ApprovalRequest(tool_name="Read", input={}))).allow is True

    # Unknown tool stays fail-closed
    unknown = await approver(ApprovalRequest(tool_name="mystery_rpc_tool", input={}))
    assert unknown.allow is False


# ---------------------------------------------------------------------------
# 3. Usage & rate-limit contract parsers
# ---------------------------------------------------------------------------

def test_acp_usage_and_rate_limit_parsers() -> None:
    u = update_usage(
        {
            "update": {
                "sessionUpdate": "usage_update",
                "usage": {"inputTokens": 100, "outputTokens": 25, "cachedReadTokens": 10},
            }
        }
    )
    assert u is not None
    assert u["prompt_tokens"] == 100
    assert u["completion_tokens"] == 25
    assert u["cached_tokens"] == 10
    assert u["total_tokens"] == 125
    assert u["usage_reported"] is True

    ru = prompt_result_usage(
        {"_meta": {"usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}}}
    )
    assert ru is not None and ru["total_tokens"] == 70

    rl = update_rate_limit(
        {
            "update": {
                "sessionUpdate": "rate_limit",
                "rate_limit_info": {
                    "rateLimitType": "five_hour",
                    "utilization": 0.82,
                    "resetsAt": "14:00",
                },
            }
        }
    )
    assert rl == {"type": "rate_limit", "window": "five_hour", "pct": 82.0, "resets_at": "14:00"}

    rl_zero = update_rate_limit(
        {"update": {"sessionUpdate": "rate_limit", "pct": 0.0}}, provider="agy"
    )
    assert rl_zero == {
        "type": "rate_limit",
        "window": "session",
        "pct": 0.0,
        "resets_at": "",
        "provider": "agy",
    }

    rl_null_util = update_rate_limit(
        {"update": {"sessionUpdate": "rate_limit", "utilization": None, "pct": 0.5}},
        provider="agy",
    )
    assert rl_null_util is not None and rl_null_util["pct"] == 0.5

    # Error-text parsing & high usage badge
    w = parse_rate_limit_error("HTTP 429 rate limit exceeded; try again in 45m", provider="agy")
    assert w is not None and w.provider == "agy" and w.pct == 100.0 and "45m" in w.resets_at
    assert parse_rate_limit_error("syntax error on line 3", provider="agy") is None

    assert high_usage_warning([QuotaWindow("claude", "five_hour", 79.9)]) is None
    assert high_usage_warning([QuotaWindow("claude", "five_hour", 84.4)]) == "quota 84%"


# ---------------------------------------------------------------------------
# 4. ACPLiveConfig equality, secret hiding, CLI flags
# ---------------------------------------------------------------------------

def test_acp_live_config_and_cli_command(tmp_path: Path) -> None:
    add_dir = tmp_path / "extra"
    add_dir.mkdir()
    secret_mcp = [
        {
            "type": "http",
            "name": "atlas",
            "url": "http://127.0.0.1:9999/mcp",
            "headers": {"Authorization": "Bearer TOP_SECRET"},
        }
    ]
    c1 = ACPLiveConfig(
        preset="agy",
        command=("agy", "acp"),
        cwd=tmp_path,
        add_dirs=(add_dir,),
        mcp_servers_json=ACPLiveConfig.mcp_json(secret_mcp),
        owner="s1",
    )
    c2 = ACPLiveConfig(
        preset="agy",
        command=("agy", "acp"),
        cwd=tmp_path.resolve(),
        add_dirs=(add_dir.resolve(),),
        mcp_servers_json=ACPLiveConfig.mcp_json(secret_mcp),
        owner="s1",
    )
    assert c1 == c2
    assert "TOP_SECRET" not in repr(c1)

    cmd = c1.cli_command()
    assert "--sandbox" in cmd
    assert "--process-per-session" in cmd
    assert "--add-dir" in cmd and str(add_dir.resolve()) in cmd

    # stdio MCP does not add --process-per-session
    c_stdio = ACPLiveConfig(
        preset="agy",
        command=("agy", "acp"),
        cwd=tmp_path,
        mcp_servers_json=ACPLiveConfig.mcp_json([{"name": "stdio_srv", "command": "mcp"}]),
    )
    assert "--process-per-session" not in c_stdio.cli_command()

    # Descendants of system roots must never enter extra_read_paths / extra_write_paths
    from atlas.harnesses.acp import _acp_sandbox_config

    sys_desc = Path("/usr/bin")
    sb_cfg = _acp_sandbox_config(
        tmp_path, allow_writes=True, preset_name="agy", add_dirs=(sys_desc,)
    )
    assert sys_desc.resolve() not in sb_cfg.extra_write_paths
    assert sys_desc.resolve() not in sb_cfg.extra_read_paths


# ---------------------------------------------------------------------------
# 5. Live manager: reuse, set_model, recycle, resume fallback, owner isolation
# ---------------------------------------------------------------------------

async def test_acp_live_manager_reuse_set_model_recycle_and_fallback(tmp_path: Path) -> None:
    script = _write_server(tmp_path)
    log_path = tmp_path / "acp.log"
    spawned: list[list[str]] = []
    mgr = ACPLiveSessionManager(
        spawn_fn=_make_spawn_fn(script, spawned=spawned, extra_env={"ACP_LOG_PATH": str(log_path)}),
        terminate_fn=_terminate_proc,
    )
    try:
        cfg = ACPLiveConfig(preset="agy", command=("agy", "acp"), cwd=tmp_path, owner="sess-a")
        t1, sid1, inv1 = await mgr.run_turn(cfg, "hello 1", model="neon-medium", select_model=True)
        t2, sid2, _ = await mgr.run_turn(cfg, "hello 2", model="neon-high", select_model=True)
        assert len(spawned) == 1
        assert sid1 == sid2 == "acp-sess-1"
        assert "reply#1" in t1 and "model=neon-medium" in t1
        assert "reply#2" in t2 and "model=neon-high" in t2
        assert inv1.total_tokens == 15

        # Config change (owner) recycles process and calls session/resume
        cfg2 = ACPLiveConfig(preset="agy", command=("agy", "acp"), cwd=tmp_path, owner="sess-b")
        t3, sid3, _ = await mgr.run_turn(cfg2, "hello 3", session_id=sid1)
        assert len(spawned) == 2
        assert sid3 == sid1
        assert "reply#1" in t3

        # Unknown session (-32002) spawns #3 to try resume, then falls back to fresh #4
        t4, sid4, inv4 = await mgr.run_turn(
            cfg2,
            "after missing",
            session_id="missing-sid",
            fallback_context="PRIOR SUMMARY",
        )
        assert len(spawned) == 4
        assert inv4.resumed_fresh is True
        assert sid4 == "acp-sess-1"
        assert "PRIOR SUMMARY" in t4

        # Non--32002 resume error propagates as HarnessError instead of fresh fallback
        with pytest.raises(HarnessError, match="Permission denied"):
            await mgr.run_turn(cfg2, "auth fail", session_id="auth-err-sid")
    finally:
        await mgr.close()


# ---------------------------------------------------------------------------
# 6. Permissions, deny-between-turns, paused_seconds, and sensitive reads
# ---------------------------------------------------------------------------

async def test_acp_live_permissions_stray_deny_and_sensitive_reads(tmp_path: Path) -> None:
    script = _write_server(tmp_path)
    (tmp_path / ".env").write_text("SECRET=TOP\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("HELLO\n", encoding="utf-8")
    extra_dir = tmp_path / "extra_dir"
    extra_dir.mkdir()
    extra_file = extra_dir / "ref.txt"
    extra_file.write_text("EXTRA\n", encoding="utf-8")
    stray_out = tmp_path / "stray.txt"
    spawned: list[list[str]] = []

    mgr = ACPLiveSessionManager(
        spawn_fn=_make_spawn_fn(
            script,
            spawned=spawned,
            extra_env={"EXTRA_FILE": str(extra_file), "STRAY_OUT": str(stray_out)},
        ),
        terminate_fn=_terminate_proc,
    )
    try:
        cfg = ACPLiveConfig(
            preset="agy",
            command=("agy", "acp"),
            cwd=tmp_path,
            add_dirs=(extra_dir,),
            owner="s-perm",
        )
        seen: list[ApprovalRequest] = []

        async def approve(req: ApprovalRequest) -> ApprovalDecision:
            seen.append(req)
            await asyncio.sleep(0.25)  # longer than idle timeout below
            return ApprovalDecision(True)

        # Open approval card must NOT count against idle OR total turn timeout
        t_perm, _, _ = await mgr.run_turn(
            cfg,
            "PERM_FLOW",
            approver=approve,
            idle_timeout_seconds=0.1,
            timeout_seconds=0.18,
        )
        assert t_perm == "perm=allow"
        assert seen and seen[0].tool_name == "Bash"

        # Sensitive read refused, normal + add_dir allowed
        t_read, _, _ = await mgr.run_turn(cfg, "READ_SENSITIVE")
        data = json.loads(t_read)
        assert data == {"env_err": True, "notes_ok": True, "extra_ok": True}

        # Stray permission between turns is denied
        t_stray, _, _ = await mgr.run_turn(cfg, "STRAY_PERM_AFTER", approver=approve)
        assert t_stray == "done-before-stray"
        await asyncio.sleep(0.2)
        assert stray_out.read_text(encoding="utf-8") == "deny"
    finally:
        await mgr.close()


# ---------------------------------------------------------------------------
# 7. Steering (version-gated), cancel, timeout retirement, usage events
# ---------------------------------------------------------------------------

async def test_acp_live_steering_usage_and_error_retirement(tmp_path: Path) -> None:
    script = _write_server(tmp_path)
    log_path = tmp_path / "steer.log"
    spawned: list[list[str]] = []
    events: list[dict[str, Any]] = []

    mgr = ACPLiveSessionManager(
        spawn_fn=_make_spawn_fn(script, spawned=spawned, extra_env={"ACP_LOG_PATH": str(log_path)}),
        terminate_fn=_terminate_proc,
        poll_interval=0.05,
    )
    try:
        cfg = ACPLiveConfig(preset="agy", command=("agy", "acp"), cwd=tmp_path, owner="s-steer")
        task = asyncio.create_task(
            mgr.run_turn(cfg, "SLOW_STEER main", on_event=events.append, idle_timeout_seconds=5.0)
        )
        await asyncio.sleep(0.08)
        assert mgr.supports_steering is True
        assert mgr.steer("SLOW_STEER STEER: follow-up") is True
        text, _, _ = await task
        assert "start " in text and "end" in text
        assert "steered:SLOW_STEER STEER: follow-up" in text
        assert mgr.queued_steer_count == 0
        # Steering must NEVER send session/cancel
        log_txt = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        assert "session/cancel" not in log_txt

        # Usage & rate-limit updates (cached_tokens from update not clobbered by result)
        _, _, inv_u = await mgr.run_turn(cfg, "USAGE_TEST", on_event=events.append)
        assert inv_u.total_tokens == 200
        assert inv_u.cached_tokens == 20
        assert any(
            e.get("type") == "rate_limit" and e.get("pct") == 85.0 and e.get("provider") == "agy"
            for e in events
        )

        # Idle timeout retires process
        with pytest.raises(HarnessError, match="no output"):
            await mgr.run_turn(cfg, "HANG_IDLE", idle_timeout_seconds=0.15, timeout_seconds=5.0)
        assert mgr.alive is False
    finally:
        await mgr.close()

    # Older agy (< 1.5.0) disables steering
    old_mgr = ACPLiveSessionManager(
        spawn_fn=_make_spawn_fn(script, spawned=[], extra_env={"FAKE_ACP_VERSION": "1.4.9"}),
        terminate_fn=_terminate_proc,
    )
    try:
        cfg_old = ACPLiveConfig(preset="agy", command=("agy", "acp"), cwd=tmp_path, owner="old")
        await old_mgr.run_turn(cfg_old, "hi")
        assert old_mgr.supports_steering is False
        assert old_mgr.steer("nope") is False
    finally:
        await old_mgr.close()


# ---------------------------------------------------------------------------
# 8. Config validation, conftest guard, toolbar badge, driver routing
# ---------------------------------------------------------------------------

def test_config_validation_conftest_guard_and_toolbar() -> None:
    _validate_chat_config({"acp_live_session": True, "agy_chat_transport": "cli"})
    _validate_chat_config({"acp_live_session": False, "agy_chat_transport": "acp"})
    with pytest.raises(ValueError, match="acp_live_session"):
        _validate_chat_config({"acp_live_session": "yes"})
    with pytest.raises(ValueError, match="agy_chat_transport"):
        _validate_chat_config({"agy_chat_transport": "grpc"})

    bar = format_bottom_toolbar(
        permissions="ask",
        plan_next=False,
        driver="acp:agy",
        ctx_pct=None,
        branch=None,
        stashed=False,
        bg_count=0,
        multiline=False,
        queued_steers=2,
        quota_warning="quota 85%",
    )
    assert "[queued 2]" in bar and "quota 85%" in bar


async def test_conftest_blocks_real_acp_live_spawn(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="real `agy acp`"):
        await acp_live._spawn_acp_live_process(
            ["agy", "acp"], cwd=tmp_path, env={}, registry_path=tmp_path / "pids.jsonl"
        )


async def test_conftest_blocks_unmarked_test_even_when_acp_contract_env_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ATLAS_ACP_CONTRACT", "1")
    with pytest.raises(RuntimeError, match="real `agy acp`"):
        await acp_live._spawn_acp_live_process(
            ["agy", "acp"], cwd=tmp_path, env={}, registry_path=tmp_path / "pids.jsonl"
        )


async def test_acp_client_uses_native_sandbox_for_agy_and_outer_seatbelt_for_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses import acp as acp_mod

    script = _write_server(tmp_path)
    wrap_calls: list[list[str]] = []
    spawned: list[list[str]] = []
    fake_temp = tmp_path / "fake-sbx"
    fake_temp.mkdir()

    def fake_wrap(argv: list[str], *, cfg: Any, env: dict[str, str]) -> Any:
        del cfg
        wrap_calls.append(list(argv))
        return list(argv), dict(env), fake_temp, True

    monkeypatch.setattr(acp_mod, "wrap_argv_with_sandbox", fake_wrap)
    orig_which = acp_mod.shutil.which
    monkeypatch.setattr(
        acp_mod.shutil,
        "which",
        lambda exe, path=None: "/usr/bin/agy" if exe == "agy" else orig_which(exe, path=path),
    )
    real_spawn = _make_spawn_fn(script, spawned=spawned)

    # agy without --sandbox appends it once and skips outer Seatbelt
    c_agy = acp_mod.ACPClient(
        ["agy", "acp"],
        cwd=tmp_path,
        env={},
        allow_writes=False,
        sandbox=True,
        allow_network=True,
        preset_name="agy",
        spawn_fn=real_spawn,
        terminate_fn=_terminate_proc,
        wrap_sandbox_with_spawn_fn=True,
    )
    async with c_agy:
        assert c_agy.sandboxed is True
    assert wrap_calls == []
    assert spawned[-1] == ["agy", "acp", "--sandbox"]

    # agy with --sandbox already present does not duplicate it
    c_agy2 = acp_mod.ACPClient(
        ["agy", "acp", "--sandbox"],
        cwd=tmp_path,
        env={},
        allow_writes=False,
        sandbox=True,
        allow_network=True,
        preset_name="agy",
        spawn_fn=real_spawn,
        terminate_fn=_terminate_proc,
        wrap_sandbox_with_spawn_fn=True,
    )
    async with c_agy2:
        assert c_agy2.sandboxed is True
    assert wrap_calls == []
    assert spawned[-1] == ["agy", "acp", "--sandbox"]

    # agy fails closed on allow_network=False with sandbox=True (cannot enforce)
    c_agy_nonet = acp_mod.ACPClient(
        ["agy", "acp"],
        cwd=tmp_path,
        env={},
        allow_writes=True,
        sandbox=True,
        allow_network=False,
        preset_name="agy",
        spawn_fn=real_spawn,
        terminate_fn=_terminate_proc,
        wrap_sandbox_with_spawn_fn=True,
    )
    before_spawns = len(spawned)
    with pytest.raises(acp_mod.HarnessUnavailableError, match="allow_network"):
        await c_agy_nonet.__aenter__()
    assert len(spawned) == before_spawns

    # agy fails closed on read-only in-folder mode with sandbox=True
    c_agy_ro = acp_mod.ACPClient(
        ["agy", "acp"],
        cwd=tmp_path,
        env={},
        allow_writes=False,
        in_folder=True,
        sandbox=True,
        allow_network=True,
        preset_name="agy",
        spawn_fn=real_spawn,
        terminate_fn=_terminate_proc,
        wrap_sandbox_with_spawn_fn=True,
    )
    with pytest.raises(acp_mod.HarnessUnavailableError, match="read-only"):
        await c_agy_ro.__aenter__()
    assert len(spawned) == before_spawns

    # Non-agy presets still wrap with outer Seatbelt
    c_claude = acp_mod.ACPClient(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={},
        allow_writes=False,
        sandbox=True,
        preset_name="claude",
        spawn_fn=real_spawn,
        terminate_fn=_terminate_proc,
        wrap_sandbox_with_spawn_fn=True,
    )
    async with c_claude:
        assert c_claude.sandboxed is True
    assert len(wrap_calls) == 1
    assert wrap_calls[0] == [sys.executable, str(script)]


async def test_acp_agy_refused_in_read_only_and_transport_falls_back_to_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.engine.policy import SessionPolicy
    from atlas.harnesses import acp as acp_mod
    from atlas.harnesses.antigravity import AntigravityCLIAdapter
    from atlas.harnesses.base import HarnessError, HarnessInvocationResult
    from atlas.router import ModelRouter
    from atlas.tui.drivers import HarnessChatDriver

    assert (
        SessionPolicy(permission_mode="read-only").turn_works_in_folder(
            "acp", direct=True, has_approver=True, preset="agy"
        )
        is False
    )
    assert (
        SessionPolicy(permission_mode="auto-edit").turn_works_in_folder(
            "acp", direct=True, has_approver=True, preset="agy"
        )
        is True
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    app_py = repo / "app.py"
    app_py.write_text("SAFE = 1\n", encoding="utf-8")
    sess_ws = tmp_path / "sess" / "harness-workspaces" / "acp_agy"
    calls: list[str] = []

    class _FailIfCalledACPLive:
        async def run_turn(self, *_a: Any, **_kw: Any) -> Any:
            calls.append("acp_live")
            raise AssertionError("acp_live must not run for agy in read-only mode")

    async def fail_oneshot(self: Any, **_kw: Any) -> Any:
        calls.append("acp_oneshot")
        raise AssertionError("ACPAdapter must not run for acp:agy in read-only mode")

    monkeypatch.setattr(acp_mod.ACPAdapter, "run_workspace_task", fail_oneshot)

    cfg = tmp_path / "cfg_cli.yaml"
    cfg.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  acp_live_session: true\n  agy_chat_transport: cli\n",
        encoding="utf-8",
    )
    drv = HarnessChatDriver(
        driver_name="acp:agy",
        router=ModelRouter(cfg),
        acp_live_manager=_FailIfCalledACPLive(),  # type: ignore[arg-type]
    )
    for direct in (True, False):
        with pytest.raises(HarnessError, match="read-only"):
            await drv.run_turn(
                user_text="inspect",
                workspace=repo,
                permission_mode="read-only",
                session_workspace=sess_ws,
                direct=direct,
            )
    assert calls == []
    assert app_py.read_text(encoding="utf-8") == "SAFE = 1\n"

    # With agy_chat_transport: acp, read-only mode falls back to agy -p with read-only settings
    captured_settings: list[dict[str, Any]] = []

    async def fake_agy_cli(self: Any, **kw: Any) -> tuple[str, str, HarnessInvocationResult]:
        calls.append("agy_cli")
        spath = kw.get("settings_path")
        captured_settings.append(
            json.loads(Path(spath).read_text(encoding="utf-8")) if spath else {}
        )
        return (
            "cli-ro-ok",
            "conv-ro",
            HarnessInvocationResult(
                text="cli-ro-ok", used_model="gemini-4-neon-medium", harness="agy"
            ),
        )

    monkeypatch.setattr(AntigravityCLIAdapter, "run_chat_turn", fake_agy_cli)
    cfg_acp = tmp_path / "cfg_acp.yaml"
    cfg_acp.write_text(
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  acp_live_session: true\n  agy_chat_transport: acp\n",
        encoding="utf-8",
    )
    drv_cli = HarnessChatDriver(
        driver_name="neon-medium",
        router=ModelRouter(cfg_acp),
        acp_live_manager=_FailIfCalledACPLive(),  # type: ignore[arg-type]
    )
    res = await drv_cli.run_turn(
        user_text="inspect",
        workspace=repo,
        permission_mode="read-only",
        session_workspace=tmp_path / "sess" / "harness-workspaces" / "agy",
        direct=True,
        agy_settings={"permissions": {"deny": ["write_file(*)"]}},
    )
    assert calls == ["agy_cli"]
    assert res.text == "cli-ro-ok"
    assert "write_file(*)" in captured_settings[0]["permissions"]["deny"]


async def test_acp_adapter_agy_run_structured_requires_complete_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses import acp as acp_mod
    from atlas.harnesses.base import HarnessError

    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    (work / "escape_link").symlink_to(outside)

    async def should_not_run(self: Any, **_kw: Any) -> Any:
        raise AssertionError("agy run_structured must fail before spawning on incomplete snapshot")

    monkeypatch.setattr(acp_mod.ACPAdapter, "_run", should_not_run)
    adapter = acp_mod.ACPAdapter(
        command=["agy", "acp"], name="agy", preset="agy", allow_network=True
    )
    with pytest.raises(HarnessError, match="without outer Seatbelt"):
        await adapter.run_structured(
            role="review",
            model="agy",
            system="s",
            user="u",
            cwd=work,
            sandbox=True,
        )


async def test_harness_chat_driver_acp_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses.base import HarnessInvocationResult

    repo = tmp_path / "repo"
    repo.mkdir()
    session_ws = tmp_path / "sess" / "harness-workspaces" / "acp_agy"
    calls: list[str] = []

    class _FakeACPLive:
        async def run_turn(self, cfg: ACPLiveConfig, prompt: str, **kw: Any) -> Any:
            calls.append(f"live:{cfg.preset}:{kw.get('model')}:{kw.get('select_model')}")
            inv = HarnessInvocationResult(
                text="live-ok",
                used_model=str(kw.get("model") or cfg.preset),
                harness="acp:agy",
            )
            return ("live-ok", "sid-live", inv)

    class _FakeACPAdapter:
        last_session_id = "sid-oneshot"

        async def run_workspace_task(self, **kw: Any) -> Any:
            calls.append(f"oneshot:{kw.get('model')}")
            inv = HarnessInvocationResult(text="oneshot-ok", used_model="agy", harness="acp:agy")
            return None, inv

    monkeypatch.setattr(
        "atlas.tui.drivers.ACPAdapter.from_config",
        lambda _cfg: _FakeACPAdapter(),
    )

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n"
        "chat:\n  acp_live_session: true\n  agy_chat_transport: cli\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg_path)

    # acp:agy in-folder -> live
    drv = HarnessChatDriver(driver_name="acp:agy", router=router, acp_live_manager=_FakeACPLive())  # type: ignore[arg-type]
    await drv.run_turn(
        user_text="hi",
        workspace=repo,
        session_workspace=session_ws,
        permission_mode="ask",
        direct=True,
        approver_factory=lambda _ws: (lambda _req: asyncio.sleep(0)),  # type: ignore[return-value,arg-type]
    )
    assert calls[-1] == "live:agy:None:False"

    # acp:agy untrusted (copy) -> one-shot
    await drv.run_turn(
        user_text="hi",
        workspace=repo,
        session_workspace=session_ws,
        permission_mode="ask",
        direct=False,
    )
    assert calls[-1] == "oneshot:agy"

    # neon-medium with agy_chat_transport: acp -> live with select_model=True
    cfg_path.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n"
        "chat:\n  acp_live_session: true\n  agy_chat_transport: acp\n",
        encoding="utf-8",
    )
    router_acp = ModelRouter(cfg_path)
    drv_agy = HarnessChatDriver(
        driver_name="neon-medium", router=router_acp, acp_live_manager=_FakeACPLive()  # type: ignore[arg-type]
    )
    await drv_agy.run_turn(
        user_text="hi",
        workspace=repo,
        session_workspace=tmp_path / "sess" / "harness-workspaces" / "neon-medium",
        permission_mode="ask",
        direct=True,
        approver_factory=lambda _ws: (lambda _req: asyncio.sleep(0)),  # type: ignore[return-value,arg-type]
    )
    assert calls[-1] == "live:agy:gemini-4-neon-medium:True"


async def test_session_teardown_steer_and_rate_limit_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from rich.console import Console

    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.branding import load_branding
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n"
        "chat:\n  driver: acp:agy\n  acp_live_session: true\n  agy_chat_transport: cli\n",
        encoding="utf-8",
    )
    router = ModelRouter(cfg_path)
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=tmp_path, driver="acp:agy", permissions="ask")
    renderer = TUIRenderer(load_branding(tmp_path), Console(file=io.StringIO(), no_color=True))
    sess = AtlasInteractiveSession(
        workspace=tmp_path,
        router=router,
        store=store,
        meta=meta,
        brand=renderer.brand,
        renderer=renderer,
    )

    closed: list[str] = []
    steered: list[str] = []

    async def fake_close() -> None:
        closed.append("acp")

    def fake_steer(text: str) -> bool:
        steered.append(text)
        return True

    monkeypatch.setattr(sess._acp_live, "close", fake_close)
    monkeypatch.setattr(sess._acp_live, "steer", fake_steer)

    # _on_steer_submit routes to _acp_live when busy
    sess._busy = "turn"
    assert sess._on_steer_submit("check edge case") is True
    assert steered == ["check edge case"]
    sess._busy = None

    # /clear and /trust off close _acp_live
    await sess.handle_slash("clear", [], "")
    assert len(closed) == 1
    await sess.handle_slash("trust", ["off"], "off")
    assert len(closed) == 2

    # switch_model to a non-ACP model closes _acp_live
    await sess.switch_model("openrouter/openai/gpt-4o", announce=False)
    assert len(closed) == 3

    # 429 HarnessError in handle_chat_turn records a QuotaWindow
    sess.meta.driver = "acp:agy"

    async def fail_429(self: Any, **kw: Any) -> Any:
        raise HarnessError("HTTP 429 quota exceeded; resets in 20m")

    monkeypatch.setattr(HarnessChatDriver, "run_turn", fail_429)
    with pytest.raises(HarnessError, match="429"):
        await sess.handle_chat_turn("trigger quota")
    assert "agy:rate_limit" in sess._rate_limits
    assert sess._rate_limits["agy:rate_limit"].pct == 100.0
    assert "20m" in sess._rate_limits["agy:rate_limit"].resets_at


async def test_read_approver_checks_all_aliases_multi_file_and_missing_path(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_text("hi\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "notes.txt"
    outside_file.write_text("notes\n", encoding="utf-8")

    # 1. AbsolutePath alias pointing to .env -> hard-denied (no prompt)
    target = _FakeApprovalTarget(ws)
    target.allow_outside_reads = False
    approver = make_harness_approver(target, who="agy")
    dec_abs_env = await approver(
        ApprovalRequest(tool_name="Read", input={"AbsolutePath": str(ws / ".env")})
    )
    assert dec_abs_env.allow is False
    assert target.reads_asked == []

    # 2. AbsolutePath alias pointing outside workspace -> prompts
    dec_abs_out = await approver(
        ApprovalRequest(tool_name="Read", input={"AbsolutePath": str(outside_file)})
    )
    assert dec_abs_out.allow is False
    assert len(target.reads_asked) == 1
    target.reads_asked.clear()

    # 3. Multi-file Read with .env as second file -> hard-denied
    dec_multi_env = await approver(
        ApprovalRequest(
            tool_name="Read",
            input={
                "file_path": str(ws / "README.md"),
                "paths": [str(ws / "README.md"), str(ws / ".env")],
            },
        )
    )
    assert dec_multi_env.allow is False
    assert target.reads_asked == []

    # 4. ACP permission_request_for_approval preserves all locations -> second .env denied
    tool, data = permission_request_for_approval(
        {
            "toolCall": {
                "kind": "read",
                "title": "read_file",
                "rawInput": {},
                "locations": [
                    {"path": str(ws / "README.md")},
                    {"path": str(ws / ".env")},
                ],
            }
        }
    )
    assert tool == "Read"
    dec_acp_loc = await approver(ApprovalRequest(tool_name=tool, input=data))
    assert dec_acp_loc.allow is False
    assert target.reads_asked == []

    # 5. Multi-file with outside file -> prompts naming outside file
    dec_multi_out = await approver(
        ApprovalRequest(
            tool_name="Read",
            input={"paths": [str(ws / "README.md"), str(outside_file)]},
        )
    )
    assert dec_multi_out.allow is False
    assert len(target.reads_asked) == 1
    assert str(outside_file.resolve()) in target.reads_asked[0][1]
    target.reads_asked.clear()

    # 6. Multi-file with outside file AND .env -> hard-denied immediately without prompting
    dec_multi_mixed = await approver(
        ApprovalRequest(
            tool_name="Read",
            input={"paths": [str(outside_file), str(ws / ".env")]},
        )
    )
    assert dec_multi_mixed.allow is False
    assert target.reads_asked == []

    # 7. rawInput.locations cannot shadow toolCall.locations
    tool_shadow, data_shadow = permission_request_for_approval(
        {
            "toolCall": {
                "kind": "read",
                "title": "read_file",
                "rawInput": {"path": str(ws / "README.md"), "locations": []},
                "locations": [{"path": str(ws / ".env")}],
            }
        }
    )
    dec_shadow = await approver(ApprovalRequest(tool_name=tool_shadow, input=data_shadow))
    assert dec_shadow.allow is False
    assert target.reads_asked == []

    # 8. Case-insensitive FILE://, file://~ home, percent-encoded %2eenv, nested list, and NUL byte
    for evil in (
        {"uri": "FILE:///etc/shadow"},
        {"file_path": "FILE:///etc/shadow"},
        {"uri": "file://~/.ssh/id_rsa"},
        {"uri": f"file://{(ws / '.env').as_posix().replace('.env', '%2eenv')}"},
        {"file_path": str(ws / "README.md"), "paths": [[str(ws / "README.md"), str(ws / ".env")]]},
        {"uri": f"file://{(ws / 'a').as_posix()}%00b"},
    ):
        dec_evil = await approver(ApprovalRequest(tool_name="Read", input=evil))
        assert dec_evil.allow is False, f"Should have denied {evil}"
        assert target.reads_asked == [], f"Should not have prompted for {evil}"

    # 9. Empty dict or unrecognized keys -> NEVER silently allowed; prompts user
    for payload in ({}, {"unknown_key": "x"}):
        target.allow_outside_reads = False
        target.reads_asked.clear()
        denied = await approver(ApprovalRequest(tool_name="Read", input=payload))
        assert denied.allow is False
        assert len(target.reads_asked) == 1

        target.allow_outside_reads = True
        target.reads_asked.clear()
        allowed = await approver(ApprovalRequest(tool_name="Read", input=payload))
        assert allowed.allow is True
        assert len(target.reads_asked) == 1


async def test_acp_edit_names_all_locations_prompts_sensitive_in_auto_edit_and_nested_reads(
    tmp_path: Path,
) -> None:
    from atlas.tui.tools import WorkspaceToolkit

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_text("hi\n", encoding="utf-8")
    (ws / "notes.txt").write_text("notes\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (ws / "secrets.yaml").write_text("k: v\n", encoding="utf-8")
    (ws / ".git-credentials").write_text("https://tok\n", encoding="utf-8")

    asked: list[tuple[str, str, str]] = []

    async def cb(action: str, title: str, preview: str) -> str:
        asked.append((action, title, preview))
        return "n"

    # 1. Edit card must name .env when rawInput.path is notes.txt and toolCall.locations has .env
    tk_ask = WorkspaceToolkit(ws, permission_mode="ask", approval_cb=cb)
    approver_ask = make_harness_approver(tk_ask, who="agy")
    tool, data = permission_request_for_approval(
        {
            "toolCall": {
                "kind": "edit",
                "title": "write_file",
                "rawInput": {"path": "notes.txt", "content": "x"},
                "locations": [{"path": ".env"}],
            }
        }
    )
    dec = await approver_ask(ApprovalRequest(tool_name=tool, input=data))
    assert dec.allow is False
    assert len(asked) == 1
    assert ".env" in asked[0][1]

    # 2. In auto-edit mode, editing .env MUST still prompt, while notes.txt auto-approves
    asked.clear()
    tk_auto = WorkspaceToolkit(ws, permission_mode="auto-edit", approval_cb=cb)
    approver_auto = make_harness_approver(tk_auto, who="agy")
    ok_notes = await approver_auto(
        ApprovalRequest(tool_name="Write", input={"file_path": "notes.txt", "content": "ok"})
    )
    assert ok_notes.allow is True
    assert asked == []

    deny_env = await approver_auto(
        ApprovalRequest(tool_name="Write", input={"file_path": ".env", "content": "BAD=1"})
    )
    assert deny_env.allow is False
    assert len(asked) == 1
    assert asked[0][0] == "write_sensitive"
    assert ".env" in asked[0][1]

    # 3. Nested / case-variant secret read alongside harmless file_path -> hard-denied
    for payload in (
        {"file_path": "README.md", "extra": {"FilePath": ".env"}},
        {"file_path": "README.md", "FilePaths": ["README.md", "secrets.yaml"]},
        {"file_path": "README.md", "paths": [".git-credentials"]},
    ):
        dec_r = await approver_auto(ApprovalRequest(tool_name="Read", input=payload))
        assert dec_r.allow is False, f"Should have denied {payload}"
