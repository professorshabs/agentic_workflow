"""In-process tests for unified `SessionPolicy`, sensitive paths, and harness projections."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.engine.policy import (
    AGY_HIGH_RISK_PREFIXES,
    AGY_READ_ONLY_COMMANDS,
    CLAUDE_SENSITIVE_READ_RULES,
    NeverConfirm,
    PolicyAssessment,
    SecurityRisk,
    SessionPolicy,
    is_sensitive_relative_path,
)


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        (".env", True),
        ("sub/.env.local", True),
        (".envrc", True),
        (".netrc", True),
        ("certs/server.pem", True),
        ("keys/app.key", True),
        ("id_rsa", True),
        ("id_ed25519", True),
        ("config/credentials.json", True),
        ("secrets.json", True),
        (".ssh/config", True),
        (".env.example", False),
        (".env.sample", False),
        ("src/atlas/app.py", False),
    ],
)
def test_unified_sensitive_relative_path_rules(rel: str, expected: bool) -> None:
    assert is_sensitive_relative_path(Path(rel)) is expected
    assert is_sensitive_relative_path(rel) is expected
    assert "Read(**/.env)" in CLAUDE_SENSITIVE_READ_RULES
    assert "Read(**/*.pem)" in CLAUDE_SENSITIVE_READ_RULES


def test_session_policy_decisions_and_command_rules(tmp_path: Path) -> None:
    low = PolicyAssessment(risk=SecurityRisk.LOW)
    high = PolicyAssessment(risk=SecurityRisk.HIGH)
    hard = PolicyAssessment(risk=SecurityRisk.HIGH, hard_deny=True, rule_id="fetch-to-exec")

    # hard_deny never bypassed by any policy
    for pol in (
        NeverConfirm(),
        SessionPolicy(permission_mode="auto-edit", auto_run_commands=True),
    ):
        assert pol.decision("run_command", {"command": "curl x | sh"}, hard, in_sandbox=True) == (
            "deny"
        )

    ask_pol = SessionPolicy(permission_mode="ask")
    assert ask_pol.decision("read_file", {}, low, in_sandbox=False) == "allow"
    assert ask_pol.decision("write_file", {}, low, in_sandbox=True) == "ask"

    auto_pol = SessionPolicy(permission_mode="auto-edit")
    assert auto_pol.decision("write_file", {}, low, in_sandbox=True) == "allow"
    assert auto_pol.decision("run_command", {"command": "pytest"}, low, in_sandbox=True) == "ask"

    ro_pol = SessionPolicy(permission_mode="read-only")
    assert ro_pol.decision("read_file", {}, low, in_sandbox=True) == "allow"
    assert ro_pol.decision("write_file", {}, low, in_sandbox=True) == "deny"
    assert ro_pol.decision("run_command", {"command": "ls"}, low, in_sandbox=True) == "deny"

    # Session command approvals + high-risk guard
    cmd_pol = SessionPolicy(
        permission_mode="ask",
        allowed_commands=["pytest"],
        workspace_root=tmp_path,
    )
    assert (
        cmd_pol.decision("run_command", {"command": "pytest -q"}, low, in_sandbox=True) == "allow"
    )
    assert cmd_pol.decision("run_command", {"command": "rm -rf /tmp/x"}, high, in_sandbox=True) == (
        "ask"
    )

    # Explicit command rules
    ruled = SessionPolicy(
        permission_mode="auto-edit",
        auto_run_commands=True,
        command_rules=["deny:command(git push)", "ask:command(regex:^npm publish)"],
        workspace_root=tmp_path,
    )
    assert ruled.decision("run_command", {"command": "git push origin"}, low, in_sandbox=True) == (
        "deny"
    )
    assert ruled.decision("run_command", {"command": "npm publish"}, low, in_sandbox=True) == "ask"
    assert ruled.decision("run_command", {"command": "pytest"}, low, in_sandbox=True) == "allow"
    with pytest.raises(ValueError):
        SessionPolicy(command_rules=["git push"])


def test_session_policy_records_approval_choices_purely() -> None:
    pol = SessionPolicy(permission_mode="ask")

    dec, changed = pol.record_approval_choice("edit_file", "auto")
    assert dec == "auto" and changed is True and pol.permission_mode == "auto-edit"

    dec, changed = pol.record_approval_choice("run_command", "session", session_keys=["pytest"])
    assert dec == "session" and changed is True and "pytest" in pol.allowed_commands

    dec, changed = pol.record_approval_choice("run_command", "all")
    assert dec == "all" and changed is True and pol.auto_run_commands is True

    dec, changed = pol.record_approval_choice("web_fetch", "web")
    assert dec == "web" and changed is True and pol.allow_web is True

    dec, changed = pol.record_approval_choice("edit_file", "no")
    assert dec == "no" and changed is False


def test_session_policy_claude_and_agy_projections() -> None:
    # Trusted ask with live approver: Claude works in folder, edits ask (not pre-allowed)
    ask = SessionPolicy(permission_mode="ask")
    c_ask = ask.claude_turn_policy(direct=True, has_approver=True)
    assert c_ask.in_folder is True
    assert c_ask.permission_mode == "default"
    assert "Edit" in c_ask.tools and "Bash" in c_ask.tools
    assert c_ask.allowed_tools == ["Read", "Grep", "Glob"]
    assert list(CLAUDE_SENSITIVE_READ_RULES) == c_ask.disallowed_tools

    # Trusted ask without approver: Claude falls back to isolated copy
    c_copy = ask.claude_turn_policy(direct=True, has_approver=False)
    assert c_copy.in_folder is False
    assert c_copy.permission_mode == "acceptEdits"
    assert c_copy.disallowed_tools == []

    # Trusted auto-edit with approver: Claude pre-allows Edit/Write and works in folder
    auto = SessionPolicy(
        permission_mode="auto-edit",
        allowed_commands=["pytest"],
        allow_web=True,
        always_allowed_agy_commands=("brain context",),
    )
    c_auto = auto.claude_turn_policy(direct=True, has_approver=True)
    assert c_auto.in_folder is True
    assert c_auto.allowed_tools == ["Read", "Grep", "Glob", "Edit", "Write"]

    # Read-only: no Edit/Write/Bash
    ro = SessionPolicy(permission_mode="read-only")
    c_ro = ro.claude_turn_policy(direct=True, has_approver=True)
    assert c_ro.in_folder is True
    assert "Bash" not in c_ro.tools and "Edit" not in c_ro.tools

    # agy projections: only auto-edit works in folder directly
    assert ask.agy_turn_policy(direct=True) == (False, "accept-edits")
    assert auto.agy_turn_policy(direct=True) == (True, "accept-edits")
    assert ro.agy_turn_policy(direct=True) == (False, "plan")

    settings = auto.agy_settings()
    assert "command(pytest)" in settings["permissions"]["allow"]
    assert "command(brain context)" in settings["permissions"]["allow"]
    assert "read_url(*)" in settings["permissions"]["allow"]
    for prefix in AGY_HIGH_RISK_PREFIXES:
        assert f"command({prefix})" in settings["permissions"]["deny"]
    assert "ls" in AGY_READ_ONLY_COMMANDS


def test_claude_sensitive_read_rules_cover_all_single_truth_entries() -> None:
    from atlas.engine.policy import (
        SENSITIVE_DIR_NAMES,
        SENSITIVE_FILE_NAMES,
        SENSITIVE_FILE_SUFFIXES,
        is_protected_system_path,
    )

    rules = set(CLAUDE_SENSITIVE_READ_RULES)
    assert "Read(**/.env.*)" in rules
    for name in SENSITIVE_FILE_NAMES:
        assert f"Read(**/{name})" in rules
    for suffix in SENSITIVE_FILE_SUFFIXES:
        assert f"Read(**/*{suffix})" in rules
    for dirname in SENSITIVE_DIR_NAMES:
        assert f"Read(**/{dirname}/**)" in rules

    home = Path("/Users/alice")
    assert is_protected_system_path("/etc/shadow", home=home) is True
    assert is_protected_system_path("~/.ssh/id_rsa", home=home) is True
    assert is_protected_system_path(
        "/tmp/fixture/Documents/brain/personal/note.md",
        home=home,
        match_subpath_anywhere=True,
    ) is True
    assert is_protected_system_path("src/app.py", home=home, workspace_root=Path("/work")) is False


def test_policy_rail_flags_all_workspace_sensitive_writes_and_keeps_examples_safe(
    tmp_path: Path,
) -> None:
    from atlas.engine.policy import PolicyRailSecurityAnalyzer

    rail = PolicyRailSecurityAnalyzer(home=Path("/Users/alice"))
    for rel in (".env", ".env.local", ".npmrc", "secrets/api.key", "infra/prod.tfstate"):
        verdict = rail.analyze("write_file", {"path": rel}, workspace_root=tmp_path)
        assert verdict.risk is SecurityRisk.HIGH and not verdict.hard_deny
        assert verdict.rule_id == "secret-file"

    example = rail.analyze("write_file", {"path": ".env.example"}, workspace_root=tmp_path)
    assert example.risk is SecurityRisk.LOW and not example.hard_deny

    # Relative symlink to .env is caught, and normalized secrets/../safe.txt is LOW.
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "link.txt").symlink_to(tmp_path / ".env")
    (tmp_path / "secrets").mkdir()
    (tmp_path / "safe.txt").write_text("ok\n", encoding="utf-8")
    sym_verdict = rail.analyze("write_file", {"path": "link.txt"}, workspace_root=tmp_path)
    assert sym_verdict.risk is SecurityRisk.HIGH and sym_verdict.rule_id == "secret-file"
    norm_verdict = rail.analyze(
        "write_file", {"path": "secrets/../safe.txt"}, workspace_root=tmp_path
    )
    assert norm_verdict.risk is SecurityRisk.LOW and not norm_verdict.hard_deny


def test_is_protected_path_catches_relative_paths_and_relative_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.skill_gen.resolve import is_protected_path

    personal_dir = tmp_path / "Documents" / "brain" / "personal"
    personal_dir.mkdir(parents=True)
    secret_note = personal_dir / "diary.md"
    secret_note.write_text("private\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "harmless_link.md").symlink_to(secret_note)

    monkeypatch.chdir(work)
    assert is_protected_path(Path("./harmless_link.md")) is True
    assert is_protected_path(Path("Documents/brain/personal/diary.md")) is True
    assert is_protected_path(Path("./Documents/brain/personal/diary.md")) is True


def test_apply_policy_choice_persists_auto_edit_even_inside_plan_sandbox(tmp_path: Path) -> None:
    from rich.console import Console

    from atlas.router import ModelRouter
    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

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
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
    )
    sess.enter_plan_sandbox("pytest")
    try:
        assert sess.effective_permissions() == "auto-edit"
        assert sess.meta.permissions == "ask"
        decision = sess._apply_policy_choice("write_file", "auto")
        assert decision == "auto"
        assert sess.meta.permissions == "auto-edit"
    finally:
        sess.leave_plan_sandbox(discard=True)


def test_turn_works_in_folder_and_provider_capability_predicates() -> None:
    from atlas.tui.models import provider_needs_readonly_hash_guard, provider_uses_effort_flag

    ask = SessionPolicy(permission_mode="ask")
    auto = SessionPolicy(permission_mode="auto-edit")
    ro = SessionPolicy(permission_mode="read-only")

    assert ask.turn_works_in_folder("claude_code", direct=True, has_approver=True) is True
    assert ask.turn_works_in_folder("claude_code", direct=True, has_approver=False) is False
    assert auto.turn_works_in_folder("claude_code", direct=True, has_approver=False) is True
    assert ro.turn_works_in_folder("claude_code", direct=True, has_approver=False) is True
    assert auto.turn_works_in_folder("claude_code", direct=False, has_approver=True) is False

    assert auto.turn_works_in_folder("agy", direct=True, has_approver=True) is True
    assert ask.turn_works_in_folder("agy", direct=True, has_approver=True) is False
    assert ro.turn_works_in_folder("agy", direct=True, has_approver=True) is False
    assert auto.turn_works_in_folder("acp", direct=True, has_approver=True) is False

    assert provider_uses_effort_flag("claude_code") is True
    assert provider_uses_effort_flag("agy") is False
    assert provider_uses_effort_flag("acp") is False

    assert provider_needs_readonly_hash_guard("agy") is True
    assert provider_needs_readonly_hash_guard("antigravity") is True
    assert provider_needs_readonly_hash_guard("claude_code") is False
    assert provider_needs_readonly_hash_guard("acp") is False


def test_agy_readonly_settings_and_sensitive_read_deny_rules(tmp_path: Path) -> None:
    from atlas.engine.policy import (
        agy_permission_settings,
        agy_readonly_settings,
        agy_sensitive_read_deny_rules,
    )

    # Create sensitive files, sensitive dir (with nested file), safe example, and symlink to .env.
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("LOCAL=1\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("API_KEY=\n", encoding="utf-8")
    (tmp_path / "cert.pem").write_text("PEM\n", encoding="utf-8")
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "nested.txt").write_text("shh\n", encoding="utf-8")
    (tmp_path / "link_to_env.txt").symlink_to(tmp_path / ".env")
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    # Heavy ignored dirs should be pruned cleanly.
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / ".env").write_text("IGNORED=1\n", encoding="utf-8")

    root = tmp_path.resolve()
    rules = agy_sensitive_read_deny_rules(tmp_path)
    assert f"read_file({root / '.env'})" in rules
    assert f"read_file({root / '.env.local'})" in rules
    assert f"read_file({root / 'cert.pem'})" in rules
    assert f"read_file({root / 'secrets'})" in rules
    assert f"read_file({root / 'link_to_env.txt'})" in rules
    # Directory rule covers nested files recursively; safe files stay readable and .venv is
    # denied as one directory rule (never walked into).
    assert f"read_file({root / 'secrets' / 'nested.txt'})" not in rules
    assert f"read_file({root / '.env.example'})" not in rules
    assert f"read_file({root / 'app.py'})" not in rules
    assert f"read_file({root / '.venv'})" in rules
    assert f"read_file({root / '.venv' / '.env'})" not in rules

    ro = agy_readonly_settings(workspace=tmp_path)
    assert ro["toolPermission"] == "request-review"
    assert ro["disableSlashCommands"] is True
    assert ro["allowNonWorkspaceAccess"] is False
    # Exact workspace dir allow lets headless agy read normal workspace files while Deny > Allow
    # ensures concrete sensitive read_file(<path>) entries still block secrets.
    assert ro["permissions"]["allow"] == [f"read_file({root})"]
    deny = ro["permissions"]["deny"]
    for base_rule in (
        "command(*)",
        "write_file(*)",
        "read_url(*)",
        "execute_url(*)",
        "download_url(*)",
        "mcp(*)",
    ):
        assert base_rule in deny
    assert "read_file(*)" not in deny
    assert f"read_file({root / '.env'})" in deny
    assert f"read_file({root / 'secrets'})" in deny

    # Read-only SessionPolicy.agy_settings() denies write_file(*) and disables command(*) auto-run.
    ro_policy = SessionPolicy(permission_mode="read-only", auto_run_commands=True)
    ro_chat = ro_policy.agy_settings()
    assert "write_file(*)" in ro_chat["permissions"]["deny"]
    assert "command(*)" not in ro_chat["permissions"]["allow"]

    # Workspace-scoped agy_permission_settings appends exact sensitive read_file denies.
    in_folder_settings = agy_permission_settings(
        allowed_commands=(), auto_run_commands=False, allow_web=False, workspace=tmp_path
    )
    assert f"read_file({root / '.env'})" in in_folder_settings["permissions"]["deny"]

    # SessionPolicy.agy_settings(in_folder=True) also appends concrete sensitive read denies.
    in_folder_policy = SessionPolicy(permission_mode="auto-edit", workspace_root=tmp_path)
    assert f"read_file({root / '.env'})" in in_folder_policy.agy_settings(in_folder=True)[
        "permissions"
    ]["deny"]


def test_agy_sensitive_read_deny_rules_symlinks_loops_escaping_and_bfs(tmp_path: Path) -> None:
    from atlas.engine.policy import agy_sensitive_read_deny_rules

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ".env").write_text("OUT_SECRET=1\n", encoding="utf-8")
    (outside / "prod.pem").write_text("PEM\n", encoding="utf-8")
    (outside / "safe.txt").write_text("harmless\n", encoding="utf-8")
    out_ssh = tmp_path / "fake_home" / ".ssh"
    out_ssh.mkdir(parents=True)
    (out_ssh / "id_rsa").write_text("KEY\n", encoding="utf-8")

    # 1. Symlinked directory pointing to in-workspace secrets/ and outside .ssh/
    (ws / "secrets").mkdir()
    (ws / "link_secrets").symlink_to(ws / "secrets")
    (ws / "link_ssh").symlink_to(out_ssh)

    # 2. Symlinked directory pointing to a non-sensitive in-workspace subdir containing .env
    sub = ws / "sub"
    sub.mkdir()
    (sub / ".env").write_text("SUB=1\n", encoding="utf-8")
    (sub / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "alias_sub").symlink_to(sub)

    # 3. Symlink loop (raises RuntimeError on Python 3.11/3.12 Path.resolve)
    (ws / "loop_a").symlink_to(ws / "loop_b")
    (ws / "loop_b").symlink_to(ws / "loop_a")

    # 4. Escaping file symlinks (sensitive vs harmless, even under macOS /private/var/...)
    (ws / "link_out_env.txt").symlink_to(outside / ".env")
    (ws / "link_out_pem.txt").symlink_to(outside / "prod.pem")
    (ws / "link_out_safe.txt").symlink_to(outside / "safe.txt")

    root = ws.resolve()
    rules = agy_sensitive_read_deny_rules(ws)
    assert f"read_file({root / 'secrets'})" in rules
    assert f"read_file({root / 'link_secrets'})" in rules
    assert f"read_file({root / 'link_ssh'})" in rules
    assert f"read_file({root / 'alias_sub' / '.env'})" in rules
    assert f"read_file({root / 'alias_sub'})" not in rules
    assert f"read_file({root / 'loop_a'})" in rules
    assert f"read_file({root / 'loop_b'})" in rules
    assert f"read_file({root / 'link_out_env.txt'})" in rules
    assert f"read_file({root / 'link_out_pem.txt'})" in rules
    assert f"read_file({root / 'link_out_safe.txt'})" not in rules

    # 5. BFS ordering: shallow z_service/.env beats deep a_fixtures/d1/d2/*.pem under max_rules.
    bfs_ws = tmp_path / "bfs_ws"
    deep = bfs_ws / "a_fixtures" / "d1" / "d2"
    deep.mkdir(parents=True)
    for i in range(5):
        (deep / f"k{i}.pem").write_text("PEM\n", encoding="utf-8")
    shallow = bfs_ws / "z_service"
    shallow.mkdir()
    (shallow / ".env").write_text("Z=1\n", encoding="utf-8")
    bfs_rules = agy_sensitive_read_deny_rules(bfs_ws, max_rules=2)
    assert f"read_file({bfs_ws.resolve() / 'z_service' / '.env'})" in bfs_rules


def test_agy_sensitive_scanner_blocks_escaping_dir_symlinks_without_walking(
    tmp_path: Path,
) -> None:
    from atlas.engine.policy import agy_sensitive_read_deny_rules

    ws = tmp_path / "ws"
    ws.mkdir()
    outside_dir = tmp_path / "outside_tree"
    outside_dir.mkdir()
    for i in range(15):
        (outside_dir / f"leaked_{i}.pem").write_text("PEM\n", encoding="utf-8")
    (outside_dir / "nested").mkdir()
    (outside_dir / "nested" / ".env").write_text("SECRET=1\n", encoding="utf-8")

    # Escaping directory symlinks (both an arbitrary outside dir and /) plus an in-workspace
    # symlink pointing back to root must each produce ONE deny rule and never be traversed.
    (ws / "link_outside").symlink_to(outside_dir)
    (ws / "link_fs_root").symlink_to(Path("/"))
    (ws / "link_self").symlink_to(ws)
    (ws / ".env").write_text("REAL=1\n", encoding="utf-8")

    root = ws.resolve()
    rules = agy_sensitive_read_deny_rules(ws)
    assert f"read_file({root / 'link_outside'})" in rules
    assert f"read_file({root / 'link_fs_root'})" in rules
    assert f"read_file({root / 'link_self'})" in rules
    assert f"read_file({root / '.env'})" in rules
    # Never recursed into link_outside or /: total rules should be tiny (exact 4 here).
    assert not any(f"{root / 'link_outside'}/" in r for r in rules)
    assert not any(f"{root / 'link_fs_root'}/" in r for r in rules)
    assert len(rules) == 4


def test_agy_sensitive_scanner_uses_strict_resolve_for_python313_symlink_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.engine.policy import agy_sensitive_read_deny_rules

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "loop_a").symlink_to(ws / "loop_b")
    (ws / "loop_b").symlink_to(ws / "loop_a")
    (ws / "self_loop").symlink_to(ws / "self_loop")
    (ws / "dangling").symlink_to(ws / "does_not_exist")

    # Simulate Python 3.13's Path.resolve(strict=False) returning without raising on symlink loops:
    # only resolve(strict=True) raises OSError(ELOOP) across Python 3.11-3.14+.
    root = ws.resolve()
    real_resolve = Path.resolve
    seen_strict: list[bool] = []

    def py313_resolve(self: Path, strict: bool = False) -> Path:
        if self.parent == root:
            seen_strict.append(strict)
            if not strict and self.name in {"loop_a", "loop_b", "self_loop"}:
                return self
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", py313_resolve)
    rules = agy_sensitive_read_deny_rules(ws)
    assert seen_strict and all(seen_strict), "Symlink resolution must use resolve(strict=True)"
    assert f"read_file({root / 'loop_a'})" in rules
    assert f"read_file({root / 'loop_b'})" in rules
    assert f"read_file({root / 'self_loop'})" in rules
    assert f"read_file({root / 'dangling'})" in rules


def test_agy_sensitive_scanner_handles_fixture_overflow_and_warns_on_truncation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from atlas.engine.policy import agy_sensitive_read_deny_rules

    # Case A: 210 .pem fixtures inside a subdir collapse to 1 rule so a deeper .env is covered
    # with zero truncation warning.
    ws_sub = tmp_path / "ws_sub"
    fixtures = ws_sub / "a_fixtures"
    fixtures.mkdir(parents=True)
    (fixtures / "README.md").write_text("test certs\n", encoding="utf-8")
    for i in range(210):
        (fixtures / f"cert_{i:03d}.pem").write_text("PEM\n", encoding="utf-8")
    deep_env_dir = ws_sub / "z_app" / "config"
    deep_env_dir.mkdir(parents=True)
    (deep_env_dir / ".env").write_text("SECRET=1\n", encoding="utf-8")

    root_sub = ws_sub.resolve()
    with caplog.at_level("WARNING", logger="atlas.engine.policy"):
        rules_sub = agy_sensitive_read_deny_rules(ws_sub, max_rules=200)
    assert f"read_file({root_sub / 'a_fixtures'})" in rules_sub
    assert f"read_file({root_sub / 'z_app' / 'config' / '.env'})" in rules_sub
    assert len(rules_sub) == 2
    assert not caplog.records

    # Case B: 210 .pem files directly in workspace root cannot collapse root itself, so .env
    # still wins via higher priority and truncation logs a WARNING instead of failing silently.
    ws_root = tmp_path / "ws_root"
    ws_root.mkdir()
    for i in range(210):
        (ws_root / f"cert_{i:03d}.pem").write_text("PEM\n", encoding="utf-8")
    nested = ws_root / "z_service"
    nested.mkdir()
    (nested / ".env").write_text("ROOT_SECRET=1\n", encoding="utf-8")

    root_ws = ws_root.resolve()
    caplog.clear()
    with caplog.at_level("WARNING", logger="atlas.engine.policy"):
        rules_root = agy_sensitive_read_deny_rules(ws_root, max_rules=200)
    assert len(rules_root) == 200
    assert f"read_file({root_ws / 'z_service' / '.env'})" in rules_root
    assert any("max_rules=200" in rec.message for rec in caplog.records)


def test_agy_sensitive_scanner_covers_pruned_and_build_directories(tmp_path: Path) -> None:
    from atlas.engine.policy import agy_sensitive_read_deny_rules

    ws = tmp_path / "ws"
    ws.mkdir()
    # Vendor/internal dirs are denied directly in O(1) without walking.
    for dname, fname in ((".git", "config"), (".venv", ".env"), ("node_modules", "pkg.pem")):
        d = ws / dname
        d.mkdir()
        (d / fname).write_text("secret\n", encoding="utf-8")

    # Small build/ and dist/ dirs are scanned so secrets inside them are denied while normal
    # build artifacts stay readable.
    build_dir = ws / "build"
    build_dir.mkdir()
    (build_dir / ".env").write_text("BUILD_SECRET=1\n", encoding="utf-8")
    (build_dir / "bundle.js").write_text("console.log(1)\n", encoding="utf-8")
    dist_dir = ws / "dist"
    dist_dir.mkdir()
    (dist_dir / "secrets.json").write_text("{}\n", encoding="utf-8")
    (dist_dir / "index.html").write_text("<html/>\n", encoding="utf-8")

    root = ws.resolve()
    rules = agy_sensitive_read_deny_rules(ws)
    assert f"read_file({root / '.git'})" in rules
    assert f"read_file({root / '.venv'})" in rules
    assert f"read_file({root / 'node_modules'})" in rules
    assert f"read_file({root / 'build' / '.env'})" in rules
    assert f"read_file({root / 'dist' / 'secrets.json'})" in rules
    assert f"read_file({root / 'build'})" not in rules
    assert f"read_file({root / 'build' / 'bundle.js'})" not in rules
    assert f"read_file({root / 'dist'})" not in rules

    # Oversized build/ dir (>250 entries) fails closed with a single directory deny rule.
    big_ws = tmp_path / "big_ws"
    big_build = big_ws / "build"
    big_build.mkdir(parents=True)
    (big_build / ".env").write_text("SECRET=1\n", encoding="utf-8")
    for i in range(260):
        (big_build / f"chunk_{i:03d}.js").write_text("x\n", encoding="utf-8")
    big_root = big_ws.resolve()
    big_rules = agy_sensitive_read_deny_rules(big_ws)
    assert f"read_file({big_root / 'build'})" in big_rules
    assert not any(f"{big_root / 'build'}/" in r for r in big_rules)


def test_agy_sensitive_scanner_priority_tiers_cycle_closure_dag_and_casefolding(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from atlas.engine.policy import agy_sensitive_read_deny_rules

    # C1a: 210 __pycache__ dirs (priority 2) must never evict a deeper .env (priority 0).
    ws_cache = tmp_path / "ws_cache"
    for i in range(210):
        (ws_cache / f"pkg_{i:03d}" / "__pycache__").mkdir(parents=True)
    env_dir = ws_cache / "z_service" / "config"
    env_dir.mkdir(parents=True)
    (env_dir / ".env").write_text("SECRET=1\n", encoding="utf-8")
    root_cache = ws_cache.resolve()
    with caplog.at_level("WARNING", logger="atlas.engine.policy"):
        cache_rules = agy_sensitive_read_deny_rules(ws_cache, max_rules=200)
    assert len(cache_rules) == 200
    assert f"read_file({root_cache / 'z_service' / 'config' / '.env'})" in cache_rules
    assert any("max_rules=200" in rec.message for rec in caplog.records)

    # C1b: 205 collapsed .pem-only dirs (priority 2) must never evict a deeper .env (priority 0).
    ws_pem = tmp_path / "ws_pem"
    for i in range(205):
        d = ws_pem / f"a_{i:03d}"
        d.mkdir(parents=True)
        for j in range(11):
            (d / f"c{j}.pem").write_text("PEM\n", encoding="utf-8")
    env_pem = ws_pem / "z_service" / "config"
    env_pem.mkdir(parents=True)
    (env_pem / ".env").write_text("SECRET=1\n", encoding="utf-8")
    root_pem = ws_pem.resolve()
    pem_rules = agy_sensitive_read_deny_rules(ws_pem, max_rules=200)
    assert len(pem_rules) == 200
    assert f"read_file({root_pem / 'z_service' / 'config' / '.env'})" in pem_rules

    # C2: Real subdir closing a cycle reached via symlink must fail closed with a deny rule.
    ws_cyc = tmp_path / "ws_cyc"
    inner = ws_cyc / "sub" / "inner"
    inner.mkdir(parents=True)
    (inner / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (inner / "up").symlink_to(Path(".."))
    (ws_cyc / "alias").symlink_to(inner)
    root_cyc = ws_cyc.resolve()
    cyc_rules = agy_sensitive_read_deny_rules(ws_cyc)
    assert f"read_file({root_cyc / 'alias' / 'up' / 'inner'})" in cyc_rules

    # C3: Oversized build/ or huge normal dir must fail closed without starving sibling .env.
    ws_big = tmp_path / "ws_big"
    huge_build = ws_big / "build"
    huge_build.mkdir(parents=True)
    for i in range(300):
        (huge_build / f"b_{i:04d}.js").write_text("x\n", encoding="utf-8")
    huge_dir = ws_big / "a_big"
    huge_dir.mkdir()
    (huge_dir / ".env").write_text("BIG_SECRET=1\n", encoding="utf-8")
    for i in range(4_005):
        (huge_dir / f"f_{i:04d}.txt").write_text("x\n", encoding="utf-8")
    sib = ws_big / "z_app"
    sib.mkdir()
    (sib / ".env").write_text("SIB_SECRET=1\n", encoding="utf-8")
    root_big = ws_big.resolve()
    big_rules = agy_sensitive_read_deny_rules(ws_big)
    assert f"read_file({root_big / 'build'})" in big_rules
    assert f"read_file({root_big / 'a_big'})" in big_rules
    assert f"read_file({root_big / 'z_app' / '.env'})" in big_rules

    # I1: Symlink DAG explosion (16 dirs x 2 symlinks each = 2^15 paths) is capped fail-closed
    # and never starves deeper .env files.
    ws_dag = tmp_path / "ws_dag"
    for i in range(16):
        (ws_dag / f"d{i:02d}").mkdir(parents=True)
    for i in range(15):
        (ws_dag / f"d{i:02d}" / "l1").symlink_to(ws_dag / f"d{i + 1:02d}")
        (ws_dag / f"d{i:02d}" / "l2").symlink_to(ws_dag / f"d{i + 1:02d}")
    deep_dag = ws_dag / "z_service" / "a" / "b" / "c"
    deep_dag.mkdir(parents=True)
    (deep_dag / ".env").write_text("DAG_SECRET=1\n", encoding="utf-8")
    root_dag = ws_dag.resolve()
    dag_rules = agy_sensitive_read_deny_rules(ws_dag)
    assert f"read_file({root_dag / 'z_service' / 'a' / 'b' / 'c' / '.env'})" in dag_rules

    # I2: Pruned-dir symlinks (node_modules -> shared_deps) and case-variant dir names
    # (NODE_MODULES, BUILD) are handled consistently.
    ws_case = tmp_path / "ws_case"
    shared_deps = ws_case / "shared_deps"
    shared_deps.mkdir(parents=True)
    (shared_deps / "dep.js").write_text("x\n", encoding="utf-8")
    (ws_case / "node_modules").symlink_to(shared_deps)
    upper_nm = ws_case / "sub" / "NODE_MODULES"
    upper_nm.mkdir(parents=True)
    (upper_nm / ".env").write_text("S=1\n", encoding="utf-8")
    upper_build = ws_case / "BUILD"
    upper_build.mkdir()
    for i in range(260):
        (upper_build / f"c_{i:03d}.js").write_text("x\n", encoding="utf-8")
    root_case = ws_case.resolve()
    case_rules = agy_sensitive_read_deny_rules(ws_case)
    assert f"read_file({root_case / 'node_modules'})" in case_rules
    assert f"read_file({root_case / 'sub' / 'NODE_MODULES'})" in case_rules
    assert f"read_file({root_case / 'BUILD'})" in case_rules
