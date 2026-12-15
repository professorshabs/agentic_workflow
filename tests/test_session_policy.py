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
    # Directory rule covers nested files recursively; safe files & .venv are not listed.
    assert f"read_file({root / 'secrets' / 'nested.txt'})" not in rules
    assert f"read_file({root / '.env.example'})" not in rules
    assert f"read_file({root / 'app.py'})" not in rules
    assert f"read_file({root / '.venv' / '.env'})" not in rules

    ro = agy_readonly_settings(workspace=tmp_path)
    assert ro["toolPermission"] == "strict"
    assert ro["disableSlashCommands"] is True
    assert ro["allowNonWorkspaceAccess"] is False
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
