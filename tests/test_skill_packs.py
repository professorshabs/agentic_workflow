"""Offline TDD tests for Item #2: portable skill packs, plugin discovery, and C4 metadata."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from atlas.cli import main as cli_main
from atlas.harnesses import run_doctor
from atlas.router import ModelRouter
from atlas.skill_packs import (
    export_skill_pack,
    install_skill_pack,
    parse_pack_source,
    read_packs_manifest,
    remove_skill_pack,
    sync_skill_packs,
    update_skill_pack,
)
from atlas.skills import (
    PathTriggerMatcher,
    _format_active_skill_section,
    check_skill_requires,
    discover_skills,
)
from atlas.state_paths import atlas_home, skills_dir, skills_manifest_path


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _make_git_pack_repo(tmp_path: Path, name: str = "demo-pack") -> tuple[Path, str, str]:
    """Create a local bare git repo with tagged v1.0.0 and v1.1.0 plugin commits."""
    work = tmp_path / f"{name}-work"
    bare = tmp_path / f"{name}.git"
    work.mkdir()
    _git(work, "init", "-b", "main")
    (work / ".claude-plugin").mkdir()
    (work / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": name, "version": "1.0.0", "skills": "./skills"}),
        encoding="utf-8",
    )
    sdir = work / "skills" / "sql-helper"
    (sdir / "scripts").mkdir(parents=True)
    (sdir / "references").mkdir(parents=True)
    (sdir / "SKILL.md").write_text(
        "---\n"
        "name: sql-helper\n"
        "description: SQL refactoring helper\n"
        "paths:\n"
        "  - '*.sql'\n"
        "  - 'models/**/*.sql'\n"
        "  - 'dbt_project.yml'\n"
        "requires:\n"
        "  bins: [python3, nonexistent_bin_xyz_999]\n"
        "  env: [ATLAS_SKILL_MISSING_ENV_999]\n"
        "---\n"
        "# SQL Helper v1\n",
        encoding="utf-8",
    )
    (sdir / "scripts" / "fmt.py").write_text("print('fmt')\n", encoding="utf-8")
    (sdir / "references" / "style.md").write_text("# Style\n", encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-m", "v1.0.0")
    c1 = _git(work, "rev-parse", "HEAD")
    _git(work, "tag", "v1.0.0")

    (work / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": name, "version": "1.1.0", "skills": "./skills"}),
        encoding="utf-8",
    )
    (sdir / "SKILL.md").write_text(
        "---\nname: sql-helper\ndescription: SQL refactoring helper v2\n---\n# SQL Helper v2\n",
        encoding="utf-8",
    )
    _git(work, "add", ".")
    _git(work, "commit", "-m", "v1.1.0")
    c2 = _git(work, "rev-parse", "HEAD")
    _git(work, "tag", "v1.1.0")

    _git(tmp_path, "clone", "--bare", str(work), str(bare))
    return bare, c1, c2


def test_state_paths_skills_dir_and_symlink_refusal(tmp_path: Path) -> None:
    sdir = skills_dir(create=True)
    assert sdir == atlas_home() / "skills"
    assert sdir.is_dir()
    assert stat.S_IMODE(sdir.stat().st_mode) == 0o700
    assert skills_manifest_path() == sdir / "manifest.json"

    # Replace skills dir with symlink -> create=True must refuse
    target = tmp_path / "outside"
    target.mkdir()
    sdir.rmdir()
    sdir.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        skills_dir(create=True)


def test_install_update_remove_and_sync_skill_packs(tmp_path: Path) -> None:
    bare, c1, c2 = _make_git_pack_repo(tmp_path)

    # Validation checks
    with pytest.raises(ValueError, match="pack name"):
        parse_pack_source(str(bare), name="../evil")
    with pytest.raises(ValueError, match="pack name"):
        parse_pack_source(str(bare), name=".dot")
    with pytest.raises(ValueError, match="pack name"):
        parse_pack_source(str(bare), name="a/b")
    with pytest.raises(ValueError, match="ref"):
        parse_pack_source(str(bare), ref="--upload-pack=x")
    with pytest.raises(ValueError, match="ref"):
        parse_pack_source(str(bare), ref="../foo")

    # Install pinned v1.0.0
    rec = install_skill_pack(str(bare), ref="v1.0.0", name="demo-pack")
    assert rec["name"] == "demo-pack"
    assert rec["ref"] == "v1.0.0"
    assert rec["commit"] == c1
    assert rec["version"] == "1.0.0"
    assert rec["skills"] == ["sql-helper"]
    installed_dir = skills_dir() / "demo-pack"
    assert installed_dir.is_dir()
    assert not (installed_dir / ".git").exists()
    manifest_path = skills_manifest_path()
    assert stat.S_IMODE(manifest_path.stat().st_mode) == 0o600

    # Update refuses unpinned when neither ref nor latest=True
    with pytest.raises(ValueError, match="--ref"):
        update_skill_pack("demo-pack")

    # Update to v1.1.0
    rec2 = update_skill_pack("demo-pack", ref="v1.1.0")
    assert rec2["commit"] == c2
    assert rec2["version"] == "1.1.0"
    assert rec2["ref"] == "v1.1.0"

    # Sync skips already-synced and updates drifted ref back to v1.0.0
    res_skip = sync_skill_packs([{"name": "demo-pack", "source": str(bare), "ref": "v1.1.0"}])
    assert res_skip[0]["status"] == "up_to_date"

    res_drift = sync_skill_packs([{"name": "demo-pack", "source": str(bare), "ref": "v1.0.0"}])
    assert res_drift[0]["status"] == "updated"
    assert read_packs_manifest()["demo-pack"]["commit"] == c1

    # Remove managed pack & unmanaged check
    assert remove_skill_pack("demo-pack") is True
    assert not installed_dir.exists()
    assert "demo-pack" not in read_packs_manifest()
    assert remove_skill_pack("does-not-exist") is False


def test_install_local_dir_rejects_escaping_symlink(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("nope\n", encoding="utf-8")
    src = tmp_path / "bad-pack"
    sdir = src / "s1"
    sdir.mkdir(parents=True)
    (sdir / "SKILL.md").write_text("---\nname: s1\n---\n# S1\n", encoding="utf-8")
    (sdir / "leak.txt").symlink_to(secret)
    with pytest.raises(ValueError, match="symlink"):
        install_skill_pack(str(src), name="bad-pack")


def test_export_skill_pack_dereferences_internal_and_skips_external(tmp_path: Path) -> None:
    src = tmp_path / "src_skills"
    src.mkdir()
    # Normal skill + junk
    normal = src / "clean-code"
    normal.mkdir()
    (normal / "SKILL.md").write_text("---\nname: clean-code\n---\n# Clean\n", encoding="utf-8")
    (normal / ".DS_Store").write_text("junk\n", encoding="utf-8")
    (normal / "__pycache__").mkdir()
    (normal / "__pycache__" / "x.pyc").write_bytes(b"0")
    (src / ".DS_Store").write_text("junk\n", encoding="utf-8")
    (src / ".mypy_cache").mkdir()
    (src / "usage").mkdir()
    (src / "usage" / "ledger.jsonl").write_text("{}\n", encoding="utf-8")

    # Internal/local symlink (study skill)
    study_real = tmp_path / "brain_backend" / "book-study"
    study_real.mkdir(parents=True)
    (study_real / "SKILL.md").write_text("---\nname: book-study\n---\n# Book\n", encoding="utf-8")
    (src / "book-study").symlink_to(study_real)

    # External plugin symlink
    ext_real = tmp_path / ".gemini" / "config" / "plugins" / "obsidian" / "skills" / "knap"
    ext_real.mkdir(parents=True)
    (ext_real / "SKILL.md").write_text("---\nname: knap\n---\n# Knap\n", encoding="utf-8")
    (src / "knap").symlink_to(ext_real)

    out = tmp_path / "exported"
    summary = export_skill_pack(src, out, name="my-skills", version="0.2.0")
    assert summary["exported"] == ["book-study", "clean-code"]
    assert summary["skipped_external"] == ["knap"]
    assert (out / ".claude-plugin" / "plugin.json").is_file()
    assert (out / "plugin.json").is_file()
    meta = json.loads((out / "plugin.json").read_text(encoding="utf-8"))
    assert meta["name"] == "my-skills" and meta["version"] == "0.2.0"
    assert (out / "skills" / "book-study" / "SKILL.md").is_file()
    assert not (out / "skills" / "book-study").is_symlink()
    assert not (out / "skills" / "knap").exists()
    assert not (out / "skills" / "clean-code" / ".DS_Store").exists()
    assert not (out / "skills" / "clean-code" / "__pycache__").exists()
    assert not (out / "skills" / "usage").exists()
    # Original source untouched
    assert (src / "knap").is_symlink()

    out_all = tmp_path / "exported-all"
    summary_all = export_skill_pack(
        src, out_all, name="my-skills", version="0.2.0", include_external=True
    )
    assert "knap" in summary_all["exported"]
    assert (out_all / "skills" / "knap" / "SKILL.md").is_file()


def test_discover_plugin_layout_c4_metadata_path_matcher_and_requires(tmp_path: Path) -> None:
    bare, _, _ = _make_git_pack_repo(tmp_path)
    install_skill_pack(str(bare), ref="v1.0.0", name="demo-pack")

    # `~/.atlas/skills` expands to ATLAS_HOME/skills
    found = discover_skills(["~/.atlas/skills"])
    assert "sql-helper" in found
    meta = found["sql-helper"]
    assert meta.pack == "demo-pack"
    assert meta.version == "1.0.0"
    assert meta.paths == ["*.sql", "models/**/*.sql", "dbt_project.yml"]
    assert "python3" in meta.requires
    assert "nonexistent_bin_xyz_999" in meta.requires
    assert "ATLAS_SKILL_MISSING_ENV_999" in meta.requires
    assert meta.scripts == ["scripts/fmt.py"]
    assert meta.references == ["references/style.md"]

    # Active prompt section lists Scripts & References
    rendered = _format_active_skill_section(meta)
    assert "Scripts: scripts/fmt.py" in rendered
    assert "References: references/style.md" in rendered

    # PathTriggerMatcher
    matcher = PathTriggerMatcher(list(found.values()))
    assert [m.name for m in matcher.match(["models/marts/orders.sql"])] == ["sql-helper"]
    assert [m.name for m in matcher.match(["dbt_project.yml"])] == ["sql-helper"]
    assert matcher.match(["src/app.py"]) == []

    # check_skill_requires flags missing bin & env, passes python3
    missing = check_skill_requires(found)
    assert "sql-helper" in missing
    assert "python3" not in missing["sql-helper"]
    assert "nonexistent_bin_xyz_999" in missing["sql-helper"]
    assert "ATLAS_SKILL_MISSING_ENV_999" in missing["sql-helper"]

    # Also discovers direct single-plugin layout (<src>/skills/<skill>/SKILL.md)
    single_plugin = tmp_path / "single-plugin"
    (single_plugin / "skills" / "p-one").mkdir(parents=True)
    (single_plugin / "plugin.json").write_text(
        json.dumps({"name": "solo", "version": "2.3.4"}), encoding="utf-8"
    )
    (single_plugin / "skills" / "p-one" / "SKILL.md").write_text(
        "---\nname: p-one\ndescription: Single\n---\n# P1\n", encoding="utf-8"
    )
    solo = discover_skills([single_plugin])
    assert solo["p-one"].pack == "solo"
    assert solo["p-one"].version == "2.3.4"


def test_router_validates_skills_packs(tmp_path: Path) -> None:
    def _write_cfg(skills_yaml: str) -> Path:
        p = tmp_path / "cfg.yaml"
        p.write_text(
            "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
            "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
            "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n"
            f"skills:\n{skills_yaml}\n",
            encoding="utf-8",
        )
        return p

    ok = _write_cfg(
        "  sources: ['~/.atlas/skills']\n"
        "  packs:\n"
        "    - name: my-pack\n"
        "      source: owner/repo\n"
        "      ref: v1.0.0\n"
    )
    assert ModelRouter(ok).skills_config()["packs"][0]["name"] == "my-pack"

    with pytest.raises(ValueError, match="skills.packs"):
        ModelRouter(_write_cfg("  packs: 'not-a-list'"))
    with pytest.raises(ValueError, match="skills.packs"):
        ModelRouter(_write_cfg("  packs:\n    - name: x\n"))


async def test_cli_skills_commands_and_doctor_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bare, _, _ = _make_git_pack_repo(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "roles:\n  builder: [openrouter/openai/gpt-4o]\n"
        "limits:\n  max_tokens: 1000\n  max_parallel_calls: 1\n  timeout_seconds: 30\n"
        "  attempts_per_model: 1\n  repair_attempts: 0\n  max_cost_usd: 1.0\n"
        "skills:\n"
        "  sources: ['~/.atlas/skills']\n"
        "  packs:\n"
        f"    - name: demo-pack\n      source: '{bare}'\n      ref: v1.0.0\n",
        encoding="utf-8",
    )

    # Doctor before sync: reports missing pack non-fatally
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-dummy")
    doc_before = await run_doctor(ModelRouter(cfg))
    assert doc_before["healthy"] is True
    assert doc_before["skills"]["packs_status"][0]["status"] == "missing"

    # atlas skills sync
    monkeypatch.setattr(sys, "argv", ["atlas", "skills", "sync", "--config", str(cfg)])
    cli_main()
    out = capsys.readouterr().out
    assert "demo-pack" in out

    # atlas skills list --json
    monkeypatch.setattr(sys, "argv", ["atlas", "skills", "list", "--config", str(cfg), "--json"])
    cli_main()
    listed = json.loads(capsys.readouterr().out)
    assert "demo-pack" in listed["packs"]
    assert "sql-helper" in listed["missing_requires"]

    # Doctor after sync: synced + missing_requires reported non-fatally
    doc_after = await run_doctor(ModelRouter(cfg))
    assert doc_after["healthy"] is True
    assert doc_after["skills"]["packs_status"][0]["status"] == "synced"
    assert "sql-helper" in doc_after["skills"]["missing_requires"]

    # atlas skills update
    monkeypatch.setattr(sys, "argv", ["atlas", "skills", "update", "demo-pack", "--ref", "v1.1.0"])
    cli_main()
    assert read_packs_manifest()["demo-pack"]["version"] == "1.1.0"

    # atlas skills remove
    monkeypatch.setattr(sys, "argv", ["atlas", "skills", "remove", "demo-pack"])
    cli_main()
    assert "demo-pack" not in read_packs_manifest()

    # atlas skills export
    src = tmp_path / "src_exp"
    (src / "alpha").mkdir(parents=True)
    (src / "alpha" / "SKILL.md").write_text("---\nname: alpha\n---\n# A\n", encoding="utf-8")
    out_exp = tmp_path / "out_exp"
    monkeypatch.setattr(
        sys,
        "argv",
        ["atlas", "skills", "export", str(src), "--out", str(out_exp), "--name", "exp-pack"],
    )
    cli_main()
    assert (out_exp / "plugin.json").is_file()
    assert (out_exp / "skills" / "alpha" / "SKILL.md").is_file()
    assert os.path.exists(out_exp / ".claude-plugin" / "plugin.json")


def test_review_regression_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from atlas.skill_packs import _copy_tree_no_escape, pack_sync_status

    # 1. Internal symlink cycle rejected instead of infinite recursion
    cyc = tmp_path / "cyclic"
    sub = cyc / "sub"
    sub.mkdir(parents=True)
    (sub / "loop").symlink_to(cyc)
    with pytest.raises(ValueError, match="cycle"):
        _copy_tree_no_escape(cyc, tmp_path / "cyc_out", dereference_internal=True)

    # 2. PathTriggerMatcher preserves dotfiles, handles zero-depth /**/, and Windows separators
    from atlas.skills import SkillMetadata

    sm_gh = SkillMetadata(
        name="ci", path="/x/SKILL.md", source_root="/x", paths=[".github/workflows/*.yml"]
    )
    sm_sql = SkillMetadata(
        name="sql", path="/y/SKILL.md", source_root="/y", paths=["models/**/*.sql"]
    )
    matcher = PathTriggerMatcher([sm_gh, sm_sql])
    assert [m.name for m in matcher.match(["github/workflows/ci.yml"])] == []
    assert [m.name for m in matcher.match([".github/workflows/ci.yml"])] == ["ci"]
    assert [m.name for m in matcher.match(["models/orders.sql"])] == ["sql"]
    assert [m.name for m in matcher.match(["models\\marts\\orders.sql"])] == ["sql"]

    # 3. parse_pack_source rejects traversal/leading-dash shorthand even with name=,
    # handles `.`, and rejects conflicting @ref + ref=
    for bad in ("../repo", "owner/..", "-owner/repo", "owner/-repo"):
        with pytest.raises(ValueError, match="pack name"):
            parse_pack_source(bad, name="safe")
    with pytest.raises(ValueError, match="Conflicting refs"):
        parse_pack_source("owner/repo@v1.0.0", ref="v2.0.0")
    monkeypatch.chdir(tmp_path)
    _, dot_name, _ = parse_pack_source(".")
    assert dot_name == tmp_path.name

    # 4. pack_sync_status handles repo: alias and invalid entries
    statuses = pack_sync_status(
        [
            {"name": "p-repo", "repo": "owner/repo", "ref": "v1.0.0"},
            {"name": "p-bad", "source": "../evil"},
        ]
    )
    assert statuses[0]["status"] == "missing"
    assert statuses[1]["status"] == "invalid"

    # 5. remove_skill_pack refuses symlinked pack path
    sroot = skills_dir(create=True)
    ext = tmp_path / "ext_pack"
    ext.mkdir()
    (sroot / "sym-pack").symlink_to(ext)
    with pytest.raises(ValueError, match="symlink"):
        remove_skill_pack("sym-pack")
    assert ext.is_dir()


def test_export_skill_pack_skips_sensitive_files_and_suggests_private_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    src = tmp_path / "src_skills"
    skill = src / "my-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: my-skill\n---\n# Skill\n", encoding="utf-8")
    (skill / "notes.md").write_text("safe notes\n", encoding="utf-8")
    (skill / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (skill / ".git-credentials").write_text("https://tok\n", encoding="utf-8")
    (skill / "secrets.yaml").write_text("api_key: x\n", encoding="utf-8")
    (skill / "id_rsa").write_text("PRIVATE KEY\n", encoding="utf-8")
    (skill / "prod.pem").write_text("PEM KEY\n", encoding="utf-8")
    sec_dir = skill / "secrets"
    sec_dir.mkdir()
    (sec_dir / "token.json").write_text('{"tok":"x"}\n', encoding="utf-8")
    nested_sec = skill / "sub" / "secrets"
    nested_sec.mkdir(parents=True)
    (nested_sec / "k.json").write_text('{"k":"y"}\n', encoding="utf-8")
    (skill / "alias.txt").symlink_to(skill / ".env")
    (skill / "alias_dir").symlink_to(sec_dir)

    out = tmp_path / "exported"
    summary = export_skill_pack(src, out, name="safe-skills", version="0.1.0")
    exp_dir = out / "skills" / "my-skill"
    assert (exp_dir / "SKILL.md").is_file()
    assert (exp_dir / "notes.md").is_file()
    assert not (exp_dir / ".env").exists()
    assert not (exp_dir / ".git-credentials").exists()
    assert not (exp_dir / "secrets.yaml").exists()
    assert not (exp_dir / "id_rsa").exists()
    assert not (exp_dir / "prod.pem").exists()
    assert not (exp_dir / "secrets").exists()
    assert not (exp_dir / "sub" / "secrets").exists()
    assert not (exp_dir / "alias.txt").exists()
    assert not (exp_dir / "alias_dir").exists()

    skipped = summary["skipped_sensitive"]
    for expected in (
        "my-skill/.env",
        "my-skill/.git-credentials",
        "my-skill/secrets.yaml",
        "my-skill/id_rsa",
        "my-skill/prod.pem",
        "my-skill/secrets",
        "my-skill/sub/secrets",
        "my-skill/alias.txt",
        "my-skill/alias_dir",
    ):
        assert expected in skipped, f"missing {expected} in {skipped}"
    assert "--private" in summary["publish_hint"]
    assert "--public" not in summary["publish_hint"]

    # CLI prints excluded sensitive file notice
    out_cli = tmp_path / "exported_cli"
    monkeypatch.setattr(
        sys,
        "argv",
        ["atlas", "skills", "export", str(src), "--out", str(out_cli), "--name", "safe-skills"],
    )
    cli_main()
    stdout = capsys.readouterr().out
    assert "skipped sensitive" in stdout.lower()
    assert "--private" in stdout
