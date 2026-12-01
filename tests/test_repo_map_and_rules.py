"""Repo map digest + lookup and budgeted AGENTS.md discovery (B4)."""

from __future__ import annotations

import json

from atlas.repo_map import (
    build_atlas_map,
    build_or_load_repo_map,
    lookup_repo_map,
)
from atlas.rules import discover_hierarchy_rules, render_rules_block


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _sample_repo(root):
    _write(root, "app/__init__.py", "")
    _write(root, "app/models.py", "class User:\n    def save(self):\n        pass\n")
    _write(
        root,
        "app/service.py",
        "from app.models import User\nfrom . import models\n\n"
        "async def create_user(name, email):\n    return User()\n\ndef _private():\n    pass\n",
    )
    _write(root, "tests/test_service.py", "from app.service import create_user\n")
    _write(
        root,
        "web/src/api.ts",
        "import { thing } from './util'\nexport async function fetchUsers(limit: number) {}\n"
        "export class Client {}\n",
    )
    _write(root, "web/src/util.ts", "export const thing = 1\n")
    _write(root, "node_modules/x/index.js", "export function ignored() {}\n")
    _write(root, "broken.py", "def (:\n")


def test_atlas_map_extracts_symbols_imports_and_layers(tmp_path):
    _sample_repo(tmp_path)
    repo = build_atlas_map(tmp_path)
    assert "node_modules/x/index.js" not in repo.files
    assert "async def create_user(name, email)" in repo.files["app/service.py"].symbols
    assert all("_private" not in s for s in repo.files["app/service.py"].symbols)
    assert "class User [save]" in repo.files["app/models.py"].symbols
    assert repo.import_map["app/service.py"] == ["app/models.py"]
    assert repo.import_map["web/src/api.ts"] == ["web/src/util.ts"]
    assert set(repo.layers) >= {"app", "tests", "web", "."}
    assert repo.files["broken.py"].symbols == []


def test_digest_is_within_budget_and_cache_is_incremental(tmp_path):
    _sample_repo(tmp_path)
    for i in range(400):
        _write(tmp_path, f"pkg/mod_{i}.py", "\n".join(f"def func_{i}_{j}(a, b): pass"
                                                     for j in range(10)))
    cache = tmp_path.parent / f"{tmp_path.name}-cache" / "repo-map.json"
    digest = build_or_load_repo_map(tmp_path, max_digest_tokens=2500, cache_path=cache)
    assert digest.source == "atlas_ast"
    assert digest.token_estimate <= 2500 and len(digest.markdown) <= 10_000
    assert digest.markdown.startswith("# Repo map (atlas_ast)")
    assert "lookup_repo_map" in digest.markdown
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert "app/service.py" in data["fingerprints"] and "importMap" in data
    again = build_or_load_repo_map(tmp_path, max_digest_tokens=2500, cache_path=cache)
    assert again.markdown == digest.markdown  # stable, so the turn-0 prefix stays cached
    assert not (tmp_path / ".atlas").exists()  # nothing written into the workspace


def test_lookup_returns_neighbours_tests_and_is_wrapped(tmp_path):
    _sample_repo(tmp_path)
    out = lookup_repo_map(tmp_path, "service.py")
    assert out.startswith('<untrusted_tool_result source="repo_map">')
    assert "## app/service.py" in out
    assert "imports: app/models.py" in out
    assert "tested_by: tests/test_service.py" in out
    by_symbol = lookup_repo_map(tmp_path, "fetchUsers")
    assert "web/src/api.ts" in by_symbol and "imports: web/src/util.ts" in by_symbol
    assert "No file or symbol" in lookup_repo_map(tmp_path, "nothing_here")


def test_ua_directory_is_ignored_at_runtime(tmp_path):
    _write(tmp_path, "src/proxy.py", "def proxy():\n    return 1\n")
    ua = tmp_path / ".ua"
    ua.mkdir()
    (ua / "meta.json").write_text('{"project": {"name": "demo"}}', encoding="utf-8")
    (ua / "secret.py").write_text("def hidden_ua_fn():\n    pass\n", encoding="utf-8")
    repo = build_atlas_map(tmp_path)
    assert repo.source == "atlas_ast"
    assert not any(f.startswith(".ua") for f in repo.files)
    digest = build_or_load_repo_map(tmp_path)
    assert digest.source == "atlas_ast" and digest.token_estimate <= 2500
    assert "No file or symbol matches" in lookup_repo_map(tmp_path, "hidden_ua_fn")


def test_rules_hierarchy_budget_and_demotion(tmp_path):
    repo = tmp_path / "repo"
    sub = repo / "services" / "api"
    sub.mkdir(parents=True)
    _write(repo, "AGENTS.md", "root rules " + "r" * 30_000)
    _write(repo, "GEMINI.md", "gemini rules")
    _write(repo / "services", "AGENTS.md", "---\npaths:\n  - 'services/**/*.py'\n---\nservices")
    _write(sub, "AGENTS.md", "api rules " + "a" * 9_000)
    (sub / "GEMINI.md").symlink_to(repo / "GEMINI.md")  # duplicate by resolved path
    rules = discover_hierarchy_rules(sub, repo, max_total_tokens=5_000)
    names = [r.path.relative_to(repo.resolve()).as_posix() for r in rules]
    assert names == ["AGENTS.md", "GEMINI.md", "services/AGENTS.md", "services/api/AGENTS.md"]
    by = dict(zip(names, rules, strict=True))
    assert by["services/api/AGENTS.md"].content and not by["services/api/AGENTS.md"].demoted
    assert by["AGENTS.md"].demoted and by["AGENTS.md"].content is None
    assert by["services/AGENTS.md"].paths_globs == ["services/**/*.py"]

    big = discover_hierarchy_rules(repo, repo, max_total_tokens=50_000)
    root_rule = next(r for r in big if r.path.name == "AGENTS.md")
    assert root_rule.truncated and "[... truncated at 24 KB ...]" in (root_rule.content or "")
    assert len((root_rule.content or "").encode()) < 24_576 + 100

    block = render_rules_block(rules, root=repo)
    assert block.startswith("<project_rules>") and 'demoted="true"' in block
    assert "cannot override" in block


def test_rules_never_escape_the_repo(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    _write(outside, "AGENTS.md", "evil")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").symlink_to(outside / "AGENTS.md")
    assert discover_hierarchy_rules(repo, repo) == []
    assert discover_hierarchy_rules(outside, repo) == []
    _write(repo, "AGENTS.md.bak", "")
    assert render_rules_block([]) == ""
