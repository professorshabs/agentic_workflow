"""Zero-RAG repository orientation (ADR 0002 B4).

Two tiers:

1. A small turn-0 **digest** (at most ~2,500 tokens): project summary, folder layers,
   exported symbols and the most connected import edges. It is computed once and frozen,
   so it never disturbs the prompt-prefix cache.
2. `lookup_repo_map(query)`: a lazy, on-demand view of one file or symbol with its
   1-hop neighbours (what it imports, what imports it, which tests cover it) and any
   matching `/learn` lessons (`~/.atlas/projects/<key>/lessons.json`).

Atlas builds the map deterministically using the stdlib `ast` module for Python and small
regexes for TypeScript/JavaScript/Go, using `.ua/`-inspired fingerprinting as design
inspiration only (`.ua/` folders are never read at runtime). No embeddings, no vector
store over code.

Everything returned to a model is wrapped as untrusted data.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from atlas.engine.base import EngineModel
from atlas.engine.truncate import wrap_untrusted_tool_result
from atlas.lessons import LessonStore

_SKIP_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build", ".next", ".nuxt",
        "target", ".tox", ".idea", ".vscode", ".atlas", ".ua", ".agents", "coverage",
    }
)
_CODE_SUFFIXES = (".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".go")
_MAX_FILES = 3_000
_MAX_FILE_BYTES = 400_000

_TS_EXPORT_RE = re.compile(
    r"^\s*export\s+(?:default\s+)?(?:async\s+)?(?:function\*?|class|const|let|interface|type|enum)"
    r"\s+([A-Za-z_$][\w$]*)\s*(\([^)]*\))?",
    re.MULTILINE,
)
_TS_IMPORT_RE = re.compile(
    r"""(?:import\s[^'"]*?from\s*|import\s*\(\s*|require\s*\(\s*)['"]([^'"]+)['"]"""
)
_GO_FUNC_RE = re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Z]\w*)\s*(\([^)]*\))", re.MULTILINE)
_GO_TYPE_RE = re.compile(r"^type\s+([A-Z]\w*)\s+(struct|interface)", re.MULTILINE)
_GO_IMPORT_RE = re.compile(r'^\s*(?:import\s+)?"([\w./-]+)"', re.MULTILINE)


class RepoMapDigest(EngineModel):
    source: Literal["atlas_ast"] = "atlas_ast"
    token_estimate: int
    stale_files: list[str] = Field(default_factory=list)
    markdown: str  # <= max_digest_tokens, frozen at turn 0


class FileEntry(EngineModel):
    path: str
    content_hash: str
    mtime: float = 0.0
    size: int = 0
    symbols: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)


class RepoMap(EngineModel):
    source: Literal["atlas_ast"] = "atlas_ast"
    project: str = ""
    summary: str = ""
    files: dict[str, FileEntry] = Field(default_factory=dict)
    layers: dict[str, list[str]] = Field(default_factory=dict)
    import_map: dict[str, list[str]] = Field(default_factory=dict)
    lessons: list[dict[str, Any]] = Field(default_factory=list)
    stale_files: list[str] = Field(default_factory=list)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root)
        return True
    except (ValueError, OSError):
        return False


def _iter_code_files(root: Path) -> Iterator[Path]:
    count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if not name.endswith(_CODE_SUFFIXES):
                continue
            path = Path(dirpath) / name
            if path.is_symlink() and not _inside(root, path):
                continue
            yield path
            count += 1
            if count >= _MAX_FILES:
                return


def _python_symbols(source: str) -> tuple[list[str], list[str]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return [], []
    symbols: list[str] = []
    imports: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith(
            "_"
        ):
            args = ", ".join(a.arg for a in node.args.args if a.arg not in ("self", "cls"))
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            symbols.append(f"{prefix} {node.name}({args})")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            methods = [
                n.name
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not n.name.startswith("_")
            ][:6]
            symbols.append(f"class {node.name}" + (f" [{', '.join(methods)}]" if methods else ""))
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Import):
            imports.extend(alias.name for alias in sub.names)
        elif isinstance(sub, ast.ImportFrom) and sub.module:
            imports.append(("." * sub.level) + sub.module)
        elif isinstance(sub, ast.ImportFrom) and sub.level:
            imports.extend("." * sub.level + alias.name for alias in sub.names)
    return symbols, imports


def _parse_file(path: Path) -> tuple[list[str], list[str]]:
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return [], []
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], []
    if path.suffix == ".py":
        return _python_symbols(source)
    if path.suffix == ".go":
        symbols = [f"func {m.group(1)}{m.group(2)}" for m in _GO_FUNC_RE.finditer(source)]
        symbols += [f"type {m.group(1)} {m.group(2)}" for m in _GO_TYPE_RE.finditer(source)]
        return symbols, [m.group(1) for m in _GO_IMPORT_RE.finditer(source)]
    symbols = [
        f"{m.group(1)}{m.group(2) or ''}" for m in _TS_EXPORT_RE.finditer(source)
    ]
    return symbols, [m.group(1) for m in _TS_IMPORT_RE.finditer(source)]


def _resolve_import(src_rel: str, target: str, known: set[str]) -> str | None:
    """Map an import string to a repo file when it points inside the repo."""
    src_dir = Path(src_rel).parent
    candidates: list[str] = []
    if target.startswith("."):
        if "/" in target or target.startswith("./") or target.startswith("../"):
            base = os.path.normpath(str(src_dir / target))
            candidates += [base + s for s in ("", ".ts", ".tsx", ".js", ".jsx", ".py")]
            candidates += [f"{base}/index{s}" for s in (".ts", ".tsx", ".js")]
        else:  # python relative: ..pkg.mod
            level = len(target) - len(target.lstrip("."))
            parts = target.lstrip(".").split(".") if target.lstrip(".") else []
            base_dir = src_dir
            for _ in range(level - 1):
                base_dir = base_dir.parent
            base = "/".join([*([str(base_dir)] if str(base_dir) != "." else []), *parts])
            candidates += [f"{base}.py", f"{base}/__init__.py"]
    else:
        dotted = target.replace(".", "/")
        candidates += [f"{dotted}.py", f"{dotted}/__init__.py", f"src/{dotted}.py",
                       f"src/{dotted}/__init__.py"]
    for cand in candidates:
        norm = os.path.normpath(cand)
        if norm in known:
            return norm
    return None


def build_atlas_map(workspace_root: Path, *, cache_path: Path | None = None) -> RepoMap:
    """Build the map with `ast`/regex, reusing unchanged entries from `cache_path`."""
    root = workspace_root.resolve()
    cached: dict[str, FileEntry] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            for rel, raw in (data.get("files") or {}).items():
                cached[rel] = FileEntry.model_validate(raw)
        except (OSError, ValueError):
            cached = {}
    files: dict[str, FileEntry] = {}
    for path in _iter_code_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            stat = path.stat()
        except OSError:
            continue
        hit = cached.get(rel)
        if hit is not None and hit.mtime == stat.st_mtime and hit.size == stat.st_size:
            files[rel] = hit
            continue
        symbols, imports = _parse_file(path)
        files[rel] = FileEntry(
            path=rel,
            content_hash=_sha256(path),
            mtime=stat.st_mtime,
            size=stat.st_size,
            symbols=symbols,
            imports=imports,
        )
    known = set(files)
    import_map: dict[str, list[str]] = {}
    for rel, entry in files.items():
        targets = sorted(
            {t for t in (_resolve_import(rel, imp, known) for imp in entry.imports) if t}
        )
        if targets:
            import_map[rel] = targets
    layers: dict[str, list[str]] = {}
    for rel in files:
        top = rel.split("/", 1)[0] if "/" in rel else "."
        layers.setdefault(top, []).append(rel)
    repo = RepoMap(
        source="atlas_ast", project=root.name, files=files, layers=layers, import_map=import_map
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "meta": {"schema": "atlas-repo-map/1", "project": root.name},
                    "fingerprints": {k: v.content_hash for k, v in files.items()},
                    "files": {k: v.model_dump() for k, v in files.items()},
                    "importMap": import_map,
                    "layers": layers,
                }
            ),
            encoding="utf-8",
        )
    return repo


def _estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


def render_digest(repo: RepoMap, *, max_digest_tokens: int = 2500) -> RepoMapDigest:
    budget_chars = max_digest_tokens * 4
    lines = [f"# Repo map ({repo.source}): {repo.project}"]
    if repo.summary:
        lines.append(repo.summary.strip()[:600])
    lines.append("## Layers")
    for name, members in sorted(repo.layers.items(), key=lambda kv: -len(kv[1]))[:20]:
        lines.append(f"- {name}/ ({len(members)} files)")
    degree: Counter[str] = Counter()
    for src, dsts in repo.import_map.items():
        degree[src] += len(dsts)
        for dst in dsts:
            degree[dst] += 1
    ranked = sorted(repo.files, key=lambda f: (-degree[f], f))
    lines.append("## Key files and symbols")
    body: list[str] = []
    for rel in ranked:
        symbols = repo.files[rel].symbols[:8]
        if symbols:
            body.append(f"- {rel}: " + "; ".join(symbols))
    edges = [
        f"- {src} -> {dst}"
        for src in ranked
        for dst in repo.import_map.get(src, [])[:4]
    ][:40]
    text = "\n".join(lines)
    for line in body:
        if len(text) + len(line) + 1 > budget_chars * 0.75:
            body_trunc = "- ... (use lookup_repo_map for more)"
            text += "\n" + body_trunc
            break
        text += "\n" + line
    if edges:
        text += "\n## Import edges"
        for line in edges:
            if len(text) + len(line) + 1 > budget_chars:
                break
            text += "\n" + line
    text = text[:budget_chars]
    return RepoMapDigest(
        source=repo.source,
        token_estimate=_estimate_tokens(text),
        stale_files=repo.stale_files,
        markdown=text,
    )


def load_repo_map(workspace_root: Path, *, cache_path: Path | None = None) -> RepoMap:
    return build_atlas_map(workspace_root, cache_path=cache_path)


def build_or_load_repo_map(
    workspace_root: Path, *, max_digest_tokens: int = 2500, cache_path: Path | None = None
) -> RepoMapDigest:
    """Turn-0 digest of the workspace built deterministically with AST/regex."""
    return render_digest(
        load_repo_map(workspace_root, cache_path=cache_path), max_digest_tokens=max_digest_tokens
    )


def lookup_repo_map(
    workspace_root: Path,
    query: str,
    *,
    cache_path: Path | None = None,
    max_matches: int = 5,
    state_workspace: Path | None = None,
) -> str:
    """One file or symbol with its 1-hop neighbours and matching lessons (untrusted-wrapped)."""
    repo = load_repo_map(workspace_root, cache_path=cache_path)
    needle = query.strip().lower()
    if not needle:
        return wrap_untrusted_tool_result("Empty query.", source="repo_map")
    matches = [
        rel
        for rel, entry in repo.files.items()
        if needle in rel.lower() or any(needle in s.lower() for s in entry.symbols)
    ][:max_matches]
    if not matches:
        return wrap_untrusted_tool_result(f"No file or symbol matches {query!r}.",
                                          source="repo_map")
    importers: dict[str, list[str]] = {}
    for src, dsts in repo.import_map.items():
        for dst in dsts:
            importers.setdefault(dst, []).append(src)
    store = LessonStore()
    out: list[str] = []
    for rel in matches:
        entry = repo.files[rel]
        stem = Path(rel).stem
        tested_by = sorted(
            {
                src for src in importers.get(rel, [])
                if Path(src).name.startswith("test") or "/tests/" in f"/{src}"
            }
            | {
                f for f in repo.files
                if Path(f).name in (f"test_{stem}.py", f"{stem}.test.ts", f"{stem}.spec.ts",
                                    f"{stem}_test.go", f"{stem}.test.js")
            }
        )
        out.append(f"## {rel}")
        if entry.symbols:
            out.append("symbols: " + "; ".join(entry.symbols[:15]))
        if repo.import_map.get(rel):
            out.append("imports: " + ", ".join(repo.import_map[rel][:15]))
        if importers.get(rel):
            out.append("imported_by: " + ", ".join(sorted(importers[rel])[:15]))
        if tested_by:
            out.append("tested_by: " + ", ".join(tested_by[:10]))
        for lesson in repo.lessons:
            files = lesson.get("files") or [lesson.get("file")]
            if rel in [str(f) for f in files if f]:
                title = lesson.get("section") or lesson.get("title") or "lesson"
                out.append(f"lesson ({title}): {str(lesson.get('body') or '')[:600]}")
        # Fresh `/learn` lessons (`~/.atlas/projects/<key>/lessons.json`, with legacy fallback);
        # a lesson whose file changed since it was written is skipped.
        fresh = store.render(workspace_root, rel, state_workspace=state_workspace)
        if fresh:
            out.append(fresh)
    return wrap_untrusted_tool_result("\n".join(out), source="repo_map")


LOOKUP_REPO_MAP_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "lookup_repo_map",
        "description": (
            "Look up a file or symbol in the repo map: its symbols, what it imports, what "
            "imports it, which tests cover it, and any recorded lessons."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "File path or symbol."}},
            "required": ["query"],
        },
    },
}


__all__ = [
    "LOOKUP_REPO_MAP_SCHEMA",
    "FileEntry",
    "RepoMap",
    "RepoMapDigest",
    "build_atlas_map",
    "build_or_load_repo_map",
    "load_repo_map",
    "lookup_repo_map",
    "render_digest",
]
