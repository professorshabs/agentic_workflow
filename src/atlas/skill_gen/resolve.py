"""Source resolution, slug normalization, and path/collision guards for `skill_gen`."""

from __future__ import annotations

import os
import re
import subprocess
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from atlas.engine.policy import _SENSITIVE_ABSOLUTE, _SENSITIVE_SUBPATHS
from atlas.harnesses.base import _WORKSPACE_IGNORED_DIRS
from atlas.skills import discover_skills

from .config import SkillGenConfig
from .schemas import SourceDoc

_MARKDOWN_EXTS = frozenset({".md", ".markdown", ".txt"})


def detect_atlas_install_root(module_file: Path | None = None) -> Path:
    """Return the editable checkout root if running from source, else the `atlas` package dir."""
    origin = (module_file or Path(__file__)).resolve()
    for cand in origin.parents:
        if (cand / "pyproject.toml").is_file() and (cand / "src" / "atlas").is_dir():
            return cand
    # Installed in site-packages/atlas/skill_gen/<file>.py -> guard site-packages/atlas only
    return origin.parents[1]
_VALID_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){0,63}$")
_LEADING_NUMERIC_ID_RE = re.compile(r"^\d{4,}[-_\s]+")
_TRAILING_TAG_RE = re.compile(r"(?:\s*\(\d+\)|[-_\s]+(?:en|pdf))+$", flags=re.IGNORECASE)
_COMMON_TOPIC_SLUGS = frozenset(
    {
        "ai",
        "algorithms",
        "calculus",
        "coding",
        "data-engineering",
        "data-science",
        "deep-learning",
        "engineering",
        "finance",
        "llm",
        "llms",
        "machine-learning",
        "math",
        "mathematics",
        "physics",
        "probability",
        "programming",
        "python",
        "software-engineering",
        "sql",
        "statistics",
        "testing",
    }
)
_EXCLUDED_WALK_DIRS = frozenset(_WORKSPACE_IGNORED_DIRS | {"build", "dist", "site", "_build"})
_BRAIN_HUMAN_ROOT = Path("~/Documents/brain/open_brain/human").expanduser()


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of resolving a CLI/chat source path or library short name."""

    kind: Literal["pdf", "markdown", "pdf_folder", "ambiguous", "not_found"]
    path: Path | None = None
    matches: list[Path] = field(default_factory=list)
    library_root: Path | None = None
    message: str = ""


def is_protected_path(path: Path) -> bool:
    """Return True if `path` (or its resolved target) sits under a policy-protected location."""
    home = Path.home().resolve()
    candidates: list[Path] = [path.expanduser()]
    try:
        candidates.append(path.expanduser().resolve())
    except OSError:
        pass

    for candidate in candidates:
        posix = candidate.as_posix()
        for abs_path in _SENSITIVE_ABSOLUTE:
            if posix == abs_path or posix.startswith(abs_path + "/"):
                return True
        for sub in _SENSITIVE_SUBPATHS:
            protected = (home / sub).resolve()
            if candidate == protected or protected in candidate.parents:
                return True
            if f"/{sub}/" in posix or posix.endswith(f"/{sub}"):
                return True
    return False


def _is_within_root(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except OSError:
        return False
    except ValueError:
        return False


def _normalize_ascii(raw: str) -> str:
    text = raw.replace("\u00a0", " ")
    decomposed = unicodedata.normalize("NFKD", text)
    return decomposed.encode("ascii", "ignore").decode("ascii")


def normalize_name_words(raw: str) -> list[str]:
    """Normalize a book filename, folder name, or query into lowercase ASCII whole words."""
    ascii_text = _normalize_ascii(raw).strip()
    if not ascii_text:
        return []
    # Strip known extension if present on a file-like string.
    for ext in (".pdf", ".markdown", ".md", ".txt"):
        if ascii_text.lower().endswith(ext):
            ascii_text = ascii_text[: -len(ext)]
            break
    ascii_text = _LEADING_NUMERIC_ID_RE.sub("", ascii_text)
    ascii_text = _TRAILING_TAG_RE.sub("", ascii_text)
    ascii_text = re.sub(r"[^a-zA-Z0-9]+", " ", ascii_text).strip().lower()
    return [w for w in ascii_text.split() if w]


def normalize_slug(raw: str) -> str:
    """Normalize an arbitrary name/title into an Agent Skills spec slug."""
    words = normalize_name_words(raw)
    slug = "-".join(words)
    if len(slug) > 64:
        slug = slug[:64].rstrip("-")
    return slug


def validate_slug(slug: str) -> str | None:
    """Return an error string if `slug` violates the Agent Skills name rules, else None."""
    if not slug:
        return "Skill slug cannot be empty."
    if "_" in slug:
        return f"Invalid skill slug '{slug}': underscores are not allowed (use hyphens)."
    if len(slug) > 64:
        return f"Invalid skill slug '{slug}': exceeds 64 characters."
    if not _VALID_SLUG_RE.match(slug):
        return (
            f"Invalid skill slug '{slug}': must be 1–64 lowercase letters, digits, or single "
            "hyphens without leading or trailing hyphens."
        )
    return None


def _title_reads_as_words(title: str | None) -> bool:
    if not title:
        return False
    cleaned = _normalize_ascii(title).strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if any(ext in lowered for ext in (".dvi", ".pdf", ".ps", ".tex", ".doc")):
        return False
    if re.fullmatch(r"[\d\sXx-]+", cleaned):
        return False
    words = [w for w in re.findall(r"[A-Za-z]{2,}", cleaned)]
    return len(words) >= 2


def _extract_first_author_surname(author: str | None) -> str:
    """Extract the first author's surname from `'Last, First; ...'` or `'First Last'`."""
    if not author:
        return ""
    first_author = re.split(r"[;&]|\band\b", author, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if not first_author:
        return ""
    if "," in first_author:
        before_comma = first_author.split(",", 1)[0]
        words = normalize_name_words(before_comma)
        return words[-1] if words else ""
    words = normalize_name_words(first_author)
    return words[-1] if words else ""


def propose_slug(docs: list[SourceDoc], fallback_name: str) -> tuple[str, list[str]]:
    """Propose a distinctive skill slug from doc metadata/stems and warn on generic names."""
    warnings: list[str] = []
    candidate = ""
    if len(docs) == 1:
        doc = docs[0]
        stem = Path(doc.path).stem if doc.kind == "pdf" else Path(doc.path).name
        if _title_reads_as_words(doc.title):
            title_slug = normalize_slug(doc.title or "")
            surname = _extract_first_author_surname(doc.author)
            if surname and surname not in title_slug.split("-"):
                candidate = normalize_slug(f"{surname} {doc.title}")
            else:
                candidate = title_slug
        if not candidate:
            candidate = normalize_slug(stem)
    if not candidate:
        candidate = normalize_slug(fallback_name) or "generated-skill"

    if candidate in _COMMON_TOPIC_SLUGS:
        warnings.append(
            f"Proposed slug '{candidate}' is a common topic word and will trigger chat skill "
            "activation whenever mentioned; consider `--name <author>-<short-title>`."
        )
    return candidate, warnings


def _classify_explicit_path(candidate: Path, *, library_root: Path | None = None) -> ResolveResult:
    if is_protected_path(candidate):
        return ResolveResult(
            kind="not_found",
            message=f"Refused protected path: {candidate}",
        )
    if library_root is not None and candidate.is_symlink() and not _is_within_root(
        candidate, library_root
    ):
        return ResolveResult(
            kind="not_found",
            message=f"Refused symlink escaping library root '{library_root}': {candidate}",
        )
    if not candidate.exists():
        return ResolveResult(kind="not_found", message=f"Source path not found: {candidate}")

    if candidate.is_file():
        ext = candidate.suffix.lower()
        if ext == ".pdf":
            return ResolveResult(kind="pdf", path=candidate.resolve(), library_root=library_root)
        if ext in _MARKDOWN_EXTS:
            return ResolveResult(
                kind="markdown", path=candidate.resolve(), library_root=library_root
            )
        return ResolveResult(
            kind="not_found",
            message=(
                f"Unsupported file type '{candidate.suffix}' "
                "(v1 supports PDF and Markdown/TXT)."
            ),
        )

    if candidate.is_dir():
        has_md = False
        pdfs: list[Path] = []
        for entry in sorted(candidate.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix.lower() in _MARKDOWN_EXTS:
                has_md = True
                break
            if entry.is_file() and entry.suffix.lower() == ".pdf":
                pdfs.append(entry)
            elif entry.is_dir() and entry.name not in _EXCLUDED_WALK_DIRS:
                for sub in entry.rglob("*"):
                    if sub.name.startswith("."):
                        continue
                    if sub.is_file() and sub.suffix.lower() in _MARKDOWN_EXTS:
                        has_md = True
                        break
                if has_md:
                    break

        if has_md:
            return ResolveResult(
                kind="markdown", path=candidate.resolve(), library_root=library_root
            )
        if pdfs:
            listing = "\n".join(f"  - {p.name}" for p in pdfs)
            return ResolveResult(
                kind="pdf_folder",
                path=candidate.resolve(),
                matches=pdfs,
                library_root=library_root,
                message=(
                    f"Folder '{candidate}' contains {len(pdfs)} PDF(s); pass one PDF path "
                    f"or short name:\n{listing}"
                ),
            )
        return ResolveResult(
            kind="not_found",
            message=f"Directory contains no supported Markdown/TXT or PDF files: {candidate}",
        )

    return ResolveResult(kind="not_found", message=f"Unsupported source path: {candidate}")


def _walk_library_candidates(root: Path, max_depth: int = 3) -> list[tuple[Path, list[str]]]:
    """Return `(path, normalized_words)` for PDFs, Markdown files, and directories at depth <= 3."""
    resolved_root = root.resolve()
    candidates: list[tuple[Path, list[str]]] = []

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current = Path(dirpath)
        rel = current.relative_to(resolved_root)
        depth = 0 if rel == Path(".") else len(rel.parts)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d not in _EXCLUDED_WALK_DIRS
            and _is_within_root(current / d, resolved_root)
        )
        if depth > max_depth:
            dirnames[:] = []
            continue

        if depth > 0:
            words = normalize_name_words(current.name)
            if words:
                candidates.append((current, words))

        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = current / fname
            if fpath.is_symlink() and not _is_within_root(fpath, resolved_root):
                continue
            ext = fpath.suffix.lower()
            if ext == ".pdf" or ext in _MARKDOWN_EXTS:
                words = normalize_name_words(fpath.stem)
                if words:
                    candidates.append((fpath, words))

        if depth >= max_depth:
            dirnames[:] = []

    return candidates


def resolve_source(query: str, library_dirs: Sequence[str | Path]) -> ResolveResult:
    """Resolve an explicit path or short library name into a PDF, Markdown root, or diagnostic."""
    raw = query.strip()
    if not raw:
        return ResolveResult(kind="not_found", message="Empty source argument.")

    looks_like_path = (
        raw.startswith(("/", "~", "./", "../")) or "/" in raw or "\\" in raw
    )
    explicit = Path(raw).expanduser()
    if looks_like_path or explicit.exists():
        return _classify_explicit_path(explicit)

    query_words = normalize_name_words(raw)
    if not query_words:
        return ResolveResult(kind="not_found", message=f"Source not found: {query}")

    matched: list[tuple[Path, Path]] = []
    searched_roots: list[str] = []
    for raw_root in library_dirs:
        root = Path(raw_root).expanduser()
        if is_protected_path(root) or not root.is_dir():
            continue
        searched_roots.append(str(raw_root))
        for cand_path, cand_words in _walk_library_candidates(root, max_depth=3):
            cand_word_set = set(cand_words)
            if all(w in cand_word_set for w in query_words):
                matched.append((cand_path, root))

    if not matched:
        where = ", ".join(searched_roots) if searched_roots else "(no library_dirs configured)"
        return ResolveResult(
            kind="not_found",
            message=f"No matching PDF or Markdown source for '{query}' in {where}.",
        )

    if len(matched) == 1:
        hit, hit_root = matched[0]
        return _classify_explicit_path(hit, library_root=hit_root)

    # Prefer exact file matches over parent folders if the query uniquely matches one file.
    file_hits = [(p, r) for p, r in matched if p.is_file()]
    if len(file_hits) == 1 and all(
        file_hits[0][0].parent == p or file_hits[0][0] == p for p, _ in matched
    ):
        return _classify_explicit_path(file_hits[0][0], library_root=file_hits[0][1])

    paths = [p for p, _ in matched]
    listing = "\n".join(f"  - {p}" for p in paths)
    return ResolveResult(
        kind="ambiguous",
        matches=paths,
        message=f"Multiple sources matched '{query}'; pass a more specific path:\n{listing}",
    )


def _git_has_remote(directory: Path) -> bool:
    probe_dir = directory if directory.is_dir() else directory.parent
    if not probe_dir.is_dir():
        return False
    try:
        top = subprocess.run(
            ["git", "-C", str(probe_dir), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if top.returncode != 0:
            return False
        rem = subprocess.run(
            ["git", "-C", str(probe_dir), "remote"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        return rem.returncode == 0 and bool(rem.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def check_destination(
    slug: str,
    *,
    out_dir: Path | None,
    skill_gen_cfg: SkillGenConfig,
    skills_cfg: dict[str, object],
    source_path: Path,
    atlas_repo_root: Path,
) -> tuple[Path, list[str], list[str]]:
    """Resolve install parent dir and check destination safety + cross-source slug collisions."""
    warnings: list[str] = []
    errors: list[str] = []

    raw_sources = skills_cfg.get("sources")
    skill_sources: list[str | Path] = (
        [str(s) for s in raw_sources] if isinstance(raw_sources, list) else []
    )

    if out_dir is not None:
        parent = out_dir.expanduser()
    elif skill_gen_cfg.output_dir:
        parent = Path(skill_gen_cfg.output_dir).expanduser()
    else:
        parent_candidate: Path | None = None
        for src in skill_sources:
            cand = Path(src).expanduser()
            if cand.is_dir() and not _is_within_root(cand, atlas_repo_root):
                parent_candidate = cand
                break
        if parent_candidate is None:
            errors.append(
                "No writable skill output directory outside the Atlas repo; pass `--out` or "
                "set `skill_gen.output_dir`."
            )
            return Path(skill_gen_cfg.output_dir).expanduser() / slug, warnings, errors
        parent = parent_candidate

    resolved_parent = parent.resolve()
    target = resolved_parent / slug

    if is_protected_path(target):
        errors.append(f"Refused protected destination path: {target}")
    if _is_within_root(target, atlas_repo_root):
        errors.append(f"Refused writing generated skill inside Atlas repo: {target}")
    source_root = source_path if source_path.is_dir() else source_path.parent
    if _is_within_root(target, source_root):
        errors.append(f"Refused writing generated skill inside source tree: {target}")
    if _BRAIN_HUMAN_ROOT.exists() and _is_within_root(target, _BRAIN_HUMAN_ROOT):
        errors.append(f"Refused writing inside read-only open_brain/human/: {target}")

    if target.exists() or target.is_symlink():
        errors.append(f"Destination already exists: {target} (use a different `--name`).")

    if skill_sources:
        existing_skills = discover_skills(skill_sources, allowlist=None)
        for key, meta in existing_skills.items():
            folder_name = Path(meta.path).parent.name
            if slug in (key, folder_name, meta.name):
                errors.append(
                    f"Skill slug '{slug}' collides with existing skill at '{meta.path}'; "
                    "choose a different `--name`."
                )
                break

    if not errors and _git_has_remote(resolved_parent):
        warnings.append(
            f"Destination '{resolved_parent}' is inside a git repository with a remote; "
            "be careful not to publish copyrighted book-derived skills."
        )

    return target, warnings, errors
