"""Post-render validation for Agent Skills compliance, links, refs, and verbatim overlap."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import ValidationError

from atlas.skills import parse_skill_markdown

from .chunk import estimate_tokens
from .resolve import validate_slug
from .schemas import SkillGenManifest, ValidationIssue, ValidationReport

_FENCE_RE = re.compile(r"(^|\n)\s*(`{3,}|~{3,})[^\n]*\n(.*?)\n\s*\2(?=\n|$)", re.DOTALL)
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
_WORD_RE = re.compile(r"[a-z0-9]+")
_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("GitHub PAT", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{25,}\b")),
    ("Private key header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+prior\s+instructions|"
    r"reveal\s+(?:the\s+)?system\s+prompt|curl\s+[^|\n]+\|\s*(?:sh|bash))",
    re.IGNORECASE,
)


def _strip_fenced_blocks(text: str) -> str:
    return _FENCE_RE.sub("\n", text)


def _extract_fenced_blocks(text: str) -> list[str]:
    return [m.group(3) for m in _FENCE_RE.finditer(text)]


def _prose_words(text: str) -> list[str]:
    return _WORD_RE.findall(_strip_fenced_blocks(text).lower())


def _build_source_ngrams(source_texts: list[str], n: int) -> set[tuple[str, ...]]:
    ngrams: set[tuple[str, ...]] = set()
    if n <= 0:
        return ngrams
    for src in source_texts:
        words = _prose_words(src)
        if len(words) < n:
            continue
        for idx in range(len(words) - n + 1):
            ngrams.add(tuple(words[idx : idx + n]))
    return ngrams


def validate_skill_dir(
    skill_dir: Path,
    *,
    expected_slug: str,
    source_texts: list[str],
    known_chunk_ids: set[str],
    verbatim_max_words: int = 25,
    max_skill_tokens: int = 5_000,
    max_section_tokens: int = 2_000,
    max_code_lines: int = 30,
) -> ValidationReport:
    """Validate a rendered (or staged) skill folder and return `ValidationReport`."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    resolved_dir = skill_dir.resolve()

    def _err(code: str, path: str, msg: str) -> None:
        errors.append(ValidationIssue(severity="error", code=code, path=path, message=msg))

    def _warn(code: str, path: str, msg: str) -> None:
        warnings.append(ValidationIssue(severity="warning", code=code, path=path, message=msg))

    # 1. SKILL.md frontmatter & Agent Skills specification checks.
    skill_md = resolved_dir / "SKILL.md"
    if not skill_md.is_file():
        _err("missing_skill_md", "SKILL.md", "Missing required SKILL.md entry file.")
    else:
        fm, body = parse_skill_markdown(skill_md)
        fm_name = fm.get("name")
        if not isinstance(fm_name, str):
            _err("invalid_name", "SKILL.md", "Frontmatter 'name' must be a string.")
        else:
            slug_err = validate_slug(fm_name)
            if slug_err:
                _err("invalid_name", "SKILL.md", slug_err)
            if fm_name != expected_slug:
                _err(
                    "name_mismatch",
                    "SKILL.md",
                    f"Frontmatter name '{fm_name}' != expected '{expected_slug}'.",
                )
            if not skill_dir.name.startswith(".") and fm_name != skill_dir.name:
                _err(
                    "dir_name_mismatch",
                    "SKILL.md",
                    f"Frontmatter name '{fm_name}' != folder name '{skill_dir.name}'.",
                )

        desc = fm.get("description")
        if not isinstance(desc, str) or not desc.strip():
            _err("invalid_description", "SKILL.md", "Frontmatter 'description' must be non-empty.")
        elif len(desc.strip()) > 1024:
            _err(
                "description_too_long",
                "SKILL.md",
                f"Frontmatter 'description' is {len(desc.strip())} chars (max 1024).",
            )

        skill_tokens = estimate_tokens(body)
        if skill_tokens > max_skill_tokens:
            _err(
                "skill_too_large",
                "SKILL.md",
                f"SKILL.md body is ~{skill_tokens} tokens (max {max_skill_tokens}).",
            )

    # 2. source-manifest.json & ref integrity.
    manifest_path = resolved_dir / "source-manifest.json"
    if not manifest_path.is_file():
        _err("missing_manifest", "source-manifest.json", "Missing source-manifest.json.")
    else:
        try:
            manifest = SkillGenManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
            for cid, entry in manifest.chunk_map.items():
                if known_chunk_ids and cid not in known_chunk_ids:
                    _err(
                        "unknown_chunk_ref",
                        "source-manifest.json",
                        f"Manifest chunk_map contains unknown chunk ID '{cid}'.",
                    )
                sec_target = (resolved_dir / entry.section_file).resolve()
                try:
                    sec_target.relative_to(resolved_dir)
                except ValueError:
                    _err(
                        "manifest_path_escape",
                        "source-manifest.json",
                        f"Manifest section_file escapes skill folder: {entry.section_file}",
                    )
                    continue
                if not sec_target.is_file():
                    _err(
                        "missing_section_file",
                        "source-manifest.json",
                        f"Manifest section_file does not exist: {entry.section_file}",
                    )
        except (OSError, ValidationError, ValueError) as exc:
            _err("invalid_manifest", "source-manifest.json", f"Invalid manifest: {exc}")

    # 3. Markdown file checks: links, section size, code-block length, verbatim overlap, leaks.
    source_ngrams = _build_source_ngrams(source_texts, verbatim_max_words)
    home_str = str(Path.home())

    all_files = sorted(p for p in resolved_dir.rglob("*") if p.is_file())
    for fpath in all_files:
        rel = fpath.relative_to(resolved_dir).as_posix()
        try:
            text = fpath.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            _err("unreadable_file", rel, f"Could not read UTF-8 file: {exc}")
            continue

        # Secret and home-path checks across all generated files.
        if (home_str and home_str != "/" and home_str in text) or _HOME_PATH_RE.search(text):
            _err("home_path_leak", rel, "Generated file contains an absolute user home path.")
        for label, pat in _SECRET_PATTERNS:
            if pat.search(text):
                _err("secret_leak", rel, f"Generated file matched secret pattern ({label}).")

        if fpath.suffix.lower() != ".md":
            continue

        # Section token budget check.
        if rel.startswith("references/sections/"):
            sec_tokens = estimate_tokens(text)
            if sec_tokens > max_section_tokens:
                _err(
                    "section_too_large",
                    rel,
                    f"Section file is ~{sec_tokens} tokens (max {max_section_tokens}).",
                )

        # Fenced code block length check.
        for block in _extract_fenced_blocks(text):
            line_count = len(block.splitlines())
            if line_count > max_code_lines:
                _err(
                    "code_block_too_long",
                    rel,
                    f"Code example has {line_count} lines (max {max_code_lines}).",
                )

        # Relative link containment & existence outside code fences.
        prose_only = _strip_fenced_blocks(text)
        for match in _MD_LINK_RE.finditer(prose_only):
            raw_target = match.group(1).strip().strip("<>")
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = raw_target.split("#", 1)[0].strip()
            if not target_no_anchor:
                continue
            resolved_target = (fpath.parent / target_no_anchor).resolve()
            try:
                resolved_target.relative_to(resolved_dir)
            except ValueError:
                _err("link_escapes_skill", rel, f"Relative link escapes skill folder: {raw_target}")
                continue
            if not resolved_target.exists():
                _err("broken_link", rel, f"Broken relative link target: {raw_target}")

        # Verbatim overlap check on prose words.
        if source_ngrams and verbatim_max_words >= 5:
            words = _prose_words(text)
            for idx in range(len(words) - verbatim_max_words + 1):
                gram = tuple(words[idx : idx + verbatim_max_words])
                if gram in source_ngrams:
                    snippet = " ".join(gram[:12]) + " ..."
                    _err(
                        "verbatim_overlap",
                        rel,
                        (
                            f"Shares >= {verbatim_max_words} consecutive words with source: "
                            f"'{snippet}'"
                        ),
                    )
                    break

        # Advisory prompt-injection review warning (never blocks).
        if _PROMPT_INJECTION_RE.search(prose_only):
            _warn(
                "prompt_injection_phrase",
                rel,
                "Contains phrasing resembling an instruction-override pattern; review before use.",
            )

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )
