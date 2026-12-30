"""Skill discovery, strict allowlist filtering, and role-prompt loading."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import math
import os
import re
import shutil
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from atlas.schemas import StrictModel
from atlas.state_paths import skills_dir

logger = logging.getLogger("atlas.skills")


class SkillMetadata(StrictModel):
    """Metadata parsed from a skill directory's `SKILL.md`."""

    name: str
    description: str = ""
    path: str
    source_root: str
    version: str | None = None
    priority: str | None = None
    pack: str | None = None
    paths: list[str] = []
    requires: list[str] = []
    scripts: list[str] = []
    references: list[str] = []


_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")


def _resolve_skill_source_dir(raw_src: str | Path) -> Path:
    """Expand `~/.atlas/skills` via `state_paths.skills_dir()` so `ATLAS_HOME` overrides apply."""
    text = str(raw_src).strip()
    if text in ("~/.atlas/skills", "~/.atlas/skills/"):
        sdir = skills_dir()
        return sdir.resolve() if sdir.exists() else sdir
    expanded = Path(raw_src).expanduser()
    default_home_skills = Path.home() / ".atlas" / "skills"
    if expanded == default_home_skills:
        sdir = skills_dir()
        return sdir.resolve() if sdir.exists() else sdir
    return expanded.resolve()


def _read_plugin_meta(folder: Path) -> tuple[str | None, str | None]:
    """Read `(name, version)` from `.claude-plugin/plugin.json` or `plugin.json`."""
    for candidate in (folder / ".claude-plugin" / "plugin.json", folder / "plugin.json"):
        if not candidate.is_file():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            name = str(data["name"]).strip() if data.get("name") else None
            version = str(data["version"]).strip() if data.get("version") else None
            return name or None, version or None
    return None, None


def _list_skill_assets(skill_dir: Path, subdir: str, *, limit: int = 50) -> list[str]:
    """List sorted regular non-symlink relative paths under `<skill_dir>/<subdir>`."""
    root = skill_dir.resolve()
    target = root / subdir
    if not target.is_dir() or target.is_symlink():
        return []
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if not (cur / d).is_symlink())
        for fname in sorted(filenames):
            fpath = cur / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            try:
                real = fpath.resolve()
                if real != root and root not in real.parents:
                    continue
                found.append(fpath.relative_to(root).as_posix())
            except (ValueError, OSError):
                continue
            if len(found) >= limit:
                return found
    return found


def _parse_str_list(raw: Any) -> list[str]:
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if item is not None and str(item).strip()]
    return []


def _parse_requires(frontmatter: Mapping[str, Any], meta_dict: Mapping[str, Any]) -> list[str]:
    raw = frontmatter.get("requires")
    if raw is None:
        raw = meta_dict.get("requires")
    if isinstance(raw, dict):
        out: list[str] = []
        for key in ("bins", "env"):
            for item in _parse_str_list(raw.get(key)):
                if item not in out:
                    out.append(item)
        return out
    return _parse_str_list(raw)


def _register_skill_entry(
    entry: Path,
    *,
    src_dir: Path,
    allowed: set[str] | None,
    discovered: dict[str, SkillMetadata],
    pack: str | None = None,
    default_version: str | None = None,
) -> None:
    if not entry.is_dir() or entry.name.startswith("."):
        return
    skill_md = entry / "SKILL.md"
    if not skill_md.is_file():
        return
    frontmatter, _ = parse_skill_markdown(skill_md)
    skill_name = str(frontmatter.get("name") or entry.name).strip()
    if allowed is not None and skill_name not in allowed and entry.name not in allowed:
        return
    canonical_key = entry.name if allowed is None or entry.name in allowed else skill_name
    if canonical_key in discovered:
        return
    raw_meta = frontmatter.get("metadata")
    meta_dict: Mapping[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    version: str | None = default_version
    priority: str | None = None
    raw_ver = meta_dict.get("version") or meta_dict.get("mcpmarket-version")
    if raw_ver is not None:
        version = str(raw_ver)
    if meta_dict.get("priority") is not None:
        priority = str(meta_dict["priority"])
    raw_paths = (
        frontmatter.get("paths")
        if frontmatter.get("paths") is not None
        else frontmatter.get("globs")
    )
    if raw_paths is None:
        raw_paths = meta_dict.get("paths")
    discovered[canonical_key] = SkillMetadata(
        name=skill_name,
        description=str(frontmatter.get("description") or "").strip(),
        path=str(skill_md),
        source_root=str(src_dir),
        version=version,
        priority=priority,
        pack=pack,
        paths=_parse_str_list(raw_paths),
        requires=_parse_requires(frontmatter, meta_dict),
        scripts=_list_skill_assets(entry, "scripts"),
        references=_list_skill_assets(entry, "references"),
    )


def parse_skill_markdown(skill_md: Path) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter (`--- ... ---`) from the Markdown body of a skill."""
    raw = skill_md.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw.strip()

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, raw.strip()

    frontmatter_text = "\n".join(lines[1:end_idx])
    parsed = yaml.safe_load(frontmatter_text) or {}
    if not isinstance(parsed, dict):
        parsed = {}
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return parsed, body


def discover_skills(
    sources: list[str | Path],
    *,
    allowlist: list[str] | None = None,
) -> dict[str, SkillMetadata]:
    """Scan `sources` for flat and plugin-layout `<skill>/SKILL.md`, filtering by `allowlist`."""
    allowed = set(allowlist) if allowlist is not None else None
    discovered: dict[str, SkillMetadata] = {}

    for raw_src in sources:
        src_dir = _resolve_skill_source_dir(raw_src)
        if not src_dir.is_dir():
            continue
        entries = sorted(src_dir.iterdir(), key=lambda p: p.name)
        # 1. Flat layout: <src>/<skill>/SKILL.md
        for entry in entries:
            _register_skill_entry(entry, src_dir=src_dir, allowed=allowed, discovered=discovered)
        # 2. Single plugin root: <src>/skills/<skill>/SKILL.md
        root_skills_dir = src_dir / "skills"
        if root_skills_dir.is_dir() and not root_skills_dir.is_symlink():
            p_name, p_ver = _read_plugin_meta(src_dir)
            for entry in sorted(root_skills_dir.iterdir(), key=lambda p: p.name):
                _register_skill_entry(
                    entry,
                    src_dir=src_dir,
                    allowed=allowed,
                    discovered=discovered,
                    pack=p_name or src_dir.name,
                    default_version=p_ver,
                )
        # 3. Installed pack layout: <src>/<pack>/skills/<skill>/SKILL.md
        for entry in entries:
            if not entry.is_dir() or entry.name.startswith(".") or entry.name == "skills":
                continue
            if (entry / "SKILL.md").is_file():
                continue
            pack_skills = entry / "skills"
            if pack_skills.is_dir() and not pack_skills.is_symlink():
                p_name, p_ver = _read_plugin_meta(entry)
                for skill_entry in sorted(pack_skills.iterdir(), key=lambda p: p.name):
                    _register_skill_entry(
                        skill_entry,
                        src_dir=src_dir,
                        allowed=allowed,
                        discovered=discovered,
                        pack=p_name or entry.name,
                        default_version=p_ver,
                    )

    return discovered


class PathTriggerMatcher:
    """Match workspace/changed relative file paths against skill `paths:` glob triggers."""

    def __init__(self, skills: Sequence[SkillMetadata]) -> None:
        self._skills = [s for s in skills if s.paths]

    @staticmethod
    def _normalize_rel(raw: str) -> str:
        s = raw.replace("\\", "/").strip()
        while s.startswith("./"):
            s = s[2:]
        return s.lstrip("/")

    @classmethod
    def _matches_pattern(cls, rel_posix: str, pattern: str) -> bool:
        pat = cls._normalize_rel(pattern)
        if not pat:
            return False
        candidates = [pat]
        if pat.startswith("**/"):
            candidates.append(pat[3:])
        if "/**/" in pat:
            candidates.append(pat.replace("/**/", "/"))
        for cand in candidates:
            if fnmatch.fnmatch(rel_posix, cand):
                return True
            try:
                if PurePosixPath(rel_posix).match(cand):
                    return True
            except ValueError:
                continue
        return False

    def match(self, file_paths: Sequence[str | Path]) -> list[SkillMetadata]:
        normalized = [self._normalize_rel(str(p)) for p in file_paths if str(p).strip()]
        normalized = [p for p in normalized if p]
        if not normalized:
            return []
        matched: list[SkillMetadata] = []
        for meta in self._skills:
            if any(
                self._matches_pattern(path, pat)
                for path in normalized
                for pat in meta.paths
            ):
                matched.append(meta)
        return matched


def check_skill_requires(skills: Mapping[str, SkillMetadata]) -> dict[str, list[str]]:
    """Check binary / env-var prerequisites declared in `SkillMetadata.requires`."""
    missing: dict[str, list[str]] = {}
    for key, meta in skills.items():
        if not meta.requires:
            continue
        absent: list[str] = []
        for req in meta.requires:
            item = req.strip()
            if not item:
                continue
            if _ENV_NAME_RE.match(item):
                if not os.environ.get(item):
                    absent.append(item)
            elif shutil.which(item) is None:
                absent.append(item)
        if absent:
            missing[key] = absent
    return missing


def resolve_role_skills(
    role: str,
    skills_cfg: dict[str, Any],
    *,
    extra_skills: list[str] | None = None,
) -> list[SkillMetadata]:
    """Return resolved `SkillMetadata` items assigned to `role` respecting the allowlist."""
    sources = list(skills_cfg.get("sources") or [])
    if not sources:
        return []

    raw_allowlist = skills_cfg.get("allowlist")
    allowlist = list(raw_allowlist) if raw_allowlist is not None else None

    role_names = list((skills_cfg.get("by_role") or {}).get(role) or [])
    if extra_skills:
        for item in extra_skills:
            if item not in role_names:
                role_names.append(item)

    if not role_names:
        return []

    available = discover_skills(sources, allowlist=allowlist)
    resolved: list[SkillMetadata] = []
    for name in role_names:
        if allowlist is not None and name not in allowlist:
            logger.warning("Ignoring non-allowlisted skill '%s' for role '%s'.", name, role)
            continue
        meta = available.get(name)
        if meta is None:
            logger.warning("Configured skill '%s' was not found in sources %s.", name, sources)
            continue
        resolved.append(meta)
    return resolved


def load_role_skill_prompt(
    role: str,
    skills_cfg: dict[str, Any],
    *,
    extra_skills: list[str] | None = None,
) -> str:
    """Load allowlisted skill Markdown bodies assigned to `role` for system prompt injection."""
    resolved = resolve_role_skills(role, skills_cfg, extra_skills=extra_skills)
    if not resolved:
        return ""

    sections = ["## Active Skills", ""]
    for meta in resolved:
        _, body = parse_skill_markdown(Path(meta.path))
        if not body:
            continue
        sections.append(f"### Skill: {meta.name}")
        if meta.description:
            sections.append(f"> {meta.description}")
        sections.append("")
        sections.append(body)
        sections.append("")
    return "\n".join(sections).strip()


def _skill_mentioned_in_text(text: str, meta: SkillMetadata) -> bool:
    """Return True when `text` references a skill by name or folder key (hyphen or space form)."""
    if not text:
        return False
    candidates: set[str] = set()
    for raw in (meta.name, Path(meta.path).parent.name):
        cleaned = raw.strip().lower()
        if not cleaned:
            continue
        candidates.add(cleaned)
        if "-" in cleaned:
            candidates.add(cleaned.replace("-", " "))
    for candidate in candidates:
        pattern = rf"(?<![a-z0-9_-]){re.escape(candidate)}(?![a-z0-9_-])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True
    return False


@dataclass(frozen=True)
class SkillMatch:
    """How well one skill fits a piece of text (`rank_skills_for_text`)."""

    key: str  # folder key: naming it in a chat message activates the skill
    name: str
    score: float  # cosine similarity (semantic) or weighted shared words (lexical)
    mode: str  # "semantic" | "lexical"


# Words in skill descriptions that say when to use a skill, not what it is about.
_SKILL_MATCH_STOPWORDS = frozenset(
    """
    the and for with from into onto that this these those when what which while your you
    use used uses using user users want wants skill skills any all also about over under
    are was were has have had can will would should could not but its it's via per each
    """.split()
)
_SKILL_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#]*")


def _skill_stem(word: str) -> str:
    for suffix in ("ing", "es", "ed", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _skill_words(text: str) -> set[str]:
    return {
        _skill_stem(w)
        for w in _SKILL_WORD_RE.findall(text.lower())
        if len(w) >= 3 and w not in _SKILL_MATCH_STOPWORDS
    }


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


async def rank_skills_for_text(
    text: str,
    skills_cfg: dict[str, Any],
    *,
    role: str = "chat",
    embed: Callable[[str], Awaitable[list[float]]] | None = None,
) -> list[SkillMatch]:
    """Rank the role's skills by how well their name and description fit `text`, best first.

    With `embed` (a text -> vector function, e.g. Gemini embeddings): cosine similarity,
    every skill listed. Without it, or if embedding fails: shared words, where a word in the
    skill's folder name counts double; skills sharing no word are left out.
    """
    resolved = resolve_role_skills(role, skills_cfg)
    if not resolved or not text.strip():
        return []
    profiles = [
        (Path(m.path).parent.name, m.name, f"{Path(m.path).parent.name}: {m.description}")
        for m in resolved
    ]
    if embed is not None:
        try:
            query_vec = await embed(text)
            vectors = await asyncio.gather(*(embed(profile) for _k, _n, profile in profiles))
            semantic = [
                SkillMatch(key, name, _cosine(query_vec, vec), "semantic")
                for (key, name, _p), vec in zip(profiles, vectors, strict=True)
            ]
            return sorted(semantic, key=lambda m: m.score, reverse=True)
        except Exception as exc:  # no network, bad key...: fall back to words
            logger.info("Skill ranking falls back to word overlap: %s", exc)
    wanted = _skill_words(text)
    lexical: list[SkillMatch] = []
    for key, name, profile in profiles:
        key_words = _skill_words(key.replace("-", " "))
        shared = wanted & _skill_words(profile)
        score = float(sum(2 if w in key_words else 1 for w in shared))
        if score > 0:
            lexical.append(SkillMatch(key, name, score, "lexical"))
    return sorted(lexical, key=lambda m: m.score, reverse=True)


def skills_named_in_text(
    text: str, skills_cfg: dict[str, Any], *, role: str = "chat"
) -> list[str]:
    """Folder keys of the role's skills that `text` names (naming one activates it)."""
    return [
        Path(m.path).parent.name
        for m in resolve_role_skills(role, skills_cfg)
        if _skill_mentioned_in_text(text, m)
    ]


def skill_named_in_text(text: str, skills_cfg: dict[str, Any], *, role: str = "chat") -> bool:
    """True when `text` names one of the role's skills (which activates it)."""
    return bool(skills_named_in_text(text, skills_cfg, role=role))


def readable_skill_dirs(role: str, skills_cfg: dict[str, Any]) -> dict[str, Path]:
    """Return `{skill_key_or_name: resolved_dir}` for skills allowlisted to `role`."""
    resolved = resolve_role_skills(role, skills_cfg)
    dirs: dict[str, Path] = {}
    for meta in resolved:
        skill_dir = Path(meta.path).parent.resolve()
        folder_key = skill_dir.name
        dirs[folder_key] = skill_dir
        if meta.name and meta.name not in dirs:
            dirs[meta.name] = skill_dir
    return dirs


@dataclass(frozen=True)
class ChatSkillResolution:
    """Resolved chat skills for one turn, including session activation state."""

    prompt: str
    harness_prompt: str
    active_skills: list[str]
    newly_activated: list[str]
    active_dirs: list[Path]
    # Folder key -> real (resolved) skill folder for each active skill, in activation order.
    skill_dir_map: dict[str, Path] = field(default_factory=dict)


def _format_active_skill_section(
    meta: SkillMetadata,
    *,
    read_only_harness: bool = False,
    folder_override: Path | None = None,
) -> str:
    _, body = parse_skill_markdown(Path(meta.path))
    if not body:
        return ""
    skill_dir = Path(meta.path).parent.resolve()
    folder_key = skill_dir.name
    lines = [f"## Active Skill: {meta.name}"]
    if meta.description:
        lines.append(f"> {meta.description}")
    lines.append(f"Skill folder: {folder_override if folder_override is not None else skill_dir}")
    if read_only_harness:
        lines.append(
            "Treat this skill and its reference files as read-only reference material; "
            "do not modify files in the skill folder."
        )
    else:
        lines.append(
            f'Read reference files with `read_file("skill:{folder_key}/references/...")`.'
        )
    if meta.scripts:
        shown = ", ".join(meta.scripts[:10])
        more = f" (+{len(meta.scripts) - 10} more)" if len(meta.scripts) > 10 else ""
        lines.append(f"Scripts: {shown}{more}")
    if meta.references:
        shown = ", ".join(meta.references[:10])
        more = f" (+{len(meta.references) - 10} more)" if len(meta.references) > 10 else ""
        lines.append(f"References: {shown}{more}")
    lines.extend(["", body, ""])
    return "\n".join(lines)


def resolve_chat_skills(
    user_text: str,
    skills_cfg: dict[str, Any],
    *,
    role: str = "chat",
    active_skills: Sequence[str] | None = None,
    max_active: int = 2,
    harness_skill_root: Path | None = None,
) -> ChatSkillResolution:
    """Resolve active chat skills across turns with session persistence and bounded capacity.

    `harness_skill_root`: where harness chat drivers get their disposable copies
    (`<root>/<folder key>`, see `sync_skill_copies`); the harness block names that path.
    """
    resolved = resolve_role_skills(role, skills_cfg)
    if not resolved:
        return ChatSkillResolution(
            prompt="",
            harness_prompt="",
            active_skills=[],
            newly_activated=[],
            active_dirs=[],
        )

    by_key: dict[str, SkillMetadata] = {}
    alias_to_key: dict[str, str] = {}
    for meta in resolved:
        folder_key = Path(meta.path).parent.name
        by_key[folder_key] = meta
        alias_to_key[folder_key] = folder_key
        if meta.name:
            alias_to_key.setdefault(meta.name, folder_key)

    ordered_active: list[str] = []
    for raw_name in active_skills or ():
        canonical = alias_to_key.get(raw_name)
        if canonical is not None and canonical not in ordered_active:
            ordered_active.append(canonical)

    newly_activated: list[str] = []
    for meta in resolved:
        canonical = Path(meta.path).parent.name
        if _skill_mentioned_in_text(user_text, meta) and canonical not in ordered_active:
            ordered_active.append(canonical)
            newly_activated.append(canonical)

    if max_active <= 0:
        ordered_active = []
    elif len(ordered_active) > max_active:
        ordered_active = ordered_active[-max_active:]

    active_set = set(ordered_active)
    newly_activated = [key for key in newly_activated if key in active_set]

    inactive = [meta for meta in resolved if Path(meta.path).parent.name not in active_set]

    sections: list[str] = []
    if inactive:
        sections.append("## Available Chat Skills")
        for meta in inactive:
            desc = f": {meta.description}" if meta.description else ""
            sections.append(f"- `{meta.name}`{desc} (mention by name to activate)")
        sections.append("")

    for key in ordered_active:
        block = _format_active_skill_section(by_key[key], read_only_harness=False)
        if block:
            sections.append(block)

    harness_sections: list[str] = []
    for key in newly_activated:
        block = _format_active_skill_section(
            by_key[key],
            read_only_harness=True,
            folder_override=(harness_skill_root / key) if harness_skill_root is not None else None,
        )
        if block:
            harness_sections.append(block)

    active_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    skill_dir_map: dict[str, Path] = {}
    for key in ordered_active:
        sdir = Path(by_key[key].path).parent.resolve()
        skill_dir_map[key] = sdir
        if sdir not in seen_dirs:
            seen_dirs.add(sdir)
            active_dirs.append(sdir)

    return ChatSkillResolution(
        prompt="\n".join(sections).strip(),
        harness_prompt="\n".join(harness_sections).strip(),
        active_skills=ordered_active,
        newly_activated=newly_activated,
        active_dirs=active_dirs,
        skill_dir_map=skill_dir_map,
    )


# A generated skill is a few hundred KB; this only stops a mis-pointed skill folder from
# being copied wholesale on every harness chat turn.
_MAX_SKILL_COPY_BYTES = 20 * 1024 * 1024


def sync_skill_copies(
    skill_dirs: Mapping[str, Path],
    copy_root: Path,
    *,
    max_total_bytes: int = _MAX_SKILL_COPY_BYTES,
) -> list[Path]:
    """Refresh disposable, read-only copies of active skills under `copy_root/<key>/`.

    Harness chat drivers (Claude Code, `agy`) get these copies through `--add-dir` instead of
    the real skill folders: they run with edits auto-accepted on an isolated project copy, and
    only that copy's diff is shown for approval, so a real skill folder could be changed
    unasked. Each call rebuilds the copies from the real folders, so anything a harness wrote
    there is discarded, and removes copies of skills that are no longer active. Only regular
    files whose real path stays inside the skill folder are copied (symlinks are skipped).
    Returns the copy folders in the order of `skill_dirs`.
    """
    root = copy_root.expanduser()
    if root.is_symlink():
        raise ValueError(f"Refusing symlinked harness skill copy root: {root}")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root = root.resolve()
    keys = list(skill_dirs)
    for key in keys:
        if not key or key in {".", ".."} or "/" in key or "\\" in key:
            raise ValueError(f"Invalid skill folder key: {key!r}")
    for existing in list(root.iterdir()):
        if existing.name not in skill_dirs:
            _remove_tree(existing)

    copies: list[Path] = []
    total = 0
    for key in keys:
        src = Path(skill_dirs[key]).resolve()
        dest = root / key
        _remove_tree(dest)
        dest.mkdir(mode=0o700)
        for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = sorted(d for d in dirnames if not (current / d).is_symlink())
            for fname in sorted(filenames):
                fpath = current / fname
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                real = fpath.resolve()
                if src != real and src not in real.parents:
                    continue
                size = real.stat().st_size
                if total + size > max_total_bytes:
                    logger.warning(
                        "Skill copy for '%s' stopped at %d bytes (limit %d).",
                        key,
                        total,
                        max_total_bytes,
                    )
                    break
                target = dest / fpath.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                shutil.copyfile(real, target)
                target.chmod(0o444)
                total += size
        copies.append(dest)
    return copies


def _remove_tree(path: Path) -> None:
    """Delete a copy (file, link or folder) under a harness skill-copy root."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def load_chat_skill_prompt(
    user_text: str,
    skills_cfg: dict[str, Any],
    *,
    role: str = "chat",
    active_skills: Sequence[str] | None = None,
    max_active: int = 2,
) -> str:
    """Return compact chat skill index, expanding active `SKILL.md` bodies with folder paths."""
    return resolve_chat_skills(
        user_text,
        skills_cfg,
        role=role,
        active_skills=active_skills,
        max_active=max_active,
    ).prompt
