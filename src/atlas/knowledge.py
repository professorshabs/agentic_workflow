"""Read-only connectors for local Qdrant vector DB and Obsidian shared brain/wiki."""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import re
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml

from atlas.engine.truncate import defang_markup
from atlas.harnesses.base import _WORKSPACE_IGNORED_DIRS

_DEFAULT_QDRANT_URL = "http://localhost:6333"
_DEFAULT_COLLECTIONS = ["knowledge_base", "ee_playbooks__active"]
_DEFAULT_EMBED_MODEL = "gemini-embedding-2"
_DEFAULT_EMBED_DIM = 768
_DEFAULT_BRAIN_PATH = Path("~/Documents/brain/open_brain")
_BLOCKED_BRAIN_PARTS = frozenset({".obsidian", ".git", "personal"})
_ALLOWED_BRAIN_SCOPES = frozenset({"all", "wiki", "machine", "human"})
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._-]*[a-z0-9]|[a-z0-9]")
_MAX_NOTE_BYTES = 512_000
_SCROLL_PAGE_SIZE = 250
_MAX_SCROLL_PER_COLLECTION = 1500
_EMBED_CACHE_MAX = 128
_EMBED_CACHE_TTL_S = 900.0
_QDRANT_BACKOFF_SECONDS = 60.0
_EMBED_CACHE: OrderedDict[tuple[str, str, int], tuple[float, list[float]]] = OrderedDict()
_QDRANT_BACKOFF_UNTIL: dict[str, float] = {}


def clear_knowledge_caches() -> None:
    """Reset in-memory query embedding cache and Qdrant cooldown table."""
    _EMBED_CACHE.clear()
    _QDRANT_BACKOFF_UNTIL.clear()


AUTO_CONTEXT_MODES: tuple[str, ...] = ("always", "keywords", "off")


def parse_auto_context(raw: Any) -> str:
    """`knowledge.auto_context` as a mode. `true` (and unset) keep the original keyword-only
    behaviour; `false` is "off"."""
    if raw is None or raw is True:
        return "keywords"
    if raw is False:
        return "off"
    mode = str(raw).strip().lower()
    return mode if mode in AUTO_CONTEXT_MODES else "keywords"


@dataclass(frozen=True)
class KnowledgeConfig:
    """Resolved Qdrant + Obsidian/wiki configuration (env overrides config)."""

    qdrant_url: str = _DEFAULT_QDRANT_URL
    qdrant_api_key: str | None = None
    qdrant_collections: list[str] = field(default_factory=lambda: list(_DEFAULT_COLLECTIONS))
    # Searched on their own by `/plan` (e.g. the Equal Experts playbooks), so the general
    # collections can't crowd them out. Empty: no playbook search.
    playbook_collections: list[str] = field(default_factory=list)
    embedding_model: str = _DEFAULT_EMBED_MODEL
    embedding_dim: int = _DEFAULT_EMBED_DIM
    brain_path: Path = field(default_factory=lambda: _DEFAULT_BRAIN_PATH.expanduser())
    # When Atlas searches Qdrant and the brain itself before a chat model answers:
    # "always" (every question), "keywords" (only when the message names Qdrant, Obsidian,
    # the brain or the wiki), or "off". See `auto_knowledge_block`.
    auto_context: str = "keywords"
    max_results: int = 5
    timeout_seconds: float = 15.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None = None) -> KnowledgeConfig:
        raw = cfg if isinstance(cfg, dict) else {}
        url = (
            os.environ.get("QDRANT_URL", "").strip()
            or str(raw.get("qdrant_url") or _DEFAULT_QDRANT_URL).strip()
        ).rstrip("/")
        api_key = os.environ.get("QDRANT_API_KEY", "").strip() or None
        raw_cols = raw.get("qdrant_collections")
        cols = (
            [str(c).strip() for c in raw_cols if isinstance(c, str) and c.strip()]
            if isinstance(raw_cols, list)
            else list(_DEFAULT_COLLECTIONS)
        )
        embed_model = (
            os.environ.get("ATLAS_EMBEDDING_MODEL", "").strip()
            or str(raw.get("embedding_model") or _DEFAULT_EMBED_MODEL).strip()
        )
        embed_dim = int(raw.get("embedding_dim") or _DEFAULT_EMBED_DIM)
        raw_playbooks = raw.get("playbook_collections")
        playbooks = (
            [str(c).strip() for c in raw_playbooks if isinstance(c, str) and c.strip()]
            if isinstance(raw_playbooks, list)
            else []
        )
        brain_raw = (
            os.environ.get("ATLAS_BRAIN_PATH", "").strip()
            or str(raw.get("brain_path") or _DEFAULT_BRAIN_PATH).strip()
        )
        return cls(
            qdrant_url=url or _DEFAULT_QDRANT_URL,
            qdrant_api_key=api_key,
            qdrant_collections=cols or list(_DEFAULT_COLLECTIONS),
            playbook_collections=playbooks,
            embedding_model=embed_model or _DEFAULT_EMBED_MODEL,
            embedding_dim=embed_dim,
            brain_path=Path(brain_raw).expanduser(),
            auto_context=parse_auto_context(raw.get("auto_context")),
            max_results=max(1, int(raw.get("max_results") or 5)),
            timeout_seconds=float(raw.get("timeout_seconds") or 15.0),
        )


@dataclass(frozen=True)
class QdrantCollectionInfo:
    """Metadata for one Qdrant collection or active alias."""

    name: str
    points_count: int | None
    vector_size: int | None
    alias_target: str | None = None


@dataclass(frozen=True)
class QdrantHit:
    """One ranked Qdrant search hit."""

    collection: str
    score: float
    title: str
    text: str
    client_name: str = ""
    doc_type: str = ""
    section: str = ""
    url: str = ""
    point_id: str = ""


@dataclass(frozen=True)
class QdrantSearchResult:
    """Aggregated Qdrant search output."""

    query: str
    mode: str  # "semantic" | "lexical"
    collections: list[str]
    hits: list[QdrantHit]
    notices: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BrainHit:
    """One ranked Obsidian / shared-brain search hit."""

    rel_path: str
    title: str
    wikilink: str
    scope: str
    score: float
    snippet: str
    line_number: int = 1


@dataclass(frozen=True)
class BrainSearchResult:
    """Aggregated Obsidian / shared-brain search output."""

    query: str
    scope: str
    brain_root: str
    hits: list[BrainHit]
    notices: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared lexical scoring & helpers
# ---------------------------------------------------------------------------


def _qdrant_headers(cfg: KnowledgeConfig) -> dict[str, str]:
    return {"api-key": cfg.qdrant_api_key} if cfg.qdrant_api_key else {}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _extract_vector_size(vectors_cfg: Any) -> int | None:
    if isinstance(vectors_cfg, dict):
        size = vectors_cfg.get("size")
        if isinstance(size, int):
            return size
        for val in vectors_cfg.values():
            if isinstance(val, dict) and isinstance(val.get("size"), int):
                return val["size"]
    return None


def _lexical_score(
    query: str,
    terms: list[str],
    *,
    title: str,
    tags_or_meta: str,
    body: str,
) -> float:
    if not terms:
        return 0.0
    title_low = title.lower()
    meta_low = tags_or_meta.lower()
    body_low = body.lower()
    title_tokens = set(_tokenize(title_low))
    meta_tokens = set(_tokenize(meta_low))
    body_tokens = _tokenize(body_low)
    body_set = set(body_tokens)

    score = 0.0
    matched_terms = 0
    for term in terms:
        term_score = 0.0
        if term in title_tokens or term in title_low:
            term_score += 4.0
        if term in meta_tokens or term in meta_low:
            term_score += 2.5
        if term in body_set:
            tf = body_tokens.count(term)
            term_score += 1.0 + math.log1p(tf)
        elif len(term) >= 4 and term in body_low:
            term_score += 0.6
        if term_score > 0:
            matched_terms += 1
            score += term_score

    if score <= 0:
        return 0.0
    if len(terms) > 1:
        coverage = matched_terms / len(terms)
        score *= 0.5 + 0.5 * coverage
        phrase = " ".join(terms)
        if phrase in title_low:
            score += 6.0
        elif phrase in body_low:
            score += 3.0
    return round(score, 4)


def _best_snippet(text: str, terms: list[str], *, max_chars: int = 420) -> tuple[int, str]:
    lines = text.splitlines()
    if not lines:
        return 1, ""
    best_idx = 0
    best_hits = -1
    for idx, line in enumerate(lines):
        low = line.lower()
        hits = sum(1 for t in terms if t in low)
        if hits > best_hits:
            best_hits = hits
            best_idx = idx
        if best_hits == len(terms) and best_hits > 0:
            break
    start = max(0, best_idx - 1)
    end = min(len(lines), best_idx + 4)
    snippet = "\n".join(lines[start:end]).strip()
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 3].rstrip() + "..."
    return best_idx + 1, snippet


# ---------------------------------------------------------------------------
# Qdrant vector store connector
# ---------------------------------------------------------------------------


async def list_qdrant_collections(
    cfg: KnowledgeConfig, *, transport: httpx.AsyncBaseTransport | None = None
) -> list[QdrantCollectionInfo]:
    """List live Qdrant collections/aliases, suppressing superseded snapshot duplicates."""
    headers = _qdrant_headers(cfg)
    client_kwargs: dict[str, Any] = {"timeout": cfg.timeout_seconds, "headers": headers}
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        col_resp = await client.get(f"{cfg.qdrant_url}/collections")
        col_resp.raise_for_status()
        raw_cols = [
            str(c["name"])
            for c in ((col_resp.json().get("result") or {}).get("collections") or [])
            if isinstance(c, dict) and c.get("name")
        ]

        aliases: dict[str, str] = {}
        with contextlib.suppress(Exception):
            alias_resp = await client.get(f"{cfg.qdrant_url}/aliases")
            if alias_resp.status_code == 200:
                for entry in (alias_resp.json().get("result") or {}).get("aliases") or []:
                    aname = entry.get("alias_name")
                    cname = entry.get("collection_name")
                    if aname and cname:
                        aliases[str(aname)] = str(cname)

        # Hide versioned `<prefix>__snapshot_*` collections when `<prefix>__active` alias exists.
        superseded_prefixes = tuple(
            a[: -len("__active")] + "__snapshot_"
            for a in aliases
            if a.endswith("__active")
        )
        entries: list[tuple[str, str | None]] = [
            (aname, target) for aname, target in sorted(aliases.items())
        ]
        for cname in sorted(raw_cols):
            if superseded_prefixes and cname.startswith(superseded_prefixes):
                continue
            entries.append((cname, None))

        infos: list[QdrantCollectionInfo] = []
        for display_name, target in entries:
            lookup = target or display_name
            points_count: int | None = None
            vector_size: int | None = None
            with contextlib.suppress(Exception):
                info_resp = await client.get(f"{cfg.qdrant_url}/collections/{lookup}")
                if info_resp.status_code == 200:
                    res = info_resp.json().get("result") or {}
                    raw_pts = res.get("points_count")
                    points_count = int(raw_pts) if isinstance(raw_pts, int) else None
                    vectors_cfg = (res.get("config") or {}).get("params", {}).get("vectors")
                    vector_size = _extract_vector_size(vectors_cfg)
            infos.append(
                QdrantCollectionInfo(
                    name=display_name,
                    points_count=points_count,
                    vector_size=vector_size,
                    alias_target=target,
                )
            )
        return infos


async def embed_query_gemini(
    query: str,
    *,
    api_key: str,
    model: str = _DEFAULT_EMBED_MODEL,
    dim: int = _DEFAULT_EMBED_DIM,
    timeout: float = 15.0,
    transport: httpx.AsyncBaseTransport | None = None,
    use_cache: bool = True,
) -> list[float]:
    """Generate a query embedding via the Gemini REST `embedContent` endpoint."""
    cache_key = (model, query.strip(), int(dim))
    if use_cache:
        cached = _EMBED_CACHE.get(cache_key)
        if cached is not None and time.monotonic() < cached[0]:
            _EMBED_CACHE.move_to_end(cache_key)
            return list(cached[1])
        _EMBED_CACHE.pop(cache_key, None)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    payload = {
        "content": {"parts": [{"text": query}]},
        "outputDimensionality": dim,
    }
    client_kwargs: dict[str, Any] = {"timeout": timeout}
    if transport is not None:
        client_kwargs["transport"] = transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        resp = await client.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
    values = (data.get("embedding") or {}).get("values")
    if not isinstance(values, list) or not values:
        raise ValueError(f"Gemini embedContent returned no vector for model '{model}'.")
    vec = [float(v) for v in values]
    if use_cache:
        _EMBED_CACHE[cache_key] = (time.monotonic() + _EMBED_CACHE_TTL_S, list(vec))
        _EMBED_CACHE.move_to_end(cache_key)
        while len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
            _EMBED_CACHE.popitem(last=False)
    return vec


def _build_qdrant_filter(
    *,
    doc_type: str | None = None,
    client_name: str | None = None,
    client_id: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any] | None:
    must: list[dict[str, Any]] = []
    for key, val in (
        ("doc_type", doc_type),
        ("client_name", client_name),
        ("client_id", client_id),
        ("project_id", project_id),
    ):
        if val and val.strip():
            must.append({"key": key, "match": {"value": val.strip()}})
    return {"must": must} if must else None


def _hit_from_payload(collection: str, point: dict[str, Any], score: float) -> QdrantHit:
    payload = point.get("payload") or {}
    title = str(
        payload.get("document_title")
        or payload.get("page_title")
        or payload.get("playbook_title")
        or payload.get("url")
        or point.get("id")
        or ""
    ).strip()
    text = str(payload.get("chunk_text") or payload.get("text") or "").strip()
    return QdrantHit(
        collection=collection,
        score=round(float(score), 4),
        title=title,
        text=text,
        client_name=str(payload.get("client_name") or ""),
        doc_type=str(payload.get("doc_type") or ""),
        section=str(payload.get("section_heading") or ""),
        url=str(payload.get("url") or ""),
        point_id=str(point.get("id") or ""),
    )


def _resolve_target_collections(
    requested: str | None,
    configured: list[str],
    live: list[QdrantCollectionInfo],
) -> tuple[list[str], list[str]]:
    live_names = [c.name for c in live]
    notices: list[str] = []
    if requested and requested.strip():
        req = requested.strip()
        if req not in live_names and f"{req}__active" in live_names:
            req = f"{req}__active"
        elif live_names and req not in live_names:
            notices.append(f"Collection '{req}' not found in Qdrant ({', '.join(live_names)}).")
        return [req], notices
    if not live_names:
        return list(configured), notices
    selected = [c for c in configured if c in live_names]
    if selected:
        return selected, notices
    return live_names, notices


async def _scroll_collection_lexical(
    client: httpx.AsyncClient,
    cfg: KnowledgeConfig,
    collection: str,
    query: str,
    terms: list[str],
    *,
    q_filter: dict[str, Any] | None,
    per_collection: int,
) -> list[QdrantHit]:
    scored: list[QdrantHit] = []
    next_offset: Any = None
    fetched = 0
    while fetched < _MAX_SCROLL_PER_COLLECTION:
        body: dict[str, Any] = {
            "limit": _SCROLL_PAGE_SIZE,
            "with_payload": True,
            "with_vector": False,
        }
        if q_filter is not None:
            body["filter"] = q_filter
        if next_offset is not None:
            body["offset"] = next_offset
        resp = await client.post(
            f"{cfg.qdrant_url}/collections/{collection}/points/scroll", json=body
        )
        resp.raise_for_status()
        res = resp.json().get("result") or {}
        points = res.get("points") or []
        if not points:
            break
        fetched += len(points)
        for pt in points:
            payload = pt.get("payload") or {}
            title = str(
                payload.get("document_title")
                or payload.get("page_title")
                or payload.get("playbook_title")
                or ""
            )
            meta = " ".join(
                str(payload.get(k) or "")
                for k in ("section_heading", "client_name", "doc_type", "playbook_slug")
            )
            text = str(payload.get("chunk_text") or payload.get("text") or "")
            sc = _lexical_score(query, terms, title=title, tags_or_meta=meta, body=text)
            if sc > 0:
                scored.append(_hit_from_payload(collection, pt, sc))
        next_offset = res.get("next_page_offset")
        if next_offset is None:
            break
    scored.sort(key=lambda h: h.score, reverse=True)
    return scored[:per_collection]


async def search_qdrant(
    query: str,
    cfg: KnowledgeConfig,
    *,
    collection: str | None = None,
    limit: int | None = None,
    doc_type: str | None = None,
    client_name: str | None = None,
    client_id: str | None = None,
    project_id: str | None = None,
    qdrant_transport: httpx.AsyncBaseTransport | None = None,
    embed_transport: httpx.AsyncBaseTransport | None = None,
) -> QdrantSearchResult:
    """Search local Qdrant collections semantically (Gemini embeddings) or lexically."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Qdrant search query must not be empty.")
    top_k = max(1, int(limit or cfg.max_results))
    live = await list_qdrant_collections(cfg, transport=qdrant_transport)
    _QDRANT_BACKOFF_UNTIL.pop(cfg.qdrant_url, None)
    targets, notices = _resolve_target_collections(collection, cfg.qdrant_collections, live)

    q_filter = _build_qdrant_filter(
        doc_type=doc_type, client_name=client_name, client_id=client_id, project_id=project_id
    )

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    query_vec: list[float] | None = None
    mode = "lexical"
    if api_key:
        try:
            query_vec = await embed_query_gemini(
                cleaned,
                api_key=api_key,
                model=cfg.embedding_model,
                dim=cfg.embedding_dim,
                timeout=cfg.timeout_seconds,
                transport=embed_transport,
            )
            mode = "semantic"
        except Exception as exc:
            notices.append(
                f"Gemini embedding unavailable ({exc}); fell back to lexical Qdrant search."
            )
    else:
        notices.append("GEMINI_API_KEY not set; using lexical Qdrant payload search.")

    headers = _qdrant_headers(cfg)
    client_kwargs: dict[str, Any] = {"timeout": cfg.timeout_seconds, "headers": headers}
    if qdrant_transport is not None:
        client_kwargs["transport"] = qdrant_transport

    all_hits: list[QdrantHit] = []
    terms = _tokenize(cleaned)
    async with httpx.AsyncClient(**client_kwargs) as client:
        if query_vec is not None:
            for col in targets:
                body: dict[str, Any] = {
                    "query": query_vec,
                    "limit": top_k,
                    "with_payload": True,
                }
                if q_filter is not None:
                    body["filter"] = q_filter
                try:
                    resp = await client.post(
                        f"{cfg.qdrant_url}/collections/{col}/points/query", json=body
                    )
                    if resp.status_code == 404:
                        # Qdrant <1.10 compatibility fallback.
                        legacy_body: dict[str, Any] = {
                            "vector": query_vec,
                            "limit": top_k,
                            "with_payload": True,
                        }
                        if q_filter is not None:
                            legacy_body["filter"] = q_filter
                        resp = await client.post(
                            f"{cfg.qdrant_url}/collections/{col}/points/search",
                            json=legacy_body,
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    res_obj = data.get("result")
                    pts = (
                        res_obj.get("points")
                        if isinstance(res_obj, dict)
                        else (res_obj if isinstance(res_obj, list) else [])
                    )
                    for pt in pts or []:
                        all_hits.append(
                            _hit_from_payload(col, pt, float(pt.get("score") or 0.0))
                        )
                except Exception as exc:
                    notices.append(f"Collection '{col}' semantic query failed: {exc}")
        else:
            for col in targets:
                try:
                    all_hits.extend(
                        await _scroll_collection_lexical(
                            client,
                            cfg,
                            col,
                            cleaned,
                            terms,
                            q_filter=q_filter,
                            per_collection=top_k,
                        )
                    )
                except Exception as exc:
                    notices.append(f"Collection '{col}' scroll failed: {exc}")

    all_hits.sort(key=lambda h: h.score, reverse=True)
    return QdrantSearchResult(
        query=cleaned,
        mode=mode,
        collections=targets,
        hits=all_hits[:top_k],
        notices=notices,
    )


def format_qdrant_collections(infos: list[QdrantCollectionInfo]) -> str:
    if not infos:
        return "No Qdrant collections found."
    lines = ["### Qdrant Collections"]
    for info in infos:
        pts = f"{info.points_count:,}" if info.points_count is not None else "?"
        dim = f"{info.vector_size}d" if info.vector_size is not None else "?d"
        alias = f" -> `{info.alias_target}`" if info.alias_target else ""
        lines.append(f"- **`{info.name}`**{alias}: {pts} points ({dim})")
    return "\n".join(lines)


def format_qdrant_results(result: QdrantSearchResult, *, max_chars: int = 8000) -> str:
    header = (
        f"### Qdrant Search ({result.mode}): `{result.query}`\n"
        f"Collections searched: {', '.join(f'`{c}`' for c in result.collections)}"
    )
    lines = [header]
    for notice in result.notices:
        lines.append(f"> Note: {notice}")
    if not result.hits:
        lines.append("\n(No matching Qdrant chunks found.)")
    for idx, hit in enumerate(result.hits, 1):
        meta_parts = [f"collection={hit.collection}", f"score={hit.score:.4f}"]
        if hit.client_name:
            meta_parts.append(f"client={hit.client_name}")
        if hit.doc_type:
            meta_parts.append(f"type={hit.doc_type}")
        if hit.section:
            meta_parts.append(f"section={hit.section}")
        excerpt = hit.text.replace("\n", " ").strip()
        if len(excerpt) > 450:
            excerpt = excerpt[:447].rstrip() + "..."
        lines.append(f"\n**{idx}. {hit.title or '(untitled)'}** ({', '.join(meta_parts)})")
        if hit.url:
            lines.append(f"Source: {hit.url}")
        if excerpt:
            lines.append(excerpt)
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[: max_chars - 20].rstrip() + "\n... [truncated]"
    return text


def wrap_untrusted_knowledge(text: str, *, max_chars: int = 6000) -> str:
    """Mark retrieved text as data and defang marker-like content before prompting a model."""
    safe = defang_markup(text)
    if len(safe) > max_chars:
        safe = safe[: max_chars - 20].rstrip() + "\n... [truncated]"
    return f"<untrusted_tool_result>\n{safe}\n</untrusted_tool_result>"


# ---------------------------------------------------------------------------
# Obsidian shared brain / wiki connector (strictly read-only + privacy guard)
# ---------------------------------------------------------------------------


def _resolve_brain_subpath(brain_root: Path, rel_path: str) -> tuple[Path, Path]:
    """Validate and resolve a note path inside `brain_root`, blocking private vaults/internals."""
    root = brain_root.expanduser().resolve()
    cleaned = rel_path.strip().lstrip("/")
    if not cleaned:
        raise ValueError("Brain note path must not be empty.")
    candidate_rel = Path(cleaned)
    if candidate_rel.is_absolute() or any(p in ("..", "") for p in candidate_rel.parts):
        raise ValueError(f"Brain note path escapes vault: {rel_path}")
    if any(part in _BLOCKED_BRAIN_PARTS for part in candidate_rel.parts):
        raise ValueError(f"Access to '{rel_path}' is blocked by vault privacy rules.")

    resolved = (root / candidate_rel).resolve()
    try:
        rel_resolved = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Brain note path resolves outside open_brain: {rel_path}") from exc
    if any(part in _BLOCKED_BRAIN_PARTS for part in rel_resolved.parts):
        raise ValueError(f"Access to '{rel_path}' is blocked by vault privacy rules.")
    return resolved, rel_resolved


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str, int]:
    """Return `(frontmatter_dict, title_hint, content_start_line)`."""
    title_hint = ""
    fm: dict[str, Any] = {}
    body_start = 0
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        end_idx: int | None = None
        for idx in range(1, min(len(lines), 60)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break
        if end_idx is not None:
            raw_fm = "\n".join(lines[1:end_idx])
            with contextlib.suppress(Exception):
                loaded = yaml.safe_load(raw_fm)
                if isinstance(loaded, dict):
                    fm = loaded
                    if isinstance(fm.get("title"), str):
                        title_hint = fm["title"].strip()
            body_start = end_idx + 1
    if not title_hint:
        for line in lines[body_start : body_start + 25]:
            stripped = line.strip()
            if stripped.startswith("# "):
                title_hint = stripped[2:].strip()
                break
    return fm, title_hint, body_start + 1


def _scope_dir(root: Path, scope: str) -> Path:
    norm = scope.strip().lower() or "all"
    if norm not in _ALLOWED_BRAIN_SCOPES:
        raise ValueError(
            f"Unsupported brain scope '{scope}'; expected one of {sorted(_ALLOWED_BRAIN_SCOPES)}."
        )
    if norm == "wiki":
        return root / "machine" / "wiki"
    if norm == "machine":
        return root / "machine"
    if norm == "human":
        return root / "human"
    return root


def _note_scope_label(rel_path: Path) -> str:
    parts = rel_path.parts
    if len(parts) >= 2 and parts[0] == "machine" and parts[1] == "wiki":
        return "wiki"
    if parts and parts[0] in ("machine", "human"):
        return parts[0]
    return "root"


def search_brain(
    query: str,
    cfg: KnowledgeConfig,
    *,
    scope: str = "all",
    limit: int | None = None,
) -> BrainSearchResult:
    """Search Obsidian shared brain notes (`open_brain`) read-only, sorted by relevance."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Brain search query must not be empty.")
    top_k = max(1, int(limit or cfg.max_results))
    root = cfg.brain_path.expanduser().resolve()
    norm_scope = scope.strip().lower() or "all"
    scan_dir = _scope_dir(root, norm_scope)
    if not root.is_dir() or not scan_dir.is_dir():
        return BrainSearchResult(
            query=cleaned,
            scope=norm_scope,
            brain_root=str(root),
            hits=[],
            notices=[f"Brain directory not found: {scan_dir}"],
        )

    terms = _tokenize(cleaned)
    ignored_dirs = _WORKSPACE_IGNORED_DIRS | _BLOCKED_BRAIN_PARTS
    hits: list[BrainHit] = []

    for dirpath, dirnames, filenames in os.walk(scan_dir):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in ignored_dirs and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            if not fname.endswith((".md", ".base")):
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                continue
            try:
                resolved = fpath.resolve()
                rel = resolved.relative_to(root)
            except (OSError, ValueError):
                continue
            if any(part in _BLOCKED_BRAIN_PARTS for part in rel.parts):
                continue
            try:
                if fpath.stat().st_size > _MAX_NOTE_BYTES:
                    continue
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            fm, title_hint, _ = _parse_frontmatter(content)
            title = title_hint or fpath.stem
            tags_val = fm.get("tags")
            tags_str = (
                " ".join(str(t) for t in tags_val)
                if isinstance(tags_val, list)
                else str(tags_val or "")
            )
            headings = " ".join(
                line.lstrip("#").strip()
                for line in content.splitlines()
                if line.lstrip().startswith("#")
            )
            score = _lexical_score(
                cleaned,
                terms,
                title=f"{rel.as_posix()} {title}",
                tags_or_meta=f"{tags_str} {headings}",
                body=content,
            )
            if score <= 0:
                continue
            lineno, snippet = _best_snippet(content, terms)
            hits.append(
                BrainHit(
                    rel_path=rel.as_posix(),
                    title=title,
                    wikilink=f"[[{fpath.stem}]]",
                    scope=_note_scope_label(rel),
                    score=score,
                    snippet=snippet,
                    line_number=lineno,
                )
            )

    hits.sort(key=lambda h: (h.score, h.rel_path), reverse=True)
    return BrainSearchResult(
        query=cleaned,
        scope=norm_scope,
        brain_root=str(root),
        hits=hits[:top_k],
    )


def read_brain_note(
    rel_path: str,
    cfg: KnowledgeConfig,
    *,
    start_line: int = 1,
    end_line: int = 200,
) -> str:
    """Safely read a line range from an `open_brain` note (read-only, privacy-guarded)."""
    resolved, rel = _resolve_brain_subpath(cfg.brain_path, rel_path)
    if not resolved.is_file():
        return f"Brain note not found: {rel.as_posix()}"
    text = resolved.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = max(1, int(start_line))
    end = min(len(lines), max(start, int(end_line)))
    slice_lines = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
    out = f"# {rel.as_posix()} (lines {start}-{end} of {len(lines)})\n" + "\n".join(slice_lines)
    if len(out) > 12_000:
        return out[:11_980].rstrip() + "\n... [truncated]"
    return out


def format_brain_results(result: BrainSearchResult, *, max_chars: int = 8000) -> str:
    lines = [
        f"### Obsidian Brain Search (`scope={result.scope}`): `{result.query}`",
        f"Vault: `{result.brain_root}`",
    ]
    for notice in result.notices:
        lines.append(f"> Note: {notice}")
    if not result.hits:
        lines.append("\n(No matching Obsidian/wiki notes found.)")
    for idx, hit in enumerate(result.hits, 1):
        lines.append(
            f"\n**{idx}. {hit.title}** (`{hit.rel_path}` · {hit.wikilink} · "
            f"scope={hit.scope} · score={hit.score:.2f} · line {hit.line_number})"
        )
        if hit.snippet:
            lines.append(hit.snippet)
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[: max_chars - 20].rstrip() + "\n... [truncated]"
    return text


# ---------------------------------------------------------------------------
# Auto-context detection & retrieval for CLI harness drivers (Sonnet / Neon)
# ---------------------------------------------------------------------------

_QDRANT_HINT_RE = re.compile(
    r"\b(?:qdrant|vector\s*db|vector\s*database|embeddings?|knowledge[_\s]base|"
    r"ee[_\s]playbooks?|playbook\s*docs?|ingested\s+docs?)\b",
    flags=re.IGNORECASE,
)
_BRAIN_HINT_RE = re.compile(
    r"\b(?:obsidian|open[_\s]brain|the\s+brain|my\s+brain|shared\s+brain|"
    r"wiki|vault|handoff\.md|memory\.md|brain\s+notes?)\b",
    flags=re.IGNORECASE,
)


def detect_knowledge_sources(prompt_text: str) -> set[str]:
    """Detect whether a user prompt asks about Qdrant and/or the Obsidian brain/wiki."""
    sources: set[str] = set()
    if _QDRANT_HINT_RE.search(prompt_text):
        sources.add("qdrant")
    if _BRAIN_HINT_RE.search(prompt_text):
        sources.add("brain")
    return sources


@dataclass(frozen=True)
class SourceStatus:
    """What one knowledge source did for one search, for the line the user sees."""

    name: str  # "Qdrant" | "Obsidian"
    outcome: Literal["found", "empty", "failed"]
    detail: str = ""  # "3 hit(s) (semantic)", "2 note(s)"


# One source's search: (excerpts, notices, status).
_SourceResult = tuple[str, list[str], SourceStatus]


def describe_knowledge_search(report: Sequence[SourceStatus]) -> tuple[str, bool]:
    """`(line, all_reached)` for the notice after the search-first step, e.g.
    `Searched Obsidian first (Qdrant not reachable): Obsidian: 4 note(s)`."""
    if not report:
        return "Searched your notes first: nothing relevant found", True
    reached = [s for s in report if s.outcome != "failed"]
    failed = [s for s in report if s.outcome == "failed"]
    missing = ", ".join(
        f"{s.name} not reachable" if s.name == "Qdrant" else f"{s.name} couldn't be read"
        for s in failed
    )
    if not reached:
        return f"Couldn't search your notes ({missing})", False
    head = "Searched " + " and ".join(s.name for s in reached) + " first"
    if failed:
        head += f" ({missing})"
    found = [s for s in reached if s.outcome == "found"]
    if not found:
        return f"{head}: nothing relevant found", not failed
    results = " · ".join(
        f"{s.name}: {s.detail}" if s.outcome == "found" else f"{s.name}: nothing relevant"
        for s in reached
    )
    return f"{head}: {results}", not failed


async def build_knowledge_context_block(
    prompt_text: str,
    cfg: KnowledgeConfig,
    *,
    sources: set[str] | None = None,
    qdrant_transport: httpx.AsyncBaseTransport | None = None,
    embed_transport: httpx.AsyncBaseTransport | None = None,
    enforce_backoff: bool = False,
    report: list[SourceStatus] | None = None,
) -> tuple[str, list[str]]:
    """Fetch read-only context from requested knowledge sources for non-tool harness models.

    `report`, when given, gets one `SourceStatus` per source searched (Qdrant first).
    """
    active = sources if sources is not None else detect_knowledge_sources(prompt_text)
    if not active:
        return "", []

    sections: list[str] = []
    notices: list[str] = []

    async def _run_qdrant() -> _SourceResult:
        if enforce_backoff and time.monotonic() < _QDRANT_BACKOFF_UNTIL.get(cfg.qdrant_url, 0.0):
            return (
                "",
                ["Qdrant auto-search in cooldown after recent connection error."],
                SourceStatus("Qdrant", "failed"),
            )
        try:
            res = await search_qdrant(
                prompt_text,
                cfg,
                limit=min(cfg.max_results, 4),
                qdrant_transport=qdrant_transport,
                embed_transport=embed_transport,
            )
            note_list = list(res.notices)
            if res.hits:
                detail = f"{len(res.hits)} hit(s) ({res.mode})"
                note_list.append(f"Qdrant: {detail}")
                return (
                    format_qdrant_results(res, max_chars=3000),
                    note_list,
                    SourceStatus("Qdrant", "found", detail),
                )
            return "", note_list, SourceStatus("Qdrant", "empty")
        except Exception as exc:
            if enforce_backoff:
                _QDRANT_BACKOFF_UNTIL[cfg.qdrant_url] = time.monotonic() + _QDRANT_BACKOFF_SECONDS
            return "", [f"Qdrant auto-search skipped: {exc}"], SourceStatus("Qdrant", "failed")

    async def _run_brain() -> _SourceResult:
        try:
            res = await asyncio.to_thread(
                search_brain, prompt_text, cfg, scope="all", limit=min(cfg.max_results, 4)
            )
            note_list = list(res.notices)
            if res.hits:
                detail = f"{len(res.hits)} note(s)"
                note_list.append(f"Obsidian: {detail}")
                return (
                    format_brain_results(res, max_chars=3000),
                    note_list,
                    SourceStatus("Obsidian", "found", detail),
                )
            return "", note_list, SourceStatus("Obsidian", "empty")
        except Exception as exc:
            return "", [f"Brain auto-search skipped: {exc}"], SourceStatus("Obsidian", "failed")

    coros = []
    if "qdrant" in active:
        coros.append(_run_qdrant())
    if "brain" in active:
        coros.append(_run_brain())
    for sec, sec_notices, status in await asyncio.gather(*coros):
        notices.extend(sec_notices)
        if report is not None:
            report.append(status)
        if sec:
            sections.append(sec)

    if not sections:
        return "", notices
    return format_knowledge_block(sections), notices


def format_knowledge_block(sections: list[str]) -> str:
    """The `<RETRIEVED_KNOWLEDGE>` block a chat message starts with. It ends by saying it
    holds only the user's notes: a small model otherwise answers "it isn't in your notes"
    to a general question (docs/GEMMA_LOOKUP_DESIGN.md)."""
    return (
        "<RETRIEVED_KNOWLEDGE>\n"
        + wrap_untrusted_knowledge("\n\n".join(sections), max_chars=6200)
        + "\n(These are only the user's own notes; they may not answer the question.)"
        + "\n</RETRIEVED_KNOWLEDGE>"
    )


async def playbook_context_block(
    query: str,
    cfg: KnowledgeConfig,
    *,
    limit: int = 5,
    qdrant_transport: httpx.AsyncBaseTransport | None = None,
    embed_transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[str, list[str]]:
    """Search each `cfg.playbook_collections` on its own for `query` (used by `/plan`).

    Returns `(excerpts, notices)`: formatted hits ("" when none) and one line per collection
    saying what happened (excerpts found, nothing matched, or Qdrant not reachable).
    """
    cleaned = query.strip()
    if not cfg.playbook_collections or not cleaned:
        return "", []
    sections: list[str] = []
    notices: list[str] = []
    for col in cfg.playbook_collections:
        label = f"Playbooks ({col})"
        try:
            res = await search_qdrant(
                cleaned,
                cfg,
                collection=col,
                limit=limit,
                qdrant_transport=qdrant_transport,
                embed_transport=embed_transport,
            )
        except Exception as exc:
            notices.append(
                f"{label}: Qdrant isn't reachable at {cfg.qdrant_url} ({exc}); "
                "planning without them."
            )
            continue
        if res.hits:
            notices.append(f"{label}: {len(res.hits)} excerpt(s) ({res.mode})")
            sections.append(format_qdrant_results(res, max_chars=4000))
        elif any("not found in Qdrant" in n for n in res.notices):
            notices.append(
                f"{label}: collection not found in Qdrant at {cfg.qdrant_url}; "
                "planning without it."
            )
        else:
            detail = "; ".join(res.notices)
            notices.append(f"{label}: nothing matched" + (f" ({detail})" if detail else ""))
    return "\n\n".join(sections), notices


# ---------------------------------------------------------------------------
# Search first: Atlas looks in Qdrant and the brain before the chat model answers
# ---------------------------------------------------------------------------

# Words that say nothing about *what* to look up. Brain search scores every word, so a raw
# "what is the JLP payments platform?" would rank notes by "what", "is" and "the".
_GROUNDING_STOPWORDS = frozenset(
    """
    a an the and or but if then so than as of to in on at by for from with without about
    into onto over under after before between through is are was were be been being am do
    does did done doing have has had having can could should would will shall may might
    must i me my mine myself we us our ours you your yours he him his she her it its they
    them their this that these those there here what which who whom whose when where why
    how whats what's please pls thanks thank ok okay yes no not hi hello hey tell show
    explain give find get let make know need want like just also more some any all again
    qdrant obsidian brain wiki vault rag notes note search searching searched check look
    kb knowledge base didn don doesn isn wasn aren weren won wouldn couldn shouldn haven
    hasn ll ve re
    """.split()
)
_MAX_GROUNDING_TERMS = 12


def grounding_query(text: str) -> str:
    """The words of a chat message worth searching for (filler words dropped); "" when the
    message has none (e.g. "thanks", "ok")."""
    terms: list[str] = []
    for tok in _tokenize(text):
        if len(tok) < 2 or tok in _GROUNDING_STOPWORDS or tok in terms:
            continue
        terms.append(tok)
        if len(terms) >= _MAX_GROUNDING_TERMS:
            break
    return " ".join(terms)


async def auto_knowledge_block(
    prompt_text: str,
    cfg: KnowledgeConfig,
    *,
    qdrant_transport: httpx.AsyncBaseTransport | None = None,
    embed_transport: httpx.AsyncBaseTransport | None = None,
    report: list[SourceStatus] | None = None,
) -> tuple[str, list[str], bool]:
    """Search the user's knowledge for a chat message, per `cfg.auto_context`.

    - "always": Qdrant and the brain, for every message with something to search for.
    - "keywords": only the sources the message names (Qdrant, Obsidian/brain/wiki).
    - "off": nothing.

    Returns `(block, notices, searched)`: the `<RETRIEVED_KNOWLEDGE>` block ("" when nothing
    matched), notices ("Qdrant: 3 hit(s) (semantic)", failures), and whether a search ran.
    `report` gets what each source did (`describe_knowledge_search` turns it into a line).
    """
    mode = cfg.auto_context
    if mode == "always":
        sources = {"qdrant", "brain"}
    elif mode == "keywords":
        sources = detect_knowledge_sources(prompt_text)
    else:
        return "", [], False
    query = grounding_query(prompt_text)
    if not sources or not query:
        return "", [], False
    auto_cfg = replace(cfg, timeout_seconds=min(float(cfg.timeout_seconds), 3.0))
    block, notices = await build_knowledge_context_block(
        query,
        auto_cfg,
        sources=sources,
        qdrant_transport=qdrant_transport,
        embed_transport=embed_transport,
        enforce_backoff=True,
        report=report,
    )
    return block, notices, True
