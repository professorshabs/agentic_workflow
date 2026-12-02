"""M2 model-stage orchestrator for `atlas generate-skill` (outline, distill, reduce, synth)."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from atlas.engine.edit import atomic_write_text
from atlas.engine.truncate import defang_markup, wrap_untrusted_tool_result
from atlas.pipeline.util import complete_json_model, prompt
from atlas.router import ModelRouter, OutputTruncatedError, TokenBudgetExceededError
from atlas.telemetry import summarize_usage

from .chunk import chunk_units, estimate_tokens, measure_prompt_bytes
from .config import load_skill_gen_config
from .extract_pdf import extract_pdf, is_front_back_matter
from .schemas import (
    Chunk,
    ChunkRecord,
    GroupDigest,
    Outline,
    PageSpan,
    PipelineResult,
    PreviewReport,
    SectionNotes,
    SkillDraft,
    SkillGenSpend,
    SourceUnit,
)

_REDUCE_GROUP_TOKEN_TARGET = 25_000


def load_prior_spend(run_dir: Path | None) -> SkillGenSpend:
    """Read cumulative spend recorded in `run_dir/skill_gen/spend.json`, if present."""
    if run_dir is None:
        return SkillGenSpend()
    spend_path = run_dir / "skill_gen" / "spend.json"
    if not spend_path.is_file():
        return SkillGenSpend()
    try:
        return SkillGenSpend.model_validate_json(spend_path.read_text(encoding="utf-8"))
    except Exception:
        return SkillGenSpend()


def make_skill_gen_router(
    base_router: ModelRouter,
    *,
    max_cost_usd: float,
    prior_billed_usd: float = 0.0,
) -> ModelRouter:
    """Return a shallow-cloned `ModelRouter` capped to the remaining `skill_gen` spend budget."""
    remaining = max(0.0, round(max_cost_usd - prior_billed_usd, 6))
    cloned = copy.copy(base_router)
    cloned.cfg = copy.deepcopy(base_router.cfg)
    cloned.cfg.setdefault("limits", {})["max_cost_usd"] = remaining
    cloned.call_log = []
    cloned._semaphores = {}
    cloned._unavailable = {}
    cloned._active_api_keys = {}
    cloned._used_fallback_keys = set()
    cloned.__dict__.pop("_role_semaphores", None)
    return cloned


def _prompt_sha256(role: str, system_prompt: str) -> str:
    return hashlib.sha256(f"{role}\0{system_prompt}".encode()).hexdigest()[:16]


def _validate_refs_postprocess(
    allowed_ids: set[str],
) -> Callable[[dict[str, Any], str], dict[str, Any]]:
    """Reject any `refs` ID not present in `allowed_ids` so schema repair can self-correct."""

    def _check(data: dict[str, Any], _used_model: str) -> dict[str, Any]:
        unknown: set[str] = set()
        for cid in data.get("chunk_ids") or []:
            if isinstance(cid, str) and cid not in allowed_ids:
                unknown.add(cid)
        for field_name in ("concepts", "procedures", "decision_rules", "pitfalls", "examples"):
            for item in data.get(field_name) or []:
                if not isinstance(item, dict):
                    continue
                for ref in item.get("refs") or []:
                    if not isinstance(ref, str) or ref not in allowed_ids:
                        unknown.add(str(ref))
        if unknown:
            raise ValueError(
                f"Unknown chunk ref ID(s): {sorted(unknown)}. "
                f"Allowed chunk IDs: {sorted(allowed_ids)}"
            )
        return data

    return _check


def _merge_section_notes(left: SectionNotes, right: SectionNotes) -> SectionNotes:
    """Deterministically merge two halves of a split chunk's `SectionNotes`."""
    chunk_ids = list(dict.fromkeys([*left.chunk_ids, *right.chunk_ids]))
    summary = f"{left.summary.strip()} {right.summary.strip()}".strip()
    return SectionNotes(
        chunk_ids=chunk_ids,
        title=left.title or right.title,
        summary=summary,
        concepts=[*left.concepts, *right.concepts],
        procedures=[*left.procedures, *right.procedures],
        decision_rules=[*left.decision_rules, *right.decision_rules],
        pitfalls=[*left.pitfalls, *right.pitfalls],
        examples=[*left.examples, *right.examples],
        uncertain=[*left.uncertain, *right.uncertain],
    )


def _split_chunk_once(chunk: Chunk, *, chunk_max_bytes: int) -> tuple[Chunk, Chunk]:
    """Split one `Chunk` roughly in half on paragraph/line boundaries after OutputTruncatedError."""
    lines = chunk.text.splitlines()
    if len(lines) >= 2:
        mid = len(lines) // 2
        part_a = "\n".join(lines[:mid]).strip() or chunk.text[: len(chunk.text) // 2]
        part_b = "\n".join(lines[mid:]).strip() or chunk.text[len(chunk.text) // 2 :]
    else:
        mid_char = max(1, len(chunk.text) // 2)
        part_a = chunk.text[:mid_char].strip()
        part_b = chunk.text[mid_char:].strip()

    label = f"{chunk.source_path} {chunk.provenance}".strip()
    out: list[Chunk] = []
    for idx, part in enumerate((part_a, part_b), start=1):
        p_bytes = min(chunk_max_bytes, measure_prompt_bytes(part, source_label=label))
        out.append(
            Chunk(
                chunk_id=chunk.chunk_id,
                unit_id=chunk.unit_id,
                unit_index=chunk.unit_index,
                chunk_index=(chunk.chunk_index * 10) + idx,
                title=f"{chunk.title} (part {idx})",
                source_path=chunk.source_path,
                provenance=chunk.provenance,
                text=part,
                estimated_tokens=estimate_tokens(part),
                prompt_bytes=p_bytes,
            )
        )
    return out[0], out[1]


def _build_outline_input(
    pages: list[PageSpan],
    *,
    max_bytes: int,
    system_prompt: str,
) -> str:
    """Format TOC pages and first lines per page within `max_bytes` for `skill_outline`."""
    sys_bytes = len(system_prompt.encode("utf-8")) + 512
    lines: list[str] = [f"total_pages: {len(pages)}", ""]
    for page in pages:
        if page.is_empty:
            continue
        snippet_lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        is_toc = any("contents" in ln.lower() for ln in snippet_lines[:4])
        preview = "\n".join(snippet_lines[:18] if is_toc else snippet_lines[:4])[:600]
        entry = f"[page_index={page.page_index} label={page.page_label}]\n{preview}\n"
        candidate = "\n".join([*lines, entry])
        wrapped = wrap_untrusted_tool_result(defang_markup(candidate), source="pdf_outline_probe")
        if len(wrapped.encode("utf-8")) + sys_bytes > max_bytes:
            break
        lines.append(entry)
    return wrap_untrusted_tool_result(defang_markup("\n".join(lines)), source="pdf_outline_probe")


def _apply_outline_to_pages(
    outline: Outline,
    pages: list[PageSpan],
    *,
    source_path: str,
    author: str | None,
) -> list[SourceUnit]:
    """Convert an inferred `Outline` into `SourceUnit`s if it maps valid non-empty sections."""
    if not outline.sections or not pages:
        return []
    by_idx = {p.page_index: p for p in pages}
    max_idx = max(by_idx)
    units: list[SourceUnit] = []
    for sec in outline.sections:
        if is_front_back_matter(sec.title):
            continue
        start = max(0, sec.start_page)
        end = min(max_idx, sec.end_page)
        if end < start:
            continue
        span_pages = [
            by_idx[i]
            for i in range(start, end + 1)
            if i in by_idx and not by_idx[i].is_empty
        ]
        if not span_pages:
            continue
        unit_num = len(units) + 1
        labels = [p.page_label for p in span_pages]
        prov = (
            f"(p. {labels[0]})"
            if len(labels) == 1 or labels[0] == labels[-1]
            else f"(p. {labels[0]}–{labels[-1]})"
        )
        body = "\n\n".join(f"[p. {p.page_label}]\n{p.text}" for p in span_pages)
        uid = hashlib.sha256(f"{source_path}:{unit_num}:{sec.title}".encode()).hexdigest()[:12]
        units.append(
            SourceUnit(
                unit_id=uid,
                index=unit_num,
                title=sec.title,
                source_path=source_path,
                provenance=prov,
                text=body,
                page_labels=labels,
                author=author,
                estimated_tokens=estimate_tokens(body),
            )
        )
    return units


def _write_run_tokens(run_dir: Path, invocation_id: str, router: ModelRouter) -> None:
    """Write `tokens.json` for the whole run, across `--from-run` resumes.

    Each invocation keeps its own call log in `skill_gen/calls/<invocation>.json` (rewritten at
    every checkpoint); `tokens.json` sums all of them, so `atlas tokens <run>` shows the run's
    full usage, not only the last attempt.
    """
    calls_dir = run_dir / "skill_gen" / "calls"
    calls_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        calls_dir / f"{invocation_id}.json",
        json.dumps(router.call_log, indent=2, default=str),
    )
    all_calls: list[dict[str, Any]] = []
    for path in sorted(calls_dir.glob("*.json")):
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(loaded, list):
            all_calls.extend(c for c in loaded if isinstance(c, dict))
    atomic_write_text(
        run_dir / "tokens.json", summarize_usage(all_calls).model_dump_json(indent=2)
    )


def _update_spend_file(
    run_dir: Path,
    prior: SkillGenSpend,
    router: ModelRouter,
    invocation_id: str,
) -> SkillGenSpend:
    _write_run_tokens(run_dir, invocation_id, router)
    summary = router.usage_summary()
    current = SkillGenSpend(
        billed_cost_usd=round(prior.billed_cost_usd + float(summary.cost_usd or 0.0), 6),
        api_equivalent_cost_usd=round(
            prior.api_equivalent_cost_usd + float(summary.api_cost_usd or 0.0), 6
        ),
        call_count=prior.call_count + summary.total_calls,
    )
    atomic_write_text(
        run_dir / "skill_gen" / "spend.json",
        current.model_dump_json(indent=2),
    )
    return current


async def _distill_one_chunk(
    chunk: Chunk,
    *,
    router: ModelRouter,
    distill_system: str,
    chunk_max_bytes: int,
    allow_split_retry: bool = True,
) -> tuple[str, SectionNotes]:
    label = f"{chunk.source_path} {chunk.provenance}".strip()
    wrapped = wrap_untrusted_tool_result(defang_markup(chunk.text), source=label)
    user_prompt = (
        f"chunk_id: {chunk.chunk_id}\n"
        f"unit_title: {chunk.title}\n"
        f"provenance: {chunk.provenance}\n\n"
        f"{wrapped}"
    )
    model = router.models_for("skill_distill")[0]
    try:
        return await complete_json_model(
            router,
            model=model,
            role="skill_distill",
            system=distill_system,
            user=user_prompt,
            schema=SectionNotes,
            postprocess=_validate_refs_postprocess({chunk.chunk_id}),
        )
    except OutputTruncatedError:
        if not allow_split_retry or len(chunk.text) < 40:
            raise
        left, right = _split_chunk_once(chunk, chunk_max_bytes=chunk_max_bytes)
        model_a, notes_a = await _distill_one_chunk(
            left,
            router=router,
            distill_system=distill_system,
            chunk_max_bytes=chunk_max_bytes,
            allow_split_retry=False,
        )
        _model_b, notes_b = await _distill_one_chunk(
            right,
            router=router,
            distill_system=distill_system,
            chunk_max_bytes=chunk_max_bytes,
            allow_split_retry=False,
        )
        return model_a, _merge_section_notes(notes_a, notes_b)


def _group_notes_for_reduce(
    units: list[SourceUnit],
    chunks: list[Chunk],
    notes_by_chunk: dict[str, SectionNotes],
) -> list[tuple[str, str, list[str], list[str], list[SectionNotes]]]:
    """Group distilled notes by `unit_id`, batching large units to stay under token targets."""
    unit_map = {u.unit_id: u for u in units}
    chunks_by_unit: dict[str, list[Chunk]] = {}
    for ch in chunks:
        chunks_by_unit.setdefault(ch.unit_id, []).append(ch)

    groups: list[tuple[str, str, list[str], list[str], list[SectionNotes]]] = []
    batch_notes: list[SectionNotes] = []
    batch_unit_ids: list[str] = []
    batch_chunk_ids: list[str] = []
    batch_titles: list[str] = []
    batch_tokens = 0

    for unit in units:
        u_chunks = chunks_by_unit.get(unit.unit_id, [])
        u_notes = [notes_by_chunk[c.chunk_id] for c in u_chunks if c.chunk_id in notes_by_chunk]
        if not u_notes:
            continue
        u_tokens = estimate_tokens(json.dumps([n.model_dump(mode="json") for n in u_notes]))
        if batch_notes and batch_tokens + u_tokens > _REDUCE_GROUP_TOKEN_TARGET:
            gid_seed = "|".join(batch_unit_ids) + "||" + "|".join(batch_chunk_ids)
            gid = hashlib.sha256(gid_seed.encode("utf-8")).hexdigest()[:12]
            gtitle = (
                batch_titles[0]
                if len(batch_titles) == 1
                else f"{batch_titles[0]} .. {batch_titles[-1]}"
            )
            groups.append((gid, gtitle, batch_unit_ids, batch_chunk_ids, batch_notes))
            batch_notes, batch_unit_ids, batch_chunk_ids, batch_titles, batch_tokens = (
                [],
                [],
                [],
                [],
                0,
            )

        batch_unit_ids.append(unit.unit_id)
        batch_chunk_ids.extend(c.chunk_id for c in u_chunks)
        batch_titles.append(unit_map[unit.unit_id].title)
        batch_notes.extend(u_notes)
        batch_tokens += u_tokens

    if batch_notes:
        gid_seed = "|".join(batch_unit_ids) + "||" + "|".join(batch_chunk_ids)
        gid = hashlib.sha256(gid_seed.encode("utf-8")).hexdigest()[:12]
        gtitle = (
            batch_titles[0]
            if len(batch_titles) == 1
            else f"{batch_titles[0]} .. {batch_titles[-1]}"
        )
        groups.append((gid, gtitle, batch_unit_ids, batch_chunk_ids, batch_notes))
    return groups


async def run_skill_gen_pipeline(
    preview: PreviewReport,
    *,
    router: ModelRouter,
    runs_root: Path = Path("runs"),
    from_run: Path | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run M2 model stages (`skill_outline`, `skill_distill`, reduce, `skill_synth`) with resume."""
    sg_cfg, _ = load_skill_gen_config(router.cfg)
    prior_spend = load_prior_spend(from_run)
    # Sortable and unique per invocation; names this invocation's call log (`calls/`).
    invocation_id = f"{time.time_ns():020d}"
    run_router = make_skill_gen_router(
        router,
        max_cost_usd=sg_cfg.max_cost_usd,
        prior_billed_usd=prior_spend.billed_cost_usd,
    )
    if (run_router.max_cost_usd or 0.0) <= 0.0:
        raise TokenBudgetExceededError(
            f"Prior spend (${prior_spend.billed_cost_usd:.4f}) already exhausted "
            f"skill_gen.max_cost_usd (${sg_cfg.max_cost_usd:.2f})."
        )

    if from_run is not None:
        run_dir = from_run
    else:
        # UTC timestamp first, like build runs (`atlas tokens` / `atlas ui` pick the newest
        # run by folder name).
        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        slug = preview.suggested_slug or "skill"
        run_dir = runs_root / f"{ts}-skill-{slug}"

    sg_dir = run_dir / "skill_gen"
    chunks_dir = sg_dir / "chunks"
    reduce_dir = sg_dir / "reduce"
    extract_dir = sg_dir / "extract"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    reduce_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(extract_dir / "preview.json", preview.model_dump_json(indent=2))

    def _emit(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    active_preview = preview
    outline_obj: Outline | None = None

    try:
        # 1. Optional outline fallback when PDF bookmarks were absent or rejected.
        if preview.needs_outline_fallback and preview.source_kind == "pdf" and preview.docs:
            pdf_doc = preview.docs[0]
            _, selected_pages, _, _, _ = extract_pdf(
                Path(pdf_doc.path),
                display_path=pdf_doc.display_path,
                min_pdf_coverage=sg_cfg.min_pdf_coverage,
            )
            outline_path = sg_dir / "outline.json"
            if outline_path.is_file():
                outline_obj = Outline.model_validate_json(outline_path.read_text(encoding="utf-8"))
                _emit(f"Reused outline ({len(outline_obj.sections)} sections) from {outline_path}")
            else:
                outline_sys = prompt("skill_outline")
                outline_user = _build_outline_input(
                    selected_pages,
                    max_bytes=sg_cfg.chunk_max_bytes,
                    system_prompt=outline_sys,
                )
                _emit("Running skill_outline fallback...")
                outline_model = run_router.models_for("skill_outline")[0]
                _, outline_obj = await complete_json_model(
                    run_router,
                    model=outline_model,
                    role="skill_outline",
                    system=outline_sys,
                    user=outline_user,
                    schema=Outline,
                )
                atomic_write_text(outline_path, outline_obj.model_dump_json(indent=2))
                _update_spend_file(run_dir, prior_spend, run_router, invocation_id)

            mapped_units = _apply_outline_to_pages(
                outline_obj,
                selected_pages,
                source_path=pdf_doc.display_path,
                author=pdf_doc.author,
            )
            if mapped_units:
                new_chunks = chunk_units(
                    mapped_units,
                    chunk_tokens=sg_cfg.chunk_tokens,
                    chunk_max_bytes=sg_cfg.chunk_max_bytes,
                )
                active_preview = preview.model_copy(
                    update={
                        "units": mapped_units,
                        "chunks": new_chunks,
                        "total_source_tokens": sum(c.estimated_tokens for c in new_chunks),
                        "needs_outline_fallback": False,
                    }
                )
                atomic_write_text(
                    extract_dir / "preview.json", active_preview.model_dump_json(indent=2)
                )

        # 2. Parallel chunk distillation with atomic checkpointing & --from-run reuse.
        distill_sys = prompt("skill_distill")
        distill_hash = _prompt_sha256("skill_distill", distill_sys)
        notes_by_chunk: dict[str, SectionNotes] = {}
        pending_chunks: list[Chunk] = []
        resumed_count = 0

        for ch in active_preview.chunks:
            cached_file = chunks_dir / f"{ch.chunk_id}.json"
            if cached_file.is_file():
                try:
                    rec = ChunkRecord.model_validate_json(cached_file.read_text(encoding="utf-8"))
                    if (
                        rec.chunk_id == ch.chunk_id
                        and rec.prompt_sha256 == distill_hash
                        and rec.role == "skill_distill"
                    ):
                        notes_by_chunk[ch.chunk_id] = rec.notes
                        resumed_count += 1
                        continue
                except Exception:
                    pass
            pending_chunks.append(ch)

        if resumed_count:
            _emit(f"Resumed {resumed_count} distilled chunk(s) from {chunks_dir}")

        new_count = 0
        spend_lock = asyncio.Lock()

        async def _run_and_save(ch: Chunk) -> None:
            nonlocal new_count
            used_model, notes = await _distill_one_chunk(
                ch,
                router=run_router,
                distill_system=distill_sys,
                chunk_max_bytes=sg_cfg.chunk_max_bytes,
            )
            record = ChunkRecord(
                chunk_id=ch.chunk_id,
                unit_id=ch.unit_id,
                prompt_sha256=distill_hash,
                role="skill_distill",
                used_model=used_model,
                notes=notes,
            )
            atomic_write_text(chunks_dir / f"{ch.chunk_id}.json", record.model_dump_json(indent=2))
            async with spend_lock:
                notes_by_chunk[ch.chunk_id] = notes
                new_count += 1
                _update_spend_file(run_dir, prior_spend, run_router, invocation_id)
                _emit(f"Distilled chunk {new_count}/{len(pending_chunks)} ({ch.chunk_id})")

        if pending_chunks:
            await asyncio.gather(*(_run_and_save(ch) for ch in pending_chunks))

        ordered_notes = [
            notes_by_chunk[ch.chunk_id]
            for ch in active_preview.chunks
            if ch.chunk_id in notes_by_chunk
        ]

        # 3. Conditional reduce when serialized notes exceed `synth_input_tokens`.
        notes_payload = json.dumps([n.model_dump(mode="json") for n in ordered_notes], indent=2)
        group_digests: list[GroupDigest] = []
        if estimate_tokens(notes_payload) > sg_cfg.synth_input_tokens:
            reduce_sys = prompt("skill_reduce")
            reduce_hash = _prompt_sha256("skill_reduce", reduce_sys)
            groups = _group_notes_for_reduce(
                active_preview.units, active_preview.chunks, notes_by_chunk
            )
            _emit(f"Notes exceed synth_input_tokens; reducing {len(groups)} group(s)...")
            reduce_model = run_router.models_for("skill_distill")[0]

            async def _reduce_group(
                gid: str,
                gtitle: str,
                u_ids: list[str],
                c_ids: list[str],
                g_notes: list[SectionNotes],
            ) -> GroupDigest:
                g_path = reduce_dir / f"{gid}.json"
                notes_serialized = json.dumps(
                    [n.model_dump(mode="json") for n in g_notes],
                    sort_keys=True,
                )
                notes_hash = hashlib.sha256(notes_serialized.encode("utf-8")).hexdigest()
                if g_path.is_file():
                    try:
                        cached = GroupDigest.model_validate_json(
                            g_path.read_text(encoding="utf-8")
                        )
                        if (
                            cached.group_id == gid
                            and cached.unit_ids == u_ids
                            and cached.chunk_ids == c_ids
                            and cached.prompt_sha256 == reduce_hash
                            and cached.notes_sha256 == notes_hash
                        ):
                            return cached
                    except Exception:
                        pass
                user_msg = (
                    f"group_title: {gtitle}\n"
                    f"allowed_chunk_ids: {json.dumps(c_ids)}\n\n"
                    f"{json.dumps([n.model_dump(mode='json') for n in g_notes], indent=2)}"
                )
                _, reduced = await complete_json_model(
                    run_router,
                    model=reduce_model,
                    role="skill_distill",
                    system=reduce_sys,
                    user=user_msg,
                    schema=SectionNotes,
                    postprocess=_validate_refs_postprocess(set(c_ids)),
                )
                digest = GroupDigest(
                    group_id=gid,
                    title=gtitle,
                    unit_ids=u_ids,
                    chunk_ids=c_ids,
                    prompt_sha256=reduce_hash,
                    notes_sha256=notes_hash,
                    notes=reduced,
                )
                atomic_write_text(g_path, digest.model_dump_json(indent=2))
                return digest

            group_digests = list(
                await asyncio.gather(*(_reduce_group(*grp) for grp in groups))
            )
            _update_spend_file(run_dir, prior_spend, run_router, invocation_id)

        # 4. Final synthesis (`skill_synth` -> `SkillDraft`).
        synth_sys = prompt("skill_synth")
        synth_model = run_router.models_for("skill_synth")[0]
        units_index = [
            {
                "unit_id": u.unit_id,
                "index": u.index,
                "title": u.title,
                "provenance": u.provenance,
            }
            for u in active_preview.units
        ]
        synth_body: Any = (
            [g.model_dump(mode="json") for g in group_digests]
            if group_digests
            else [n.model_dump(mode="json") for n in ordered_notes]
        )
        synth_user = (
            f"slug: {active_preview.suggested_slug}\n"
            f"source_kind: {active_preview.source_kind}\n"
            f"units: {json.dumps(units_index, indent=2)}\n\n"
            f"distilled_notes: {json.dumps(synth_body, indent=2)}"
        )
        _emit("Synthesizing SkillDraft via skill_synth...")
        synth_used_model, draft = await complete_json_model(
            run_router,
            model=synth_model,
            role="skill_synth",
            system=synth_sys,
            user=synth_user,
            schema=SkillDraft,
        )
        atomic_write_text(sg_dir / "synth.json", draft.model_dump_json(indent=2))
        final_spend = _update_spend_file(run_dir, prior_spend, run_router, invocation_id)

        used_models = list(
            dict.fromkeys(
                [
                    *(
                        str(entry.get("used_model") or entry.get("requested_model") or "")
                        for entry in run_router.call_log
                        if entry.get("used_model") or entry.get("requested_model")
                    ),
                    synth_used_model,
                ]
            )
        )
        usage_dict = run_router.usage_summary().model_dump(mode="json")

        return PipelineResult(
            run_dir=str(run_dir),
            preview=active_preview,
            outline=outline_obj,
            section_notes=ordered_notes,
            group_digests=group_digests,
            draft=draft,
            spend=final_spend,
            resumed_chunks=resumed_count,
            new_chunks=new_count,
            models_used=used_models,
            usage_summary=usage_dict,
        )
    except TokenBudgetExceededError as exc:
        _update_spend_file(run_dir, prior_spend, run_router, invocation_id)
        raise TokenBudgetExceededError(
            f"{exc}\nResume with: atlas generate-skill {preview.source_query!r} "
            f"--from-run {run_dir}"
        ) from exc
    except BaseException as exc:
        _update_spend_file(run_dir, prior_spend, run_router, invocation_id)
        if isinstance(exc, Exception):
            raise RuntimeError(
                f"{exc}\nResume with: atlas generate-skill {preview.source_query!r} "
                f"--from-run {run_dir}"
            ) from exc
        raise
