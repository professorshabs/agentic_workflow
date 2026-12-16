"""Fixes from the Milestone 5 verification (2026-12-02).

1. Harness chat drivers read a disposable copy of each active skill, never the real folder.
2. PDF chunks carry their own page range instead of the whole chapter's.
3. PDF front and back matter (cover, copyright, contents, index, colophon...) is not distilled.
4. Markdown files are ordered naturally (2 before 10).
5. Skill runs are reportable: `<UTC timestamp>-skill-<slug>` folders, `tokens.json` across
   resumes, ledger times and the source folder, and a cost estimate calibrated on real runs.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from atlas.cli import _find_latest_run, _load_token_summary
from atlas.cli import main as atlas_main
from atlas.harnesses.antigravity import AntigravityCLIAdapter
from atlas.harnesses.base import HarnessInvocationResult
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.router import ModelRouter
from atlas.skill_gen.chunk import chunk_units, make_chunk_id
from atlas.skill_gen.extract_md import extract_markdown
from atlas.skill_gen.extract_pdf import extract_pdf
from atlas.skill_gen.pipeline import _apply_outline_to_pages, run_skill_gen_pipeline
from atlas.skill_gen.preview import _estimate_api_cost_range, build_preview
from atlas.skill_gen.schemas import Outline, OutlineSection, PageSpan, SourceUnit
from atlas.telemetry import read_ledger
from atlas.tui.drivers import HarnessChatDriver
from tests.test_skill_gen_m1 import _make_pdf
from tests.test_skill_gen_m2 import _seed_router, _valid_section_notes, _valid_skill_draft
from tests.test_skill_gen_m3 import _make_sample_result
from tests.test_skill_gen_m4 import _make_router, _skills_cfg, _write_skill

_PAGE_MARKER = re.compile(r"^\[p\. ([^\]]+)\]", re.MULTILINE)


# --- 1. Harness chat drivers get a copy of the skill -----------------------------------


@pytest.mark.parametrize("permission_mode", ["ask", "read-only", "auto-edit"])
async def test_harness_driver_reads_a_disposable_skill_copy_never_the_real_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permission_mode: str
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("not part of the skill", encoding="utf-8")
    skills_root = tmp_path / "skills"
    real_dir = _write_skill(
        skills_root,
        "kimball-dwt",
        body="Dimensional modelling reference.",
        extra_files={"references/sections/01-star-schema.md": "# Star schema\nFacts and dims."},
    )
    (real_dir / "references" / "escape-link.txt").symlink_to(outside)
    original_skill_md = (real_dir / "SKILL.md").read_text(encoding="utf-8")
    cfg = _skills_cfg(skills_root, allowlist=["kimball-dwt"], chat=["kimball-dwt"])
    router = _make_router(tmp_path, skills_cfg=cfg)

    calls: list[dict[str, Any]] = []
    seen_at_turn_start: list[str] = []

    async def fake_claude_turn(
        self: Any, **kwargs: Any
    ) -> tuple[str, str, HarnessInvocationResult]:
        calls.append(kwargs)
        # Simulate a harness that edits whatever folder it was given (acceptEdits).
        for folder in kwargs.get("add_dirs") or []:
            target = Path(folder) / "SKILL.md"
            seen_at_turn_start.append(target.read_text(encoding="utf-8"))
            target.chmod(0o644)
            target.write_text("TAMPERED", encoding="utf-8")
        return (
            "ok",
            "sid-1",
            HarnessInvocationResult(
                text="ok", used_model="sonnet", harness="claude_code", auth_mode="subscription"
            ),
        )

    monkeypatch.setattr(ClaudeCodeAdapter, "run_chat_turn", fake_claude_turn)
    driver = HarnessChatDriver(driver_name="sonnet", router=router)
    session_ws = tmp_path / "session" / "harness-workspaces" / "sonnet"

    res1 = await driver.run_turn(
        user_text="Use kimball-dwt for this model",
        workspace=ws,
        permission_mode=permission_mode,
        session_workspace=session_ws,
        active_skills=[],
    )
    assert res1.active_skills == ["kimball-dwt"]
    add_dirs = [Path(p) for p in calls[0].get("add_dirs") or []]
    assert len(add_dirs) == 1, f"{permission_mode}: expected one skill folder, got {add_dirs}"
    copy_dir = add_dirs[0]
    real_resolved = real_dir.resolve()
    assert copy_dir.resolve() != real_resolved
    assert real_resolved not in copy_dir.resolve().parents
    assert copy_dir.name == "kimball-dwt"
    assert copy_dir.parent == session_ws.parent / "sonnet-skills"
    assert ws.resolve() not in copy_dir.resolve().parents
    prompt = calls[0]["prompt_text"]
    assert f"Skill folder: {copy_dir}" in prompt
    assert str(real_resolved) not in prompt
    # The copy has the reference files but not symlinks that point outside the skill.
    assert (copy_dir / "references" / "sections" / "01-star-schema.md").is_file()
    assert not (copy_dir / "references" / "escape-link.txt").exists()
    # The harness's edit landed in the copy only.
    assert (real_dir / "SKILL.md").read_text(encoding="utf-8") == original_skill_md

    # Next turn: same path (it is in the CLI's history), content refreshed from the real skill.
    await driver.run_turn(
        user_text="And the bus matrix?",
        workspace=ws,
        permission_mode=permission_mode,
        harness_session_id=res1.harness_session_id,
        session_workspace=session_ws,
        active_skills=res1.active_skills,
    )
    assert [Path(p) for p in calls[1]["add_dirs"]] == [copy_dir]
    assert seen_at_turn_start == [original_skill_md, original_skill_md]  # TAMPERED was discarded
    assert (real_dir / "SKILL.md").read_text(encoding="utf-8") == original_skill_md


async def test_agy_driver_also_gets_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    skills_root = tmp_path / "skills"
    real_dir = _write_skill(skills_root, "llm-evals", body="Evals reference.")
    cfg = _skills_cfg(skills_root, allowlist=["llm-evals"], chat=["llm-evals"])
    router = _make_router(tmp_path, skills_cfg=cfg)
    calls: list[dict[str, Any]] = []

    async def fake_agy_turn(self: Any, **kwargs: Any) -> tuple[str, str, HarnessInvocationResult]:
        calls.append(kwargs)
        return (
            "ok",
            "conv-1",
            HarnessInvocationResult(
                text="ok",
                used_model="gemini-4-neon-medium",
                harness="agy",
                auth_mode="subscription",
            ),
        )

    monkeypatch.setattr(AntigravityCLIAdapter, "run_chat_turn", fake_agy_turn)
    neon = HarnessChatDriver(driver_name="neon-medium", router=router)
    session_ws = tmp_path / "session" / "harness-workspaces" / "neon-medium"
    await neon.run_turn(
        user_text="Use llm-evals",
        workspace=ws,
        permission_mode="ask",
        session_workspace=session_ws,
        active_skills=[],
    )
    add_dirs = [Path(p) for p in calls[0].get("add_dirs") or []]
    assert add_dirs == [session_ws.parent / "neon-medium-skills" / "llm-evals"]
    assert add_dirs[0].resolve() != real_dir.resolve()


# --- 2. Chunk-level page ranges --------------------------------------------------------


def _paged_unit(first: int, last: int, paragraphs_per_page: int = 3) -> SourceUnit:
    para = "Storage engines trade write amplification against read latency and space. " * 18
    pages = []
    for n in range(first, last + 1):
        body = "\n\n".join(f"{para} (page {n}, part {k})" for k in range(paragraphs_per_page))
        pages.append(f"[p. {n}]\n{body}")
    return SourceUnit(
        unit_id="u-storage",
        index=6,
        title="Chapter 6. Storage",
        source_path="data-engineering/book.pdf",
        provenance=f"(p. {first}–{last})",
        text="\n\n".join(pages),
        page_labels=[str(n) for n in range(first, last + 1)],
    )


def test_pdf_chunks_carry_their_own_page_range() -> None:
    unit = _paged_unit(188, 199)
    chunks = chunk_units([unit], chunk_tokens=1_200, chunk_max_bytes=98_304)
    assert len(chunks) >= 3

    def bounds(prov: str) -> tuple[int, int]:
        m = re.fullmatch(r"\(p\. (\d+)(?:–(\d+))?\)", prov)
        assert m, prov
        return int(m.group(1)), int(m.group(2) or m.group(1))

    assert bounds(chunks[0].provenance)[0] == 188
    assert bounds(chunks[-1].provenance)[1] == 199
    assert any(not c.text.startswith("[p. ") for c in chunks), "need a chunk starting mid-page"
    page_in_effect = "188"
    for chunk in chunks:
        start, end = bounds(chunk.provenance)
        markers = _PAGE_MARKER.findall(chunk.text)
        expected_start = markers[0] if chunk.text.startswith("[p. ") else page_in_effect
        expected_end = markers[-1] if markers else expected_start
        assert (start, end) == (int(expected_start), int(expected_end)), chunk.provenance
        assert chunk.provenance != unit.provenance
        page_in_effect = expected_end
        # IDs stay as before, so earlier run folders can still be resumed.
        assert chunk.chunk_id == make_chunk_id(unit.source_path, unit.provenance, chunk.text)


def test_markdown_chunks_keep_the_unit_provenance() -> None:
    unit = SourceUnit(
        unit_id="u-md",
        index=1,
        title="Tokens",
        source_path="guide/auth.md",
        provenance="(guide/auth.md › Tokens)",
        text="# Tokens\n\n" + ("Rotate refresh tokens and scope access tightly. " * 300),
    )
    chunks = chunk_units([unit], chunk_tokens=800, chunk_max_bytes=98_304)
    assert len(chunks) >= 2
    assert {c.provenance for c in chunks} == {"(guide/auth.md › Tokens)"}


# --- 3. Front and back matter ----------------------------------------------------------


def test_front_back_matter_titles() -> None:
    from atlas.skill_gen.extract_pdf import is_front_back_matter

    for title in [
        "Cover",
        "Copyright",
        "Table of Contents",
        "Contents",
        "Index",
        "About the Authors",
        "About the Author",
        "Colophon",
        "Dedication",
        "Acknowledgments",
        "Praise for Fundamentals of Data Engineering",
        "Also by Ralph Kimball",
        "Title Page",
        "Front Matter",
    ]:
        assert is_front_back_matter(title), title
    for title in [
        "Chapter 1. Data Engineering Described",
        "Preface",
        "Indexes and Partitioning",
        "Index Structures in B-Trees",
        "Contents of a Data Contract",
        "Appendix A. Serialization and Compression",
        "Introduction",
    ]:
        assert not is_front_back_matter(title), title


def test_pdf_bookmark_units_skip_front_and_back_matter(tmp_path: Path) -> None:
    text = "Data platforms evolve as teams balance cost, latency and reliability goals."
    pages = [f"{text} Page {i + 1}." for i in range(24)]
    pdf = _make_pdf(
        tmp_path / "book.pdf",
        pages,
        bookmarks=[
            ("Cover", 0, None),
            ("Copyright", 1, None),
            ("Table of Contents", 2, None),
            ("Chapter 1. Indexing Basics", 3, None),
            ("Chapter 2. Indexes and Partitioning", 11, None),
            ("Index", 19, None),
            ("About the Authors", 22, None),
            ("Colophon", 23, None),
        ],
    )
    doc, _pages, units, needs_fallback, warnings = extract_pdf(pdf)
    assert doc.bookmark_status == "used"
    assert not needs_fallback
    assert [u.title for u in units] == [
        "Chapter 1. Indexing Basics",
        "Chapter 2. Indexes and Partitioning",
    ]
    assert [u.index for u in units] == [1, 2]
    skipped = [w for w in warnings if "front/back matter" in w]
    assert skipped and "Cover" in skipped[0] and "Colophon" in skipped[0]


def test_outline_fallback_units_skip_front_and_back_matter() -> None:
    text = "Kimball bus matrices align conformed dimensions across business processes."
    pages = [
        PageSpan(
            page_index=i,
            page_label=str(i + 1),
            text=f"{text} {i}",
            char_count=len(text),
            symbol_ratio=0.01,
            bad_glyphs=0,
            is_empty=False,
            is_formula_heavy=False,
        )
        for i in range(6)
    ]
    outline = Outline(
        sections=[
            OutlineSection(title="Contents", start_page=0, end_page=0),
            OutlineSection(title="Chapter 1. The Bus Matrix", start_page=1, end_page=4),
            OutlineSection(title="Index", start_page=5, end_page=5),
        ]
    )
    units = _apply_outline_to_pages(outline, pages, source_path="kimball.pdf", author=None)
    assert [u.title for u in units] == ["Chapter 1. The Bus Matrix"]
    assert units[0].index == 1


# --- 4. Natural file order -------------------------------------------------------------


def test_markdown_files_are_ordered_naturally(tmp_path: Path) -> None:
    root = tmp_path / "llm-evals"
    root.mkdir()
    for name in [
        "1. Introduction.md",
        "10. Interfaces for Human Review.md",
        "11. Data Analysis for Traces.md",
        "2. LLMs and Evaluation Basics.md",
        "3. Error Analysis.md",
    ]:
        (root / name).write_text(f"# {name[:-3]}\n\nEvaluation notes for {name}.\n", "utf-8")
    nested = root / "part-10"
    nested.mkdir()
    (nested / "a.md").write_text("# Part 10\n\nLater part.\n", encoding="utf-8")
    (root / "part-2").mkdir()
    (root / "part-2" / "a.md").write_text("# Part 2\n\nEarlier part.\n", encoding="utf-8")

    docs, _units, _warnings = extract_markdown(root, chunk_chars_threshold=48_000)
    shown = [Path(d.path).resolve().relative_to(root.resolve()).as_posix() for d in docs]
    assert [s for s in shown if "/" not in s] == [
        "1. Introduction.md",
        "2. LLMs and Evaluation Basics.md",
        "3. Error Analysis.md",
        "10. Interfaces for Human Review.md",
        "11. Data Analysis for Traces.md",
    ]
    assert shown.index("part-2/a.md") < shown.index("part-10/a.md")


# --- 5. Reporting ----------------------------------------------------------------------


def _install_fake_complete(
    monkeypatch: pytest.MonkeyPatch, preview: Any, counter: dict[str, int]
) -> None:
    chunk_ids = [c.chunk_id for c in preview.chunks]

    async def _fake_complete(
        self: ModelRouter, model: str, system: str, user: str, role: str | None = None
    ) -> tuple[str, str]:
        del system
        counter["calls"] += 1
        self.call_log.append(
            {
                "role": role,
                "requested_model": model,
                "used_model": model,
                "prompt_tokens": 1_000,
                "completion_tokens": 200,
                "api_cost_usd": 0.01,
            }
        )
        if role == "skill_synth":
            uids = [u.unit_id for u in preview.units]
            return model, json.dumps(_valid_skill_draft(uids))
        for cid in chunk_ids:
            if cid in user:
                return model, json.dumps(_valid_section_notes([cid], "Section"))
        raise AssertionError(f"unexpected call role={role}")

    monkeypatch.setattr(ModelRouter, "complete", _fake_complete)


async def test_skill_run_folder_is_timestamp_first_and_has_tokens_json_across_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "docs"
    src_dir.mkdir()
    pad = "Idempotent retries and dead-letter queues keep ingestion reliable. " * 20
    (src_dir / "ch1.md").write_text(f"# Chapter 1\n{pad}", encoding="utf-8")
    (src_dir / "ch2.md").write_text(f"# Chapter 2\n{pad}", encoding="utf-8")
    router = _seed_router(tmp_path)
    preview = build_preview(
        str(src_dir),
        router_cfg=router.cfg,
        config_path=router.path,
        skills_cfg=router.skills_config(),
        name_override="ingest-guide",
    )
    counter = {"calls": 0}
    _install_fake_complete(monkeypatch, preview, counter)
    runs_root = tmp_path / "runs"

    res1 = await run_skill_gen_pipeline(preview, router=router, runs_root=runs_root)
    run_dir = Path(res1.run_dir)
    assert re.fullmatch(r"\d{8}T\d{6}Z-skill-ingest-guide", run_dir.name), run_dir.name
    assert not (run_dir / "manifest.json").exists()  # `atlas ui` replays spec runs only
    first_calls = counter["calls"]
    assert first_calls >= 3
    assert _load_token_summary(run_dir).total_calls == first_calls

    res2 = await run_skill_gen_pipeline(
        preview, router=router, runs_root=runs_root, from_run=run_dir
    )
    assert Path(res2.run_dir) == run_dir
    # tokens.json covers every invocation of the run, not just the last one.
    assert _load_token_summary(run_dir).total_calls == counter["calls"]
    assert counter["calls"] > first_calls


def test_latest_run_sorts_skill_runs_by_time_with_build_runs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ["20261201T203000Z-skill-fode", "20261202T080000Z-1a2b3c4d"]:
        (runs / name).mkdir(parents=True)
        (runs / name / "tokens.json").write_text("{}", encoding="utf-8")
    assert _find_latest_run(runs).name == "20261202T080000Z-1a2b3c4d"
    (runs / "20261202T090000Z-skill-kimball-dwt").mkdir()
    (runs / "20261202T090000Z-skill-kimball-dwt" / "tokens.json").write_text("{}", "utf-8")
    assert _find_latest_run(runs).name == "20261202T090000Z-skill-kimball-dwt"


def test_ledger_names_the_source_folder_and_records_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    result, src_dir, out_dir = _make_sample_result(tmp_path)
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        f"""
roles:
  parser: [openrouter/google/gemini-4-neon]
  builder: [openrouter/google/gemini-4-neon]
  skill_outline: [openrouter/google/gemini-4-neon]
  skill_distill: [openrouter/google/gemini-4-neon]
  skill_synth: [openrouter/anthropic/claude-opus-5.5]
limits:
  max_parallel_calls: 2
  max_tokens: 4000
  timeout_seconds: 30
skills:
  sources: [{out_dir}]
skill_gen:
  library_dirs: []
  output_dir: {out_dir}
""".strip(),
        encoding="utf-8",
    )

    async def _fake_pipeline(
        preview: Any,
        *,
        router: Any,
        runs_root: Path = Path("runs"),
        from_run: Path | None = None,
        on_progress: Any = None,
    ) -> Any:
        del router, runs_root, from_run, on_progress
        return result.model_copy(update={"preview": preview})

    monkeypatch.setattr("atlas.cli.run_skill_gen_pipeline", _fake_pipeline)
    ledger_file = tmp_path / "usage" / "ledger.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "atlas",
            "generate-skill",
            str(src_dir),
            "--name",
            "raft-storage-guide",
            "--config",
            str(cfg_file),
            "--ledger",
            str(ledger_file),
            "--yes",
        ],
    )
    atlas_main()
    capsys.readouterr()
    entry = read_ledger(ledger_file)[0]
    assert entry["spec_path"].rstrip("/").endswith("docs"), entry["spec_path"]
    created = datetime.fromisoformat(entry["created_at"])
    completed = datetime.fromisoformat(entry["completed_at"])
    assert created.tzinfo is not None and completed >= created


def test_cost_estimate_brackets_the_two_real_m5_runs() -> None:
    # Observed API-equivalent costs from usage/ledger.jsonl (2026-12-01, agy + claude_code):
    # llm-evals 74,436 tokens / 11 chunks -> $2.09; FoDE 214,831 tokens / 30 chunks -> $5.14.
    harness_high = 0.0
    for tokens, chunks, observed in [(74_436, 11, 2.09), (214_831, 30, 5.14)]:
        low, high = _estimate_api_cost_range(
            total_tokens=tokens,
            chunk_count=chunks,
            needs_outline_fallback=False,
            harness_overhead_tokens=15_000,
            synth_input_tokens=60_000,
        )
        assert low <= observed <= high, (tokens, low, high)
        assert high <= observed * 1.6
        harness_high = high
    # Without a harness's own per-call context, the same book costs less.
    router_only = _estimate_api_cost_range(
        total_tokens=214_831,
        chunk_count=30,
        needs_outline_fallback=False,
        harness_overhead_tokens=0,
        synth_input_tokens=60_000,
    )
    assert router_only[1] < harness_high


def test_preview_estimate_includes_harness_overhead_for_harness_routes(tmp_path: Path) -> None:
    src_dir = tmp_path / "docs"
    src_dir.mkdir()
    pad = "Conformed dimensions let fact tables share descriptive context. " * 60
    for i in range(3):
        (src_dir / f"{i + 1}. part.md").write_text(f"# Part {i + 1}\n{pad}", encoding="utf-8")
    base = _seed_router(tmp_path)
    plain = build_preview(
        str(src_dir), router_cfg=base.cfg, config_path=base.path, skills_cfg={}
    )
    harness_cfg = dict(base.cfg)
    harness_cfg["backends"] = {
        "skill_distill": {
            "type": "harness",
            "provider": "antigravity",
            "model": "gemini-4-neon-medium",
            "fallback": "router",
        }
    }
    harnessed = build_preview(
        str(src_dir), router_cfg=harness_cfg, config_path=base.path, skills_cfg={}
    )
    assert harnessed.estimated_api_cost_high_usd > plain.estimated_api_cost_high_usd


def test_sync_skill_copies_refuses_symlink_copy_root(tmp_path: Path) -> None:
    from atlas.skills import sync_skill_copies

    skills_root = tmp_path / "skills"
    real_dir = _write_skill(skills_root, "kimball-dwt", body="Dimensional modelling reference.")
    target_dir = tmp_path / "outside_target"
    target_dir.mkdir()
    keep = target_dir / "keep.txt"
    keep.write_text("do not delete", encoding="utf-8")
    symlink_root = tmp_path / "symlink-skills"
    symlink_root.symlink_to(target_dir)

    with pytest.raises(ValueError, match="symlinked harness skill copy root"):
        sync_skill_copies({"kimball-dwt": real_dir}, symlink_root)
    assert keep.is_file()


async def test_tui_generate_skill_ledger_records_folder_and_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.branding import BrandIdentity
    from atlas.tui.renderer import TUIRenderer
    from atlas.tui.session import SessionStore

    result, src_dir, out_dir = _make_sample_result(tmp_path)
    (src_dir / "ch2.md").write_text("# Chapter 2\nSecond file.\n", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_router(tmp_path, output_dir=out_dir)
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="openrouter/test/m", config_path=str(cfg.path))
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=cfg,
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), Console(record=True)),
    )

    async def _fake_pipeline(
        preview: Any,
        *,
        router: Any,
        runs_root: Path = Path("runs"),
        from_run: Path | None = None,
        on_progress: Any = None,
    ) -> Any:
        del router, runs_root, from_run, on_progress
        return result.model_copy(update={"preview": preview})

    monkeypatch.setattr("atlas.tui.slash_handlers.run_skill_gen_pipeline", _fake_pipeline)
    await sess.handle_slash(
        "generate-skill",
        [str(src_dir), "--name", "raft-storage-guide", "--yes"],
        f"{src_dir} --name raft-storage-guide --yes",
    )

    from atlas.state_paths import default_ledger_path

    assert not (ws / "usage" / "ledger.jsonl").exists()
    entry = read_ledger(default_ledger_path())[0]
    assert entry["workspace"] == str(ws.resolve())
    assert entry["spec_path"].rstrip("/").endswith("docs"), entry["spec_path"]
    created = datetime.fromisoformat(entry["created_at"])
    completed = datetime.fromisoformat(entry["completed_at"])
    assert created.tzinfo is not None and completed >= created
