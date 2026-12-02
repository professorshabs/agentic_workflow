"""Offline tests for Milestone 1 of `atlas generate-skill` (no model calls)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.constants import PageLabelStyle
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from atlas.router import ModelRouter
from atlas.skill_gen.chunk import chunk_units, make_chunk_id, measure_prompt_bytes
from atlas.skill_gen.config import validate_skill_gen_config
from atlas.skill_gen.extract_md import clean_obsidian_markdown, extract_markdown
from atlas.skill_gen.extract_pdf import extract_pdf, parse_page_selection
from atlas.skill_gen.preview import build_preview, format_preview
from atlas.skill_gen.resolve import (
    is_protected_path,
    normalize_name_words,
    propose_slug,
    resolve_source,
    validate_slug,
)
from atlas.skill_gen.schemas import SourceDoc, SourceUnit
from atlas.skills import discover_skills


def _make_pdf(
    path: Path,
    pages_text: list[str],
    *,
    bookmarks: list[tuple[str, int, str | None]] | None = None,
    single_root: str | None = None,
    page_labels: list[tuple[int, int, PageLabelStyle, int]] | None = None,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Create a real multi-page PDF programmatically with extractable text & optional outline."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            raw_pdf_stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode(
                "latin-1", "replace"
            )
            stream.set_data(raw_pdf_stream)
            page[NameObject("/Contents")] = writer._add_object(stream)

    if page_labels:
        for idx_from, idx_to, style, start in page_labels:
            writer.set_page_label(idx_from, idx_to, style=style, start=start)

    root_ref = None
    if single_root is not None:
        root_ref = writer.add_outline_item(title=single_root, page_number=0)

    if bookmarks:
        for title, page_num, _parent_key in bookmarks:
            writer.add_outline_item(title=title, page_number=page_num, parent=root_ref)

    if metadata:
        writer.add_metadata(metadata)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        writer.write(fh)
    return path


def test_pdf_extraction_bookmarks_labels_and_selection(tmp_path):
    pdf = _make_pdf(
        tmp_path / "ddia.pdf",
        [
            "Preface with enough descriptive prose to pass the minimum character check easily.",
            "Chapter one introduces reliable scalable and maintainable software systems clearly.",
            "Chapter two explores data models relational schemas and document query patterns.",
            "Chapter three explains storage engines log structured merge trees and B trees.",
        ],
        bookmarks=[
            ("Chapter 1: Foundations", 1, None),
            ("Chapter 2: Data Models", 2, None),
            ("Chapter 3: Storage", 3, None),
        ],
        page_labels=[
            (0, 0, PageLabelStyle.LOWERCASE_ROMAN, 1),
            (1, 3, PageLabelStyle.DECIMAL, 1),
        ],
        metadata={"/Title": "Designing Data Intensive Applications", "/Author": "Martin Kleppmann"},
    )

    doc, pages, units, needs_fallback, warnings = extract_pdf(pdf)
    assert doc.bookmark_status == "used"
    assert needs_fallback is False
    assert doc.coverage == 1.0
    assert [p.page_label for p in pages] == ["i", "1", "2", "3"]
    assert len(units) == 4  # Front Matter + 3 chapters
    assert units[0].title == "Front Matter"
    assert units[1].provenance == "(p. 1)"
    assert not warnings

    # `--pages` uses printed labels first (`i` -> 0, `2-3` -> 2, 3).
    assert parse_page_selection("i,2-3", pages) == [0, 2, 3]
    doc_sel, sel_pages, sel_units, _, _ = extract_pdf(pdf, pages_spec="2-3")
    assert [p.page_label for p in sel_pages] == ["2", "3"]
    assert [u.title for u in sel_units] == ["Chapter 2: Data Models", "Chapter 3: Storage"]


def test_pdf_single_root_outline_descends_and_rejects_bad_bookmarks(tmp_path):
    nested = _make_pdf(
        tmp_path / "nested.pdf",
        [
            "Intro page text with enough words to exceed empty page threshold easily.",
            "Chapter one body discussing distributed consensus and state machine replication.",
            "Chapter two body discussing partitioned indexes and consistent hashing rings.",
        ],
        single_root="Book Root",
        bookmarks=[("1. Consensus", 1, "root"), ("2. Partitioning", 2, "root")],
    )
    doc, _, units, needs_fallback, _ = extract_pdf(nested)
    assert doc.bookmark_status == "used"
    assert needs_fallback is False
    assert [u.title for u in units] == ["Front Matter", "1. Consensus", "2. Partitioning"]

    # No bookmarks -> outline fallback.
    plain = _make_pdf(
        tmp_path / "plain.pdf",
        [
            "Page one prose discussing warehouse dimensional modeling and star schemas.",
            "Page two prose discussing slowly changing dimensions and fact tables.",
        ],
    )
    doc_plain, _, units_plain, fb_plain, _ = extract_pdf(plain)
    assert doc_plain.bookmark_status == "none"
    assert fb_plain is True
    assert len(units_plain) == 1

    # One bookmark per page + repeated titles (Feller pattern) -> rejected.
    feller = _make_pdf(
        tmp_path / "feller.pdf",
        [f"Page {i} discusses random walks and Markov chains in detail." for i in range(14)],
        bookmarks=[("Feller_IntroProbability_Page", i, None) for i in range(14)],
    )
    doc_feller, _, _, fb_feller, _ = extract_pdf(feller)
    assert doc_feller.bookmark_status == "rejected"
    assert fb_feller is True

    # Part I container bookmark expands to its direct child chapters.
    parted = _make_pdf(
        tmp_path / "parted.pdf",
        [
            "Preface page with plenty of introductory text for the threshold.",
            "Chapter 1 discusses data engineering described and lifecycle roles.",
            "Chapter 2 discusses storage engines, streaming, and orchestration.",
        ],
        bookmarks=[("Preface", 0, None)],
    )
    # Build an explicit Part I -> [Chapter 1, Chapter 2] outline via PdfWriter directly.
    writer = PdfWriter(clone_from=parted)
    writer.outline.clear()
    writer.add_outline_item(title="Preface", page_number=0)
    part_ref = writer.add_outline_item(title="Part I. Foundations", page_number=1)
    writer.add_outline_item(title="Chapter 1. Described", page_number=1, parent=part_ref)
    writer.add_outline_item(title="Chapter 2. Lifecycle", page_number=2, parent=part_ref)
    parted_out = tmp_path / "parted_expanded.pdf"
    with parted_out.open("wb") as fh:
        writer.write(fh)
    doc_part, _, units_part, fb_part, _ = extract_pdf(parted_out)
    assert doc_part.bookmark_status == "used"
    assert fb_part is False
    assert [u.title for u in units_part] == [
        "Preface",
        "Chapter 1. Described",
        "Chapter 2. Lifecycle",
    ]


def test_pdf_empty_image_page_and_symbol_heavy_warning(tmp_path):
    # Low coverage (1 usable of 4 pages -> 0.25 < 0.8) triggers OCR refusal in preview.
    scanned = _make_pdf(
        tmp_path / "scanned.pdf",
        [
            "Only one readable page with enough words to pass the forty character minimum.",
            "",
            "   ",
            "tiny",
        ],
    )
    doc_scan, _, _, _, warns_scan = extract_pdf(scanned, min_pdf_coverage=0.8)
    assert doc_scan.coverage == 0.25
    assert any("below min_pdf_coverage" in w for w in warns_scan)

    report = build_preview(
        str(scanned),
        router_cfg={"skills": {"sources": [str(tmp_path / "skills")]}},
        config_path=tmp_path / "cfg.yaml",
        out_dir=tmp_path / "skills",
    )
    assert any("ocrmypdf" in err for err in report.blocking_errors)

    # Symbol-heavy page triggers formula-heavy warning without blocking.
    formula_pdf = _make_pdf(
        tmp_path / "math.pdf",
        [
            "Sum +=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+= equation with many math symbols ++++====",
            "Normal prose page discussing theorem intuition and geometric meaning clearly.",
        ],
    )
    doc_math, pages_math, _, _, warns_math = extract_pdf(formula_pdf)
    assert pages_math[0].is_formula_heavy is True
    assert doc_math.formula_heavy_pages == ["1"]
    assert any("formula-heavy" in w and "docling" in w for w in warns_math)


def test_library_lookup_normalization_and_safety_guards(tmp_path):
    lib = tmp_path / "raw"
    (lib / "physics").mkdir(parents=True)
    (lib / "data-engineering").mkdir(parents=True)
    taylor = _make_pdf(
        lib / "physics" / "309700726-Classical-Mechanics-Taylor-pdf.pdf",
        ["Classical mechanics Lagrangian and Hamiltonian dynamics explained clearly."],
    )
    kimball = _make_pdf(
        lib / "data-engineering" / "Ralph_Kimball_Margy_Ross-The_Data_Warehouse_Toolkit-EN (1).pdf",
        ["Dimensional modeling star schemas and conformed dimensions explained clearly."],
    )
    schoning = _make_pdf(
        lib / "physics" / "Schöning [Intro] Logic.pdf",
        ["Propositional logic resolution and completeness theorem explained clearly."],
    )
    (lib / ".DS_Store").write_bytes(b"\x00\x01")

    assert normalize_name_words("309700726-Classical-Mechanics-Taylor-pdf.pdf") == [
        "classical",
        "mechanics",
        "taylor",
    ]
    assert normalize_name_words("Schöning [Intro] Logic.pdf") == ["schoning", "intro", "logic"]

    res1 = resolve_source("taylor", [lib])
    assert res1.kind == "pdf" and res1.path == taylor.resolve()

    res2 = resolve_source("warehouse toolkit", [lib])
    assert res2.kind == "pdf" and res2.path == kimball.resolve()

    res3 = resolve_source("schoning", [lib])
    assert res3.kind == "pdf" and res3.path == schoning.resolve()

    # Folder containing PDFs lists them instead of failing silently.
    res_dir = resolve_source(str(lib / "physics"), [lib])
    assert res_dir.kind == "pdf_folder"
    assert len(res_dir.matches) == 2

    # Symlink escaping library root is ignored/rejected.
    outside = _make_pdf(tmp_path / "outside-secret.pdf", ["Outside secret text."])
    esc = lib / "physics" / "outside-secret.pdf"
    esc.symlink_to(outside)
    assert resolve_source("outside-secret", [lib]).kind == "not_found"

    # Policy protected path (`Documents/brain/personal`) is refused.
    personal_cand = Path.home() / "Documents/brain/personal/notes.md"
    assert is_protected_path(personal_cand) is True
    assert "Refused protected path" in resolve_source(str(personal_cand), [lib]).message


def test_markdown_nav_obsidian_cleanup_and_exclusions(tmp_path):
    docs_root = tmp_path / "docs"
    (docs_root / "guide").mkdir(parents=True)
    (docs_root / "node_modules" / "pkg").mkdir(parents=True)
    (docs_root / ".git").mkdir()

    (docs_root / ".DS_Store").write_bytes(b"junk")
    (docs_root / "node_modules" / "pkg" / "ignored.md").write_text("# Ignore me", encoding="utf-8")
    (docs_root / ".git" / "ignored.md").write_text("# Ignore git", encoding="utf-8")

    (docs_root / "mkdocs.yml").write_text(
        "nav:\n  - Intro: intro.md\n  - Auth: guide/auth.md\n",
        encoding="utf-8",
    )
    (docs_root / "intro.md").write_text(
        "---\ntitle: Intro Guide\n---\n# Intro\nFirst page.",
        encoding="utf-8",
    )
    (docs_root / "guide" / "auth.md").write_text(
        "---\n"
        "title: Token Auth\n"
        "source: https://example.com/auth\n"
        "author: Jane Doe\n"
        "---\n"
        "# Token Auth\n\n"
        "> [!note] Key Rule\n"
        "> See [[OAuth Spec|OAuth 2.1]] and [[JWT]] with ==short TTL==.\n\n"
        "![[arch-diagram.png]]\n\n"
        "```markdown\n"
        "# Heading inside fence must not split\n"
        "[[KeepRawInCode]] ==keep==\n"
        "```\n",
        encoding="utf-8",
    )

    cleaned, embeds = clean_obsidian_markdown(
        "Use [[Page|Alias]] and [[Plain]], ==hi==.\n```\n[[InsideCode]]\n```"
    )
    assert embeds == []
    assert "Use Alias and Plain, hi." in cleaned
    assert "[[InsideCode]]" in cleaned

    docs, units, warns = extract_markdown(docs_root)
    assert [d.display_path for d in docs] == ["intro.md", "guide/auth.md"]
    assert docs[0].nav_file == "mkdocs.yml"
    assert docs[1].dropped_embeds == ["arch-diagram.png"]
    assert any("Dropped 1 Obsidian embed" in w for w in warns)
    assert "Key Rule" in units[1].text
    assert "OAuth 2.1" in units[1].text
    assert "short TTL" in units[1].text
    assert "[[KeepRawInCode]]" in units[1].text
    assert "source: https://example.com/auth" in units[1].provenance

    # Escaping symlink inside Markdown tree raises ValueError.
    outside_md = tmp_path / "secret.md"
    outside_md.write_text("# Secret", encoding="utf-8")
    (docs_root / "escape.md").symlink_to(outside_md)
    with pytest.raises(ValueError, match="escapes"):
        extract_markdown(docs_root)


def test_chunk_determinism_fences_and_utf8_byte_cap():
    code_block = "```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n```"
    math_para = " ".join(["∑(αᵢ·βᵢ) ∈ ℝⁿ → ∞"] * 120)
    unit = SourceUnit(
        unit_id="u1",
        index=1,
        title="Unit One",
        source_path="notes/ch1.md",
        provenance="(notes/ch1.md › One)",
        text=f"# Heading\n\n{math_para}\n\n{code_block}\n\nClosing paragraph.",
    )

    byte_cap = 5_500
    c1 = chunk_units([unit], chunk_tokens=1_000, chunk_max_bytes=byte_cap)
    c2 = chunk_units([unit], chunk_tokens=1_000, chunk_max_bytes=byte_cap)
    assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
    assert len(c1) >= 2
    for chunk in c1:
        assert chunk.prompt_bytes <= byte_cap
        assert (
            measure_prompt_bytes(
                chunk.text, source_label=f"{chunk.source_path} {chunk.provenance}"
            )
            == chunk.prompt_bytes
        )
    # The small fenced block should remain intact inside one chunk (not split across chunks).
    assert any("```python\nx_0 = 0" in c.text and "x_39 = 39\n```" in c.text for c in c1)
    assert make_chunk_id("a", "b", "c") == make_chunk_id("a", "b", "c")


def test_slug_rules_dot_folder_skip_and_collisions(tmp_path):
    assert validate_slug("book_name") is not None
    assert validate_slug("-bad") is not None
    assert validate_slug("a--b") is not None
    assert validate_slug("kimball-dwt") is None

    _, slug_warns = propose_slug(
        [
            SourceDoc(
                path=str(tmp_path / "calculus.pdf"),
                display_path="calculus.pdf",
                kind="pdf",
                sha256="abc",
                title="prml-web-sol.dvi",
            )
        ],
        "calculus",
    )
    assert any("common topic word" in w for w in slug_warns)

    # Multi-author "Last, First; Last2, First2;" picks first author's surname.
    fnd_slug, fnd_warns = propose_slug(
        [
            SourceDoc(
                path=str(tmp_path / "fnd.pdf"),
                display_path="fnd.pdf",
                kind="pdf",
                sha256="def",
                title="Fundamentals of Data Engineering",
                author="Reis, Joe;Housley, Matt;",
            )
        ],
        "fnd",
    )
    assert fnd_slug == "reis-fundamentals-of-data-engineering"
    assert fnd_warns == []

    # `discover_skills` skips dot-folders like `.ddia.atlas-tmp-123`.
    skills_dir = tmp_path / "skills"
    (skills_dir / ".ddia.atlas-tmp-123").mkdir(parents=True)
    (skills_dir / ".ddia.atlas-tmp-123" / "SKILL.md").write_text(
        "---\nname: ddia\ndescription: tmp\n---\n", encoding="utf-8"
    )
    (skills_dir / "existing-skill").mkdir(parents=True)
    (skills_dir / "existing-skill" / "SKILL.md").write_text(
        "---\nname: existing-skill\ndescription: ok\n---\n", encoding="utf-8"
    )
    assert list(discover_skills([skills_dir]).keys()) == ["existing-skill"]

    # Cross-source slug collision blocks preview.
    other_source = tmp_path / "other-skills"
    (other_source / "shared-folder").mkdir(parents=True)
    (other_source / "shared-folder" / "SKILL.md").write_text(
        "---\nname: ddia\ndescription: already used\n---\n", encoding="utf-8"
    )
    src_md = tmp_path / "ddia-notes.md"
    src_md.write_text("# DDIA Notes\nDistributed systems basics.", encoding="utf-8")
    report = build_preview(
        str(src_md),
        router_cfg={
            "skills": {"sources": [str(skills_dir), str(other_source)]},
            "skill_gen": {"output_dir": str(skills_dir)},
        },
        config_path=tmp_path / "harness.yaml",
        name_override="ddia",
    )
    assert any("collides with existing skill" in e for e in report.blocking_errors)


def test_skill_gen_config_validation_and_cli_dry_run(tmp_path):
    cfg, warns = validate_skill_gen_config({"library_dirs": [str(tmp_path / "missing")]})
    assert cfg.max_cost_usd == 5.0
    assert len(warns) == 1 and "not found" in warns[0]

    with pytest.raises(ValueError, match="min_pdf_coverage"):
        validate_skill_gen_config({"min_pdf_coverage": 1.5})
    with pytest.raises(ValueError, match="chunk_max_bytes"):
        validate_skill_gen_config({"chunk_max_bytes": True})

    # Validate checked-in configs directly.
    ModelRouter(Path("config/models.yaml"))
    ModelRouter(Path("config/harness.yaml"))

    # CLI `--dry-run` works with `generate-skill` and `generate_skill` alias.
    src_dir = tmp_path / "book_docs"
    src_dir.mkdir()
    pad = "Clean technical documentation paragraph explaining architecture and patterns. " * 14
    (src_dir / "ch1.md").write_text(f"# Chapter 1\n{pad}", encoding="utf-8")
    (src_dir / "ch2.md").write_text(f"# Chapter 2\n{pad}", encoding="utf-8")
    out_dir = tmp_path / "skills_out"
    out_dir.mkdir()

    # Git remote warning check in destination.
    subprocess.run(["git", "-C", str(out_dir), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(out_dir), "remote", "add", "origin", "https://example.com/skills.git"],
        check=True,
    )

    cfg_file = tmp_path / "test_cfg.yaml"
    cfg_file.write_text(
        f"""
roles:
  parser: [openrouter/google/gemini-4-neon]
  researcher: [openrouter/google/gemini-4-neon]
  judge: [openrouter/anthropic/claude-opus-5.5]
  builder: [openrouter/google/gemini-4-neon]
  fixer: [openrouter/anthropic/claude-sonnet-5.5]
limits:
  max_parallel_calls: 2
  max_tokens: 4000
  timeout_seconds: 30
  max_cost_usd: 2.0
skills:
  sources: [{out_dir}]
skill_gen:
  library_dirs: []
  output_dir: {out_dir}
""".strip(),
        encoding="utf-8",
    )

    for cmd_name in ("generate-skill", "generate_skill"):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "atlas.cli",
                cmd_name,
                str(src_dir),
                "--config",
                str(cfg_file),
                "--sections",
                "1-2",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "Config:" in proc.stdout
        assert "git repository with a remote" in proc.stdout

    # Default config without `--config` uses `resolve_chat_config` (`config/harness.yaml`).
    proc_default = subprocess.run(
        [
            sys.executable,
            "-m",
            "atlas.cli",
            "generate-skill",
            str(src_dir),
            "--out",
            str(out_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_default.returncode == 0, proc_default.stderr
    assert "config/harness.yaml" in proc_default.stdout
    preview_obj = build_preview(
        str(src_dir),
        router_cfg=ModelRouter(Path("config/harness.yaml")).cfg,
        config_path=Path("config/harness.yaml"),
        out_dir=out_dir,
    )
    assert "Structure:" in format_preview(preview_obj)
