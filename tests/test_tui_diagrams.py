"""Mermaid fences drawn as text diagrams in chat replies (docs/MERMAID_DIAGRAMS_DESIGN.md)."""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest
from rich.console import Console, Group
from rich.markdown import Markdown

from atlas.router import ModelRouter
from atlas.tui import diagrams
from atlas.tui.branding import BrandIdentity
from atlas.tui.diagrams import draw_mermaid, split_mermaid_blocks
from atlas.tui.renderer import TUIRenderer
from atlas.tui.streaming import LiveMarkdownStreamer

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)

FLOW = "graph LR\n    A[Ingest] --> B[Transform]\n    B --> C[Serve]\n"
REPLY = f"Here is the flow:\n\n```mermaid\n{FLOW}```\n\nThat's it."


@pytest.fixture(autouse=True)
def _terminal_env(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    diagrams.clear_cache()


def _console(width: int = 100, *, terminal: bool = True) -> Console:
    return Console(
        record=True, width=width, height=40, force_terminal=terminal, color_system="truecolor"
    )


# -- split_mermaid_blocks ---------------------------------------------------------------


def test_split_finds_closed_mermaid_fence_between_text():
    parts = split_mermaid_blocks(REPLY)
    assert [p.is_mermaid for p in parts] == [False, True, False]
    assert parts[0].text.strip() == "Here is the flow:"
    assert parts[1].text == FLOW.rstrip("\n")
    assert parts[1].raw.startswith("```mermaid") and parts[1].raw.endswith("```")
    assert parts[2].text.strip() == "That's it."


def test_split_leaves_other_fences_unclosed_fences_and_nested_examples_alone():
    other = "```python\nprint('x')\n```"
    assert [p.is_mermaid for p in split_mermaid_blocks(other)] == [False]

    unclosed = "Streaming:\n\n```mermaid\ngraph LR\n  A --> B"
    parts = split_mermaid_blocks(unclosed)
    assert [p.is_mermaid for p in parts] == [False]
    assert parts[0].text == unclosed

    nested = "````markdown\n```mermaid\ngraph LR\n  A --> B\n```\n````"
    assert [p.is_mermaid for p in split_mermaid_blocks(nested)] == [False]


def test_split_accepts_tilde_fences_info_case_and_longer_closing_fence():
    text = "~~~ Mermaid title\ngraph TD\n  X --> Y\n~~~~\n"
    parts = split_mermaid_blocks(text)
    assert [p.is_mermaid for p in parts] == [True]
    assert parts[0].text == "graph TD\n  X --> Y"


# -- draw_mermaid -----------------------------------------------------------------------


def test_draw_returns_box_drawing_text_with_node_labels():
    drawn = draw_mermaid(FLOW, width=100, use_ascii=False, color=False)
    assert drawn is not None
    plain = drawn.plain
    for label in ("Ingest", "Transform", "Serve"):
        assert label in plain
    assert "┌" in plain or "╭" in plain
    assert max(len(line) for line in plain.splitlines()) <= 100


def test_draw_ascii_uses_only_ascii_characters():
    drawn = draw_mermaid(FLOW, width=100, use_ascii=True, color=False)
    assert drawn is not None
    assert drawn.plain.isascii()


def test_draw_shrinks_to_fit_or_gives_up_when_too_wide():
    wide = "graph LR\n" + "\n".join(
        f"    N{i}[Quite a long node label {i}] --> N{i + 1}[Another long node label {i + 1}]"
        for i in range(12)
    )
    narrow = draw_mermaid(wide, width=60, use_ascii=False, color=False)
    if narrow is not None:
        assert max(len(line) for line in narrow.plain.splitlines()) <= 60
    assert draw_mermaid(wide, width=8, use_ascii=False, color=False) is None


def test_draw_returns_none_for_unknown_types_empty_source_and_errors(monkeypatch):
    assert draw_mermaid("notadiagram foo bar", width=100, use_ascii=False, color=False) is None
    assert draw_mermaid("   ", width=100, use_ascii=False, color=False) is None

    import termaid

    def boom(*_a, **_k):
        raise RuntimeError("layout failed")

    monkeypatch.setattr(termaid, "render", boom)
    diagrams.clear_cache()
    assert draw_mermaid(FLOW, width=100, use_ascii=False, color=False) is None


def test_draw_returns_none_when_termaid_is_not_installed(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "termaid" or name.startswith("termaid."):
            raise ImportError("no termaid")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    diagrams.clear_cache()
    assert draw_mermaid(FLOW, width=100, use_ascii=False, color=False) is None


def test_draw_colour_adds_styles_and_cached_results_are_independent_copies():
    first = draw_mermaid(FLOW, width=100, use_ascii=False, color=True)
    assert first is not None
    assert first.spans, "coloured drawing should carry Rich styles"
    assert not first.plain.startswith("\n") and not first.plain.endswith("\n")
    first.append("mutated")
    second = draw_mermaid(FLOW, width=100, use_ascii=False, color=True)
    assert second is not None
    assert "mutated" not in second.plain


SCREENSHOT_FLOW = """graph TD
    subgraph "Architecture Trade-off Triangle"
    A[Technical Requirements] --- B[Team Productivity]
    B --- C[Business Goals]
    C --- A
    end

    subgraph "Design Principles"
    D[Decoupling] --> E[Reliability]
    F[Idempotency] --> E
    G[Observability] --> E
    end

    E --- A
"""


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            "graph TD\n  A[One] \u2014\u2014 B[Two]\n  B \u2014> C[Three]\n", id="em-dashes"
        ),
        pytest.param("graph LR\n  A[Go] \u2013> B[Stop]\n", id="en-dash-arrow"),
        pytest.param("graph LR\n  A[Start --> B[End]\n", id="missing-bracket"),
        pytest.param("graph TD\n  A[One --> \n  B{{{\n", id="syntax-error"),
        pytest.param("flowchart LR\n  Start here --> End\n", id="space-in-id"),
    ],
)
def test_draw_keeps_the_source_for_flowcharts_termaid_would_draw_wrongly(source):
    # termaid never raises on bad Mermaid: it draws boxes of leftover syntax
    # ("One] —— B[Two").
    assert draw_mermaid(source, width=100, use_ascii=False, color=False) is None


@pytest.mark.parametrize(
    "source, labels",
    [
        pytest.param(SCREENSHOT_FLOW, ("Business Goals", "Reliability"), id="screenshot"),
        pytest.param(
            'flowchart LR\n  A["List [x] and (y)"] -->|yes| B{Decide?}\n  B -.-> C([Stadium])\n',
            ("List [x] and (y)", "Decide?", "Stadium"),
            id="quoted-label-edge-label-shapes",
        ),
        pytest.param(
            "---\ntitle: Demo\n---\n%% a comment\nflowchart LR\n  A:::warn --> B[Plan \u2014 v2]\n"
            "  classDef warn fill:#f96\n",
            ("Plan \u2014 v2",),
            id="frontmatter-comment-class-dash-in-label",
        ),
    ],
)
def test_draw_still_draws_valid_flowcharts(source, labels):
    drawn = draw_mermaid(source, width=120, use_ascii=False, color=False)
    assert drawn is not None
    for label in labels:
        assert label in drawn.plain


# A reply from the owner's chat (2026-12-10): termaid 0.16 laid it out with a 216-row
# vertical line under the first node (277 rows for 10 boxes).
CREATIVE_FLOW = """graph TD
    %% Nodes
    Start((The Spark)) --> Concept[Concept Creation]

    subgraph "The Synthesis Phase"
    Concept --> Affinity[Affinity Mapping]
    Affinity --> Patterns{Identify Patterns}
    Patterns -->|Grouped Ideas| Themes[Distilled Themes]
    end

    subgraph "The Blueprint Phase"
    Themes --> Architecture[Architecture Outline]
    Architecture --> Tech[Technology Choices]
    Tech --> Design[Solution Design]
    end

    subgraph "The Realization"
    Design --> Build[Implementation]
    Build --> Product((Final Solution))
    end

    %% Styling
    style Start fill:#f9f,stroke:#333,stroke-width:2px
    style Synthesis Phase fill:#e1f5fe,stroke:#01579b,stroke-dasharray: 5 5
"""


def _longest_run_of_same_line(text: str) -> int:
    longest = run = 0
    prev = None
    for line in text.splitlines():
        run = run + 1 if line == prev else 1
        longest = max(longest, run)
        prev = line
    return longest


@pytest.mark.parametrize("color", [False, True])
def test_draw_squeezes_long_runs_of_identical_rows(color):
    drawn = draw_mermaid(CREATIVE_FLOW, width=120, use_ascii=False, color=color)
    assert drawn is not None
    plain = drawn.plain
    assert _longest_run_of_same_line(plain) <= 3
    assert len(plain.splitlines()) < 80
    for label in ("The Spark", "Concept Creation", "Grouped Ideas", "Final Solution"):
        assert label in plain


# -- renderer ---------------------------------------------------------------------------


def test_renderer_draws_mermaid_in_place_and_keeps_surrounding_markdown():
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    renderable = r.build_markdown_renderable(REPLY)
    assert isinstance(renderable, Group)
    con.print(renderable)
    out = con.export_text()
    assert "Here is the flow:" in out
    assert "That's it." in out
    assert "Transform" in out
    assert "graph LR" not in out  # the source is replaced by the drawing
    assert "mermaid diagram" in out
    assert out.index("Here is the flow:") < out.index("Transform") < out.index("That's it.")


def test_renderer_returns_plain_markdown_without_diagrams_or_when_turned_off():
    r = TUIRenderer(BrandIdentity(), _console())
    assert isinstance(r.build_markdown_renderable("Just **text**."), Markdown)

    r.render_diagrams = False
    assert isinstance(r.build_markdown_renderable(REPLY), Markdown)


def test_renderer_keeps_mermaid_source_when_output_is_not_a_terminal():
    con = _console(terminal=False)
    r = TUIRenderer(BrandIdentity(), con)
    r.render_markdown(REPLY)
    out = con.export_text()
    assert "graph LR" in out
    assert "mermaid diagram" not in out


def test_renderer_falls_back_to_the_code_block_when_a_diagram_cannot_be_drawn():
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    r.render_markdown("Odd one:\n\n```mermaid\nnotadiagram foo bar\n```\n")
    out = con.export_text()
    assert "notadiagram foo bar" in out
    assert "mermaid diagram" not in out


def test_renderer_plain_terminal_draws_without_colour(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    r.render_markdown(REPLY)
    out = con.export_text()
    assert "Transform" in out
    assert "graph LR" not in out


def test_no_color_uses_ascii_diagrams_matching_plain_ui(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm-256color")
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    assert r._use_unicode() is False
    r.render_markdown(REPLY)
    out = con.export_text()
    assert "Transform" in out
    assert not any(ch in out for ch in "┌─┐│└┘")
    assert "\x1b[" not in out

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert r._use_unicode() is False


def test_streamer_draws_a_mermaid_block_once_its_fence_closes():
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    streamer = LiveMarkdownStreamer(r, live_enabled=False)
    chunks = ("Intro para.\n\n", "```mermaid\ngraph LR\n", "    A[One] --> B[Two]\n", "```\n\n")
    for chunk in chunks:
        streamer.feed(chunk)
    streamer.finish()
    out = con.export_text()
    assert "Intro para." in out
    assert "One" in out and "Two" in out
    assert "graph LR" not in out


def test_renderer_shows_the_code_block_for_a_broken_flowchart():
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    r.render_markdown("Broken:\n\n```mermaid\ngraph TD\n  A[One] \u2014\u2014 B[Two]\n```\n")
    out = con.export_text()
    assert "A[One] \u2014\u2014 B[Two]" in out
    assert "mermaid diagram" not in out


def test_caption_uses_ascii_when_the_terminal_is_not_unicode(monkeypatch):
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    monkeypatch.setattr(r, "_use_unicode", lambda: False)
    con.print(r.build_markdown_renderable(REPLY))
    out = con.export_text()
    assert "mermaid diagram" in out
    caption = next(line for line in out.splitlines() if "mermaid diagram" in line)
    assert caption.isascii()


def test_live_preview_keeps_an_unfinished_diagram_as_code(monkeypatch):
    # The preview closes an open fence itself; drawing that half-written source on every
    # update would show a wrong diagram and redraw it many times a second.
    import atlas.tui.renderer as renderer_mod

    calls: list[str] = []
    real_draw = renderer_mod.draw_mermaid

    def counting_draw(source, **kwargs):
        calls.append(source)
        return real_draw(source, **kwargs)

    monkeypatch.setattr(renderer_mod, "draw_mermaid", counting_draw)
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    streamer = LiveMarkdownStreamer(r, live_enabled=True)
    for chunk in ("Intro para.\n\n", "```mermaid\ngraph LR\n", "    A[One] --> B[Two]\n"):
        streamer.feed(chunk)
    assert calls == []  # still streaming: shown as code, not drawn
    streamer.feed("```\n\nAfter.\n")
    streamer.finish()
    assert calls == ["graph LR\n    A[One] --> B[Two]"]
    out = con.export_text()
    assert "One" in out and "Two" in out and "After." in out
    assert "mermaid diagram" in out


def test_renderer_says_once_when_termaid_is_missing(monkeypatch):
    # The dependency was added to pyproject.toml, but an existing .venv doesn't have it until
    # `pip install -e .` runs again; without a note the diagram just stayed as code.
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "termaid" or name.startswith("termaid."):
            raise ImportError("no termaid")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    diagrams.clear_cache()
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    r.render_markdown(REPLY)
    r.render_markdown(REPLY)
    out = con.export_text()
    assert out.count("graph LR") == 2  # both replies keep their code block
    assert out.count("termaid") == 1  # the note is shown once per session
    assert "pip install -e ." in out


def test_renderer_adds_no_install_note_when_a_diagram_fails_for_another_reason():
    con = _console()
    r = TUIRenderer(BrandIdentity(), con)
    r.render_markdown("Odd one:\n\n```mermaid\nnotadiagram foo bar\n```\n")
    assert "pip install" not in con.export_text()


# -- config -----------------------------------------------------------------------------


def test_router_validates_render_diagrams_boolean(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(MIN_CFG + "chat:\n  render_diagrams: maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chat.render_diagrams"):
        ModelRouter(bad)

    good = tmp_path / "good.yaml"
    good.write_text(MIN_CFG + "chat:\n  render_diagrams: false\n", encoding="utf-8")
    assert ModelRouter(good).chat_config()["render_diagrams"] is False


def test_session_applies_render_diagrams_setting(tmp_path: Path):
    from atlas.tui.app import AtlasInteractiveSession
    from atlas.tui.session import SessionStore

    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG + "chat:\n  render_diagrams: false\n", encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="gemma", permissions="ask")
    renderer = TUIRenderer(BrandIdentity(), _console())
    assert renderer.render_diagrams is True
    AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=renderer,
    )
    assert renderer.render_diagrams is False
