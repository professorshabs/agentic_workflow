"""`/plan` grounding (docs/PLAN_GROUNDING_DESIGN.md): the requirements are what Atlas searches
for, playbook collections are searched on their own, and relevant chat skills are picked.

No model, Qdrant or Gemini is called: transports and drivers are stand-ins.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

from atlas.knowledge import KnowledgeConfig, playbook_context_block
from atlas.router import ModelRouter
from atlas.skills import rank_skills_for_text
from atlas.tui import app as app_module
from atlas.tui import drivers as drivers_module
from atlas.tui import ergonomics as ergonomics_module
from atlas.tui.app import AtlasInteractiveSession
from atlas.tui.branding import BrandIdentity
from atlas.tui.drivers import DriverTurnResult
from atlas.tui.renderer import TUIRenderer
from atlas.tui.session import SessionStore

TOPIC = "Build a three.js horse racing game with a responsive frontend UI"
PLAN = "## Goal\nHorse game\n## Practices\nTest first\n## Steps\n1. Scene"


def _skill(root: Path, key: str, description: str) -> None:
    folder = root / key
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {key}\ndescription: {description}\n---\n# {key}\nBody of {key}.\n",
        encoding="utf-8",
    )


def _skills_dir(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    _skill(root, "designing-frontend", "Design frontend UI, layouts and responsive web pages.")
    _skill(root, "obsidian-bases", "Create Obsidian Bases views over vault notes.")
    _skill(root, "debugging-code", "Find and fix the root cause of failing tests and bugs.")
    return root


def _config(tmp_path: Path, *, playbooks: bool = True, skills: bool = True) -> str:
    text = (
        "roles:\n  parser: [m]\n  builder: [m]\n"
        "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
        "chat:\n  supervisors: [opus]\n"
        "knowledge:\n  auto_context: always\n"
        f"  brain_path: {tmp_path / 'brain'}\n"
    )
    if playbooks:
        text += "  playbook_collections: [ee_playbooks__active]\n"
    if skills:
        root = _skills_dir(tmp_path)
        text += (
            f"skills:\n  sources: [{root}]\n"
            "  by_role:\n    chat: [designing-frontend, obsidian-bases, debugging-code]\n"
        )
    return text


def _session(tmp_path: Path, cfg_text: str) -> tuple[AtlasInteractiveSession, Console]:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(cfg_text, encoding="utf-8")
    store = SessionStore(root=tmp_path / "sessions")
    meta = store.create_session(cwd=ws, driver="openrouter/test-model")
    console = Console(record=True, width=200)
    sess = AtlasInteractiveSession(
        workspace=ws,
        router=ModelRouter(cfg),
        store=store,
        meta=meta,
        brand=BrandIdentity(),
        renderer=TUIRenderer(BrandIdentity(), console),
    )
    return sess, console


def _stand_ins(
    monkeypatch: pytest.MonkeyPatch,
    sess: AtlasInteractiveSession,
    *,
    playbook: tuple[str, list[str]] = ("", []),
) -> dict[str, list[Any]]:
    seen: dict[str, list[Any]] = {"turns": [], "lookups": [], "reviews": [], "playbook": []}

    async def fake_run_turn(self: Any, **kwargs: Any) -> DriverTurnResult:
        seen["turns"].append(kwargs["user_text"])
        return DriverTurnResult(text=PLAN, driver="openrouter", model="test", harness="litellm")

    async def fake_auto(prompt_text: str, _cfg: Any, **_kw: Any) -> tuple[str, list[str], bool]:
        seen["lookups"].append(prompt_text)
        return "", [], True

    async def fake_playbook(query: str, _cfg: Any, **_kw: Any) -> tuple[str, list[str]]:
        seen["playbook"].append(query)
        return playbook

    async def fake_review(**kwargs: Any) -> None:
        seen["reviews"].append(kwargs)
        return None

    async def fake_ask(_message: str, *, default: str = "") -> str:
        return "c"  # cancel after the plan is written

    monkeypatch.setattr(drivers_module.OpenRouterChatDriver, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(drivers_module.OpenRouterChatDriver, "run_turn", fake_run_turn)
    monkeypatch.setattr(app_module, "auto_knowledge_block", fake_auto)
    monkeypatch.setattr(ergonomics_module, "playbook_context_block", fake_playbook)
    monkeypatch.setattr(ergonomics_module, "consult_supervisors_parallel", fake_review)
    monkeypatch.setattr(sess, "_ask", fake_ask)
    return seen


# ---------------------------------------------------------------------------
# /plan in a session
# ---------------------------------------------------------------------------


async def test_plan_searches_knowledge_for_the_requirements_not_its_instructions(
    monkeypatch, tmp_path
):
    sess, _ = _session(tmp_path, _config(tmp_path, playbooks=False, skills=False))
    seen = _stand_ins(monkeypatch, sess)

    await sess.handle_slash("plan", TOPIC.split(), TOPIC)

    assert seen["lookups"], "the plan turn should search knowledge"
    for lookup in seen["lookups"]:
        assert "horse" in lookup and "PLAN MODE" not in lookup


async def test_plan_uses_playbook_excerpts_and_supervisors_see_them(monkeypatch, tmp_path):
    sess, console = _session(tmp_path, _config(tmp_path, skills=False))
    block = "### Qdrant Search\n**1. Delivery Playbook**\nTest first in small, safe steps."
    seen = _stand_ins(
        monkeypatch,
        sess,
        playbook=(block, ["Playbooks (ee_playbooks__active): 1 excerpt(s) (semantic)"]),
    )

    await sess.handle_slash("plan", TOPIC.split(), TOPIC)

    assert seen["playbook"] == [TOPIC]  # searched once, for the requirements
    plan_turn = seen["turns"][0]
    assert "Test first in small, safe steps." in plan_turn
    assert "playbook excerpts" in plan_turn.lower()
    assert "## Practices" in plan_turn
    review_ctx = seen["reviews"][0]["context_summary"]
    assert "Test first in small, safe steps." in review_ctx
    # Marked as data for the supervisors too (ADR 0002 B5), as in the plan turns.
    excerpt_at = review_ctx.index("Test first in small, safe steps.")
    assert review_ctx.rfind("<untrusted_tool_result>", 0, excerpt_at) != -1
    assert "Playbooks (ee_playbooks__active): 1 excerpt(s)" in console.export_text()


async def test_plan_names_the_picked_skills_so_they_activate(monkeypatch, tmp_path):
    sess, console = _session(tmp_path, _config(tmp_path, playbooks=False))
    seen = _stand_ins(monkeypatch, sess)

    await sess.handle_slash("plan", TOPIC.split(), TOPIC)

    plan_turn = seen["turns"][0]
    assert "`designing-frontend`" in plan_turn
    assert "obsidian-bases`" not in plan_turn.split("Available Chat Skills")[0]
    assert "Planning with skills: designing-frontend" in console.export_text()


async def test_skills_named_in_plan_are_used_and_nothing_else_is_picked(monkeypatch, tmp_path):
    sess, console = _session(tmp_path, _config(tmp_path, playbooks=False))
    seen = _stand_ins(monkeypatch, sess)
    topic = "Use debugging-code to plan fixing the flaky frontend tests"

    await sess.handle_slash("plan", topic.split(), topic)

    assert "Use these skills" not in seen["turns"][0]  # naming them already activates them
    out = console.export_text()
    # Printed like picked skills, and nothing else is picked next to them.
    assert "Planning with skills: debugging-code (named in the request)" in out
    assert "designing-frontend" not in out
    assert "debugging-code" in seen["reviews"][0]["context_summary"]


async def test_plan_skills_can_be_switched_off(monkeypatch, tmp_path):
    cfg = _config(tmp_path, playbooks=False).replace(
        "chat:\n  supervisors: [opus]\n", "chat:\n  supervisors: [opus]\n  plan_skills: 0\n"
    )
    sess, _ = _session(tmp_path, cfg)
    seen = _stand_ins(monkeypatch, sess)
    await sess.handle_slash("plan", TOPIC.split(), TOPIC)
    assert "Use these skills" not in seen["turns"][0]


# ---------------------------------------------------------------------------
# Skill ranking
# ---------------------------------------------------------------------------


def _skills_cfg(tmp_path: Path) -> dict[str, Any]:
    return {
        "sources": [str(_skills_dir(tmp_path))],
        "by_role": {"chat": ["designing-frontend", "obsidian-bases", "debugging-code"]},
    }


async def test_rank_skills_by_word_overlap_without_embeddings(tmp_path):
    matches = await rank_skills_for_text(TOPIC, _skills_cfg(tmp_path))
    assert matches and matches[0].key == "designing-frontend"
    assert matches[0].mode == "lexical"
    assert all(m.key != "obsidian-bases" for m in matches)


async def test_rank_skills_semantically_and_fall_back_when_embedding_fails(tmp_path):
    vectors = {
        TOPIC: [1.0, 0.0, 0.0],
        "designing-frontend": [0.9, 0.1, 0.0],
        "debugging-code": [0.2, 1.0, 0.0],
        "obsidian-bases": [0.0, 0.0, 1.0],
    }

    async def embed(text: str) -> list[float]:
        key = next((k for k in vectors if text.startswith(k)), None)
        assert key is not None, text
        return vectors[key]

    skills_cfg = _skills_cfg(tmp_path)
    matches = await rank_skills_for_text(TOPIC, skills_cfg, embed=embed)
    assert [m.key for m in matches][:2] == ["designing-frontend", "debugging-code"]
    assert matches[0].mode == "semantic" and matches[0].score > 0.9

    async def broken(_text: str) -> list[float]:
        raise httpx.ConnectError("offline")

    fallback = await rank_skills_for_text(TOPIC, skills_cfg, embed=broken)
    assert fallback and fallback[0].mode == "lexical"


# ---------------------------------------------------------------------------
# Playbook search
# ---------------------------------------------------------------------------


def _qdrant(points: list[dict[str, Any]]) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/collections":
            return httpx.Response(
                200, json={"result": {"collections": [{"name": "knowledge_base"},
                                                       {"name": "ee_playbooks__snap_2"}]}}
            )
        if path == "/aliases":
            return httpx.Response(
                200,
                json={"result": {"aliases": [{"alias_name": "ee_playbooks__active",
                                              "collection_name": "ee_playbooks__snap_2"}]}},
            )
        if path.startswith("/collections/") and path.count("/") == 2:
            return httpx.Response(
                200, json={"result": {"points_count": 3,
                                      "config": {"params": {"vectors": {"size": 4}}}}}
            )
        if path == "/collections/ee_playbooks__active/points/query":
            return httpx.Response(200, json={"result": {"points": points}})
        return httpx.Response(404, json={"status": "not_found"})

    return httpx.MockTransport(handler)


def _embed() -> httpx.MockTransport:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": {"values": [0.1, 0.2, 0.3, 0.4]}})

    return httpx.MockTransport(handler)


async def test_playbook_search_uses_only_the_playbook_collection(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = KnowledgeConfig(playbook_collections=["ee_playbooks__active"], embedding_dim=4)
    point = {"id": "p1", "score": 0.8, "payload": {
        "document_title": "Delivery Playbook", "text": "Test first in small, safe steps."}}
    block, notices = await playbook_context_block(
        "horse game", cfg, qdrant_transport=_qdrant([point]), embed_transport=_embed()
    )
    assert "Test first in small, safe steps." in block
    assert "collection=ee_playbooks__active" in block
    assert any(n.startswith("Playbooks (ee_playbooks__active): 1 excerpt(s)") for n in notices)

    empty_block, empty_notices = await playbook_context_block(
        "horse game", cfg, qdrant_transport=_qdrant([]), embed_transport=_embed()
    )
    assert empty_block == ""
    assert any("nothing matched" in n for n in empty_notices)


async def test_playbook_search_says_when_qdrant_is_not_reachable():
    async def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    cfg = KnowledgeConfig(playbook_collections=["ee_playbooks__active"])
    block, notices = await playbook_context_block(
        "horse game", cfg, qdrant_transport=httpx.MockTransport(refuse)
    )
    assert block == ""
    assert any("isn't reachable" in n and "http://localhost:6333" in n for n in notices)


async def test_no_playbook_collections_means_no_search():
    block, notices = await playbook_context_block("horse game", KnowledgeConfig())
    assert (block, notices) == ("", [])


def test_playbook_collections_come_from_config_and_are_validated(tmp_path):
    cfg = KnowledgeConfig.from_dict({"playbook_collections": ["ee_playbooks__active"]})
    assert cfg.playbook_collections == ["ee_playbooks__active"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "roles:\n  parser: [m]\nknowledge:\n  playbook_collections: ee_playbooks__active\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="playbook_collections"):
        ModelRouter(bad)
