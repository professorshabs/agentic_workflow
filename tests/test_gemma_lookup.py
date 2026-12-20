"""Gemma past the user's notes: `web_search` and `ask_cloud` (docs/GEMMA_LOOKUP_DESIGN.md).

No real harness or model: the Gemma loop and `ClaudeCodeAdapter.run_structured` are
stand-ins; the fake loop calls the tools the way Gemma would.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from atlas.engine.secrets import SecretRegistry
from atlas.harnesses.base import HarnessInvocationResult
from atlas.harnesses.claude_code import ClaudeCodeAdapter
from atlas.local_models import LocalModelCandidate
from atlas.router import ModelRouter
from atlas.tui import drivers as drivers_module
from atlas.tui.drivers import LocalGemmaDriver
from atlas.tui.tools import WorkspaceToolkit

MIN_CFG = (
    "roles:\n  parser: [m]\n  builder: [m]\n"
    "limits:\n  max_parallel_calls: 1\n  max_tokens: 100\n  timeout_seconds: 10\n"
)
CAND = LocalModelCandidate(
    provider="lm_studio", name="google/gemma-4-12b-qat", base_url="http://127.0.0.1:1234/v1"
)


def _router(tmp_path: Path, chat: str = "") -> ModelRouter:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(MIN_CFG + (f"chat:\n{chat}" if chat else ""), encoding="utf-8")
    return ModelRouter(cfg)


class Approvals:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[str, str, str]] = []

    async def __call__(self, action: str, title: str, preview: str) -> str:
        self.asked.append((action, title, preview))
        return self.answers.pop(0) if self.answers else "n"


def _reply(text: str, model: str = "haiku") -> HarnessInvocationResult:
    return HarnessInvocationResult(
        text=text,
        used_model=model,
        harness="claude_code",
        auth_mode="subscription",
        prompt_tokens=900,
        completion_tokens=100,
        total_tokens=1000,
    )


async def _turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, dict[str, Any]]],
    *,
    chat: str = "",
    approvals: Approvals | None = None,
    secrets: SecretRegistry | None = None,
    perms: str = "ask",
) -> tuple[Any, dict[str, Any], list[dict[str, Any]], WorkspaceToolkit]:
    """One Gemma turn whose model calls each `(tool, args)` in `calls`, in order."""
    seen: dict[str, Any] = {"results": []}
    sent: list[dict[str, Any]] = []

    async def fake_structured(self: Any, **kw: Any) -> HarnessInvocationResult:
        sent.append(kw)
        return _reply(f"About 1,800 km by road. Sources: https://example.org/{len(sent)}")

    async def fake_loop(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        seen["tools"] = [t["function"]["name"] for t in kwargs["tools"]]
        seen["system"] = kwargs["messages"][0]["content"]
        for name, args in calls:
            seen["results"].append(await kwargs["dispatch_tool"](name, json.dumps(args)))
        return "Done.", {}

    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", fake_structured)
    monkeypatch.setattr(drivers_module, "run_openai_tool_loop", fake_loop)
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    toolkit = WorkspaceToolkit(ws, permission_mode=perms, approval_cb=approvals or Approvals())
    res = await LocalGemmaDriver(
        candidate=CAND, router=_router(tmp_path, chat), secrets=secrets
    ).run_turn(
        user_text="what is the distance from Cape Town to Mbombela?",
        history=[],
        toolkit=toolkit,
        notify=lambda _m: None,
    )
    return res, seen, sent, toolkit


DISTANCE = ("web_search", {"query": "road distance Cape Town to Mbombela"})


async def test_gemma_gets_the_lookup_tools_and_is_told_the_notes_are_not_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _res, seen, sent, _tk = await _turn(tmp_path, monkeypatch, [])
    assert {"web_search", "ask_cloud"} <= set(seen["tools"])
    assert "isn't in your notes" in seen["system"]
    assert "`web_search`" in seen["system"] and "`ask_cloud`" in seen["system"]
    assert sent == []  # nothing goes to the cloud unless Gemma asks


async def test_lookups_off_still_lets_gemma_answer_from_general_knowledge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _res, seen, _sent, _tk = await _turn(tmp_path, monkeypatch, [], chat="  lookups: false\n")
    assert "web_search" not in seen["tools"] and "ask_cloud" not in seen["tools"]
    assert "isn't in your notes" in seen["system"]
    assert "`web_search`" not in seen["system"]


async def test_a_lookup_model_claude_code_cannot_run_offers_no_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _res, seen, _sent, _tk = await _turn(
        tmp_path, monkeypatch, [], chat="  lookup_model: neon-medium\n"
    )
    assert "web_search" not in seen["tools"]


async def test_web_search_asks_once_then_the_session_allows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvals = Approvals("web")
    res, seen, sent, toolkit = await _turn(
        tmp_path, monkeypatch, [DISTANCE, DISTANCE], approvals=approvals
    )
    assert len(approvals.asked) == 1
    action, title, preview = approvals.asked[0]
    assert action == "web_fetch" and "Claude Haiku" in title
    assert preview == "road distance Cape Town to Mbombela"
    assert toolkit.allow_web is True
    assert len(sent) == 2
    kw = sent[0]
    assert kw["model"] == "haiku" and kw["tools"] == ["WebSearch"]
    assert kw["replace_system_prompt"] is True
    assert kw["user"] == "road distance Cape Town to Mbombela"
    assert "1,800 km" in seen["results"][0] and "example.org/1" in seen["results"][0]
    lookups = [c for c in res.extra_calls if c.get("role") == "chat_lookup"]
    assert len(lookups) == 2 and lookups[0]["total_tokens"] == 1000


async def test_ask_cloud_sends_the_question_and_context_without_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = ("ask_cloud", {"question": "Which route is shorter?", "context": "N1 or N2"})
    _res, seen, sent, _tk = await _turn(tmp_path, monkeypatch, [call], approvals=Approvals("y"))
    assert sent[0]["tools"] == [] and "Which route is shorter?" in sent[0]["user"]
    assert "N1 or N2" in sent[0]["user"]
    assert sent[0]["system"] != ""  # its own short prompt, not Claude Code's
    assert "1,800 km" in seen["results"][0]


async def test_declined_lookup_calls_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _res, seen, sent, toolkit = await _turn(
        tmp_path, monkeypatch, [DISTANCE], approvals=Approvals("n")
    )
    assert sent == [] and seen["results"][0].startswith("Denied")
    assert toolkit.allow_web is False


async def test_lookups_work_in_read_only_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _res, _seen, sent, _tk = await _turn(
        tmp_path, monkeypatch, [DISTANCE], approvals=Approvals("y"), perms="read-only"
    )
    assert len(sent) == 1


async def test_secrets_never_reach_the_card_or_the_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = SecretRegistry()
    secrets.register("TOKEN", "sk-live-1234567890abcdef")
    approvals = Approvals("y")
    call = ("ask_cloud", {"question": "why does sk-live-1234567890abcdef fail?"})
    _res, _seen, sent, _tk = await _turn(
        tmp_path, monkeypatch, [call], approvals=approvals, secrets=secrets
    )
    assert "sk-live-1234567890abcdef" not in approvals.asked[0][2]
    assert "sk-live-1234567890abcdef" not in sent[0]["user"]


async def test_at_most_three_lookups_per_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _res, seen, sent, _tk = await _turn(
        tmp_path, monkeypatch, [DISTANCE] * 4, approvals=Approvals("web")
    )
    assert len(sent) == 3
    assert "limit" in seen["results"][3].lower()


async def test_an_empty_query_or_a_failed_lookup_is_reported_to_gemma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atlas.harnesses.base import HarnessError

    async def failing(self: Any, **kw: Any) -> HarnessInvocationResult:
        raise HarnessError("quota cooldown")

    seen: dict[str, Any] = {"results": []}

    async def fake_loop(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        for name, args in [("web_search", {"query": " "}), DISTANCE]:
            seen["results"].append(await kwargs["dispatch_tool"](name, json.dumps(args)))
        return "Done.", {}

    monkeypatch.setattr(ClaudeCodeAdapter, "run_structured", failing)
    monkeypatch.setattr(drivers_module, "run_openai_tool_loop", fake_loop)
    toolkit = WorkspaceToolkit(tmp_path, permission_mode="ask", approval_cb=Approvals("web"))
    await LocalGemmaDriver(candidate=CAND, router=_router(tmp_path)).run_turn(
        user_text="q", history=[], toolkit=toolkit, notify=lambda _m: None
    )
    assert seen["results"][0].startswith("Error")
    assert "quota cooldown" in seen["results"][1]


async def test_claude_command_line_for_a_web_search(tmp_path: Path) -> None:
    from atlas.harnesses.process_group import MockCLIRunner

    envelope = json.dumps({"type": "result", "result": "ok", "is_error": False})
    runner = MockCLIRunner(
        binaries={"claude": "/bin/claude"},
        responses=[(0, "2.1.332", ""), (0, "  --safe-mode", ""), (0, envelope, "")],
    )
    await ClaudeCodeAdapter(runner=runner).run_structured(
        role="lookup",
        model="haiku",
        system="Search.",
        user="q",
        tools=["WebSearch"],
        replace_system_prompt=True,
    )
    args = next(c for c in runner.calls if "-p" in c["args"])["args"]
    assert args[args.index("--tools") + 1] == "WebSearch"
    assert args[args.index("--allowedTools") + 1] == "WebSearch"
    with pytest.raises(ValueError, match="Bash"):
        await ClaudeCodeAdapter(runner=runner).run_structured(
            role="lookup", model="haiku", system="s", user="q", tools=["Bash"]
        )


def test_lookup_config_is_validated(tmp_path: Path) -> None:
    for bad, key in (("  lookups: maybe\n", "lookups"), ("  lookup_model: ''\n", "lookup_model")):
        with pytest.raises(ValueError, match=key):
            _router(tmp_path, bad)


def test_the_knowledge_block_says_it_is_only_the_notes() -> None:
    from atlas.knowledge import format_knowledge_block

    block = format_knowledge_block(["Note A: about logistics distance"])
    assert block.startswith("<RETRIEVED_KNOWLEDGE>")
    assert block.endswith("</RETRIEVED_KNOWLEDGE>")
    assert "only the user's own notes" in block


async def test_the_guarded_executor_lets_a_lookup_through_in_read_only_mode(
    tmp_path: Path,
) -> None:
    from atlas.engine.capabilities import resolve_model_capabilities
    from atlas.engine.tools import ToolCallRequest
    from atlas.tui.drivers import _guarded

    asked: list[str] = []

    async def lookup(kind: str, text: str, context: str) -> str:
        asked.append(f"{kind}:{text}")
        return "answer"

    toolkit = WorkspaceToolkit(tmp_path, permission_mode="read-only")
    toolkit.lookup_cb = lookup
    outcomes = await _guarded(toolkit).execute(
        [ToolCallRequest(id="1", name="web_search", arguments={"query": "distance"})],
        caps=resolve_model_capabilities(CAND.name, provider=CAND.provider),
    )
    assert asked == ["web_search:distance"] and outcomes[0].content == "answer"
    toolkit.lookup_cb = None
    assert "not available" in await toolkit.dispatch("ask_cloud", '{"question": "q"}')
