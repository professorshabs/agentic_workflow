"""Gemma past the user's notes: `web_search` and `ask_cloud` (docs/GEMMA_LOOKUP_DESIGN.md).

When Qdrant and Obsidian don't answer, Gemma may search the web or ask a cloud model one
question. Both run one `claude -p` with Atlas's own short system prompt (`--system-prompt`,
default model Haiku, `chat.lookup_model`): `web_search` with Claude Code's `WebSearch` tool
only, `ask_cloud` with no tools. The user approves the first lookup of a session on the web
approval card (`w` allows the rest); at most `MAX_LOOKUPS_PER_MESSAGE` per message.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from atlas.engine.secrets import SecretRegistry
from atlas.engine.truncate import wrap_untrusted_tool_result
from atlas.harnesses.claude_code import ClaudeCodeAdapter

from .models import format_model_display, resolve_harness_model

MAX_LOOKUPS_PER_MESSAGE = 3
QUERY_MAX_CHARS = 2_000
CONTEXT_MAX_CHARS = 6_000

# Behaviour code, paid for on every lookup: keep it short.
WEB_SEARCH_SYSTEM = """\
Search the web to answer the question. Reply in a few sentences with the answer and the \
figures that matter, then a line "Sources:" with the URLs you used. Say plainly when the \
sources disagree or you found nothing reliable."""

ASK_CLOUD_SYSTEM = """\
Answer the question from a local assistant briefly and accurately. Use the context when it \
is given. Say plainly what you are unsure of."""


def lookup_model_id(chat_cfg: dict[str, Any] | None) -> str | None:
    """The Claude Code model id behind the lookups, or `None` when they are off (or the
    configured model isn't a Claude Code model)."""
    cfg = chat_cfg or {}
    if cfg.get("lookups", True) is False:
        return None
    spec = resolve_harness_model(str(cfg.get("lookup_model") or "haiku"))
    if spec is None or spec[0] != "claude_code":
        return None
    return spec[1]


def _cap(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " […]"


class CloudLookup:
    """`WorkspaceToolkit.lookup_cb` for one Gemma message: approval, limit, call, usage."""

    def __init__(
        self,
        *,
        model: str,
        confirm: Callable[[str, str], Any],
        record: Callable[[Any], None],
        adapter: ClaudeCodeAdapter | None = None,
        secrets: SecretRegistry | None = None,
    ) -> None:
        self.model = model
        self.label = format_model_display(model)
        self._confirm = confirm
        self._record = record
        self._adapter = adapter or ClaudeCodeAdapter()
        self._mask = secrets.mask_text if secrets is not None else (lambda text: text)
        self.used = 0

    async def __call__(self, kind: str, text: str, context: str = "") -> str:
        text, context = self._mask(text.strip()), self._mask(context.strip())
        if not text:
            what = "query" if kind == "web_search" else "question"
            return f"Error: '{what}' must not be empty."
        if self.used >= MAX_LOOKUPS_PER_MESSAGE:
            return (
                f"Lookup limit reached ({MAX_LOOKUPS_PER_MESSAGE} per message). Answer with "
                "what you have and say what is still unknown."
            )
        web = kind == "web_search"
        title = (
            f"Search the web with {self.label} (cloud)"
            if web
            else f"Ask {self.label} (cloud) this question"
        )
        if not await self._confirm(title, text):
            return f"Denied: the user declined the {'web search' if web else 'cloud question'}."
        self.used += 1
        user = _cap(text, QUERY_MAX_CHARS)
        if context:
            user += "\n\nCONTEXT:\n" + _cap(context, CONTEXT_MAX_CHARS)
        try:
            res = await self._adapter.run_structured(
                role="lookup",
                model=self.model,
                system=WEB_SEARCH_SYSTEM if web else ASK_CLOUD_SYSTEM,
                user=user,
                tools=["WebSearch"] if web else [],
                replace_system_prompt=True,
                auth="subscription",
                max_budget_usd=0.25,
                timeout_seconds=150.0,
            )
        except Exception as exc:
            return f"Error: the {'web search' if web else 'cloud question'} failed: {exc}"
        self._record(res)
        source = "web_search" if web else "ask_cloud"
        return wrap_untrusted_tool_result(
            f"{self.label} ({'web search' if web else 'no web'}):\n{res.text.strip()}",
            source=source,
        )
