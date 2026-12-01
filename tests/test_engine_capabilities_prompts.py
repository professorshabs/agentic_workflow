"""Model capabilities, error classification and the cache-tiered prompt registry (A4, A8)."""

from __future__ import annotations

import json

import httpx
import pytest

from atlas.engine.capabilities import (
    get_ollama_api_url,
    is_budget_exceeded_error,
    is_context_window_exceeded,
    is_prompt_cache_too_small,
    is_transient_http_error,
    resolve_model_capabilities,
    translate_ollama_error,
)
from atlas.engine.prompts import (
    CacheTier,
    CallableSection,
    PromptRegistry,
    TextSection,
    apply_anthropic_cache_control,
    create_registry,
    normalize_assistant_tool_calls,
    normalize_tool_call_arguments,
)
from atlas.local_models import LocalModelCandidate, run_tool_smoke_check


@pytest.mark.parametrize(
    "model",
    ["claude-sonnet-4-5", "anthropic/claude-opus-5-5", "openrouter/anthropic/claude-sonnet-5"],
)
def test_claude_models_get_no_local_aliases(model):
    caps = resolve_model_capabilities(model)
    assert caps.apply_local_arg_aliases is False
    assert caps.truncate_after_chars == 40_000
    assert caps.max_context_tokens == 200_000


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("google/gemma-4-12b-qat", "lm_studio"),
        ("gemma4:12b", "ollama"),
        ("ollama_chat/gemma4:12b", ""),
        ("mlx-community/gemma-4-12b-4bit", "mlx"),
        ("google/gemma-4-12b-qat", ""),
    ],
)
def test_local_gemma_models_get_aliases_and_small_truncation(model, provider):
    caps = resolve_model_capabilities(model, provider=provider)
    assert caps.apply_local_arg_aliases is True
    assert caps.truncate_after_chars == 12_000
    assert caps.supports_vision is True
    assert caps.omit_temperature is False


def test_anthropic_cache_control_only_for_first_party_anthropic():
    assert resolve_model_capabilities("anthropic/claude-sonnet-5").apply_anthropic_cache_control
    assert not resolve_model_capabilities(
        "openrouter/anthropic/claude-sonnet-5"
    ).apply_anthropic_cache_control
    assert not resolve_model_capabilities("claude-sonnet-5").apply_anthropic_cache_control


@pytest.mark.parametrize("model", ["o3-mini", "openai/o4-mini", "gpt-5.1", "openai/gpt-5"])
def test_openai_reasoning_models_drop_temperature_and_use_max_completion_tokens(model):
    caps = resolve_model_capabilities(model)
    assert caps.omit_temperature and caps.is_thinking_model
    assert caps.sampling_kwargs(0.0) == {}
    assert caps.token_limit_kwargs(512) == {"max_completion_tokens": 512}


def test_gpt_41_uses_max_completion_tokens_but_keeps_temperature():
    caps = resolve_model_capabilities("openai/gpt-4.1")
    assert caps.uses_max_completion_tokens and not caps.omit_temperature
    assert caps.sampling_kwargs() == {"temperature": 0.2}


def test_local_thinking_models_keep_reasoning_content():
    caps = resolve_model_capabilities("qwen3:14b", provider="ollama")
    assert caps.is_thinking_model and caps.preserve_reasoning_content
    assert caps.token_limit_kwargs(100) == {"max_tokens": 100}


@pytest.mark.parametrize(
    "message",
    [
        "This model's maximum context length is 8192 tokens",
        "litellm.ContextWindowExceededError: blah",
        "prompt is too long: 210000 tokens > 200000 maximum",
        "The input token count (1200000) exceeds the maximum number of tokens allowed",
        "the request exceeds the available context size, try increasing it",
        "Trying to keep the first 9000 tokens when context the overflows",
    ],
)
def test_context_overflow_is_recognised_across_providers(message):
    assert is_context_window_exceeded(message)
    assert not is_transient_http_error(None, message)


def test_transient_and_budget_classification():
    assert is_transient_http_error(429)
    assert is_transient_http_error(503)
    assert not is_transient_http_error(400, "bad request")
    assert is_transient_http_error(None, httpx.ReadTimeout("read timed out"))
    assert is_transient_http_error(None, "Anthropic is overloaded")
    assert not is_transient_http_error(None, "invalid api key")
    assert is_budget_exceeded_error("You exceeded your current quota")
    assert is_budget_exceeded_error("Your credit balance is too low")
    assert not is_transient_http_error(None, "Budget exceeded: timeout soon")
    assert is_prompt_cache_too_small("block is below the minimum cacheable size")


def test_ollama_api_url_from_openai_base():
    assert get_ollama_api_url("http://localhost:11434/v1", "tags") == (
        "http://localhost:11434/api/tags"
    )
    assert get_ollama_api_url("http://localhost:11434/", "/api/show") == (
        "http://localhost:11434/api/show"
    )


def test_translate_ollama_errors_are_actionable():
    refused = translate_ollama_error(
        httpx.ConnectError("[Errno 61] Connection refused"), base_url="http://localhost:11434"
    )
    assert "ollama serve" in refused and "localhost:11434" in refused
    missing = translate_ollama_error(
        RuntimeError('model "gemma4:12b" not found, try pulling it first'), model="gemma4:12b"
    )
    assert "ollama pull gemma4:12b" in missing
    oom = translate_ollama_error(RuntimeError("500: failed to allocate buffer"), model="m")
    assert "out of memory" in oom and "ollama stop" in oom
    other = translate_ollama_error(RuntimeError("weird"), model="m")
    assert other.startswith("Ollama error: weird")


def test_registry_freezes_dynamic_block_after_turn_zero():
    calls = {"n": 0}

    def env(ctx):
        calls["n"] += 1
        return f"date: {ctx['date']}"

    reg = PromptRegistry()
    reg.register(TextSection("role", "You build apps."))
    reg.register(CallableSection("env", env))
    reg.register(TextSection("rules", "Run tests.", when=lambda ctx: ctx.get("rules", True)))

    first = reg.render_blocks({"date": "2026-11-30"})
    second = reg.render_blocks({"date": "2026-12-01"})
    assert first == second == ("You build apps.\n\nRun tests.", "date: 2026-11-30")
    assert calls["n"] == 1
    reg.refresh()
    assert reg.render_blocks({"date": "2026-12-01"})[1] == "date: 2026-12-01"
    assert reg.render({"rules": False}).startswith("You build apps.\n\ndate:")
    with pytest.raises(ValueError):
        reg.register(TextSection("role", "again"))
    assert reg.names == ["role", "env", "rules"]
    assert CacheTier.STATIC.value == "static"


def test_create_registry_kinds():
    reg = create_registry("build")
    static, dynamic = reg.render_blocks({"workspace": "/w", "date": "d", "platform": "Darwin"})
    assert "builder" in static
    assert "workspace: /w" in dynamic and "platform: Darwin" in dynamic
    with pytest.raises(ValueError):
        create_registry("nope")


def test_tool_call_arguments_are_canonical():
    assert normalize_tool_call_arguments('{ "b": 1, "a": [1, 2] }') == '{"a":[1,2],"b":1}'
    assert normalize_tool_call_arguments({"z": "é", "a": None}) == '{"a":null,"z":"é"}'
    assert normalize_tool_call_arguments("not json") == "not json"
    assert normalize_tool_call_arguments(None) == "{}"
    msg = {
        "role": "assistant",
        "tool_calls": [{"id": "1", "function": {"name": "x", "arguments": '{"b":1, "a":2}'}}],
    }
    fixed = normalize_assistant_tool_calls(msg)
    assert fixed["tool_calls"][0]["function"]["arguments"] == '{"a":2,"b":1}'
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"b":1, "a":2}'


def test_anthropic_cache_control_marks_three_breakpoints():
    payload = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ],
        "tools": [{"name": "a"}, {"name": "b"}],
    }
    caps = resolve_model_capabilities("anthropic/claude-sonnet-5")
    out = apply_anthropic_cache_control(payload, caps)
    assert out["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert out["messages"][1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert out["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in out["tools"][0]
    assert payload["messages"][0]["content"] == "sys"  # input untouched
    local = resolve_model_capabilities("gemma4:12b", provider="ollama")
    assert apply_anthropic_cache_control(payload, local) is payload


async def test_smoke_check_omits_temperature_for_reasoning_models(monkeypatch):
    seen: list[dict] = []

    async def fake_post(self, url, json=None, **kw):  # noqa: A002
        seen.append(json)
        body = {
            "choices": [
                {"message": {"tool_calls": [{"function": {"name": "ping", "arguments": "{}"}}]}}
            ]
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    for name, expect_temp in (("gemma4:12b", True), ("o3-mini", False)):
        cand = LocalModelCandidate(provider="ollama", name=name, base_url="http://x/v1")
        ok, _ = await run_tool_smoke_check(cand)
        assert ok
        assert ("temperature" in seen[-1]) is expect_temp
        if expect_temp:
            assert seen[-1]["temperature"] == 0.0
    assert json.dumps(seen)  # payloads stay JSON-serializable


async def test_smoke_check_explains_a_refused_ollama_connection(monkeypatch):
    async def refuse(self, url, json=None, **kw):  # noqa: A002
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "post", refuse)
    cand = LocalModelCandidate(provider="ollama", name="gemma4:12b", base_url="http://x/v1")
    ok, detail = await run_tool_smoke_check(cand)
    assert not ok and "ollama serve" in detail
