"""Secret registry, stream masking, header/query redaction and the TTL map (B7, B8)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from atlas.engine.secrets import (
    SecretRegistry,
    SkipSecretMasking,
    StreamOutputMask,
    TTLStateMap,
    redact_headers,
    redact_url_query,
    set_active_secret_registry,
)
from atlas.events import _clean, redact

KEY = "sk-ant-12345-abcdefghijklmnop"


@pytest.fixture
def registry() -> SecretRegistry:
    reg = SecretRegistry()
    reg.register("ANTHROPIC_API_KEY", KEY)
    reg.register("SHORT", "abc")  # ignored: too short
    return reg


def test_mask_text_longest_first_and_rotation(registry):
    registry.register("INNER", "sk-ant-12345")  # a prefix of KEY
    assert registry.mask_text(f"key={KEY}") == "key=[REDACTED:ANTHROPIC_API_KEY]"
    assert registry.mask_text("x sk-ant-12345 y") == "x [REDACTED:INNER] y"
    registry.register("ANTHROPIC_API_KEY", "sk-ant-NEWVALUE-999999")
    assert "[REDACTED:ANTHROPIC_API_KEY]" in registry.mask_text(KEY)  # old value still masked
    assert registry.mask_text("abc") == "abc"
    assert registry.max_secret_len == len(KEY)


def test_register_env_picks_credential_names():
    reg = SecretRegistry()
    reg.register_env({"OPENROUTER_API_KEY": "sk-or-123456789", "HOME": "/Users/someone"})
    assert reg.mask_text("sk-or-123456789 /Users/someone") == (
        "[REDACTED:OPENROUTER_API_KEY] /Users/someone"
    )


def test_mask_model_recurses_and_respects_skip(registry):
    class Payload(BaseModel):
        text: str
        items: list[str]

    class Raw(SkipSecretMasking):
        text: str

    masked = registry.mask_model({"a": [KEY, (KEY,)], "m": Payload(text=KEY, items=[KEY])})
    assert masked["a"][0] == "[REDACTED:ANTHROPIC_API_KEY]"
    assert masked["a"][1] == ("[REDACTED:ANTHROPIC_API_KEY]",)
    assert masked["m"].items == ["[REDACTED:ANTHROPIC_API_KEY]"]
    raw = Raw(text=KEY)
    assert registry.mask_model(raw) is raw
    assert SecretRegistry().mask_model({"a": KEY}) == {"a": KEY}


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 64])
def test_stream_mask_never_leaks_a_split_secret(registry, chunk_size):
    text = f"start {KEY} middle {KEY}{KEY} end"
    mask = StreamOutputMask(registry)
    pieces = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    emitted = [mask.feed(p) for p in pieces]
    emitted.append(mask.flush())
    joined = "".join(emitted)
    assert joined == registry.mask_text(text)
    for prefix_len in range(4, len(KEY) + 1):
        assert KEY[:prefix_len] not in joined
        assert all(KEY[:prefix_len] not in piece for piece in emitted)


def test_stream_mask_passthrough_without_secrets():
    mask = StreamOutputMask(SecretRegistry())
    assert mask.feed("hello ") == "hello "
    assert mask.feed("world") == "world"
    assert mask.flush() == ""


def test_redact_headers_and_query():
    headers = {"Authorization": "Bearer abc", "X-Goog-Api-Key": "k", "Accept": "json"}
    assert redact_headers(headers) == {
        "Authorization": "[redacted]",
        "X-Goog-Api-Key": "[redacted]",
        "Accept": "json",
    }
    url = "https://api.example.com/v1/m?key=AIzaXYZ&alt=sse&token=t0k#frag"
    assert redact_url_query(url) == (
        "https://api.example.com/v1/m?key=[redacted]&alt=sse&token=[redacted]#frag"
    )
    assert redact_url_query("https://bob:hunter2@host/x") == "https://bob:[redacted]@host/x"
    assert redact_url_query("/api/events?after=3") == "/api/events?after=3"


def test_events_redact_uses_the_active_registry_and_url_rules(registry):
    custom = "custom-secret-value-xyz"
    registry.register("CUSTOM", custom)
    set_active_secret_registry(registry)
    try:
        out = redact(f"calling https://h/x?api_key=zzz with {custom}")
        assert "[REDACTED:CUSTOM]" in out and "api_key=[redacted]" in out
        assert custom not in out
        cleaned = _clean({"headers": {"Authorization": "Bearer x", "Accept": "a"}})
        assert cleaned["headers"] == {"Authorization": "[redacted]", "Accept": "a"}
    finally:
        set_active_secret_registry(None)
    assert redact(custom) == custom  # no registry: only shape-based masking


def test_ttl_state_map_expires_and_bounds():
    now = [0.0]
    ttl: TTLStateMap[str, int] = TTLStateMap(ttl_seconds=10, max_entries=2, clock=lambda: now[0])
    ttl.set("a", 1)
    ttl.set("b", 2)
    ttl.set("c", 3)  # evicts the oldest
    assert ttl.get("a") is None and len(ttl) == 2
    now[0] = 5
    assert ttl.get("b") == 2
    now[0] = 11
    assert ttl.get("b") is None
    ttl.set("d", 4)
    now[0] = 30
    assert ttl.reap() == 2 and len(ttl) == 0
    ttl.set("e", 5)
    assert ttl.pop("e") == 5 and ttl.pop("e") is None


def test_mask_model_preserves_nested_skip_and_register_env_broadened():
    class Raw(SkipSecretMasking):
        text: str

    class Outer(BaseModel):
        secret: str
        raw: Raw

    reg = SecretRegistry()
    reg.register_env(
        {
            "DB_PASSWORD": "pw-super-secret-value",
            "DATABASE_URL": "postgres://u:secretpass@db/app",
            "AWS_ACCESS_KEY_ID": "AKIAIOSFODNN7EXAMPLE",
        }
    )
    out = reg.mask_model(
        Outer(secret="pw-super-secret-value", raw=Raw(text="AKIAIOSFODNN7EXAMPLE"))
    )
    assert out.secret == "[REDACTED:DB_PASSWORD]"
    assert isinstance(out.raw, Raw)
    assert out.raw.text == "AKIAIOSFODNN7EXAMPLE"
    assert "[REDACTED:DATABASE_URL]" in reg.mask_text("url=postgres://u:secretpass@db/app")


async def test_transports_and_trajectory_mask_final_response_and_logs(tmp_path):
    import json
    from types import SimpleNamespace

    import httpx

    from atlas.engine.capabilities import resolve_model_capabilities
    from atlas.engine.trajectory import TrajectoryLog
    from atlas.engine.transport import LiteLLMTransport, OpenAICompatTransport

    reg = SecretRegistry()
    reg.register("API_KEY", KEY)
    caps = resolve_model_capabilities("gemma4:12b", provider="ollama")

    # Non-streaming OpenAICompatTransport response masks content & reasoning_content.
    def json_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": f"token {KEY}", "reasoning_content": f"think {KEY}"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    transport = OpenAICompatTransport("http://local/v1", "gemma4:12b", secrets=reg)
    transport._client = httpx.AsyncClient(transport=httpx.MockTransport(json_handler))
    deltas: list[str] = []
    resp = await transport.complete([], [], caps=caps, on_text_delta=deltas.append)
    await transport.aclose()
    assert KEY not in "".join(deltas) and KEY not in resp.content
    assert KEY not in (resp.reasoning_content or "")
    assert "[REDACTED:API_KEY]" in resp.content

    # SSE streaming OpenAICompatTransport masks split secret in final TransportResponse too.
    half = len(KEY) // 2
    sse_chunk_two = (
        f'data: {{"choices": [{{"delta": {{"content": "{KEY[half:]} b"}}, '
        '"finish_reason": "stop"}]}\n\n'
    )
    sse_body = (
        f'data: {{"choices": [{{"delta": {{"content": "a {KEY[:half]}"}}}}]}}\n\n'
        + sse_chunk_two
        + "data: [DONE]\n\n"
    ).encode()
    sse_transport = OpenAICompatTransport("http://local/v1", "gemma4:12b", secrets=reg)
    sse_transport._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse_body
            )
        )
    )
    sse_deltas: list[str] = []
    sse_resp = await sse_transport.complete([], [], caps=caps, on_text_delta=sse_deltas.append)
    await sse_transport.aclose()
    assert KEY not in "".join(sse_deltas) and KEY not in sse_resp.content
    assert "[REDACTED:API_KEY]" in sse_resp.content

    # LiteLLMTransport masks both deltas and returned TransportResponse.
    async def fake_acompletion(**_kw):
        msg = SimpleNamespace(content=f"out {KEY}", reasoning_content=f"r {KEY}", tool_calls=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage={"prompt_tokens": 1, "completion_tokens": 1},
            model="openrouter/x",
        )

    lit = LiteLLMTransport("openrouter/x", completion_fn=fake_acompletion, secrets=reg)
    lit_deltas: list[str] = []
    lit_resp = await lit.complete([], [], caps=caps, on_text_delta=lit_deltas.append)
    assert KEY not in "".join(lit_deltas) and KEY not in lit_resp.content
    assert KEY not in (lit_resp.reasoning_content or "")

    # TrajectoryLog redacts registered secrets, query secrets, and sensitive headers.
    tpath = tmp_path / "traj.jsonl"
    log = TrajectoryLog(tpath, secrets=reg)
    log.append(
        "tool_result",
        {
            "content": f"seen {KEY} and https://h/x?api_key=supersecret123",
            "headers": {"Authorization": "Bearer topsecretvalue"},
        },
    )
    raw_disk = tpath.read_text(encoding="utf-8")
    assert KEY not in raw_disk and "supersecret123" not in raw_disk
    assert "topsecretvalue" not in raw_disk
    loaded = json.loads(raw_disk.splitlines()[0])["payload"]
    assert "[REDACTED:API_KEY]" in loaded["content"]
    assert loaded["headers"]["Authorization"] == "[redacted]"
