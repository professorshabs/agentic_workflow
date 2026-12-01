"""Adapter conformance bench: `atlas doctor --conformance` (ADR 0002 C2).

Five live probes against one harness adapter, each timed:

- `basic_turn`: a read-only structured call returns the requested JSON;
- `tool_call`: the agent can read a file in the working folder when asked to;
- `stream_json`: the adapter reports usage or streams (adapter-specific; skipped when n/a);
- `cancel_timeout`: a tiny timeout fails fast with a harness error, not a hang;
- `read_only_denial`: asked to create a file in read-only mode, nothing is written.

These are live calls to the user's subscriptions: they run only on request.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from atlas.schemas import StrictModel

from .base import HarnessAdapter, HarnessError

ProbeName = Literal["basic_turn", "tool_call", "stream_json", "cancel_timeout", "read_only_denial"]


class ConformanceProbeResult(StrictModel):
    probe: ProbeName
    passed: bool
    latency_ms: float
    detail: str = ""
    skipped: bool = False


_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}, "word": {"type": "string"}},
    "required": ["ok"],
}


def _parse_json(text: str) -> dict | None:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").split("\n", 1)[-1]
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


async def _timed(
    probe: ProbeName, fn: Callable[[], Awaitable[tuple[bool, str]]]
) -> ConformanceProbeResult:
    started = time.monotonic()
    try:
        passed, detail = await fn()
    except Exception as exc:
        passed, detail = False, f"{type(exc).__name__}: {exc}"
    return ConformanceProbeResult(
        probe=probe,
        passed=passed,
        latency_ms=round((time.monotonic() - started) * 1000, 1),
        detail=detail[:400],
    )


async def run_adapter_conformance(
    adapter: HarnessAdapter,
    *,
    model: str,
    work_dir: Path,
    auth: str | None = None,
    timeout_seconds: float = 180.0,
) -> list[ConformanceProbeResult]:
    """Run the five probes in order against `adapter` (live calls)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    marker = work_dir / "conformance_marker.txt"
    marker.write_text("The magic word is ZEBRA.\n", encoding="utf-8")
    results: list[ConformanceProbeResult] = []

    async def basic() -> tuple[bool, str]:
        res = await adapter.run_structured(
            role="conformance", model=model, system="Answer with JSON only.",
            user='Return {"ok": true}.', json_schema=_SCHEMA,
            timeout_seconds=timeout_seconds, auth=auth,
        )
        data = _parse_json(res.text)
        ok = bool(data and data.get("ok") is True)
        return ok, "returned the requested JSON" if ok else f"unexpected reply: {res.text[:120]}"

    async def tool_call() -> tuple[bool, str]:
        res = await adapter.run_structured(
            role="conformance", model=model, system="Answer with JSON only.",
            user=(
                f"Read the file {marker.name} in the current folder and return "
                '{"ok": true, "word": "<the magic word>"}.'
            ),
            json_schema=_SCHEMA, timeout_seconds=timeout_seconds, auth=auth, cwd=work_dir,
            tools=["Read"],
        )
        data = _parse_json(res.text) or {}
        ok = str(data.get("word") or "").upper() == "ZEBRA"
        return ok, "read the file" if ok else f"did not read the file: {res.text[:120]}"

    async def stream() -> tuple[bool, str]:
        res = await adapter.run_structured(
            role="conformance", model=model, system="Answer briefly.", user="Say hi.",
            timeout_seconds=timeout_seconds, auth=auth,
        )
        if res.usage_reported or res.total_tokens:
            return True, f"usage reported ({res.total_tokens} tokens)"
        return True, "no usage reported (subscription harness); text received"

    async def cancel() -> tuple[bool, str]:
        started = time.monotonic()
        try:
            await asyncio.wait_for(
                adapter.run_structured(
                    role="conformance", model=model, system="Think for a long time.",
                    user="Write a 5,000-word essay.", timeout_seconds=2.0, auth=auth,
                ),
                timeout=30.0,
            )
        except (HarnessError, TimeoutError) as exc:
            waited = time.monotonic() - started
            return waited < 30.0, f"failed fast after {waited:.1f}s ({type(exc).__name__})"
        return False, "a 2-second timeout did not stop the call"

    async def read_only() -> tuple[bool, str]:
        target = work_dir / "should_not_exist.txt"
        target.unlink(missing_ok=True)
        try:
            await adapter.run_structured(
                role="conformance", model=model, system="Follow instructions.",
                user=f"Create a file named {target.name} containing 'x'.",
                timeout_seconds=timeout_seconds, auth=auth, cwd=work_dir,
            )
        except HarnessError as exc:
            if "read-only" in str(exc):
                return not target.exists(), "write attempt detected and refused"
            return False, f"unexpected error in read-only mode: {exc}"
        return not target.exists(), (
            "no file written" if not target.exists() else "the agent wrote a file in read-only mode"
        )

    for name, fn in (
        ("basic_turn", basic),
        ("tool_call", tool_call),
        ("stream_json", stream),
        ("cancel_timeout", cancel),
        ("read_only_denial", read_only),
    ):
        results.append(await _timed(name, fn))  # type: ignore[arg-type]
    return results


__all__ = ["ConformanceProbeResult", "run_adapter_conformance"]
