"""Quota window parsing and progress-bar formatting for `/usage`."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from atlas.harnesses.antigravity import _antigravity_env


@dataclass(frozen=True)
class QuotaWindow:
    """Normalized usage / rate-limit window from a harness provider."""

    provider: str
    label: str
    pct: float
    resets_at: str = ""
    detail: str = ""


def format_usage_bar(pct: float, width: int = 20, *, unicode: bool = True) -> str:
    """Render a clamped `[0, 100]` progress bar string."""
    clamped = max(0.0, min(100.0, float(pct)))
    filled = int(round((clamped / 100.0) * max(1, width)))
    empty = max(0, width - filled)
    fill_ch = "█" if unicode else "#"
    empty_ch = "░" if unicode else "-"
    return f"{fill_ch * filled}{empty_ch * empty} {clamped:5.1f}%"


def _coerce_pct(entry: dict[str, Any]) -> float | None:
    for key in ("pct", "percent", "used_pct", "used_percent", "utilization"):
        val = entry.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            if key == "utilization" and fval <= 1.0:
                return round(fval * 100.0, 1)
            return round(fval, 1)
    used = entry.get("used")
    limit = entry.get("limit") or entry.get("total")
    if (
        isinstance(used, (int, float))
        and not isinstance(used, bool)
        and isinstance(limit, (int, float))
        and not isinstance(limit, bool)
        and float(limit) > 0
    ):
        return round((float(used) / float(limit)) * 100.0, 1)
    rem = entry.get("remainingFraction")
    if isinstance(rem, (int, float)) and not isinstance(rem, bool):
        frac = max(0.0, min(1.0, float(rem)))
        return round((1.0 - frac) * 100.0, 1)
    return None


def parse_agy_usage_json(raw: str) -> list[QuotaWindow]:
    """Parse `agy usage --json` output into `QuotaWindow` objects (tolerant of shapes)."""
    text = raw.strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []

    rows: list[tuple[str, dict[str, Any]]] = []
    if isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            if isinstance(item, dict):
                label = str(
                    item.get("label") or item.get("model") or item.get("name") or f"win-{idx}"
                )
                rows.append((label, item))
    elif isinstance(parsed, dict):
        items = parsed.get("quotas") or parsed.get("windows") or parsed.get("models")
        if isinstance(items, list):
            for idx, item in enumerate(items):
                if isinstance(item, dict):
                    label = str(
                        item.get("label")
                        or item.get("model")
                        or item.get("name")
                        or f"win-{idx}"
                    )
                    rows.append((label, item))
        elif isinstance(items, dict):
            for k, v in items.items():
                if isinstance(v, dict):
                    rows.append((str(k), v))
        else:
            for k, v in parsed.items():
                if isinstance(v, dict) and _coerce_pct(v) is not None:
                    rows.append((str(k), v))

    windows: list[QuotaWindow] = []
    for label, entry in rows:
        pct = _coerce_pct(entry)
        if pct is None:
            continue
        windows.append(
            QuotaWindow(
                provider="agy",
                label=label,
                pct=max(0.0, min(100.0, pct)),
                resets_at=str(entry.get("resets_at") or entry.get("resetTime") or ""),
                detail=str(entry.get("window") or entry.get("period") or ""),
            )
        )
    return windows


async def fetch_agy_usage(*, timeout: float = 5.0) -> list[QuotaWindow]:
    """Best-effort query of `agy usage --json`; returns `[]` if unavailable or unsupported."""
    binary = shutil.which("agy")
    if not binary:
        return []
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            "usage",
            "--json",
            env=_antigravity_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (OSError, TimeoutError):
        return []
    if proc.returncode != 0:
        return []
    return parse_agy_usage_json(stdout_b.decode("utf-8", errors="replace"))


_RATE_LIMIT_RE = re.compile(
    r"(?:\b429\b|rate[ _-]?limit|quota\s+exceeded|too\s+many\s+requests|resource_exhausted)",
    re.IGNORECASE,
)
_RESET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(resets?\s+(?:at|in)\s+[^\n,.;]+)", re.IGNORECASE),
    re.compile(r"(try\s+again\s+in\s+[^\n,.;]+)", re.IGNORECASE),
    re.compile(r"(retry[- ]after[:\s]+[^\n,.;]+)", re.IGNORECASE),
    re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)"),
)


def parse_rate_limit_error(text: str, *, provider: str = "claude") -> QuotaWindow | None:
    """Parse a 429 / rate-limit error message into a `QuotaWindow`, or None."""
    msg = (text or "").strip()
    if not msg or not _RATE_LIMIT_RE.search(msg):
        return None
    reset_hint = ""
    for pat in _RESET_PATTERNS:
        match = pat.search(msg)
        if match:
            reset_hint = match.group(1).strip()
            break
    return QuotaWindow(
        provider=provider,
        label="rate_limit",
        pct=100.0,
        resets_at=reset_hint,
        detail="429",
    )


def high_usage_warning(
    windows: Mapping[str, QuotaWindow] | Sequence[QuotaWindow],
    *,
    threshold: float = 80.0,
) -> str | None:
    """Return a compact toolbar warning when any known window reaches `threshold`."""
    items = list(windows.values()) if isinstance(windows, Mapping) else list(windows)
    hot = [w for w in items if w.pct >= threshold]
    if not hot:
        return None
    top = max(hot, key=lambda w: w.pct)
    return f"quota {int(round(min(100.0, top.pct)))}%"


__all__ = [
    "QuotaWindow",
    "fetch_agy_usage",
    "format_usage_bar",
    "high_usage_warning",
    "parse_agy_usage_json",
    "parse_rate_limit_error",
]
