"""Vendor quota cooldown circuit-breaker and parallel `agy` concurrency cap (P1.10)."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import AsyncIterator

# `\b429\b`, not `429`: a bare 429 also matches inside session UUIDs and line numbers.
_QUOTA_ERROR_RE = re.compile(
    r"(individual quota reached|quota reached|rate[- ]?limit(?:ed)?|too many requests|\b429\b|"
    r"usage limit reached|5-?hour limit|weekly limit)",
    re.IGNORECASE,
)


class VendorQuotaGuard:
    """Stop calling a harness vendor until cooldown expires after a quota/rate-limit failure."""

    def __init__(self) -> None:
        self._cooldowns: dict[str, tuple[float, str]] = {}

    def record_quota_error(
        self, vendor: str, message: str, *, cooldown_seconds: float = 300.0
    ) -> bool:
        """Record a quota failure if `message` looks like a vendor limit; return True if matched."""
        if not _QUOTA_ERROR_RE.search(message or ""):
            return False
        self._cooldowns[vendor] = (
            time.monotonic() + max(1.0, float(cooldown_seconds)),
            (message or "quota reached").strip()[:200],
        )
        return True

    def record_cooldown(
        self, vendor: str, reason: str, *, cooldown_seconds: float = 300.0
    ) -> None:
        """Start a cooldown for a failure already known to be a quota or rate limit."""
        self._cooldowns[vendor] = (
            time.monotonic() + max(1.0, float(cooldown_seconds)),
            (reason or "rate limited").strip()[:200],
        )

    def is_in_cooldown(self, vendor: str) -> str | None:
        """Return reason string if `vendor` is currently in cooldown, else None."""
        entry = self._cooldowns.get(vendor)
        if entry is None:
            return None
        until, reason = entry
        if time.monotonic() >= until:
            self._cooldowns.pop(vendor, None)
            return None
        return reason

    def clear(self, vendor: str | None = None) -> None:
        if vendor is None:
            self._cooldowns.clear()
        else:
            self._cooldowns.pop(vendor, None)


DEFAULT_QUOTA_GUARD = VendorQuotaGuard()

_AGY_SEMAPHORES: dict[tuple[int, int], asyncio.Semaphore] = {}


@contextlib.asynccontextmanager
async def agy_concurrency_slot(max_parallel: int = 2) -> AsyncIterator[None]:
    """Limit concurrent local `agy` CLI invocations per event loop to reduce burst bans."""
    limit = max(1, int(max_parallel))
    key = (id(asyncio.get_running_loop()), limit)
    sem = _AGY_SEMAPHORES.get(key)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        _AGY_SEMAPHORES[key] = sem
    async with sem:
        yield


__all__ = ["DEFAULT_QUOTA_GUARD", "VendorQuotaGuard", "agy_concurrency_slot"]
