"""Secret masking for model output, logs and events (ADR 0002 B7, B8).

`SecretRegistry` knows the actual credential values in play (including the previous
value after a rotation) and replaces them with `[REDACTED:<name>]`, longest first so a
secret that contains another is never half-masked. `StreamOutputMask` does the same for
streamed text, holding back just enough of the tail that a secret split across chunks
(`"sk-an"` + `"t-12345"`) is still caught before any of it is shown.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

MIN_SECRET_LENGTH = 6

SENSITIVE_HEADER_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "openai-api-key",
        "anthropic-api-key",
    }
)
_SENSITIVE_QUERY_KEYS = (
    "key", "api_key", "apikey", "token", "access_token", "refresh_token", "id_token",
    "secret", "client_secret", "password", "passwd", "sig", "signature", "auth",
)
_QUERY_RE = re.compile(
    r"([?&](?:" + "|".join(_SENSITIVE_QUERY_KEYS) + r")=)[^&#\s\"'<>]+",
    re.IGNORECASE,
)
_USERINFO_RE = re.compile(r"(\b[a-z][a-z0-9+.\-]*://[^:/@\s]+:)[^@/\s]+(@)", re.IGNORECASE)
REDACTED = "[redacted]"
_MAX_REDACT_TEXT = 4000
_SECRET_TOKEN_RE = re.compile(
    r"(sk-ant-[A-Za-z0-9_\-]{12,}|sk-or-[A-Za-z0-9_\-]{12,}|sk-[A-Za-z0-9_\-]{20,}"
    r"|AIza[0-9A-Za-z_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|(?i:bearer)\s+[A-Za-z0-9._\-]{16,})"
)


def redact(text: str, limit: int = _MAX_REDACT_TEXT) -> str:
    """Mask secrets and cap the length of stored text."""
    registry = active_secret_registry()
    cleaned = registry.mask_text(text) if registry is not None else text
    cleaned = _SECRET_TOKEN_RE.sub(REDACTED, cleaned)
    if "=" in cleaned or "@" in cleaned:
        cleaned = redact_url_query(cleaned)
    if len(cleaned) > limit:
        cleaned = cleaned[:limit] + " ...[truncated]"
    return cleaned


class SkipSecretMasking(BaseModel):
    """Mixin for models whose content must never be rewritten by `mask_model`."""


class SecretRegistry:
    """Known secret values (current and rotated) and their names."""

    def __init__(self) -> None:
        self._by_value: dict[str, str] = {}
        self._pattern: re.Pattern[str] | None = None
        self._lock = threading.Lock()

    def register(self, name: str, value: str | None) -> None:
        """Track `value` under `name`. Short values are ignored (too many false hits)."""
        text = str(value or "")
        if len(text) < MIN_SECRET_LENGTH:
            return
        with self._lock:
            self._by_value[text] = name  # a rotated name keeps its old value too
            ordered = sorted(self._by_value, key=len, reverse=True)
            self._pattern = re.compile("|".join(re.escape(v) for v in ordered))

    def register_env(self, environ: Mapping[str, str], names: list[str] | None = None) -> None:
        """Register credential-looking variables (`*_API_KEY`, `*_TOKEN`, `*_SECRET`, etc.)."""
        exact_names = {"AWS_ACCESS_KEY_ID", "DATABASE_URL"}
        suffixes = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD", "_PRIVATE_KEY")
        for key, value in environ.items():
            if names is not None and key not in names:
                continue
            upper = key.upper()
            if names is None and not (upper.endswith(suffixes) or upper in exact_names):
                continue
            self.register(key, value)

    @property
    def has_secrets(self) -> bool:
        return bool(self._by_value)

    @property
    def max_secret_len(self) -> int:
        return max((len(v) for v in self._by_value), default=0)

    def _finditer(self, text: str) -> list[re.Match[str]]:
        pattern = self._pattern
        return list(pattern.finditer(text)) if pattern is not None else []

    def mask_text(self, text: str) -> str:
        pattern = self._pattern
        if pattern is None or not text:
            return text
        return pattern.sub(lambda m: f"[REDACTED:{self._by_value[m.group(0)]}]", text)

    def mask_model(self, obj: Any) -> Any:
        """Recursively mask strings in dicts, lists, tuples and Pydantic models."""
        if not self.has_secrets:
            return obj
        if isinstance(obj, SkipSecretMasking):
            return obj
        if isinstance(obj, str):
            return self.mask_text(obj)
        if isinstance(obj, BaseModel):
            updates: dict[str, Any] = {}
            for field_name in type(obj).model_fields:
                updates[field_name] = self.mask_model(getattr(obj, field_name))
            return obj.model_copy(update=updates)
        if isinstance(obj, dict):
            return {k: self.mask_model(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.mask_model(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(self.mask_model(v) for v in obj)
        return obj


class StreamOutputMask:
    """Mask secrets in a stream of text chunks without ever leaking a partial secret."""

    def __init__(self, registry: SecretRegistry) -> None:
        self._registry = registry
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not self._registry.has_secrets:
            out, self._buf = self._buf + chunk, ""
            return out
        self._buf += chunk
        keep = self._registry.max_secret_len - 1
        cut = max(0, len(self._buf) - keep)
        for match in self._registry._finditer(self._buf):
            if match.start() < cut < match.end():
                cut = match.end()  # emit the complete (masked) secret rather than split it
        emit, self._buf = self._buf[:cut], self._buf[cut:]
        return self._registry.mask_text(emit)

    def flush(self) -> str:
        out, self._buf = self._registry.mask_text(self._buf), ""
        return out


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Copy of `headers` with credential-bearing values replaced."""
    return {
        k: (REDACTED if str(k).lower() in SENSITIVE_HEADER_NAMES else str(v))
        for k, v in headers.items()
    }


def redact_url_query(url_or_path: str) -> str:
    """Mask `?key=`, `?token=`-style query values and `user:pass@` in URLs."""
    text = _QUERY_RE.sub(lambda m: m.group(1) + REDACTED, url_or_path)
    return _USERINFO_RE.sub(lambda m: m.group(1) + REDACTED + m.group(2), text)


_ACTIVE: SecretRegistry | None = None


def set_active_secret_registry(registry: SecretRegistry | None) -> None:
    """Make `registry` the one `events.redact` consults (None to clear)."""
    global _ACTIVE
    _ACTIVE = registry


def active_secret_registry() -> SecretRegistry | None:
    return _ACTIVE


K = TypeVar("K")
V = TypeVar("V")


class TTLStateMap(Generic[K, V]):
    """Bounded map whose entries expire, for per-request stream state."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 1800.0,
        max_entries: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = max(1, int(max_entries))
        self._clock = clock
        self._items: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def set(self, key: K, value: V) -> None:
        with self._lock:
            self._items.pop(key, None)
            self._items[key] = (self._clock(), value)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def _fresh(self, stamp: float) -> bool:
        return self._clock() - stamp <= self.ttl_seconds

    def get(self, key: K) -> V | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            if not self._fresh(item[0]):
                self._items.pop(key, None)
                return None
            return item[1]

    def pop(self, key: K) -> V | None:
        with self._lock:
            item = self._items.pop(key, None)
        if item is None or not self._fresh(item[0]):
            return None
        return item[1]

    def reap(self) -> int:
        """Drop expired entries; return how many were removed."""
        with self._lock:
            stale = [k for k, (stamp, _) in self._items.items() if not self._fresh(stamp)]
            for key in stale:
                self._items.pop(key, None)
        return len(stale)


__all__ = [
    "MIN_SECRET_LENGTH",
    "REDACTED",
    "SENSITIVE_HEADER_NAMES",
    "SecretRegistry",
    "SkipSecretMasking",
    "StreamOutputMask",
    "TTLStateMap",
    "active_secret_registry",
    "redact",
    "redact_headers",
    "redact_url_query",
    "set_active_secret_registry",
]
