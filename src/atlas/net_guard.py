"""Shared loopback HTTP guard for Atlas's local servers (ADR 0002 D1).

The agy `/chat/completions` shaping proxy (and any future local server) listens on
127.0.0.1. A page open in the user's browser can still reach it through DNS rebinding or a
forged request, so every request must prove it is a same-host loopback request before it
is served:

- exactly one `Host` header, naming 127.0.0.1 or localhost on our port;
- no `Origin` header, or exactly one naming that same host;
- a peer address on the loopback interface, when known;
- an origin-form request target (`/path?query`) with no control characters.

`HTTPMessage.get()` silently returns only the first of several same-named headers, so this
module always reads them with `get_all()`.
"""

from __future__ import annotations

import email.message
from typing import Final

MAX_PROXY_BODY_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB

_LOOPBACK_PEERS: Final[frozenset[str]] = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


class RequestBodyTooLargeError(ValueError):
    """A request body exceeded the configured byte cap."""

    def __init__(self, limit: int, *, received: int | None = None) -> None:
        self.limit = limit
        self.received = received
        detail = f" (got {received} bytes)" if received is not None else ""
        super().__init__(f"Request body is larger than {limit} bytes{detail}.")


def is_safe_request_target(target: str) -> bool:
    """True for an origin-form target such as `/api/events?after=3`.

    Rejects absolute-form (`http://evil/x`), protocol-relative (`//evil/x`) and
    authority-form targets, backslash tricks, and any control or null character.
    """
    if not isinstance(target, str) or not target.startswith("/"):
        return False
    if target.startswith("//") or target.startswith("/\\"):
        return False
    return not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target)


def raw_request_target(requestline: str, fallback: str) -> str:
    """The request target exactly as the client sent it.

    `BaseHTTPRequestHandler` rewrites a leading `//` to `/` before setting `self.path`,
    which would hide a protocol-relative target from `is_safe_request_target`. Reading
    the raw request line keeps that check honest; a non-empty malformed line fails closed.
    """
    raw = str(requestline or "")
    if not raw.strip():
        return fallback
    parts = raw.split(" ")
    return parts[1] if len(parts) >= 3 and parts[1] else ""


def _allowed_hosts(port: int) -> frozenset[str]:
    return frozenset({f"127.0.0.1:{port}", f"localhost:{port}"})


def is_local_client_request(
    *,
    headers: email.message.Message,
    port: int,
    client_host: str | None = None,
    request_target: str | None = None,
) -> bool:
    """True only for a well-formed same-origin request from this machine."""
    hosts = _allowed_hosts(port)
    host_values = headers.get_all("Host") or []
    if len(host_values) != 1 or str(host_values[0]).strip().lower() not in hosts:
        return False
    origin_values = headers.get_all("Origin") or []
    if len(origin_values) > 1:
        return False
    if origin_values and str(origin_values[0]).strip().lower() not in {
        f"http://{h}" for h in hosts
    }:
        return False
    if client_host is not None and client_host not in _LOOPBACK_PEERS:
        return False
    return request_target is None or is_safe_request_target(request_target)


__all__ = [
    "MAX_PROXY_BODY_BYTES",
    "RequestBodyTooLargeError",
    "is_local_client_request",
    "is_safe_request_target",
    "raw_request_target",
]
