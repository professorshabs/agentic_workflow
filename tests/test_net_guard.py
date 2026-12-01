"""Loopback guard (ADR 0002 D1) for `atlas ui` and the agy chat-completions proxy."""

from __future__ import annotations

import email.message
import http.server
import json
import socket
import socketserver
import threading
from collections.abc import Iterator

import pytest

from atlas.events import RunEventBus
from atlas.harnesses.antigravity import _local_openai_proxy
from atlas.net_guard import (
    MAX_PROXY_BODY_BYTES,
    RequestBodyTooLargeError,
    is_local_client_request,
    is_safe_request_target,
)
from atlas.ui import WorkflowUIServer

PORT = 8765


def _headers(*pairs: tuple[str, str]) -> email.message.Message:
    msg = email.message.Message()
    for key, value in pairs:
        msg[key] = value  # Message.__setitem__ appends, so duplicates are kept
    return msg


@pytest.mark.parametrize(
    "target",
    ["/", "/api/events?after=3", "/v1/chat/completions", "/api/artifact/report.md"],
)
def test_origin_form_targets_are_safe(target):
    assert is_safe_request_target(target)


@pytest.mark.parametrize(
    "target",
    [
        "",
        "api/events",
        "//evil.com/path",
        "/\\evil.com",
        "http://evil.com/v1",
        "https://evil.com/v1",
        "evil.com:443",
        "*",
        "/a\r\nX-Injected: 1",
        "/a\nb",
        "/nul\x00byte",
        "/del\x7f",
    ],
)
def test_unsafe_targets_are_refused(target):
    assert not is_safe_request_target(target)


def test_single_loopback_host_without_origin_is_allowed():
    for host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"LOCALHOST:{PORT}"):
        assert is_local_client_request(headers=_headers(("Host", host)), port=PORT)


def test_matching_origin_is_allowed():
    headers = _headers(("Host", f"127.0.0.1:{PORT}"), ("Origin", f"http://localhost:{PORT}"))
    assert is_local_client_request(headers=headers, port=PORT, client_host="127.0.0.1")


@pytest.mark.parametrize(
    "pairs",
    [
        (),
        (("Host", "evil.example"),),
        (("Host", f"127.0.0.1:{PORT + 1}"),),
        (("Host", "127.0.0.1"),),
        (("Host", f"127.0.0.1:{PORT}"), ("Host", "evil.example")),
        (("Host", "evil.example"), ("Host", f"127.0.0.1:{PORT}")),
        (("Host", f"127.0.0.1:{PORT}"), ("Origin", "http://evil.example")),
        (("Host", f"127.0.0.1:{PORT}"), ("Origin", f"https://127.0.0.1:{PORT}")),
        (("Host", f"127.0.0.1:{PORT}"), ("Origin", "null")),
        (
            ("Host", f"127.0.0.1:{PORT}"),
            ("Origin", f"http://127.0.0.1:{PORT}"),
            ("Origin", "http://evil.example"),
        ),
    ],
)
def test_bad_host_or_origin_headers_are_refused(pairs):
    assert not is_local_client_request(headers=_headers(*pairs), port=PORT)


def test_non_loopback_peer_is_refused():
    headers = _headers(("Host", f"127.0.0.1:{PORT}"))
    assert not is_local_client_request(headers=headers, port=PORT, client_host="192.168.1.5")
    assert is_local_client_request(headers=headers, port=PORT, client_host="::1")


def test_unsafe_request_target_is_refused_even_with_good_headers():
    headers = _headers(("Host", f"127.0.0.1:{PORT}"))
    assert not is_local_client_request(
        headers=headers, port=PORT, request_target="http://evil.com/v1"
    )
    assert is_local_client_request(headers=headers, port=PORT, request_target="/v1/models")


def test_body_too_large_error_carries_the_limit():
    err = RequestBodyTooLargeError(10, received=11)
    assert err.limit == 10 and err.received == 11
    assert "10" in str(err)
    assert MAX_PROXY_BODY_BYTES == 10 * 1024 * 1024


# --- socket-level tests against both servers -------------------------------------------


def _raw_request(port: int, request: bytes, *, timeout: float = 5.0) -> int:
    """Send raw bytes and return the HTTP status code of the reply."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        try:
            sock.sendall(request)
        except (BrokenPipeError, ConnectionResetError):
            pass
        data = b""
        while b"\r\n" not in data:
            try:
                chunk = sock.recv(4096)
            except ConnectionResetError:
                break
            if not chunk:
                break
            data += chunk
    status_line = data.split(b"\r\n", 1)[0].decode("latin-1")
    return int(status_line.split()[1])


@pytest.fixture
def ui_server() -> Iterator[WorkflowUIServer]:
    bus = RunEventBus()
    bus.add("run", "run", "passed", "", {"result": "verified"})
    srv = WorkflowUIServer(bus, mode="replay")
    srv.start()
    yield srv
    srv.stop()
    bus.close()


def _ui_get(port: int, target: str, *extra_headers: str, host: str | None = None) -> bytes:
    lines = [f"GET {target} HTTP/1.1", f"Host: {host or f'127.0.0.1:{port}'}"]
    lines.extend(extra_headers)
    lines.append("Connection: close")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


def test_ui_server_accepts_a_plain_loopback_request(ui_server):
    assert _raw_request(ui_server.port, _ui_get(ui_server.port, "/api/info")) == 200


@pytest.mark.parametrize(
    "request_builder",
    [
        lambda port: _ui_get(port, "/api/info", "Host: evil.example"),
        lambda port: _ui_get(port, "/api/info", f"Origin: http://127.0.0.1:{port}", "Origin: x"),
        lambda port: _ui_get(port, "//evil.com/api/info"),
        lambda port: _ui_get(port, "http://evil.com/api/info"),
        lambda port: _ui_get(port, "/api/info", host="evil.example"),
    ],
    ids=["duplicate-host", "duplicate-origin", "protocol-relative", "absolute-form", "bad-host"],
)
def test_ui_server_refuses_forged_requests(ui_server, request_builder):
    assert _raw_request(ui_server.port, request_builder(ui_server.port)) == 403


class _EchoUpstream(http.server.BaseHTTPRequestHandler):
    hits: list[str] = []

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _ok(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        _EchoUpstream.hits.append(self.path)
        body = json.dumps({"ok": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _ok
    do_POST = _ok


@pytest.fixture
def proxy_port() -> Iterator[int]:
    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    _EchoUpstream.hits = []
    upstream = _Srv(("127.0.0.1", 0), _EchoUpstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        with _local_openai_proxy(url, reasoning_effort="low") as proxy_url:
            yield int(proxy_url.rsplit(":", 1)[1].split("/", 1)[0])
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=2.0)


def _proxy_post(port: int, target: str, body: bytes, *headers: str, host: str | None = None):
    lines = [
        f"POST {target} HTTP/1.1",
        f"Host: {host or f'127.0.0.1:{port}'}",
        "Content-Type: application/json",
        *headers,
        "Connection: close",
    ]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


def test_proxy_forwards_a_plain_loopback_request(proxy_port):
    body = b'{"model":"m","messages":[]}'
    req = _proxy_post(proxy_port, "/v1/chat/completions", body, f"Content-Length: {len(body)}")
    assert _raw_request(proxy_port, req) == 200
    assert _EchoUpstream.hits == ["/v1/chat/completions"]


@pytest.mark.parametrize(
    ("target", "headers", "host"),
    [
        ("/v1/models", ("Host: evil.example",), None),
        ("/v1/models", ("Origin: http://evil.example",), None),
        ("//evil.com/v1/models", (), None),
        ("http://evil.com/v1/models", (), None),
        ("/v1/models", (), "evil.example"),
    ],
    ids=["duplicate-host", "foreign-origin", "protocol-relative", "absolute-form", "bad-host"],
)
def test_proxy_refuses_forged_requests_without_forwarding(proxy_port, target, headers, host):
    req = _proxy_post(proxy_port, target, b"", "Content-Length: 0", *headers, host=host)
    assert _raw_request(proxy_port, req) == 403
    assert _EchoUpstream.hits == []


def test_proxy_refuses_an_oversized_content_length(proxy_port):
    req = _proxy_post(
        proxy_port,
        "/v1/chat/completions",
        b"{}",
        f"Content-Length: {MAX_PROXY_BODY_BYTES + 1}",
    )
    assert _raw_request(proxy_port, req) == 413
    assert _EchoUpstream.hits == []


def test_proxy_refuses_an_oversized_chunked_body(proxy_port):
    first = b"x" * (MAX_PROXY_BODY_BYTES // 2)
    chunk = f"{len(first):x}\r\n".encode() + first + b"\r\n"
    huge_header = f"{MAX_PROXY_BODY_BYTES:x}\r\n".encode()
    req = _proxy_post(
        proxy_port, "/v1/chat/completions", chunk + huge_header, "Transfer-Encoding: chunked"
    )
    assert _raw_request(proxy_port, req, timeout=15.0) == 413
    assert _EchoUpstream.hits == []


def test_proxy_accepts_a_small_chunked_body(proxy_port):
    payload = b'{"model":"m","messages":[]}'
    body = f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n"
    req = _proxy_post(proxy_port, "/v1/chat/completions", body, "Transfer-Encoding: chunked")
    assert _raw_request(proxy_port, req) == 200
    assert _EchoUpstream.hits == ["/v1/chat/completions"]


def test_raw_request_target_reads_the_unmodified_request_line():
    from atlas.net_guard import raw_request_target

    assert raw_request_target("GET //evil.com/x HTTP/1.1", "/evil.com/x") == "//evil.com/x"
    assert raw_request_target("GET /api HTTP/1.1", "/api") == "/api"
    assert raw_request_target("", "/fallback") == "/fallback"
    assert raw_request_target("MALFORMED", "/fallback") == ""
