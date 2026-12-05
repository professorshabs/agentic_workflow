"""Read one web page as text for a chat model's `web_fetch` tool (Phase 2 web access).

Only `http`/`https`, and only public addresses: a page on this machine or the local network
(loopback, private, link-local, ...) is refused, also after a redirect, so a model can't use
the tool to reach local services. Downloads stop at `max_bytes`. HTML is turned into plain
text. The caller marks the result as untrusted data.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
from collections.abc import Awaitable, Callable
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

Resolver = Callable[[str, int], Awaitable[list[str]]]

MAX_FETCH_BYTES = 2 * 1024 * 1024
_MAX_REDIRECTS = 5
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml")
_SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "head"}
_BLOCK_TAGS = {
    "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header",
    "footer", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "hr", "dd", "dt",
}


class WebFetchError(ValueError):
    """The URL can't or mustn't be fetched."""


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag in _SKIP_TAGS:
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in _SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Readable text of an HTML page: title first, scripts and styles dropped."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    text = "".join(parser.parts)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.splitlines()]
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    title = " ".join(parser.title.split())
    return f"# {title}\n\n{body}" if title else body


async def _default_resolver(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port)
    return [str(info[4][0]) for info in infos]


def _is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def check_public_url(url: str, resolver: Resolver | None = None) -> None:
    """Raise `WebFetchError` unless `url` is http(s) on a host with only public addresses."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise WebFetchError(f"Only http and https pages can be read, not '{parts.scheme}:'.")
    host = parts.hostname
    if not host:
        raise WebFetchError("The URL has no host name.")
    if parts.username or parts.password:
        raise WebFetchError("URLs with a user name or password are not fetched.")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = await (resolver or _default_resolver)(host, port)
    except OSError as exc:
        raise WebFetchError(f"Could not resolve {host}: {exc}") from exc
    if not addresses:
        raise WebFetchError(f"Could not resolve {host}.")
    private = [a for a in addresses if not _is_public(a)]
    if private:
        raise WebFetchError(
            f"{host} points to a local or private address ({private[0]}); Atlas only reads "
            "public web pages."
        )


async def fetch_web_text(
    url: str,
    *,
    timeout_seconds: float = 20.0,
    max_bytes: int = MAX_FETCH_BYTES,
    resolver: Resolver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Fetch `url` and return its text (HTML converted), with the final URL on top."""
    current = url.strip()
    async with httpx.AsyncClient(
        follow_redirects=False,
        timeout=timeout_seconds,
        transport=transport,
        headers={
            "User-Agent": "Atlas/0.2 (local coding assistant)",
            "Accept": "text/*,*/*;q=0.5",
        },
    ) as client:
        for _hop in range(_MAX_REDIRECTS + 1):
            await check_public_url(current, resolver)
            async with client.stream("GET", current) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise WebFetchError(f"Redirect from {current} has no location.")
                    current = urljoin(current, location)
                    continue
                ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                data = b""
                truncated = False
                async for chunk in resp.aiter_bytes():
                    data += chunk
                    if len(data) > max_bytes:
                        data = data[:max_bytes]
                        truncated = True
                        break
                status = resp.status_code
                encoding = resp.charset_encoding or "utf-8"
            if ctype and not ctype.startswith(_TEXT_TYPES):
                return f"{current}\nHTTP {status}; not a text page ({ctype}, {len(data)} bytes)."
            raw = data.decode(encoding, errors="replace")
            looks_html = "html" in ctype or raw.lstrip()[:15].lower().startswith(
                ("<!doctype html", "<html")
            )
            text = html_to_text(raw) if looks_html else raw
            cut = " (page cut at the size limit)" if truncated else ""
            return f"{current}\nHTTP {status}{cut}\n\n{text}"
    raise WebFetchError(f"Too many redirects from {url}.")
