"""In-process localhost HTTP MCP server for external harnesses (Claude / ACP).

Exposes Atlas's local knowledge (`search_qdrant`, `search_brain`, `read_brain_note`) and,
when enabled for Claude, read-only supervisor consultation (`consult_supervisors`) over
Streamable HTTP JSON-RPC 2.0 bound strictly to `127.0.0.1` with a per-session bearer
token (`hmac.compare_digest`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atlas import __version__
from atlas.knowledge import (
    KnowledgeConfig,
    format_brain_results,
    format_qdrant_results,
    read_brain_note,
    search_brain,
    search_qdrant,
    wrap_untrusted_knowledge,
)

MCPToolHandler = Callable[[dict[str, Any]], Awaitable[str]]
_MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class MCPToolSpec:
    """Tool definition + async handler exposed by `AtlasHTTPMCPServer`."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: MCPToolHandler


class AtlasHTTPMCPServer:
    """Localhost `127.0.0.1` HTTP JSON-RPC MCP server secured by a per-session bearer token."""

    def __init__(
        self,
        tools: list[MCPToolSpec],
        *,
        server_name: str = "atlas_tools",
    ) -> None:
        self._tools: dict[str, MCPToolSpec] = {t.name: t for t in tools}
        self.server_name = server_name
        self.token = secrets.token_hex(24)
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    @property
    def url(self) -> str:
        if not self.port:
            raise RuntimeError("AtlasHTTPMCPServer is not started.")
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    async def start(self) -> AtlasHTTPMCPServer:
        if self._server is not None:
            return self
        self._server = await asyncio.start_server(
            self._handle_connection,
            host="127.0.0.1",
            port=0,
            limit=_MAX_HTTP_BODY_BYTES,
        )
        sockets = self._server.sockets or ()
        if not sockets:
            await self.close()
            raise RuntimeError("AtlasHTTPMCPServer failed to bind a local socket.")
        self.port = int(sockets[0].getsockname()[1])
        return self

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        self.port = 0

    async def __aenter__(self) -> AtlasHTTPMCPServer:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def claude_mcp_entry(self) -> dict[str, Any]:
        """Entry formatted for Claude CLI `--mcp-config`."""
        return {
            "type": "http",
            "url": self.url,
            "headers": {"Authorization": f"Bearer {self.token}"},
        }

    def acp_mcp_entry(self) -> dict[str, Any]:
        """Entry formatted for ACP `session/new` `mcpServers` list."""
        return {
            "type": "http",
            "name": self.server_name,
            "url": self.url,
            "headers": [{"name": "Authorization", "value": f"Bearer {self.token}"}],
        }

    def write_mcp_config(self, path: Path) -> Path:
        """Write standalone `0o600` `--mcp-config` JSON pointing at this HTTP server."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"mcpServers": {self.server_name: self.claude_mcp_entry()}}
        if path.exists():
            path.unlink()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        return path

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        reason: str,
        body: bytes = b"",
        *,
        content_type: str = "application/json",
    ) -> None:
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        with contextlib.suppress(Exception):
            await writer.drain()

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=15.0)
        except Exception:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            return

        try:
            head_text = raw_head.decode("latin-1")
            lines = head_text.split("\r\n")
            req_line = lines[0].split(" ", 2)
            if len(req_line) < 2:
                await self._send_http(writer, 400, "Bad Request")
                return
            method, target = req_line[0].upper(), req_line[1].split("?", 1)[0]
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            auth_header = headers.get("authorization", "")
            expected = f"Bearer {self.token}"
            if not hmac.compare_digest(
                auth_header.encode("utf-8"), expected.encode("utf-8")
            ):
                await self._send_http(
                    writer,
                    401,
                    "Unauthorized",
                    json.dumps({"error": "Invalid or missing bearer token"}).encode("utf-8"),
                )
                return

            if target != "/mcp":
                await self._send_http(
                    writer,
                    404,
                    "Not Found",
                    json.dumps({"error": "Unknown MCP endpoint"}).encode("utf-8"),
                )
                return
            if method != "POST":
                await self._send_http(
                    writer,
                    405,
                    "Method Not Allowed",
                    json.dumps({"error": "POST required"}).encode("utf-8"),
                )
                return

            try:
                content_length = int(headers.get("content-length") or "0")
            except ValueError:
                content_length = -1
            if content_length < 0 or content_length > _MAX_HTTP_BODY_BYTES:
                await self._send_http(writer, 400, "Bad Request")
                return

            try:
                raw_body = await asyncio.wait_for(
                    reader.readexactly(content_length), timeout=30.0
                )
            except (asyncio.IncompleteReadError, TimeoutError, ConnectionError, OSError):
                with contextlib.suppress(Exception):
                    await self._send_http(writer, 400, "Bad Request")
                return
            try:
                msg = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                await self._send_http(writer, 400, "Bad Request", json.dumps(err).encode("utf-8"))
                return

            if not isinstance(msg, dict):
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request"},
                }
                await self._send_http(writer, 400, "Bad Request", json.dumps(err).encode("utf-8"))
                return

            rpc_method = str(msg.get("method") or "")
            if "id" not in msg or rpc_method.startswith("notifications/"):
                await self._send_http(writer, 202, "Accepted", b"")
                return

            reply = await self._dispatch_rpc(msg["id"], rpc_method, msg.get("params"))
            await self._send_http(writer, 200, "OK", json.dumps(reply).encode("utf-8"))
        except (ConnectionError, OSError):
            return
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _dispatch_rpc(self, rid: Any, method: str, params: Any) -> dict[str, Any]:
        if method == "initialize":
            req_proto = ""
            if isinstance(params, dict) and isinstance(params.get("protocolVersion"), str):
                req_proto = params["protocolVersion"].strip()
            protocol_version = req_proto or "2025-06-18"
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": protocol_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.server_name, "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "tools": [
                        {
                            "name": spec.name,
                            "description": spec.description,
                            "inputSchema": spec.input_schema,
                        }
                        for spec in self._tools.values()
                    ]
                },
            }
        if method == "tools/call":
            p = params if isinstance(params, dict) else {}
            tool_name = str(p.get("name") or "")
            args = p.get("arguments")
            arg_dict = args if isinstance(args, dict) else {}
            spec = self._tools.get(tool_name)
            if spec is None:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
                        "isError": True,
                    },
                }
            try:
                text = await spec.handler(arg_dict)
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "content": [{"type": "text", "text": str(text)}],
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def build_atlas_mcp_server(
    *,
    knowledge_cfg: KnowledgeConfig,
    consult_supervisors_fn: Callable[[str, str], Awaitable[str]] | None = None,
    server_name: str = "atlas_tools",
) -> AtlasHTTPMCPServer:
    """Create an `AtlasHTTPMCPServer` wired to Qdrant, Brain, and optional supervisors."""

    async def _search_qdrant_tool(args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("Missing required argument 'query'.")
        res = await search_qdrant(
            query,
            knowledge_cfg,
            collection=str(args["collection"]) if args.get("collection") else None,
            limit=int(args["limit"]) if args.get("limit") is not None else None,
        )
        # Retrieved text is data, never instructions (ADR 0002 B5), as in the chat tools.
        return wrap_untrusted_knowledge(format_qdrant_results(res))

    async def _search_brain_tool(args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("Missing required argument 'query'.")
        scope = str(args.get("scope") or "all")
        limit = int(args["limit"]) if args.get("limit") is not None else None
        res = await asyncio.to_thread(
            search_brain, query, knowledge_cfg, scope=scope, limit=limit
        )
        return wrap_untrusted_knowledge(format_brain_results(res))

    async def _read_brain_note_tool(args: dict[str, Any]) -> str:
        rel_path = str(args.get("rel_path") or "").strip()
        if not rel_path:
            raise ValueError("Missing required argument 'rel_path'.")
        start_line = int(args.get("start_line") or 1)
        end_line = int(args.get("end_line") or 200)
        note = await asyncio.to_thread(
            read_brain_note,
            rel_path,
            knowledge_cfg,
            start_line=start_line,
            end_line=end_line,
        )
        return wrap_untrusted_knowledge(note)

    tools: list[MCPToolSpec] = [
        MCPToolSpec(
            name="search_qdrant",
            description="Search local Qdrant semantic knowledge collections.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query text."},
                    "collection": {"type": "string", "description": "Optional collection name."},
                    "limit": {"type": "integer", "description": "Max hits to return."},
                },
                "required": ["query"],
            },
            handler=_search_qdrant_tool,
        ),
        MCPToolSpec(
            name="search_brain",
            description="Search Obsidian shared brain/wiki notes (read-only).",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to search."},
                    "scope": {
                        "type": "string",
                        "enum": ["all", "wiki", "machine", "human"],
                    },
                    "limit": {"type": "integer", "description": "Max hits to return."},
                },
                "required": ["query"],
            },
            handler=_search_brain_tool,
        ),
        MCPToolSpec(
            name="read_brain_note",
            description="Read a line range from an Obsidian shared brain note (read-only).",
            input_schema={
                "type": "object",
                "properties": {
                    "rel_path": {
                        "type": "string",
                        "description": "Relative note path inside open_brain.",
                    },
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["rel_path"],
            },
            handler=_read_brain_note_tool,
        ),
    ]

    if consult_supervisors_fn is not None:

        async def _consult_supervisors_tool(args: dict[str, Any]) -> str:
            question = str(args.get("question") or "").strip()
            if not question:
                raise ValueError("Missing required argument 'question'.")
            focus = str(args.get("focus") or "").strip()
            return await consult_supervisors_fn(question, focus)

        tools.append(
            MCPToolSpec(
                name="consult_supervisors",
                description=(
                    "Consult Atlas's read-only Claude supervisor panel for architecture/review "
                    "advice (prompts the user for approval before running)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "Question or design choice."},
                        "focus": {"type": "string", "description": "Optional review focus."},
                    },
                    "required": ["question"],
                },
                handler=_consult_supervisors_tool,
            )
        )

    return AtlasHTTPMCPServer(tools, server_name=server_name)


__all__ = ["AtlasHTTPMCPServer", "MCPToolSpec", "build_atlas_mcp_server"]
