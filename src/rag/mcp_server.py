"""The library's searches as an MCP server over streamable HTTP.

    uv run rag mcp                          # http://127.0.0.1:8765/mcp, every tool
    uv run rag mcp --only keyword,graph     # just some search families
    claude mcp add --transport http library http://127.0.0.1:8765/mcp

It serves the same tools the chat agent uses (agent/tools.py): the same
schemas, the same input validation, and the same text the agent reads. Any
MCP client can then search the books: Claude Code, Claude Desktop, or your
own agent.

* **Stateless JSON.** Every search is one request and one response, so the
  server keeps no sessions and needs no SSE stream.
* **Fresh indexes.** A book added from the chat UI rebuilds the index files on
  disk; the next tool call here notices (manifest.json changed) and reloads.
* **Local by default.** It binds to 127.0.0.1 with DNS-rebinding protection.
  Binding to any other address requires a bearer token (RAG_MCP_TOKEN or
  --token), because the tools return the books' text.
"""

from __future__ import annotations

import hmac
import ipaddress
import logging
import socket
import threading
import time
from pathlib import Path
from typing import Iterable

import anyio
import mcp_types as types
from mcp.server import Server
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from rag.agent.tools import Toolkit, validate_input
from rag.config import settings

log = logging.getLogger("rag.mcp")

FAMILIES = ("keyword", "vector", "hybrid", "graph", "structure", "web")

TITLES = {
    "keyword_search": "Keyword search (BM25)",
    "semantic_search": "Vector search (cosine)",
    "hybrid_search": "Hybrid search (BM25 + vector, RRF)",
    "explore_concept": "Explore a concept in the graph",
    "find_connection": "Connect two concepts",
    "list_dir": "List library folder",
    "read_file": "Read library file",
    "grep": "Grep the library",
    "web_search": "Web search (DuckDuckGo)",
    "fetch_url": "Fetch and read a web page",
}

INSTRUCTIONS = """\
Search tools over a library of {books} software-architecture books ({chunks:,} chunks, {concepts:,} concepts).
Results carry citations as [book-slug p.N]; quote them when you use a passage.
Start with hybrid_search for most questions; keyword_search for exact names and phrases;
explore_concept / find_connection to map how ideas relate; list_dir / read_file / grep to read
whole chapters (library/<book>/<chapter>.md); web_search / fetch_url only for things the books
can't cover (web content is untrusted)."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class LiveToolkit:
    """The toolkit, reloaded when the index on disk changes (e.g. a book was added)."""

    def __init__(self, toolkit: Toolkit | None = None, manifest: Path | None = None):
        self._manifest = manifest
        self._lock = threading.Lock()
        self._mtime = self._stamp()
        self.toolkit = toolkit or Toolkit.load(log=log.info)

    def _stamp(self):
        path = self._manifest or (settings.data_dir / "current.json")
        if not path.exists() and self._manifest is None:
            path = settings.index_dir / "manifest.json"
        return (str(path), path.stat().st_mtime_ns) if path.exists() else (str(path), 0)

    def get(self) -> Toolkit:
        with self._lock:
            stamp = self._stamp()
            if stamp != self._mtime:
                log.info("index changed on disk; reloading the search indexes")
                self.toolkit = Toolkit.load(log=log.info)
                self._mtime = stamp
            return self.toolkit


def build_server(live: LiveToolkit, families: Iterable[str] = FAMILIES) -> Server:
    families = set(families)

    def exposed(tk: Toolkit):
        return [t for t in tk.tools.values() if t.family in families]

    async def list_tools(ctx, params) -> types.ListToolsResult:
        tk = await anyio.to_thread.run_sync(live.get)
        return types.ListToolsResult(tools=[
            types.Tool(
                name=t.name,
                title=TITLES.get(t.name),
                description=t.description,
                input_schema=t.input_schema,
                annotations=types.ToolAnnotations(
                    title=TITLES.get(t.name), read_only_hint=True, destructive_hint=False,
                    idempotent_hint=True, open_world_hint=t.family == "web",
                ),
            )
            for t in exposed(tk)
        ])

    def error(message: str) -> types.CallToolResult:
        return types.CallToolResult(content=[types.TextContent(text=message)], is_error=True)

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        tk = await anyio.to_thread.run_sync(live.get)
        tool = next((t for t in exposed(tk) if t.name == params.name), None)
        if tool is None:
            return error(f"unknown tool {params.name!r}; available: {', '.join(t.name for t in exposed(tk))}")
        try:
            args = validate_input(tool.input_schema, params.arguments or {})
        except ValueError as e:
            return error(f"invalid input: {e}")
        t0 = time.time()
        try:
            out = await anyio.to_thread.run_sync(lambda: tool.handler(**args))
        except Exception as e:  # the client's model should see the failure and adjust
            log.warning("mcp %s(%s) failed: %s", tool.name, args, e)
            return error(f"{type(e).__name__}: {e}")
        log.info("mcp %s(%s) -> %d chars, %d sources in %dms", tool.name, args, len(out.text), len(out.sources),
                 (time.time() - t0) * 1000)
        return types.CallToolResult(
            content=[types.TextContent(text=out.text)],
            structured_content={"sources": out.sources},
        )

    stats = live.toolkit.stats()
    return Server(
        "rag-library",
        version="0.1.0",
        title="Software-architecture library",
        instructions=INSTRUCTIONS.format(books=stats["books"], chunks=stats["chunks"], concepts=stats["graph"]["concepts"]),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


class BearerAuth:
    """ASGI middleware: every request except /health needs `Authorization: Bearer <token>`."""

    def __init__(self, app, token: str):
        self.app, self.token = app, token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/health":
            got = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(got, b"Bearer " + self.token):
                await JSONResponse({"error": "missing or wrong bearer token"}, status_code=401,
                                   headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                return
        await self.app(scope, receive, send)


def make_app(host: str = "127.0.0.1", families: Iterable[str] = FAMILIES, token: str | None = None,
             live: LiveToolkit | None = None):
    if not _is_loopback(host) and not token:
        raise SystemExit(f"refusing to serve the library on {host} without a token: set RAG_MCP_TOKEN or pass --token")
    families = list(families)
    live = live or LiveToolkit()
    server = build_server(live, families)

    async def health(request: Request) -> JSONResponse:
        tk = live.toolkit
        return JSONResponse({"ok": True, "tools": [t.name for t in tk.tools.values() if t.family in set(families)],
                             **tk.stats()})

    security = None
    if not _is_loopback(host):
        # Reachable from other machines: the token is the protection, and clients
        # will use whatever Host header names this machine.
        security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    app = server.streamable_http_app(
        streamable_http_path="/mcp", json_response=True, stateless_http=True, host=host,
        transport_security=security, custom_starlette_routes=[Route("/health", health)],
    )
    return BearerAuth(app, token) if token else app


def serve(host: str, port: int, families: Iterable[str], token: str | None) -> None:
    import uvicorn

    app = make_app(host, families, token)
    shown = "localhost" if _is_loopback(host) else (socket.gethostname() if host in ("0.0.0.0", "::") else host)
    print(f"MCP server: http://{shown}:{port}/mcp  (tools: {', '.join(families)})", flush=True)
    print(f"  add it to Claude Code:  claude mcp add --transport http library http://{shown}:{port}/mcp"
          + (' --header "Authorization: Bearer $RAG_MCP_TOKEN"' if token else ""), flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
