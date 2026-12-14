"""External MCP servers configured from the Settings screen.

Entries live in ``data/mcp-servers.json`` (mode 0600). Bearer tokens are kept
server-side only: ``public_view`` never includes them, only whether one is set.

A server that has been tested successfully (``tools`` cached) and is enabled
contributes its tools to the chat toolkit (see agent/tools.py), namespaced as
``<server-slug>_<tool>`` so they cannot collide with the library's own tools.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx2
import mcp_types as types
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from rag.config import settings

CONNECT_TIMEOUT_S = 10.0
CALL_TIMEOUT_S = 30.0
_LOCK = threading.Lock()
TRANSPORTS = ("http", "sse")


def store_path() -> Path:
    return settings.data_dir / "mcp-servers.json"


def _read() -> list[dict]:
    path = store_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    servers = data.get("servers") if isinstance(data, dict) else data
    return [s for s in servers if isinstance(s, dict)] if isinstance(servers, list) else []


def _write(servers: list[dict]) -> None:
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"servers": servers}, indent=2))
    tmp.chmod(0o600)
    tmp.replace(path)


def load_servers() -> list[dict]:
    with _LOCK:
        return _read()


def get_server(server_id: str) -> dict | None:
    return next((s for s in load_servers() if s.get("id") == server_id), None)


def public_view(server: dict) -> dict:
    """What the browser may see: everything except the token itself."""
    return {
        "id": server["id"], "name": server.get("name", ""), "url": server.get("url", ""),
        "transport": server.get("transport", "http"), "enabled": bool(server.get("enabled", True)),
        "has_token": bool(server.get("token")), "created_at": server.get("created_at"),
        "last_test": server.get("last_test"), "tools": server.get("tools") or [],
    }


def validate_url(url: str) -> str:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must be an http(s) address, e.g. https://example.com/mcp")
    return url


def _clean_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise ValueError("a name is required")
    return name[:80]


def add_server(name: str, url: str, transport: str = "http", token: str = "", enabled: bool = True) -> dict:
    if transport not in TRANSPORTS:
        raise ValueError(f"transport must be one of {TRANSPORTS}")
    entry = {
        "id": uuid.uuid4().hex[:12], "name": _clean_name(name), "url": validate_url(url),
        "transport": transport, "token": token or "", "enabled": bool(enabled),
        "created_at": time.time(), "last_test": None, "tools": [],
    }
    with _LOCK:
        servers = _read()
        if any(s.get("name", "").lower() == entry["name"].lower() for s in servers):
            raise ValueError(f"a server named {entry['name']!r} already exists")
        servers.append(entry)
        _write(servers)
    return entry


def update_server(server_id: str, fields: dict) -> dict | None:
    """Apply only the keys present in `fields` (token=None keeps, token="" clears)."""
    with _LOCK:
        servers = _read()
        server = next((s for s in servers if s.get("id") == server_id), None)
        if server is None:
            return None
        if "name" in fields and fields["name"] is not None:
            name = _clean_name(fields["name"])
            if any(s is not server and s.get("name", "").lower() == name.lower() for s in servers):
                raise ValueError(f"a server named {name!r} already exists")
            server["name"] = name
        if "url" in fields and fields["url"] is not None:
            server["url"] = validate_url(fields["url"])
        if "transport" in fields and fields["transport"] is not None:
            if fields["transport"] not in TRANSPORTS:
                raise ValueError(f"transport must be one of {TRANSPORTS}")
            server["transport"] = fields["transport"]
        if "token" in fields and fields["token"] is not None:
            server["token"] = fields["token"] or ""
        if "enabled" in fields and fields["enabled"] is not None:
            server["enabled"] = bool(fields["enabled"])
        _write(servers)
        return server


def delete_server(server_id: str) -> bool:
    with _LOCK:
        servers = _read()
        kept = [s for s in servers if s.get("id") != server_id]
        if len(kept) == len(servers):
            return False
        _write(kept)
        return True


def record_test_result(server_id: str, result: dict) -> dict | None:
    """Persist the outcome of a test; on success also cache the tool schemas."""
    with _LOCK:
        servers = _read()
        server = next((s for s in servers if s.get("id") == server_id), None)
        if server is None:
            return None
        server["last_test"] = {
            "at": time.time(), "ok": bool(result.get("ok")), "latency_ms": result.get("latency_ms"),
            "server_name": result.get("server_name"), "version": result.get("version"),
            "protocol_version": result.get("protocol_version"), "tool_count": len(result.get("tools") or []),
            "error": result.get("error"),
        }
        if result.get("ok"):
            server["tools"] = result.get("tools") or []
        _write(servers)
        return server


def mcp_tool_name(server_name: str, tool_name: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", (server_name or "mcp").lower()).strip("_") or "mcp"
    tool = re.sub(r"[^a-zA-Z0-9_]+", "_", tool_name or "tool").strip("_") or "tool"
    name = f"{slug}_{tool}"[:64].rstrip("_")
    return name if name[0].isalpha() else f"mcp_{name}"[:64]


def normalize_schema(schema: Any) -> dict:
    schema = dict(schema) if isinstance(schema, dict) else {}
    if not isinstance(schema.get("properties"), dict):
        schema["properties"] = {}
    if not isinstance(schema.get("required"), list):
        schema["required"] = []
    schema.setdefault("type", "object")
    return schema


@asynccontextmanager
async def _open_session(config: dict, timeout: float = CONNECT_TIMEOUT_S):
    headers = {"Authorization": f"Bearer {config['token']}"} if config.get("token") else None
    if config.get("transport") == "sse":
        streams = sse_client(config["url"], headers=headers, timeout=timeout, sse_read_timeout=timeout + 5)
    else:
        streams = streamable_http_client(
            config["url"], http_client=create_mcp_http_client(headers=headers, timeout=httpx2.Timeout(timeout)))
    async with streams as opened:
        async with ClientSession(opened[0], opened[1]) as session:
            yield session


def _serialize_tool(tool) -> dict:
    return {
        "name": tool.name,
        "title": getattr(tool, "title", None) or tool.name,
        "description": (tool.description or "")[:2000],
        "input_schema": normalize_schema(getattr(tool, "input_schema", None)),
    }


def _error_text(e: BaseException) -> str:
    """Unwrap task-group exception groups (the MCP transports use them) to the root cause."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return f"{type(e).__name__}: {e}"[:500]


async def test_connection(config: dict, timeout: float = CONNECT_TIMEOUT_S) -> dict:
    """Connect, initialize, and list tools. Never raises; failures come back as data."""
    started = time.monotonic()
    try:
        async with _open_session(config, timeout) as session:
            init = await asyncio.wait_for(session.initialize(), timeout)
            tools: list[dict] = []
            cursor = None
            for _ in range(20):  # paginate, but not forever
                params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
                page = await asyncio.wait_for(session.list_tools(params=params), timeout)
                tools.extend(_serialize_tool(t) for t in page.tools)
                cursor = getattr(page, "next_cursor", None)
                if not cursor:
                    break
        info = init.server_info
        return {
            "ok": True, "latency_ms": round((time.monotonic() - started) * 1000),
            "server_name": getattr(info, "name", None), "version": getattr(info, "version", None),
            "protocol_version": getattr(init, "protocol_version", None),
            "instructions": (getattr(init, "instructions", None) or "")[:2000],
            "tools": tools, "error": None,
        }
    except Exception as e:  # the Settings screen shows this verbatim; keep it short and token-free
        message = _error_text(e)
        return {"ok": False, "latency_ms": round((time.monotonic() - started) * 1000),
                "server_name": None, "version": None, "protocol_version": None,
                "instructions": "", "tools": [], "error": message[:500]}


def find_oreilly_search_server() -> dict | None:
    """The enabled server offering the O'Reilly catalog search tool (tested = tools cached)."""
    for server in load_servers():
        if not server.get("enabled"):
            continue
        if any(t.get("name") == "search_oreilly_content" for t in server.get("tools") or []):
            return server
    return None


def parse_oreilly_results(text: str) -> list[dict]:
    """Flatten the O'Reilly search tool's JSON text into title cards, best score first."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    results = data.get("search_results") if isinstance(data, dict) else None
    items = results.values() if isinstance(results, dict) else results if isinstance(results, list) else []
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        authors = it.get("authors") or []
        out.append({
            "title": it.get("title") or "Untitled",
            "authors": [a for a in authors if isinstance(a, str)],
            "url": it.get("url") or "",
            "format": it.get("display_format") or it.get("marketing_type") or "",
            "year": (str(it.get("publication_date") or "")[:4] or None),
            "pages": it.get("page_count"),
            "score": it.get("relevance_score"),
        })
    out.sort(key=lambda t: t["score"] if isinstance(t["score"], (int, float)) else 0, reverse=True)
    return out


async def call_mcp_tool(config: dict, tool_name: str, args: dict, timeout: float = CALL_TIMEOUT_S) -> str:
    """Call one tool on a configured server and flatten its result to text."""
    async with _open_session(config, min(timeout, CONNECT_TIMEOUT_S)) as session:
        await asyncio.wait_for(session.initialize(), CONNECT_TIMEOUT_S)
        result = await asyncio.wait_for(session.call_tool(tool_name, args), timeout)
    parts: list[str] = []
    for block in result.content or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
        elif getattr(block, "type", "") == "image":
            parts.append("[image content omitted]")
        else:
            parts.append(str(block))
    if not parts and result.structured_content:
        parts.append(json.dumps(result.structured_content, default=str)[:8000])
    text = "\n".join(parts).strip() or "(no output)"
    if result.is_error:
        raise RuntimeError(text[:1000])
    return text[:20000]
