"""Command line: `uv run rag ingest | serve | mcp | ask "question" | research "question"`."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Agentic RAG over your PDF library")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="build the library, chunks, graph and vectors from data/pdfs")
    p_ing.add_argument("--no-embed", action="store_true", help="skip the Voyage embedding step")

    p_srv = sub.add_parser("serve", help="start the chat UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")

    p_mcp = sub.add_parser("mcp", help="serve the searches as an MCP server (streamable HTTP)")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8765)
    p_mcp.add_argument("--only", default=None, metavar="FAMILIES",
                       help="comma-separated search families to expose: keyword,vector,hybrid,graph,structure,web")
    p_mcp.add_argument("--token", default=None, help="require this bearer token (default: $RAG_MCP_TOKEN)")

    p_ask = sub.add_parser("ask", help="ask one question in the terminal, printing every step")
    p_ask.add_argument("question", nargs="+")
    p_ask.add_argument("--effort", default=None)

    p_res = sub.add_parser("research", help="research a question with the choreographed team of subagents, printing every event")
    p_res.add_argument("question", nargs="+")
    p_res.add_argument("--effort", default=None)

    args = parser.parse_args()

    from rag.logs import setup_logging

    # The terminal `ask` already prints every step, so keep its log output quiet.
    setup_logging("warning" if args.cmd in ("ask", "research") and "RAG_LOG_LEVEL" not in os.environ else None)

    if args.cmd == "ingest":
        from rag.ingest.generations import build_and_publish

        build_and_publish(embed=not args.no_embed)
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("rag.server:app", host=args.host, port=args.port, reload=args.reload)
    elif args.cmd == "mcp":
        from rag.config import settings
        from rag.mcp_server import FAMILIES, serve

        families = [f.strip() for f in args.only.split(",")] if args.only else \
            [f for f in FAMILIES if f != "web" or settings.web_search]
        if unknown := sorted(set(families) - set(FAMILIES)):
            parser.error(f"unknown search families {unknown}; choose from {', '.join(FAMILIES)}")
        serve(args.host, args.port, families, args.token or os.environ.get("RAG_MCP_TOKEN") or None)
    elif args.cmd == "ask":
        from rag.agent.runner import ask_in_terminal

        sys.exit(asyncio.run(ask_in_terminal(" ".join(args.question), effort=args.effort)))
    elif args.cmd == "research":
        from rag.agent.runner import research_in_terminal

        sys.exit(asyncio.run(research_in_terminal(" ".join(args.question), effort=args.effort)))
