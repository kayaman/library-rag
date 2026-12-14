"""External MCP servers from Settings: store, admin endpoints, test flow, toolkit registration."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag import config, external_mcp, server
from rag.agent import tools
from rag.agent.tools import Toolkit, validate_input
from rag.ingest import generations, jobs, pipeline

FAKE_TOOL = {"name": "echo", "title": "Echo", "description": "Echo text back",
             "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}
FAKE_OK = {"ok": True, "latency_ms": 3, "server_name": "FakeMCP", "version": "1.2",
           "protocol_version": "2025-01-01", "instructions": "", "tools": [FAKE_TOOL], "error": None}


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    settings = replace(config.settings, data_dir=tmp_path / "data", pdf_dir=tmp_path / "data" / "pdfs")
    for module in (jobs, generations, pipeline, tools, server, external_mcp):
        monkeypatch.setattr(module, "settings", settings)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    return settings


def test_store_crud_and_public_view_hides_token(isolated):
    entry = external_mcp.add_server("GitHub", "https://example.com/mcp", "http", "secret123", True)
    pub = external_mcp.public_view(entry)
    assert pub["has_token"] is True and "token" not in pub
    assert "secret123" not in json.dumps(pub)
    on_disk = json.loads((isolated.data_dir / "mcp-servers.json").read_text())
    assert on_disk["servers"][0]["token"] == "secret123"  # stored server-side only

    kept = external_mcp.update_server(entry["id"], {"token": None, "enabled": False})
    assert kept["token"] == "secret123" and kept["enabled"] is False  # None keeps the token
    cleared = external_mcp.update_server(entry["id"], {"token": ""})
    assert cleared["token"] == ""
    with pytest.raises(ValueError, match="already exists"):
        external_mcp.add_server("github", "https://example.com/mcp")
    with pytest.raises(ValueError, match="http"):
        external_mcp.add_server("Bad", "example.com/mcp")
    assert external_mcp.delete_server(entry["id"]) is True
    assert external_mcp.load_servers() == []
    assert external_mcp.delete_server(entry["id"]) is False


def test_oreilly_titles_prompt_and_definition_gating():
    from rag.agent.prompts import oreilly_search_tool, system_prompt
    from rag.agent.tools import Tool

    def tool(name, family):
        return Tool(name, family, name, {"type": "object", "properties": {}}, lambda **kw: None)

    tk = SimpleNamespace(
        corpus=SimpleNamespace(books={}), vectors=object(),
        tools={"keyword_search": tool("keyword_search", "keyword"),
               "o_reilly_search_search_oreilly_content": tool("o_reilly_search_search_oreilly_content", "mcp")})
    assert oreilly_search_tool(tk) == "o_reilly_search_search_oreilly_content"

    on = system_prompt(tk, oreilly_titles=True)
    assert "Titles to explore" in on and "o_reilly_search_search_oreilly_content" in on
    assert "subject already covered" in on
    assert "Titles to explore" not in system_prompt(tk, oreilly_titles=False)
    no_tool = SimpleNamespace(corpus=tk.corpus, vectors=tk.vectors, tools={"keyword_search": tk.tools["keyword_search"]})
    assert oreilly_search_tool(no_tool) is None
    assert "Titles to explore" not in system_prompt(no_tool, oreilly_titles=True)

    real = Toolkit.__new__(Toolkit)
    real.tools = tk.tools
    assert [d["name"] for d in real.definitions(oreilly=True)] == list(tk.tools)
    assert [d["name"] for d in real.definitions(oreilly=False)] == ["keyword_search"]


OREILLY_SAMPLE = json.dumps({"search_results": {
    "urn:orm:book:1": {"title": "Low Relevance", "authors": ["A. One"], "url": "https://learning.oreilly.com/library/view/-/1/",
                      "display_format": "book", "publication_date": "2020-01-15", "page_count": 300, "relevance_score": 0.4},
    "urn:orm:book:2": {"title": "High Relevance", "authors": ["B. Two", "C. Three"], "url": "https://learning.oreilly.com/library/view/-/2/",
                      "display_format": "book", "publication_date": "2026-02-18", "page_count": 672, "relevance_score": 0.9},
}})


def test_parse_oreilly_results_sorts_best_first_and_maps_fields():
    titles = external_mcp.parse_oreilly_results(OREILLY_SAMPLE)
    assert [t["title"] for t in titles] == ["High Relevance", "Low Relevance"]
    assert titles[0]["authors"] == ["B. Two", "C. Three"]
    assert titles[0]["year"] == "2026" and titles[0]["pages"] == 672 and titles[0]["format"] == "book"
    assert titles[0]["url"].endswith("/2/")
    assert external_mcp.parse_oreilly_results("not json") == []
    assert external_mcp.parse_oreilly_results("{}") == []


def test_oreilly_suggestions_endpoint(isolated, monkeypatch):
    async def fake_call(config, tool_name, args, timeout=30):
        assert tool_name == "search_oreilly_content" and args["query"] == "event driven architecture"
        return OREILLY_SAMPLE

    monkeypatch.setattr(external_mcp, "call_mcp_tool", fake_call)
    with TestClient(server.app) as client:
        assert client.post("/api/oreilly-suggestions", json={"query": "event driven architecture"}).status_code == 404
        entry = external_mcp.add_server("O'Reilly Search", "https://api.oreilly.com/api/search/v1/mcp", "http", "tok", True)
        external_mcp.record_test_result(entry["id"], {
            "ok": True, "latency_ms": 1, "server_name": "mcp-content-discovery-search", "version": "1.30.0",
            "protocol_version": "2025-03-26",
            "tools": [{"name": "search_oreilly_content", "title": "Search", "description": "", "input_schema": {}}], "error": None})
        res = client.post("/api/oreilly-suggestions", json={"query": "event driven architecture", "n_items": 5})
        assert res.status_code == 200
        body = res.json()
        assert body["titles"][0]["title"] == "High Relevance" and body["titles"][0]["authors"] == ["B. Two", "C. Three"]


def test_research_agents_are_instructed_on_oreilly_titles():
    from rag.research.prompts import (
        critic_system, planner_system, specialist_system, tools_for_specialist, writer_system)

    oreilly = SimpleNamespace(name="o_reilly_search_search_oreilly_content", family="mcp")
    tk = SimpleNamespace(corpus=SimpleNamespace(books={}), vectors=object(),
                         tools={"o_reilly_search_search_oreilly_content": oreilly})

    planner = planner_system(tk, web=False)
    assert "exactly one extra sub-question" in planner and "O'Reilly titles to suggest" in planner
    assert "O'Reilly titles" not in planner_system(tk, web=False, oreilly=False)

    librarian = specialist_system(tk, "librarian")
    assert "O'Reilly titles to suggest" in librarian and "never cite them with [Book, p. N]" in librarian
    assert "O'Reilly titles to suggest" not in specialist_system(tk, "cartographer")
    assert "O'Reilly titles" not in specialist_system(tk, "librarian", oreilly=False)

    assert "Titles to explore" in writer_system(tk)
    assert "Titles to explore" not in writer_system(tk, oreilly=False)
    assert "don't score it down" in critic_system(tk, 7, web=False)
    assert "don't score it down" not in critic_system(tk, 7, web=False, oreilly=False)

    assert tools_for_specialist("librarian", tk)[-1] == "o_reilly_search_search_oreilly_content"
    assert tools_for_specialist("librarian", tk, oreilly=False) == ["hybrid_search", "keyword_search", "semantic_search", "read_file"]
    assert "o_reilly_search_search_oreilly_content" not in tools_for_specialist("cartographer", tk)
    bare = SimpleNamespace(corpus=tk.corpus, vectors=tk.vectors, tools={})
    assert tools_for_specialist("librarian", bare) == ["hybrid_search", "keyword_search", "semantic_search", "read_file"]


def test_validate_input_tolerates_external_schemas():
    schema = {"type": "object", "properties": {"items": {"type": "array"}, "cfg": {"type": "object"}}, "required": ["items"]}
    assert validate_input(schema, {"items": [1, 2], "cfg": {"a": 1}}) == {"items": [1, 2], "cfg": {"a": 1}}
    assert validate_input({"type": "object"}, {}) == {}
    with pytest.raises(ValueError, match="unknown field"):
        validate_input({}, {"x": 1})


def test_test_connection_success_and_failure_shapes(monkeypatch):
    class FakeSession:
        async def initialize(self):
            return SimpleNamespace(server_info=SimpleNamespace(name="FakeMCP", version="2.0"),
                                   protocol_version="2025-06-18", instructions="hi")

        async def list_tools(self, params=None):
            tool = SimpleNamespace(name="echo", title="Echo", description="Echo",
                                   input_schema={"type": "object", "properties": {"text": {"type": "string"}}})
            return SimpleNamespace(tools=[tool], next_cursor=None)

    @asynccontextmanager
    async def fake_open(config, timeout=10):
        yield FakeSession()

    monkeypatch.setattr(external_mcp, "_open_session", fake_open)
    ok = asyncio.run(external_mcp.test_connection({"url": "http://x/mcp", "transport": "http", "token": ""}))
    assert ok["ok"] is True and ok["server_name"] == "FakeMCP" and ok["latency_ms"] >= 0
    assert ok["tools"][0]["name"] == "echo"
    assert ok["tools"][0]["input_schema"]["properties"] == {"text": {"type": "string"}}
    assert ok["tools"][0]["input_schema"]["required"] == []  # normalized

    @asynccontextmanager
    async def failing_open(config, timeout=10):
        raise RuntimeError("connection refused")
        yield  # pragma: no cover

    monkeypatch.setattr(external_mcp, "_open_session", failing_open)
    bad = asyncio.run(external_mcp.test_connection({"url": "http://x/mcp", "transport": "http", "token": ""}))
    assert bad["ok"] is False and "connection refused" in bad["error"] and bad["tools"] == []

    @asynccontextmanager
    async def grouped_open(config, timeout=10):
        raise BaseExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("401 Unauthorized")])
        yield  # pragma: no cover

    monkeypatch.setattr(external_mcp, "_open_session", grouped_open)
    grouped = asyncio.run(external_mcp.test_connection({"url": "http://x/mcp", "transport": "http", "token": ""}))
    assert grouped["ok"] is False and grouped["error"] == "RuntimeError: 401 Unauthorized"


def test_toolkit_registers_only_tested_enabled_servers(isolated, monkeypatch):
    on = external_mcp.add_server("Local", "http://127.0.0.1:8765/mcp", "http", "", True)
    external_mcp.record_test_result(on["id"], FAKE_OK)
    off = external_mcp.add_server("Off", "http://127.0.0.1:8766/mcp", "http", "", False)
    external_mcp.record_test_result(off["id"], FAKE_OK)

    tk = Toolkit.load(lambda *a: None)
    assert "local_echo" in tk.tools and tk.tools["local_echo"].family == "mcp"
    assert "off_echo" not in tk.tools  # disabled servers are not offered
    assert tk.tools["local_echo"].description.startswith("External MCP tool from Local:")

    async def fake_call(config, tool_name, args, timeout=30):
        assert (config["url"], tool_name, args) == ("http://127.0.0.1:8765/mcp", "echo", {"text": "hi"})
        return "hello back"

    monkeypatch.setattr(external_mcp, "call_mcp_tool", fake_call)
    out = tk.tools["local_echo"].handler(text="hi")
    assert out.text == "hello back" and out.data == {"mcp_server": "Local", "mcp_tool": "echo"}


def test_admin_endpoints_and_visitor_blocked(isolated, monkeypatch):
    public = replace(isolated, public_mode=True, admin_token="secret-token")
    monkeypatch.setattr(server, "settings", public)
    server.state.conversations.clear()
    server.state.ui_runs.clear()

    async def fake_test(config, timeout=external_mcp.CONNECT_TIMEOUT_S):
        assert config["url"] == "http://127.0.0.1:8765/mcp" and config["token"] == "s3cr3t-value"
        return dict(FAKE_OK)

    monkeypatch.setattr(external_mcp, "test_connection", fake_test)

    with TestClient(server.app) as client:
        client.cookies.set("rag_visitor", "a" * 32)
        assert client.get("/api/mcp-servers").status_code == 401
        assert client.post("/api/mcp-servers", json={"name": "Local", "url": "http://127.0.0.1:8765/mcp"}).status_code == 401
        assert client.post("/api/mcp-servers/test", json={"url": "http://127.0.0.1:8765/mcp"}).status_code == 401

        assert client.post("/api/admin/session", json={"token": "secret-token"}).status_code == 200
        created = client.post("/api/mcp-servers", json={
            "name": "Local", "url": "http://127.0.0.1:8765/mcp", "token": "s3cr3t-value"})
        assert created.status_code == 201
        body = created.json()
        assert body["has_token"] is True and "token" not in body and "s3cr3t-value" not in created.text
        sid = body["id"]

        tested = client.post("/api/mcp-servers/test", json={"id": sid})
        assert tested.status_code == 200 and tested.json()["ok"] is True
        listed = client.get("/api/mcp-servers").json()
        assert listed[0]["last_test"]["ok"] is True and listed[0]["tools"][0]["name"] == "echo"
        # The tested server's tool is offered to chat under its namespaced name.
        assert "local_echo" in server.state.toolkit.tools

        updated = client.put(f"/api/mcp-servers/{sid}", json={"enabled": False})
        assert updated.json()["enabled"] is False
        assert "local_echo" not in server.state.toolkit.tools  # reload dropped it
        assert client.delete(f"/api/mcp-servers/{sid}").status_code == 200
        assert client.get("/api/mcp-servers").json() == []
        assert client.post("/api/mcp-servers/test", json={"id": "missing"}).status_code == 404
        assert client.post("/api/mcp-servers", json={"name": "Bad", "url": "example.com/mcp"}).status_code == 422
