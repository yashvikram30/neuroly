import asyncio
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app import mcp_server
from app.auth import get_agent_keys
from app.main import app
from app.proposals import ProposalError, list_pending

KEYS = "claude-code:key-cc,muse:key-muse"


@pytest.fixture(autouse=True)
def _clean():
    yield
    app.dependency_overrides.clear()


def test_exactly_the_seven_tools_are_registered():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert sorted(t.name for t in tools) == [
        "add_note",
        "get_context",
        "get_graph",
        "get_related",
        "list_recent",
        "search",
        "update_note",
    ]


def test_mcp_endpoint_requires_a_key(monkeypatch):
    monkeypatch.setattr(mcp_server, "get_agent_keys", lambda: KEYS)
    c = TestClient(app)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    for headers in (
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Basic key-cc"},
    ):
        r = c.post("/mcp", json=body, headers=headers)
        assert r.status_code == 401, headers
        assert r.headers["www-authenticate"] == "Bearer"


def test_mcp_endpoint_rejects_everything_with_no_keys_configured(monkeypatch):
    monkeypatch.setattr(mcp_server, "get_agent_keys", lambda: "")
    r = TestClient(app).post("/mcp", json={}, headers={"Authorization": "Bearer "})
    assert r.status_code == 401


def test_search_route_still_guarded():
    app.dependency_overrides[get_agent_keys] = lambda: KEYS
    assert TestClient(app).get("/search", params={"q": "x"}).status_code == 401


def test_tools_label_proposals_with_the_calling_agent(db, monkeypatch):
    @contextmanager
    def fake_db():
        yield db

    monkeypatch.setattr(mcp_server, "_db", fake_db)
    monkeypatch.setattr(db, "commit", lambda: None)  # keep the test transaction open
    token = mcp_server.current_agent.set("muse")
    try:
        receipt = mcp_server.add_note("from-muse.md", "# Hi\n\nthere", reason="test")
        assert receipt["status"] == "pending"
        assert [(p.agent, p.path) for p in list_pending(db)] == [
            ("muse", "from-muse.md")
        ]
        with pytest.raises(ProposalError):
            mcp_server.add_note("../bad.md", "# x\n\ny")
        with pytest.raises(ProposalError):
            mcp_server.update_note("nothing-here.md", "# x\n\ny")
    finally:
        mcp_server.current_agent.reset(token)
