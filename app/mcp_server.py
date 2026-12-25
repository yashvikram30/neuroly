"""MCP server: the tools agents call. Mounted into the FastAPI app at /mcp (see app/main.py)."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse

from app import graph, proposals, tools
from app.auth import agent_from_header, get_agent_keys
from app.db import connect
from app.embeddings import GeminiEmbedder
from app.search import search as run_search

# Set by AgentAuthMiddleware for each request; tools read it to label proposals.
current_agent: ContextVar[str] = ContextVar("current_agent", default="unknown")

mcp = FastMCP(
    "neuroly",
    instructions=(
        "Yash's private second brain. Use `search` to find passages (each has a citation: "
        "quote it). Use `get_context` to read a whole note. Use `get_related` to inspect a "
        "note's outgoing links, backlinks, and similar notes, and `get_graph` to explore the "
        "note graph or a local neighborhood. `add_note` and `update_note` only PROPOSE "
        "changes: they wait in a pending queue until Yash approves, so never tell the user "
        "a note was saved or is searchable until then."
    ),
    stateless_http=True,
    json_response=True,
    # Host-header (DNS-rebinding) checks guard unauthenticated localhost servers. Every request
    # here needs an API key, and a hosted URL would fail the localhost-only check.
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@contextmanager
def _db() -> Iterator:
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def _embedder() -> GeminiEmbedder:
    return GeminiEmbedder()


@mcp.tool()
def search(query: str, limit: int = 5) -> dict:
    """Search Yash's notes by keyword and meaning. Returns ranked passages with citations."""
    limit = max(1, min(limit, 20))
    with _db() as conn:
        results = run_search(conn, _embedder(), query, limit)
    return {"query": query, "results": [asdict(r) for r in results]}


@mcp.tool()
def get_context(path: str) -> dict:
    """Read one whole note by its path (the part before ' › ' in a citation)."""
    with _db() as conn:
        return tools.get_context(conn, path)


@mcp.tool()
def list_recent(limit: int = 10) -> list[dict]:
    """List the most recently changed notes (path, title, updated_at)."""
    with _db() as conn:
        return tools.list_recent(conn, limit)


@mcp.tool()
def get_related(
    path: str, limit: int = 5, min_similarity: float = graph.DEFAULT_MIN_SIMILARITY
) -> dict:
    """Return outgoing links, backlinks, and semantically similar notes for one note."""
    with _db() as conn:
        return graph.get_related(conn, path, limit=limit, min_similarity=min_similarity)


@mcp.tool()
def get_graph(
    center: str | None = None,
    depth: int = 1,
    include_semantic: bool = True,
    include_unresolved: bool = False,
    include_pending: bool = False,
    min_similarity: float = graph.DEFAULT_MIN_SIMILARITY,
    top_k: int = graph.DEFAULT_TOP_K,
) -> dict:
    """Return nodes, edges, and stats for the knowledge graph (or a neighborhood around center)."""
    with _db() as conn:
        return graph.build_graph(
            conn,
            center=center,
            depth=depth,
            include_semantic=include_semantic,
            include_unresolved=include_unresolved,
            include_pending=include_pending,
            min_similarity=min_similarity,
            top_k=top_k,
        )


@mcp.tool()
def add_note(path: str, content: str, reason: str = "") -> dict:
    """Propose a NEW note (full Markdown, starting with a '# Title' heading).

    path is vault-relative and ends in .md, e.g. 'masters/upc.md'. The note is queued for
    Yash's approval and is not searchable until approved.
    """
    with _db() as conn:
        receipt = proposals.propose_note(
            conn, current_agent.get(), "add", path, content, reason
        )
        conn.commit()
        return receipt


@mcp.tool()
def update_note(path: str, content: str, reason: str = "") -> dict:
    """Propose replacing an EXISTING note with new full content (read it first with get_context).

    Queued for Yash's approval; the current note stays as-is until then.
    """
    with _db() as conn:
        receipt = proposals.propose_note(
            conn, current_agent.get(), "update", path, content, reason
        )
        conn.commit()
        return receipt


class AgentAuthMiddleware:
    """ASGI wrapper: 401 unless the request carries a valid agent key; records who is calling."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        auth = headers.get(b"authorization", b"").decode("latin-1")
        agent = agent_from_header(get_agent_keys(), auth)
        if agent is None:
            response = JSONResponse(
                {"detail": "Missing or invalid API key"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            return await response(scope, receive, send)
        token = current_agent.set(agent)
        try:
            await self.app(scope, receive, send)
        finally:
            current_agent.reset(token)
