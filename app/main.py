from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.auth import (
    VIEWER_COOKIE_NAME,
    get_viewer_token,
    require_agent,
    require_viewer,
    verify_viewer_token,
    viewer_cookie_value,
)
from app.db import connect
from app.embeddings import GeminiEmbedder
from app.graph import (
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    build_graph,
    get_note_detail,
    get_pending_detail,
)
from app.mcp_server import AgentAuthMiddleware, mcp
from app.proposals import ProposalError
from app.search import search

GRAPH_HTML_PATH = Path(__file__).parent / "static" / "graph.html"


class LoginRequest(BaseModel):
    token: str


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    async with (
        mcp.session_manager.run()
    ):  # the MCP sub-app needs its session manager running
        yield


app = FastAPI(title="neuroly", lifespan=lifespan)


def get_conn() -> Iterator:
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def get_embedder() -> GeminiEmbedder:
    return GeminiEmbedder()


# Auth runs first: a bad key is rejected before any DB connection or Gemini client is created.
@app.get("/search", dependencies=[Depends(require_agent)])
def search_endpoint(
    q: Annotated[str, Query(min_length=1)],
    conn: Annotated[psycopg.Connection, Depends(get_conn)],
    embedder: Annotated[GeminiEmbedder, Depends(get_embedder)],
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
):
    return {
        "query": q,
        "results": [asdict(r) for r in search(conn, embedder, q, limit)],
    }


def _proposal_http_error(exc: ProposalError) -> HTTPException:
    msg = str(exc)
    status = 404 if msg.startswith(("no note", "no proposal")) else 400
    return HTTPException(status_code=status, detail=msg)


@app.get("/graph", response_class=HTMLResponse)
def graph_page() -> HTMLResponse:
    return HTMLResponse(GRAPH_HTML_PATH.read_text(encoding="utf-8"))


@app.post("/api/login")
def viewer_login(
    body: LoginRequest,
    request: Request,
    response: Response,
    expected: Annotated[str, Depends(get_viewer_token)],
):
    if not expected:
        raise HTTPException(
            status_code=503, detail="VIEWER_TOKEN is not configured on the server"
        )
    if not verify_viewer_token(expected, body.token.strip()):
        raise HTTPException(status_code=401, detail="Invalid viewer token")
    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    response.set_cookie(
        key=VIEWER_COOKIE_NAME,
        value=viewer_cookie_value(expected),
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=60 * 60 * 24 * 30,
        path="/",
    )
    return {"ok": True}


@app.post("/api/logout")
def viewer_logout(response: Response):
    response.delete_cookie(key=VIEWER_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/graph", dependencies=[Depends(require_viewer)])
def graph_endpoint(
    conn: Annotated[psycopg.Connection, Depends(get_conn)],
    center: Annotated[str | None, Query()] = None,
    depth: Annotated[int, Query(ge=1, le=4)] = 1,
    include_semantic: bool = True,
    include_unresolved: bool = True,
    include_pending: bool = False,
    min_similarity: Annotated[float, Query(ge=0.0, le=1.0)] = DEFAULT_MIN_SIMILARITY,
    top_k: Annotated[int, Query(ge=1, le=20)] = DEFAULT_TOP_K,
):
    try:
        return build_graph(
            conn,
            center=center,
            depth=depth,
            include_semantic=include_semantic,
            include_unresolved=include_unresolved,
            include_pending=include_pending,
            min_similarity=min_similarity,
            top_k=top_k,
        )
    except ProposalError as exc:
        raise _proposal_http_error(exc) from exc


@app.get("/api/note", dependencies=[Depends(require_viewer)])
def note_detail_endpoint(
    path: Annotated[str, Query(min_length=1)],
    conn: Annotated[psycopg.Connection, Depends(get_conn)],
    limit: Annotated[int, Query(ge=1, le=20)] = 8,
    min_similarity: Annotated[float, Query(ge=0.0, le=1.0)] = DEFAULT_MIN_SIMILARITY,
):
    try:
        return get_note_detail(
            conn, path, limit=limit, min_similarity=min_similarity
        )
    except ProposalError as exc:
        raise _proposal_http_error(exc) from exc


@app.get("/api/pending/{pid}", dependencies=[Depends(require_viewer)])
def pending_detail_endpoint(
    pid: str,
    conn: Annotated[psycopg.Connection, Depends(get_conn)],
):
    try:
        return get_pending_detail(conn, pid)
    except ProposalError as exc:
        raise _proposal_http_error(exc) from exc


# MCP lives at /mcp. Mounted last so the routes above win; AgentAuthMiddleware guards it.
app.mount("/", AgentAuthMiddleware(mcp.streamable_http_app()))
