from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, Query

from app.auth import require_agent
from app.db import connect
from app.embeddings import GeminiEmbedder
from app.mcp_server import AgentAuthMiddleware, mcp
from app.search import search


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


# MCP lives at /mcp. Mounted last so the routes above win; AgentAuthMiddleware guards it.
app.mount("/", AgentAuthMiddleware(mcp.streamable_http_app()))
