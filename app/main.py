from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, Query

from app.db import connect
from app.embeddings import GeminiEmbedder
from app.search import search

# NOTE: no authentication yet (Day 3). Run locally only; do not deploy before API-key auth exists.
app = FastAPI(title="neuroly")


def get_conn() -> Iterator:
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def get_embedder() -> GeminiEmbedder:
    return GeminiEmbedder()


@app.get("/search")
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
