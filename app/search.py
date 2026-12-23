import math
import re
from dataclasses import dataclass
from typing import Protocol

import psycopg

RRF_K = 60
POOL = 20  # candidates taken from each ranker before merging
BM25_K1 = 1.5
BM25_B = 0.75

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "am",
        "do",
        "does",
        "did",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "and",
        "or",
        "but",
        "with",
        "from",
        "by",
        "as",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "me",
        "my",
        "we",
        "you",
        "your",
        "when",
        "what",
        "where",
        "which",
        "who",
        "how",
        "why",
        "can",
        "could",
        "should",
        "would",
        "will",
    ]
)
_SUFFIXES = ("ing", "ed", "es", "s", "e")


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class SearchResult:
    n: int  # 1-based, so an agent can cite it as [n]
    chunk_id: int
    path: str
    title: str
    heading: str | None
    text: str
    score: float
    citation: str  # e.g. "timeline.md › Key Dates › Now to January 2027"


def _stem(word: str) -> str:
    """Very crude stemmer so 'application'/'applications' and 'close'/'closes' match."""
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS]


def bm25_rank(
    query_tokens: list[str], docs: dict[int, list[str]]
) -> list[tuple[int, float]]:
    """Score every doc against the query with BM25. Returns (id, score) best first, score > 0 only."""
    if not docs or not query_tokens:
        return []
    n = len(docs)
    avg_len = sum(len(t) for t in docs.values()) / n or 1.0
    df = {q: sum(1 for t in docs.values() if q in t) for q in set(query_tokens)}
    scored: list[tuple[int, float]] = []
    for doc_id, tokens in docs.items():
        score = 0.0
        for q in set(query_tokens):
            tf = tokens.count(q)
            if not tf:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            score += (
                idf
                * tf
                * (BM25_K1 + 1)
                / (tf + BM25_K1 * (1 - BM25_B + BM25_B * len(tokens) / avg_len))
            )
        if score > 0:
            scored.append((doc_id, score))
    return sorted(scored, key=lambda x: (-x[1], x[0]))


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: merge ranked id lists by summing 1/(k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def search(
    conn: psycopg.Connection, embedder: QueryEmbedder, query: str, limit: int = 5
) -> list[SearchResult]:
    rows = conn.execute(
        "select c.id, n.path, n.title, c.heading, c.text"
        " from chunks c join notes n on n.id = c.note_id"
    ).fetchall()
    if not rows:
        return []
    info = {r[0]: r for r in rows}

    # 1. keyword ranking (BM25 over title + heading + text)
    docs = {r[0]: tokenize(f"{r[2]} {r[3] or ''} {r[4]}") for r in rows}
    keyword_ids = [i for i, _ in bm25_rank(tokenize(query), docs)[:POOL]]

    # 2. meaning ranking (cosine distance to the query embedding)
    qvec = embedder.embed_query(query)
    vector_ids = [
        r[0]
        for r in conn.execute(
            "select id from chunks where embedding is not null"
            " order by embedding <=> %s::vector limit %s",
            (qvec, POOL),
        ).fetchall()
    ]

    # 3. merge the two rankings
    results: list[SearchResult] = []
    for n, (chunk_id, score) in enumerate(
        rrf([keyword_ids, vector_ids])[:limit], start=1
    ):
        _, path, title, heading, text = info[chunk_id]
        results.append(
            SearchResult(
                n=n,
                chunk_id=chunk_id,
                path=path,
                title=title,
                heading=heading,
                text=text,
                score=round(score, 5),
                citation=f"{path} › {heading}" if heading else path,
            )
        )
    return results
