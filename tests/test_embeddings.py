import math

import httpx
import pytest

from app.db import Settings
from app.embeddings import DIMENSIONS, GeminiEmbedder, normalize


def test_normalize_gives_unit_length():
    v = normalize([3.0, 4.0])
    assert v == pytest.approx([0.6, 0.8])


def test_normalize_zero_vector_is_unchanged():
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


def _mock_embedder(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiEmbedder(api_key="test", client=client)


def test_embed_documents_batches_and_normalizes():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        reqs = json.loads(request.content)["requests"]
        calls.append(len(reqs))
        assert all(r["taskType"] == "RETRIEVAL_DOCUMENT" for r in reqs)
        return httpx.Response(
            200, json={"embeddings": [{"values": [3.0, 4.0]} for _ in reqs]}
        )

    vecs = _mock_embedder(handler).embed_documents(["x"] * 120)
    assert calls == [50, 50, 20]
    assert len(vecs) == 120 and vecs[0] == pytest.approx([0.6, 0.8])


def test_query_uses_query_task_type():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen["task"] = json.loads(request.content)["requests"][0]["taskType"]
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0]}]})

    _mock_embedder(handler).embed_query("when is the deadline?")
    assert seen["task"] == "RETRIEVAL_QUERY"


def test_retries_on_rate_limit(monkeypatch):
    monkeypatch.setattr("app.embeddings.time.sleep", lambda s: None)
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, json={})
        return httpx.Response(200, json={"embeddings": [{"values": [1.0]}]})

    assert _mock_embedder(handler).embed_query("q") == [1.0]
    assert attempts["n"] == 3


@pytest.mark.skipif(not Settings().gemini_api_key, reason="no GEMINI_API_KEY in .env")
def test_live_gemini_returns_unit_768_vectors():
    e = GeminiEmbedder()
    doc = e.embed_documents(["applications close in March"])[0]
    assert len(doc) == DIMENSIONS
    assert math.sqrt(sum(x * x for x in doc)) == pytest.approx(1.0, abs=1e-6)
    # meaning match beats an unrelated text even with no shared words
    q = e.embed_query("when is the deadline?")
    other = e.embed_documents(["bananas are yellow"])[0]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert dot(q, doc) > dot(q, other)
