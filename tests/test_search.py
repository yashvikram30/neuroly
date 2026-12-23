from fastapi.testclient import TestClient

from app.auth import get_agent_keys
from app.main import app, get_conn, get_embedder
from app.search import bm25_rank, rrf, search, tokenize


def _vec(i: int) -> list[float]:
    v = [0.0] * 768
    v[i] = 1.0
    return v


class QueryEmbedder:
    def __init__(self, vec):
        self.vec = vec

    def embed_query(self, text):
        return self.vec


def _seed(db, rows):
    """rows: (path, heading, text, embedding_axis). Inserts notes + one chunk each."""
    for path, heading, text, axis in rows:
        note_id = db.execute(
            "insert into notes (path, title, content_hash) values (%s, %s, 'h') returning id",
            (path, path.removesuffix(".md")),
        ).fetchone()[0]
        db.execute(
            "insert into chunks (note_id, chunk_index, heading, text, embedding)"
            " values (%s, 0, %s, %s, %s)",
            (note_id, heading, text, _vec(axis)),
        )


# ---- pure functions: no database ----


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("When is the application deadline?") == tokenize(
        "applications deadlines"
    )


def test_stemmer_matches_close_forms():
    assert tokenize("closes") == tokenize("close") == tokenize("closing")


def test_bm25_rare_term_beats_common_term():
    docs = {
        1: tokenize("visa visa visa sponsorship"),
        2: tokenize("sponsorship remote remote"),
        3: tokenize("remote remote work"),
        4: tokenize("remote office"),
    }
    # 'visa' appears in one doc only, 'remote' in three: the visa doc must win
    ranked = bm25_rank(tokenize("visa remote"), docs)
    assert ranked[0][0] == 1


def test_bm25_ignores_docs_with_no_match():
    assert bm25_rank(tokenize("banana"), {1: tokenize("apple pie")}) == []


def test_rrf_prefers_items_in_both_lists():
    merged = [i for i, _ in rrf([[1, 2, 3], [3, 4, 5]])]
    assert (
        merged[0] == 3
    )  # rank 3 in one list + rank 1 in the other beats rank 1 in just one


def test_rrf_ties_are_stable():
    assert [i for i, _ in rrf([[1], [2]])] == [1, 2]


# ---- hybrid search against the database ----

ROWS = [
    ("kw.md", "Dates", "The visa interview happens soon.", 0),  # keyword match only
    ("vec.md", "Other", "Completely unrelated sentence here.", 1),  # vector match only
    ("both.md", "Visa", "Visa sponsorship details and rules.", 2),  # matches both
]


def test_keyword_only_hit_is_found(db):
    _seed(db, ROWS)
    # query vector is orthogonal to every stored vector: only BM25 can tell them apart
    out = search(db, QueryEmbedder(_vec(100)), "visa interview")
    assert out[0].path == "kw.md"


def test_vector_only_hit_is_found(db):
    _seed(db, ROWS)
    # query words match nothing: only the embedding can tell them apart
    out = search(db, QueryEmbedder(_vec(1)), "zzzz qqqq")
    assert out[0].path == "vec.md"


def test_hit_in_both_rankers_comes_first(db):
    _seed(db, ROWS)
    out = search(db, QueryEmbedder(_vec(2)), "visa sponsorship")
    assert out[0].path == "both.md"
    assert out[0].score > out[1].score


def test_results_carry_citations_and_numbers(db):
    _seed(db, ROWS)
    out = search(db, QueryEmbedder(_vec(2)), "visa", limit=2)
    assert [r.n for r in out] == [1, 2]
    assert out[0].citation == "both.md › Visa"
    assert out[0].text and out[0].title == "both"


def test_empty_database_returns_nothing(db):
    assert search(db, QueryEmbedder(_vec(0)), "anything") == []


def test_limit_is_respected(db):
    _seed(db, ROWS)
    assert len(search(db, QueryEmbedder(_vec(2)), "visa", limit=1)) == 1


# ---- the HTTP endpoint ----


def test_search_endpoint(db):
    _seed(db, ROWS)
    app.dependency_overrides[get_conn] = lambda: db
    app.dependency_overrides[get_embedder] = lambda: QueryEmbedder(_vec(2))
    app.dependency_overrides[get_agent_keys] = lambda: "muse:secret-key"
    try:
        client = TestClient(app)
        auth = {"Authorization": "Bearer secret-key"}
        r = client.get(
            "/search", params={"q": "visa sponsorship", "limit": 2}, headers=auth
        )
        assert r.status_code == 200
        body = r.json()
        assert body["query"] == "visa sponsorship"
        assert body["results"][0]["citation"] == "both.md › Visa"
        assert client.get("/search", headers=auth).status_code == 422  # q is required
    finally:
        app.dependency_overrides.clear()
