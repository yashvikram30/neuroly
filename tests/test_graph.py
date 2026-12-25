import pytest
from fastapi.testclient import TestClient

from app.auth import VIEWER_COOKIE_NAME, get_viewer_token, viewer_cookie_value
from app.graph import build_graph, compute_similar_map, get_note_detail, get_pending_detail, get_related
from app.ingest import ingest_vault
from app.main import app, get_conn
from app.proposals import ProposalError, propose_note


class StaticEmbedder:
    """Assigns deterministic orthogonal/similar 768-dim vectors by note title."""

    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            vec = [0.0] * 768
            for key, v in self.vectors.items():
                if key in t:
                    vec = v
                    break
            out.append(vec)
        return out


def _vec(x: float, y: float, z: float = 0.0) -> list[float]:
    return [x, y, z] + [0.0] * 765


def _seed_vault(db, tmp_path):
    (tmp_path / "masters").mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / "masters" / "upc.md").write_text(
        "# UPC\n\nSee [[timeline]] and [eth](eth.md) and [[Future Note]].\n"
    )
    (tmp_path / "masters" / "eth.md").write_text(
        "# ETH\n\nRelated to [[masters/upc|UPC]].\n"
    )
    (tmp_path / "timeline.md").write_text(
        "# Timeline\n\nKey dates for applications.\n"
    )
    (tmp_path / "notes" / "cooking.md").write_text(
        "# Cooking\n\nPasta recipe with garlic.\n"
    )
    emb = StaticEmbedder(
        {
            "UPC": _vec(1.0, 0.0),
            "ETH": _vec(0.95, 0.3122499),  # ~0.95 cosine with UPC
            "Timeline": _vec(0.8, 0.6),  # ~0.80 cosine with UPC
            "Cooking": _vec(0.0, 0.0, 1.0),  # orthogonal
        }
    )
    ingest_vault(db, emb, tmp_path, commit_each=False)


def test_compute_similar_map_respects_threshold_and_topk():
    vecs = {
        "a.md": _vec(1.0, 0.0),
        "b.md": _vec(0.9, 0.4358899),
        "c.md": _vec(0.7, 0.7141428),
        "d.md": _vec(0.0, 0.0, 1.0),
    }
    sim = compute_similar_map(vecs, min_similarity=0.65, top_k=1)
    assert sim["a.md"][0][0] == "b.md"
    assert len(sim["a.md"]) == 1
    assert sim["d.md"] == []


def test_build_graph_edges_ghosts_pending_and_focus(db, tmp_path):
    _seed_vault(db, tmp_path)
    propose_note(
        db, "muse", "update", "masters/upc.md", "# UPC\n\nUpdated.\n", reason="fresh date"
    )
    propose_note(
        db, "muse", "add", "notes/new.md", "# New Note\n\nDraft.\n", reason="new idea"
    )

    g = build_graph(
        db,
        include_semantic=True,
        include_unresolved=True,
        include_pending=True,
        min_similarity=0.75,
    )
    kinds = {n["kind"] for n in g["nodes"]}
    assert kinds == {"note", "unresolved", "pending"}
    assert g["stats"]["notes"] == 4
    assert g["stats"]["unresolved"] == 1
    assert g["stats"]["pending"] == 2
    assert any(
        e["kind"] == "link"
        and e["source"] == "masters/upc.md"
        and e["target"] == "timeline.md"
        for e in g["edges"]
    )
    assert any(
        e["kind"] == "semantic"
        and {e["source"], e["target"]} == {"masters/upc.md", "masters/eth.md"}
        for e in g["edges"]
    )
    assert any(
        e["kind"] == "pending" and e["target"] == "masters/upc.md"
        for e in g["edges"]
    )

    # Focused neighborhood around cooking.md only contains cooking.md
    local = build_graph(
        db, center="notes/cooking.md", depth=1, include_semantic=True, include_unresolved=True
    )
    assert [n["id"] for n in local["nodes"]] == ["notes/cooking.md"]
    assert local["edges"] == []

    with pytest.raises(ProposalError):
        build_graph(db, center="does-not-exist.md")


def test_get_related_and_details(db, tmp_path):
    _seed_vault(db, tmp_path)
    rel = get_related(db, "masters/upc.md", min_similarity=0.75)
    assert [(o["path"], o["resolved"]) for o in rel["outgoing"]] == [
        ("masters/eth.md", True),
        ("timeline.md", True),
        ("Future Note", False),
    ]
    assert [b["path"] for b in rel["backlinks"]] == ["masters/eth.md"]
    assert [s["path"] for s in rel["similar"]] == ["masters/eth.md", "timeline.md"]

    detail = get_note_detail(db, "masters/upc.md", min_similarity=0.75)
    assert "See [[timeline]]" in detail["content"]
    assert len(detail["backlinks"]) == 1

    receipt = propose_note(
        db, "claude-code", "update", "timeline.md", "# Timeline\n\nUpdated dates.\n", reason="fix"
    )
    pdetail = get_pending_detail(db, receipt["id"])
    assert pdetail["action"] == "update"
    assert "-Key dates for applications." in pdetail["diff"]
    assert "+Updated dates." in pdetail["diff"]


def test_viewer_auth_and_routes():
    token = "super-secret-viewer-token"
    app.dependency_overrides[get_viewer_token] = lambda: token
    app.dependency_overrides[get_conn] = lambda: (_ for _ in ()).throw(
        AssertionError("DB touched")
    )
    try:
        c = TestClient(app)
        # HTML login shell is served publicly
        page = c.get("/graph")
        assert page.status_code == 200
        assert "neuroly graph" in page.text

        # Protected API routes reject without valid cookie
        for path in ("/api/graph", "/api/note?path=a.md", "/api/pending/abcd1234"):
            assert c.get(path).status_code == 401, path

        # Bad login rejected
        assert c.post("/api/login", json={"token": "wrong"}).status_code == 401

        # Good login sets HttpOnly cookie (never the raw token)
        ok = c.post("/api/login", json={"token": token})
        assert ok.status_code == 200
        cookie = ok.cookies.get(VIEWER_COOKIE_NAME)
        assert cookie == viewer_cookie_value(token)
        assert cookie != token

        # Logout clears cookie
        out = c.post("/api/logout")
        assert out.status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_viewer_login_fails_closed_when_unconfigured():
    app.dependency_overrides[get_viewer_token] = lambda: ""
    try:
        c = TestClient(app)
        assert c.post("/api/login", json={"token": "anything"}).status_code == 503
        assert c.get("/api/graph").status_code == 401
    finally:
        app.dependency_overrides.clear()
