from fastapi.testclient import TestClient

from app.auth import agent_for_key, get_agent_keys, parse_agent_keys
from app.main import app, get_conn, get_embedder

RAW = "claude-code:abc123,muse:def456"


def test_parse_agent_keys():
    assert parse_agent_keys(RAW) == {"abc123": "claude-code", "def456": "muse"}


def test_parse_ignores_blanks_and_malformed():
    assert parse_agent_keys(" ,noColon, :nokeyname,name: ") == {}


def test_known_key_returns_agent_name():
    assert agent_for_key(RAW, "def456") == "muse"


def test_unknown_or_empty_key_is_rejected():
    assert agent_for_key(RAW, "nope") is None
    assert agent_for_key(RAW, "") is None
    assert agent_for_key("", "") is None


def _client(keys: str = RAW) -> TestClient:
    # get_conn/get_embedder are overridden so a 401 can never touch the DB or Gemini.
    app.dependency_overrides[get_agent_keys] = lambda: keys
    app.dependency_overrides[get_conn] = lambda: (_ for _ in ()).throw(
        AssertionError("DB touched")
    )
    app.dependency_overrides[get_embedder] = lambda: (_ for _ in ()).throw(
        AssertionError("embedder touched")
    )
    return TestClient(app)


def test_search_requires_key():
    try:
        c = _client()
        for headers in (
            {},
            {"Authorization": "Bearer nope"},
            {"Authorization": "Basic abc123"},
            {"Authorization": "Bearer "},
        ):
            r = c.get("/search", params={"q": "x"}, headers=headers)
            assert r.status_code == 401, headers
            assert r.headers["www-authenticate"] == "Bearer"
    finally:
        app.dependency_overrides.clear()


def test_search_rejects_everything_when_no_keys_configured():
    try:
        r = _client("").get(
            "/search", params={"q": "x"}, headers={"Authorization": "Bearer "}
        )
        assert r.status_code == 401
    finally:
        app.dependency_overrides.clear()
