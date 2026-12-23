import pytest

from app.db import Settings, connect, init_schema


@pytest.fixture
def conn():
    """Real Neon connection. Skips without DATABASE_URL. Rolls back, so tests leave no data."""
    if not Settings().database_url:
        pytest.skip("no DATABASE_URL set (see .env.example)")
    c = connect()
    init_schema(c)
    yield c
    c.rollback()
    c.close()


@pytest.fixture
def db(conn):
    """Like `conn`, but starts with empty notes. The delete is rolled back, so real data is safe."""
    conn.execute("delete from notes")
    return conn
