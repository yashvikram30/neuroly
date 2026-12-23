import pytest

from app.db import Settings, connect, init_schema


@pytest.fixture
def conn():
    if not Settings().database_url:
        pytest.skip("no DATABASE_URL set (see .env.example)")
    c = connect()
    init_schema(c)
    yield c
    c.rollback()  # tests never leave data behind
    c.close()


def test_tables_exist(conn):
    rows = conn.execute(
        "select table_name from information_schema.tables where table_schema='public'"
    ).fetchall()
    names = {r[0] for r in rows}
    assert {"notes", "chunks"} <= names


def test_chunk_roundtrip_and_keyword_column(conn):
    note_id = conn.execute(
        "insert into notes (path, title, content_hash) values ('t.md','t','h') returning id"
    ).fetchone()[0]
    conn.execute(
        "insert into chunks (note_id, chunk_index, text, embedding) values (%s, 0, %s, %s)",
        (note_id, "applications close in March", [0.1] * 768),
    )
    hit = conn.execute(
        "select count(*) from chunks where tsv @@ plainto_tsquery('english','application')"
    ).fetchone()[0]
    assert hit == 1
