"""Read-only tool logic shared by the MCP server. Plain functions, so they are easy to test."""

import psycopg

from app.proposals import ProposalError, validate_path


def get_context(conn: psycopg.Connection, path: str) -> dict:
    """Full text of one note, for reading around a search hit."""
    rel = validate_path(path)
    row = conn.execute(
        "select id, title, content, updated_at from notes where path = %s", (rel,)
    ).fetchone()
    if not row:
        raise ProposalError(f"no note at {rel}")
    note_id, title, content, updated_at = row
    if content is None:  # not backfilled yet: rebuild from chunks (may repeat overlap)
        content = "\n\n".join(
            r[0]
            for r in conn.execute(
                "select text from chunks where note_id = %s order by chunk_index",
                (note_id,),
            )
        )
    return {
        "path": rel,
        "title": title,
        "citation": rel,
        "updated_at": updated_at.isoformat(),
        "content": content,
    }


def list_recent(conn: psycopg.Connection, limit: int = 10) -> list[dict]:
    limit = max(1, min(limit, 50))
    rows = conn.execute(
        "select path, title, updated_at from notes order by updated_at desc, path limit %s",
        (limit,),
    ).fetchall()
    return [{"path": p, "title": t, "updated_at": u.isoformat()} for p, t, u in rows]
