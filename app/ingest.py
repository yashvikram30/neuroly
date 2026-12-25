import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import psycopg

from app.chunking import Chunk, chunk_markdown
from app.links import extract_links

EXCLUDE_DIRS = {"inbox"}  # agent proposals wait here until approved


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class IngestResult:
    added: int = 0
    updated: int = 0
    skipped: int = 0
    removed: int = 0


def iter_markdown(vault: Path) -> Iterator[Path]:
    """Yield .md files in the vault, skipping dot-folders, dot-files and EXCLUDE_DIRS."""
    for path in sorted(vault.rglob("*.md")):
        rel = path.relative_to(vault)
        if rel.name.startswith("."):
            continue
        if any(part.startswith(".") or part in EXCLUDE_DIRS for part in rel.parts[:-1]):
            continue
        yield path


def note_title(markdown: str, path: Path) -> str:
    m = re.search(r"^#\s+(.*\S)\s*$", markdown, flags=re.MULTILINE)
    return m.group(1) if m else path.stem


def _embed_input(title: str, chunk: Chunk) -> str:
    """Text sent to the embedder: heading context first, so 'UPC › Deadlines' helps matching."""
    context = chunk.heading or title
    return f"{context}\n\n{chunk.text}"


def _replace_links(
    conn: psycopg.Connection, note_id, markdown: str, rel_path: str
) -> None:
    links = extract_links(markdown, source_path=rel_path)
    conn.execute("delete from note_links where source_note_id = %s", (note_id,))
    if links:
        with conn.cursor() as cur:
            cur.executemany(
                "insert into note_links (source_note_id, raw_target, link_kind)"
                " values (%s, %s, %s)",
                [(note_id, link.raw_target, link.link_kind) for link in links],
            )


def ingest_note(
    conn: psycopg.Connection, embedder: Embedder, vault: Path, path: Path
) -> str:
    """Ingest one file. Returns 'added', 'updated' or 'skipped'. Does not commit."""
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(vault).as_posix()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    row = conn.execute(
        "select id, content_hash, content from notes where path = %s", (rel,)
    ).fetchone()
    if row and row[1] == digest:
        if (
            row[2] is None
        ):  # note ingested before the content column existed: backfill, no re-embed
            conn.execute("update notes set content = %s where id = %s", (text, row[0]))
        has_links = conn.execute(
            "select 1 from note_links where source_note_id = %s limit 1", (row[0],)
        ).fetchone()
        if not has_links:
            links = extract_links(text, source_path=rel)
            if links:
                with conn.cursor() as cur:
                    cur.executemany(
                        "insert into note_links (source_note_id, raw_target, link_kind)"
                        " values (%s, %s, %s) on conflict do nothing",
                        [(row[0], link.raw_target, link.link_kind) for link in links],
                    )
        return "skipped"

    title = note_title(text, path)
    chunks = chunk_markdown(text)
    vectors = (
        embedder.embed_documents([_embed_input(title, c) for c in chunks])
        if chunks
        else []
    )

    note_id = conn.execute(
        """
        insert into notes (path, title, content_hash, content) values (%s, %s, %s, %s)
        on conflict (path) do update
            set title = excluded.title,
                content_hash = excluded.content_hash,
                content = excluded.content,
                updated_at = now()
        returning id
        """,
        (rel, title, digest, text),
    ).fetchone()[0]
    conn.execute("delete from chunks where note_id = %s", (note_id,))
    with conn.cursor() as cur:
        cur.executemany(
            "insert into chunks (note_id, chunk_index, heading, text, embedding)"
            " values (%s, %s, %s, %s, %s)",
            [(note_id, c.index, c.heading, c.text, v) for c, v in zip(chunks, vectors)],
        )
    _replace_links(conn, note_id, text, rel)
    return "updated" if row else "added"


def ingest_vault(
    conn: psycopg.Connection,
    embedder: Embedder,
    vault: Path,
    *,
    prune: bool = True,
    commit_each: bool = True,
) -> IngestResult:
    if not vault.is_dir():
        raise FileNotFoundError(f"vault not found: {vault}")
    files = list(iter_markdown(vault))
    if not files:
        raise ValueError(f"no Markdown files in {vault}; refusing to ingest or prune")

    result = IngestResult()
    for path in files:
        status = ingest_note(conn, embedder, vault, path)
        setattr(result, status, getattr(result, status) + 1)
        if commit_each:
            conn.commit()

    if prune:
        keep = [p.relative_to(vault).as_posix() for p in files]
        gone = conn.execute(
            "delete from notes where path <> all(%s) returning path", (keep,)
        ).fetchall()
        result.removed = len(gone)
        if commit_each:
            conn.commit()
    return result
