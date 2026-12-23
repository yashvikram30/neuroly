"""Agent-proposed notes: validate, queue in `pending_notes`, and apply on approval.

Nothing here commits. Callers (MCP tools, scripts/pending.py) own the transaction.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

import psycopg

from app.ingest import EXCLUDE_DIRS, Embedder, ingest_note

MAX_CONTENT_CHARS = 50_000
MAX_REASON_CHARS = 500
MAX_PENDING_PER_AGENT = 25


class ProposalError(ValueError):
    """A proposal was rejected. The message is safe to show to the agent."""


@dataclass
class Pending:
    id: str
    action: str
    path: str
    content: str
    agent: str
    reason: str | None
    status: str
    created_at: datetime


_COLUMNS = "id::text, action, path, content, agent, reason, status, created_at"


def validate_path(raw: str) -> str:
    """Return a clean vault-relative path like 'masters/upc.md', or raise ProposalError."""
    p = (raw or "").strip()
    if not p or len(p) > 200:
        raise ProposalError("path must be 1-200 characters")
    if p.startswith("/") or "\\" in p or any(ord(c) < 32 for c in p):
        raise ProposalError(
            "path must be relative, use '/' separators, no control characters"
        )
    parts = PurePosixPath(p).parts
    if any(
        part.startswith(".") for part in parts
    ):  # blocks '..', '.', dot-files and dot-folders
        raise ProposalError("path must not contain '.' or '..' or hidden parts")
    if parts[0] in EXCLUDE_DIRS:
        raise ProposalError(f"path must not start with '{parts[0]}/'")
    if not parts[-1].lower().endswith(".md"):
        raise ProposalError("path must end in .md")
    return PurePosixPath(*parts).as_posix()


def propose_note(
    conn: psycopg.Connection,
    agent: str,
    action: str,
    path: str,
    content: str,
    reason: str = "",
) -> dict:
    """Queue a proposed add/update. Returns a small receipt for the agent."""
    if action not in ("add", "update"):
        raise ProposalError("action must be 'add' or 'update'")
    rel = validate_path(path)
    content = content.replace("\r\n", "\n")
    if not content.strip():
        raise ProposalError("content is empty")
    if len(content) > MAX_CONTENT_CHARS:
        raise ProposalError(f"content is over {MAX_CONTENT_CHARS} characters")

    existing = conn.execute(
        "select content from notes where path = %s", (rel,)
    ).fetchone()
    if action == "add" and existing:
        raise ProposalError(f"{rel} already exists; use update_note to change it")
    if action == "update" and not existing:
        raise ProposalError(f"{rel} does not exist; use add_note to create it")
    if (
        action == "update"
        and existing[0] is not None
        and existing[0].strip() == content.strip()
    ):
        raise ProposalError("content is identical to the current note")

    waiting = conn.execute(
        "select count(*) from pending_notes where agent = %s and status = 'pending'",
        (agent,),
    ).fetchone()[0]
    if waiting >= MAX_PENDING_PER_AGENT:
        raise ProposalError(
            f"{waiting} proposals from {agent} are already waiting for approval; try again later"
        )

    pid = conn.execute(
        "insert into pending_notes (action, path, content, agent, reason)"
        " values (%s, %s, %s, %s, %s) returning id::text",
        (action, rel, content, agent, reason.strip()[:MAX_REASON_CHARS] or None),
    ).fetchone()[0]
    return {
        "id": pid,
        "status": "pending",
        "action": action,
        "path": rel,
        "message": "Saved for review. It is not searchable until Yash approves it.",
    }


def list_pending(conn: psycopg.Connection) -> list[Pending]:
    rows = conn.execute(
        f"select {_COLUMNS} from pending_notes where status = 'pending' order by created_at"
    ).fetchall()
    return [Pending(*r) for r in rows]


def get_pending(conn: psycopg.Connection, pid: str) -> Pending:
    """Find a pending proposal by full id or unique prefix (at least 4 characters)."""
    pid = pid.strip().lower()
    if len(pid) < 4:
        raise ProposalError("give at least 4 characters of the id")
    rows = conn.execute(
        f"select {_COLUMNS} from pending_notes where starts_with(id::text, %s)", (pid,)
    ).fetchall()
    if not rows:
        raise ProposalError(f"no proposal matches '{pid}'")
    if len(rows) > 1:
        raise ProposalError(
            f"'{pid}' matches {len(rows)} proposals; give more characters"
        )
    return Pending(*rows[0])


def _require_pending(p: Pending) -> None:
    if p.status != "pending":
        raise ProposalError(f"proposal {p.id[:8]} is already {p.status}")


def approve(
    conn: psycopg.Connection, embedder: Embedder, vault: Path, pid: str
) -> Pending:
    """Write the proposal into the vault, ingest it (so it becomes searchable), mark approved."""
    p = get_pending(conn, pid)
    _require_pending(p)
    rel = validate_path(p.path)  # re-check: never trust what is stored
    vault = vault.resolve()
    target = (vault / rel).resolve()
    if not target.is_relative_to(vault):
        raise ProposalError("path escapes the vault")

    text = p.content if p.content.endswith("\n") else p.content + "\n"
    if (
        p.action == "add"
        and target.exists()
        and target.read_text(encoding="utf-8") != text
    ):
        raise ProposalError(f"{rel} already exists in the vault with different content")
    if p.action == "update" and not target.exists():
        raise ProposalError(f"{rel} is not in the vault, so it cannot be updated")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    ingest_note(conn, embedder, vault, target)
    conn.execute(
        "update pending_notes set status = 'approved', decided_at = now() where id = %s::uuid",
        (p.id,),
    )
    p.status = "approved"
    return p


def reject(conn: psycopg.Connection, pid: str) -> Pending:
    p = get_pending(conn, pid)
    _require_pending(p)
    conn.execute(
        "update pending_notes set status = 'rejected', decided_at = now() where id = %s::uuid",
        (p.id,),
    )
    p.status = "rejected"
    return p
