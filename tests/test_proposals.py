import hashlib

import pytest

from app.ingest import ingest_note
from app.proposals import (
    MAX_PENDING_PER_AGENT,
    ProposalError,
    approve,
    get_pending,
    list_pending,
    propose_note,
    reject,
    validate_path,
)
from app.tools import get_context, list_recent


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[0.0] * 767 + [1.0] for _ in texts]


NOTE = "# UPC\n\n## Deadlines\n\nApplications close on 3 March.\n"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "/abs.md",
        "../x.md",
        "a/../../x.md",
        "a\\b.md",
        ".hidden.md",
        ".git/x.md",
        "a/.secret/x.md",
        "inbox/x.md",
        "inbox/pending/x.md",
        "notes.txt",
        "x" * 201 + ".md",
        "a\x00.md",
    ],
)
def test_validate_path_rejects(bad):
    with pytest.raises(ProposalError):
        validate_path(bad)


def test_validate_path_accepts_and_normalizes():
    assert validate_path("masters/upc.md") == "masters/upc.md"
    assert validate_path("  a//b.MD ") == "a/b.MD"


def test_add_goes_to_pending_and_is_not_searchable(db):
    receipt = propose_note(db, "muse", "add", "upc.md", NOTE, "found it in an email")
    assert receipt["status"] == "pending"
    assert (
        db.execute("select count(*) from notes where path = 'upc.md'").fetchone()[0]
        == 0
    )
    pending = list_pending(db)
    assert [(p.agent, p.path, p.action) for p in pending] == [("muse", "upc.md", "add")]
    assert pending[0].reason == "found it in an email"


def test_add_existing_and_update_missing_are_rejected(db, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nhello\n")
    ingest_note(db, FakeEmbedder(), tmp_path, tmp_path / "a.md")
    with pytest.raises(ProposalError, match="already exists"):
        propose_note(db, "muse", "add", "a.md", "# A\n\nnew")
    with pytest.raises(ProposalError, match="does not exist"):
        propose_note(db, "muse", "update", "missing.md", "# M\n\nnew")
    with pytest.raises(ProposalError, match="identical"):
        propose_note(db, "muse", "update", "a.md", "# A\n\nhello")


def test_empty_oversized_and_bad_action_are_rejected(db):
    with pytest.raises(ProposalError):
        propose_note(db, "muse", "add", "x.md", "   \n")
    with pytest.raises(ProposalError):
        propose_note(db, "muse", "add", "x.md", "a" * 50_001)
    with pytest.raises(ProposalError):
        propose_note(db, "muse", "delete", "x.md", "# X\n\ny")


def test_per_agent_pending_cap(db):
    for i in range(MAX_PENDING_PER_AGENT):
        propose_note(db, "muse", "add", f"n{i}.md", f"# N{i}\n\ntext")
    with pytest.raises(ProposalError, match="waiting"):
        propose_note(db, "muse", "add", "overflow.md", "# O\n\ntext")
    propose_note(
        db, "claude-code", "add", "other-agent.md", "# O\n\ntext"
    )  # separate budget


def test_approve_writes_vault_file_and_makes_note_searchable(db, tmp_path):
    receipt = propose_note(db, "muse", "add", "masters/upc.md", NOTE)
    p = approve(db, FakeEmbedder(), tmp_path, receipt["id"][:6])
    assert p.status == "approved"
    assert (tmp_path / "masters/upc.md").read_text() == NOTE
    row = db.execute(
        "select content_hash, content from notes where path = 'masters/upc.md'"
    ).fetchone()
    assert row[0] == hashlib.sha256(NOTE.encode()).hexdigest() and row[1] == NOTE
    assert (
        db.execute(
            "select count(*) from chunks c join notes n on n.id = c.note_id where n.path = 'masters/upc.md'"
        ).fetchone()[0]
        >= 1
    )
    assert list_pending(db) == []
    with pytest.raises(ProposalError, match="already approved"):
        approve(db, FakeEmbedder(), tmp_path, receipt["id"])


def test_approve_update_replaces_note(db, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nold text\n")
    ingest_note(db, FakeEmbedder(), tmp_path, tmp_path / "a.md")
    receipt = propose_note(db, "muse", "update", "a.md", "# A\n\nnew text")
    approve(db, FakeEmbedder(), tmp_path, receipt["id"])
    assert (tmp_path / "a.md").read_text() == "# A\n\nnew text\n"
    assert get_context(db, "a.md")["content"] == "# A\n\nnew text\n"


def test_approve_refuses_to_clobber_or_escape(db, tmp_path):
    (tmp_path / "taken.md").write_text("# Mine\n\nprecious\n")
    receipt = propose_note(db, "muse", "add", "taken.md", "# Theirs\n\nother")
    with pytest.raises(ProposalError, match="already exists in the vault"):
        approve(db, FakeEmbedder(), tmp_path, receipt["id"])
    assert (tmp_path / "taken.md").read_text() == "# Mine\n\nprecious\n"

    # even a row written straight into the table (bypassing propose_note) cannot escape the vault
    db.execute(
        "insert into pending_notes (action, path, content, agent) values ('add', '../evil.md', 'x', 'bad')"
    )
    evil = next(p for p in list_pending(db) if p.agent == "bad")
    with pytest.raises(ProposalError):
        approve(db, FakeEmbedder(), tmp_path / "sub", evil.id)
    assert not (tmp_path / "evil.md").exists()


def test_reject_and_ambiguous_ids(db):
    r = propose_note(db, "muse", "add", "x.md", "# X\n\ny")
    assert reject(db, r["id"]).status == "rejected"
    assert list_pending(db) == []
    with pytest.raises(ProposalError, match="already rejected"):
        reject(db, r["id"])
    with pytest.raises(ProposalError, match="at least 4"):
        get_pending(db, "ab")
    with pytest.raises(ProposalError, match="no proposal"):
        get_pending(db, "ffffffff")


def test_get_context_and_list_recent(db, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nalpha\n")
    (tmp_path / "b.md").write_text("# B\n\nbeta\n")
    for n in ("a.md", "b.md"):
        ingest_note(db, FakeEmbedder(), tmp_path, tmp_path / n)
    ctx = get_context(db, "a.md")
    assert (
        ctx["title"] == "A" and "alpha" in ctx["content"] and ctx["citation"] == "a.md"
    )
    assert {r["path"] for r in list_recent(db, 10)} == {"a.md", "b.md"}
    assert len(list_recent(db, 1)) == 1
    with pytest.raises(ProposalError, match="no note"):
        get_context(db, "nope.md")
    with pytest.raises(ProposalError):
        get_context(db, "../etc/passwd.md")
