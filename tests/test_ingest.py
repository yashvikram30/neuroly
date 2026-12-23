import pytest

from app.ingest import ingest_vault, iter_markdown


class FakeEmbedder:
    """Deterministic stand-in for Gemini: no network, records what it was asked to embed."""

    def __init__(self):
        self.calls = 0
        self.inputs: list[str] = []

    def embed_documents(self, texts):
        self.calls += 1
        self.inputs.extend(texts)
        return [[1.0] + [0.0] * 767 for _ in texts]


@pytest.fixture
def db(conn):
    conn.execute("delete from notes")  # rolled back at teardown; real data is safe
    return conn


def _run(db, vault, emb, **kw):
    return ingest_vault(db, emb, vault, commit_each=False, **kw)


def _vault(tmp_path):
    (tmp_path / "a.md").write_text("# Alpha\n\n## Deadlines\nApplications close in March.\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("No heading here, just text.\n")
    return tmp_path


def test_adds_notes_and_chunks(db, tmp_path):
    r = _run(db, _vault(tmp_path), FakeEmbedder())
    assert (r.added, r.updated, r.skipped, r.removed) == (2, 0, 0, 0)
    notes = dict(db.execute("select path, title from notes").fetchall())
    assert notes == {"a.md": "Alpha", "sub/b.md": "b"}  # title falls back to filename
    heading, text = db.execute(
        "select heading, text from chunks c join notes n on n.id=c.note_id"
        " where n.path='a.md'"
    ).fetchone()
    assert heading == "Alpha › Deadlines" and "March" in text


def test_rerun_skips_unchanged_without_calling_embedder(db, tmp_path):
    vault, emb = _vault(tmp_path), FakeEmbedder()
    _run(db, vault, emb)
    calls = emb.calls
    r = _run(db, vault, emb)
    assert (r.added, r.updated, r.skipped) == (0, 0, 2)
    assert emb.calls == calls


def test_changed_file_replaces_its_chunks(db, tmp_path):
    vault = _vault(tmp_path)
    _run(db, vault, FakeEmbedder())
    (vault / "a.md").write_text("# Alpha\n\n## Deadlines\nNow closes in May.\n")
    r = _run(db, vault, FakeEmbedder())
    assert (r.updated, r.skipped) == (1, 1)
    texts = [t for (t,) in db.execute("select text from chunks").fetchall()]
    assert any("May" in t for t in texts) and not any("March" in t for t in texts)


def test_deleted_file_is_pruned(db, tmp_path):
    vault = _vault(tmp_path)
    _run(db, vault, FakeEmbedder())
    (vault / "sub" / "b.md").unlink()
    r = _run(db, vault, FakeEmbedder())
    assert r.removed == 1
    assert [p for (p,) in db.execute("select path from notes").fetchall()] == ["a.md"]


def test_no_prune_keeps_missing_notes(db, tmp_path):
    vault = _vault(tmp_path)
    _run(db, vault, FakeEmbedder())
    (vault / "sub" / "b.md").unlink()
    r = _run(db, vault, FakeEmbedder(), prune=False)
    assert r.removed == 0
    assert db.execute("select count(*) from notes").fetchone()[0] == 2


def test_embed_input_includes_heading_context(db, tmp_path):
    emb = FakeEmbedder()
    _run(db, _vault(tmp_path), emb)
    assert any(i.startswith("Alpha › Deadlines\n\n") for i in emb.inputs)


def test_empty_vault_is_refused(db, tmp_path):
    with pytest.raises(ValueError, match="no Markdown files"):
        _run(db, tmp_path, FakeEmbedder())


def test_missing_vault_is_refused(db, tmp_path):
    with pytest.raises(FileNotFoundError):
        _run(db, tmp_path / "nope", FakeEmbedder())


def test_iter_markdown_skips_inbox_and_dot_folders(tmp_path):
    for rel in ["keep.md", "x/keep2.md", "inbox/pending.md", ".git/c.md", ".obsidian/n.md", ".hidden.md"]:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("# t\n")
    names = [p.relative_to(tmp_path).as_posix() for p in iter_markdown(tmp_path)]
    assert names == ["keep.md", "x/keep2.md"]
