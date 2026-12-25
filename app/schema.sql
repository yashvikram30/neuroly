CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS notes (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    path         text NOT NULL UNIQUE,      -- relative path inside the vault
    title        text NOT NULL,
    content_hash text NOT NULL,             -- skip re-embedding unchanged files
    updated_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    note_id     uuid NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    heading     text,                       -- nearest Markdown heading, for citations
    text        text NOT NULL,
    embedding   vector(768),                -- gemini-embedding-001 at 768 dims (app/embeddings.py)
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (note_id, chunk_index)
);

-- No vector index yet: an exact scan is fast for a small vault.
-- Add HNSW (CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)) once chunks reach ~10k.
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);

-- Full note text, so agents can read a whole note (get_context) and updates can be diffed.
ALTER TABLE notes ADD COLUMN IF NOT EXISTS content text;

-- Agent-proposed writes wait here until Yash approves them (scripts/pending.py).
-- Pending text lives in the DB, not the vault, so the hosted server never needs vault access.
CREATE TABLE IF NOT EXISTS pending_notes (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    action     text NOT NULL CHECK (action IN ('add', 'update')),
    path       text NOT NULL,               -- relative path inside the vault
    content    text NOT NULL,               -- full proposed Markdown
    agent      text NOT NULL,               -- which agent proposed it
    reason     text,
    status     text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    created_at timestamptz NOT NULL DEFAULT now(),
    decided_at timestamptz
);
CREATE INDEX IF NOT EXISTS pending_notes_status_idx ON pending_notes (status, created_at);

-- Explicit links extracted from note Markdown ([[wikilinks]] and relative .md links).
-- Stores raw_target; canonical resolution happens against live notes.path so backlinks
-- never go stale when notes are added, approved, or deleted.
CREATE TABLE IF NOT EXISTS note_links (
    id             bigserial PRIMARY KEY,
    source_note_id uuid NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    raw_target     text NOT NULL,
    link_kind      text NOT NULL CHECK (link_kind IN ('wikilink', 'markdown')),
    UNIQUE (source_note_id, raw_target, link_kind)
);
CREATE INDEX IF NOT EXISTS note_links_source_idx ON note_links (source_note_id);
