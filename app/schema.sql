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
    embedding   vector(768),                -- nomic-embed-text dimension
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (note_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
