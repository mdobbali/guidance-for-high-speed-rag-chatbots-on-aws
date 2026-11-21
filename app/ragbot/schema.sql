-- ragbot schema. __EMBED_DIM__ is replaced at apply time (Titan V2 default: 1024).
-- Every row carries tenant_id and row-level security limits a session to the
-- tenant set with: SELECT set_config('app.tenant_id', '<tenant>', true);
-- Roles with superuser or BYPASSRLS skip these policies: connect the app as a
-- dedicated role without them.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    tenant_id    text        NOT NULL,
    doc_id       text        NOT NULL,
    sha256       text        NOT NULL,
    version      text        NOT NULL,
    title        text        NOT NULL,
    source_uri   text,
    is_current   boolean     NOT NULL DEFAULT true,
    ingested_by  text        NOT NULL,
    ingested_at  timestamptz NOT NULL DEFAULT now(),
    superseded_at timestamptz,
    PRIMARY KEY (tenant_id, doc_id, sha256)
);

-- At most one current version per document.
CREATE UNIQUE INDEX IF NOT EXISTS documents_one_current
    ON documents (tenant_id, doc_id) WHERE is_current;

CREATE TABLE IF NOT EXISTS chunks (
    tenant_id    text    NOT NULL,
    chunk_id     text    NOT NULL,
    doc_id       text    NOT NULL,
    doc_sha256   text    NOT NULL,
    ordinal      integer NOT NULL,
    section      text    NOT NULL,
    page_start   integer NOT NULL,
    page_end     integer NOT NULL,
    content      text    NOT NULL,
    content_hash text    NOT NULL,
    embedding    vector(__EMBED_DIM__) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    PRIMARY KEY (tenant_id, chunk_id),
    FOREIGN KEY (tenant_id, doc_id, doc_sha256)
        REFERENCES documents (tenant_id, doc_id, sha256) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (tenant_id, doc_id, doc_sha256);

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'documents' AND policyname = 'tenant_isolation') THEN
        CREATE POLICY tenant_isolation ON documents
            USING (tenant_id = current_setting('app.tenant_id', true))
            WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE tablename = 'chunks' AND policyname = 'tenant_isolation') THEN
        CREATE POLICY tenant_isolation ON chunks
            USING (tenant_id = current_setting('app.tenant_id', true))
            WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
    END IF;
END
$$;
