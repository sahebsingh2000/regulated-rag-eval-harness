-- PostgreSQL + pgvector + Row-Level Security (RLS) schema
-- Enforces tenant and role isolation at the database layer as defense-in-depth.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    allowed_roles   TEXT[] NOT NULL,
    title           TEXT NOT NULL,
    content         TEXT NOT NULL,
    embedding       vector(1536),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON document_chunks (tenant_id);
CREATE INDEX IF NOT EXISTS idx_chunks_roles  ON document_chunks USING GIN (allowed_roles);

CREATE TABLE IF NOT EXISTS query_audit_log (
    audit_id        BIGSERIAL PRIMARY KEY,
    request_id      TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    user_role       TEXT NOT NULL,
    query_text      TEXT NOT NULL,
    cited_chunk_ids TEXT[] NOT NULL DEFAULT '{}',
    pii_redacted    BOOLEAN NOT NULL DEFAULT FALSE,
    status          TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Enable Row-Level Security on document_chunks
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_role_isolation ON document_chunks;
CREATE POLICY tenant_role_isolation ON document_chunks
    USING (
        tenant_id = current_setting('app.current_tenant', true)
        AND current_setting('app.current_role', true) = ANY(allowed_roles)
    );
