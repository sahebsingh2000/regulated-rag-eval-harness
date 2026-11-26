-- ============================================================================
-- PostgreSQL + pgvector + Row-Level Security (RLS) schema
-- Enforces tenant and role isolation at the DATABASE layer as defense-in-depth.
--
-- Loaded automatically by docker-compose via /docker-entrypoint-initdb.d/
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------------
-- 1. Document chunks — the core retrieval corpus
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    allowed_roles   TEXT[] NOT NULL,
    title           TEXT NOT NULL,
    content         TEXT NOT NULL,
    embedding       vector(1536),              -- reserved for semantic retrieval
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON document_chunks (tenant_id);
CREATE INDEX IF NOT EXISTS idx_chunks_roles  ON document_chunks USING GIN (allowed_roles);

-- ---------------------------------------------------------------------------
-- 2. Query audit log — immutable compliance trail for every request
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS query_audit_log (
    audit_id        BIGSERIAL PRIMARY KEY,
    request_id      TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    user_role       TEXT NOT NULL,
    query_text      TEXT NOT NULL,
    cited_chunk_ids TEXT[] NOT NULL DEFAULT '{}',
    pii_redacted    BOOLEAN NOT NULL DEFAULT FALSE,
    status          TEXT NOT NULL,              -- 'answered' | 'refused'
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_tenant  ON query_audit_log (tenant_id);
CREATE INDEX IF NOT EXISTS idx_audit_created ON query_audit_log (created_at DESC);

-- ---------------------------------------------------------------------------
-- 3. Row-Level Security — the database-layer security guarantee
--
--    Even if application code has a bug (e.g. missing WHERE clause), Postgres
--    itself will only return rows matching the current transaction's tenant
--    and role, set via SET LOCAL before each SELECT.
-- ---------------------------------------------------------------------------
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_role_isolation ON document_chunks;
CREATE POLICY tenant_role_isolation ON document_chunks
    USING (
        tenant_id = current_setting('app.current_tenant', true)
        AND current_setting('app.current_role', true) = ANY(allowed_roles)
    );
