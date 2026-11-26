import json
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .models import DocumentChunk, UserContext
from .rbac import assert_zero_leakage
from .retriever import ScopedHybridRetriever


def resolve_storage_backend(backend: Optional[str] = None) -> str:
    """Resolve storage backend ('memory' by default for offline tests/CI, or 'postgres')."""
    val = (backend if backend is not None else os.getenv("STORAGE_BACKEND", "memory")).strip().lower()
    if val not in {"memory", "postgres"}:
        raise ValueError(f"Unsupported STORAGE_BACKEND: {val!r}. Expected 'memory' or 'postgres'.")
    return val


def build_rls_set_local_queries(tenant_id: str, role: str) -> Tuple[Tuple[str, Tuple[str, ...]], Tuple[str, Tuple[str, ...]]]:
    """Return parameterized SET LOCAL statements for PostgreSQL RLS session variables."""
    return (
        ("SET LOCAL app.current_tenant = %s", (tenant_id,)),
        ("SET LOCAL app.current_role = %s", (role,)),
    )


def _execute_set_local(cur: Any, query: str, value: str) -> None:
    """Execute a SET LOCAL statement safely in psycopg v3 or mock cursors."""
    try:
        from psycopg import sql

        ident = "app.current_tenant" if "current_tenant" in query else "app.current_role"
        # Use ClientCursor-compatible literal formatting when connected to real Postgres,
        # while still supporting mock cursors that expect (query, (value,)) signature.
        if type(cur).__module__.startswith("psycopg"):
            stmt = sql.SQL(f"SET LOCAL {ident} = {{}}").format(sql.Literal(value))
            cur.execute(stmt)
        else:
            cur.execute(query, (value,))
    except ImportError:
        cur.execute(query, (value,))


class PostgresStore:
    """PostgreSQL + pgvector + Row-Level Security (RLS) store using psycopg v3."""

    def __init__(self, dsn: Optional[str] = None, connect_fn: Optional[Any] = None) -> None:
        self.dsn = dsn or os.getenv(
            "DATABASE_URL",
            "postgresql://rag_user:rag_pass@localhost:5432/regulated_rag",
        )
        self._connect_fn = connect_fn

    def _connect(self) -> Any:
        if self._connect_fn is not None:
            return self._connect_fn(self.dsn)
        import psycopg

        return psycopg.connect(self.dsn)

    def upsert_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0
        with self._connect() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    for c in chunks:
                        cur.execute(
                            """
                            INSERT INTO document_chunks (chunk_id, doc_id, tenant_id, allowed_roles, title, content)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (chunk_id) DO UPDATE SET
                                doc_id = EXCLUDED.doc_id,
                                tenant_id = EXCLUDED.tenant_id,
                                allowed_roles = EXCLUDED.allowed_roles,
                                title = EXCLUDED.title,
                                content = EXCLUDED.content
                            """,
                            (c.chunk_id, c.doc_id, c.tenant_id, c.allowed_roles, c.title, c.content),
                        )
        return len(chunks)

    def count_chunks(self) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM document_chunks")
                row = cur.fetchone()
                return int(row[0]) if row else 0

    def fetch_scoped_chunks(self, user: UserContext) -> List[DocumentChunk]:
        """Fetch chunks inside an RLS-enforced transaction using SET LOCAL."""
        (q_tenant, p_tenant), (q_role, p_role) = build_rls_set_local_queries(
            user.tenant_id, user.role.strip().lower()
        )
        with self._connect() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    _execute_set_local(cur, q_tenant, p_tenant[0])
                    _execute_set_local(cur, q_role, p_role[0])
                    cur.execute(
                        """
                        SELECT chunk_id, doc_id, tenant_id, allowed_roles, title, content
                        FROM document_chunks
                        """
                    )
                    rows = cur.fetchall()
        chunks = [
            DocumentChunk(
                chunk_id=r[0],
                doc_id=r[1],
                tenant_id=r[2],
                allowed_roles=list(r[3]),
                title=r[4],
                content=r[5],
            )
            for r in rows
        ]
        assert_zero_leakage(chunks, user)
        return chunks

    def log_query(
        self,
        request_id: str,
        user: UserContext,
        query_text: str,
        cited_chunk_ids: List[str],
        pii_redacted: bool,
        status: str,
    ) -> None:
        """Persist every query and its outcome to query_audit_log."""
        with self._connect() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO query_audit_log (
                            request_id, user_id, tenant_id, user_role,
                            query_text, cited_chunk_ids, pii_redacted, status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            request_id,
                            user.user_id,
                            user.tenant_id,
                            user.role,
                            query_text,
                            cited_chunk_ids,
                            pii_redacted,
                            status,
                        ),
                    )


class PostgresScopedRetriever(ScopedHybridRetriever):
    """Hybrid retriever backed by PostgreSQL + pgvector RLS transactions."""

    def __init__(self, store: PostgresStore, seed_chunks: Optional[List[DocumentChunk]] = None) -> None:
        super().__init__(chunks=seed_chunks or [])
        self.store = store
        if seed_chunks and self.store.count_chunks() == 0:
            self.store.upsert_chunks(seed_chunks)

    @property
    def total_chunks(self) -> int:
        return self.store.count_chunks()

    def add_chunk(self, chunk: DocumentChunk) -> None:
        self.store.upsert_chunks([chunk])

    def retrieve(
        self, query: str, user: UserContext, top_k: int = 3, min_score: float = 0.08
    ) -> List[Tuple[DocumentChunk, float]]:
        scoped_chunks = self.store.fetch_scoped_chunks(user)
        if not scoped_chunks:
            return []
        temp_retriever = ScopedHybridRetriever(scoped_chunks)
        return temp_retriever.retrieve(query=query, user=user, top_k=top_k, min_score=min_score)


def create_retriever(corpus_path: Path, backend: Optional[str] = None) -> ScopedHybridRetriever:
    """Factory returning either in-memory or PostgreSQL RLS-backed retriever."""
    resolved = resolve_storage_backend(backend)
    if resolved == "postgres":
        raw = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        seed = [DocumentChunk(**item) for item in raw]
        return PostgresScopedRetriever(store=PostgresStore(), seed_chunks=seed)
    return ScopedHybridRetriever.from_json_file(corpus_path)
