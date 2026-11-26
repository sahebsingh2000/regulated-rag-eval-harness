import json
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request

from .agent import RegulatedRAGAgent
from .db import PostgresScopedRetriever, create_retriever, resolve_storage_backend
from .ingest import build_chunks_from_text, extract_pdf_text
from .llm import LLMClient
from .models import DocumentChunk, QueryRequest, QueryResponse

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data" / "sample_corpus.json"


def _parse_roles(raw_roles: object) -> List[str]:
    if isinstance(raw_roles, list):
        roles = [str(r).strip() for r in raw_roles if str(r).strip()]
    elif isinstance(raw_roles, str):
        text = raw_roles.strip()
        if text.startswith("["):
            roles = [str(r).strip() for r in json.loads(text) if str(r).strip()]
        else:
            roles = [r.strip() for r in text.split(",") if r.strip()]
    else:
        roles = []
    if not roles:
        raise HTTPException(status_code=422, detail="allowed_roles must contain at least one role.")
    return roles


def create_app(
    corpus_path: Path = DEFAULT_CORPUS,
    storage_backend: Optional[str] = None,
) -> FastAPI:
    app = FastAPI(
        title="Regulated Multi-Tenant RAG API",
        version="2.0.0",
        description="LangGraph RBAC-scoped RAG service with pgvector RLS, PII redaction, and document ingestion.",
    )
    backend = resolve_storage_backend(storage_backend)
    retriever = create_retriever(corpus_path=corpus_path, backend=backend)
    audit_store = retriever.store if isinstance(retriever, PostgresScopedRetriever) else None
    agent = RegulatedRAGAgent(retriever=retriever, llm_client=LLMClient(), audit_store=audit_store)

    @app.get("/health")
    def health() -> Dict[str, object]:
        return {
            "status": "ok",
            "indexed_chunks": retriever.total_chunks,
            "storage_backend": backend,
            "llm_provider": agent.llm.provider,
        }

    @app.post("/v1/query", response_model=QueryResponse)
    def query_documents(payload: QueryRequest) -> QueryResponse:
        return agent.run(payload)

    @app.post("/v1/documents", status_code=201)
    def ingest_document(chunk: DocumentChunk) -> Dict[str, str]:
        retriever.add_chunk(chunk)
        return {"status": "indexed", "chunk_id": chunk.chunk_id}

    @app.post("/v1/ingest", status_code=201)
    async def ingest_raw_or_file(request: Request) -> Dict[str, object]:
        content_type = request.headers.get("content-type", "").lower()
        raw_text = ""
        tenant_id = ""
        allowed_roles: List[str] = []
        title = "Uploaded Document"
        doc_id: Optional[str] = None
        chunk_size = 500
        chunk_overlap = 80
        source_type = "text"

        if "multipart/form-data" in content_type:
            form = await request.form()
            tenant_id = str(form.get("tenant_id", "")).strip()
            allowed_roles = _parse_roles(form.get("allowed_roles", ""))
            title = str(form.get("title") or "Uploaded Document").strip()
            doc_id = str(form.get("doc_id")).strip() if form.get("doc_id") else None
            chunk_size = int(form.get("chunk_size") or 500)
            chunk_overlap = int(form.get("chunk_overlap") or 80)

            upload = form.get("file")
            if upload is not None and hasattr(upload, "read"):
                file_bytes = await upload.read()
                filename = (getattr(upload, "filename", "") or "").lower()
                if filename.endswith(".pdf"):
                    raw_text = extract_pdf_text(file_bytes)
                    source_type = "pdf"
                else:
                    raw_text = file_bytes.decode("utf-8", errors="replace")
                    source_type = "markdown" if filename.endswith(".md") else "text"
            else:
                raw_text = str(form.get("text") or form.get("content") or "").strip()
        else:
            body = await request.json()
            tenant_id = str(body.get("tenant_id", "")).strip()
            allowed_roles = _parse_roles(body.get("allowed_roles", []))
            title = str(body.get("title") or "Uploaded Document").strip()
            doc_id = body.get("doc_id")
            chunk_size = int(body.get("chunk_size", 500))
            chunk_overlap = int(body.get("chunk_overlap", 80))
            raw_text = str(body.get("text") or body.get("content") or "").strip()
            source_type = str(body.get("source_type") or "markdown")

        if not tenant_id:
            raise HTTPException(status_code=422, detail="tenant_id is required.")
        if not raw_text:
            raise HTTPException(status_code=422, detail="No extractable text provided for ingestion.")

        chunks = build_chunks_from_text(
            text=raw_text,
            tenant_id=tenant_id,
            allowed_roles=allowed_roles,
            title=title,
            doc_id=doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            metadata={"source_type": source_type},
        )
        for chunk in chunks:
            retriever.add_chunk(chunk)

        return {
            "status": "indexed",
            "doc_id": chunks[0].doc_id if chunks else (doc_id or ""),
            "chunks_indexed": len(chunks),
            "chunk_ids": [c.chunk_id for c in chunks],
        }

    return app


app = create_app()
