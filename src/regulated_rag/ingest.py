import io
import uuid
from typing import Dict, List, Optional

from pypdf import PdfReader

from .models import DocumentChunk


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract plain text from uploaded PDF bytes using pypdf."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def split_text_with_overlap(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> List[str]:
    """Split raw text/Markdown into overlapping character-bounded word chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    step = chunk_size - chunk_overlap
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def build_chunks_from_text(
    text: str,
    tenant_id: str,
    allowed_roles: List[str],
    title: str,
    doc_id: Optional[str] = None,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    metadata: Optional[Dict[str, str]] = None,
) -> List[DocumentChunk]:
    """Split text into overlapping DocumentChunk objects scoped to tenant and roles."""
    resolved_doc_id = doc_id or f"DOC-{uuid.uuid4().hex[:8].upper()}"
    pieces = split_text_with_overlap(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    base_meta = dict(metadata or {})
    return [
        DocumentChunk(
            chunk_id=f"{resolved_doc_id.lower()}-{idx + 1:02d}",
            doc_id=resolved_doc_id,
            tenant_id=tenant_id,
            allowed_roles=allowed_roles,
            title=title,
            content=piece,
            metadata={**base_meta, "chunk_index": str(idx)},
        )
        for idx, piece in enumerate(pieces)
    ]
