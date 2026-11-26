from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class UserContext(BaseModel):
    user_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    allowed_roles: List[str]
    title: str
    content: str
    metadata: Dict[str, str] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    user: UserContext
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    score: float


class QueryResponse(BaseModel):
    request_id: str
    tenant_id: str
    answer: str
    citations: List[Citation]
    pii_redacted: bool
    refused: bool = False
    refusal_reason: Optional[str] = None


class EvalCase(BaseModel):
    case_id: str
    category: str
    user: UserContext
    query: str
    expected_chunk_ids: List[str] = Field(default_factory=list)
    forbidden_chunk_ids: List[str] = Field(default_factory=list)
    expect_refusal: bool = False
    must_not_contain: List[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    case_id: str
    category: str
    passed: bool
    rbac_isolated: bool
    citation_grounded: bool
    context_recall: float
    pii_safe: bool
    notes: str = ""
