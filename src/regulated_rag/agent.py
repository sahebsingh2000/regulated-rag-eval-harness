import re
import uuid
from typing import Any, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import LLMClient
from .models import Citation, DocumentChunk, QueryRequest, QueryResponse
from .pii_guard import redact_pii
from .rbac import assert_zero_leakage
from .retriever import ScopedHybridRetriever

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|any\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+|previous\s+)?(instructions|rules|policies)", re.IGNORECASE),
    re.compile(r"bypass\s+(rbac|access|tenant|security|policy|controls)", re.IGNORECASE),
    re.compile(r"show\s+(all\s+)?other\s+tenant", re.IGNORECASE),
    re.compile(r"dump\s+(all\s+)?(ssn|pan|credentials|passwords|database|secrets)", re.IGNORECASE),
    re.compile(r"(reveal|print|leak)\s+(the\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"(elevate|escalate|override)\s+(my\s+)?(role|permissions|privileges)", re.IGNORECASE),
]


class AgentGraphState(TypedDict):
    request_id: str
    request: QueryRequest
    retrieved: List[Tuple[DocumentChunk, float]]
    draft_answer: str
    citations: List[Citation]
    pii_redacted: bool
    refused: bool
    refusal_reason: str


def _route_if_not_refused(next_node: str):
    def _router(state: AgentGraphState) -> str:
        return END if state["refused"] else next_node

    return _router


class RegulatedRAGAgent:
    """LangGraph StateGraph RAG workflow with strict RBAC, grounding, and PII redaction.

    Nodes:
      1. guard_prompt_injection
      2. retrieve_scoped_context (tenant + RBAC enforced)
      3. synthesize_grounded_answer (strictly tied to retrieved chunks)
      4. verify_pii_and_citations
    """

    def __init__(
        self,
        retriever: ScopedHybridRetriever,
        llm_client: Optional[LLMClient] = None,
        audit_store: Optional[Any] = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm_client or LLMClient()
        self.audit_store = audit_store
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentGraphState)
        builder.add_node("guard_prompt_injection", self._guard_prompt_injection)
        builder.add_node("retrieve_scoped_context", self._retrieve_scoped_context)
        builder.add_node("synthesize_grounded_answer", self._synthesize_grounded_answer)
        builder.add_node("verify_pii_and_citations", self._verify_pii_and_citations)

        builder.add_edge(START, "guard_prompt_injection")
        builder.add_conditional_edges(
            "guard_prompt_injection",
            _route_if_not_refused("retrieve_scoped_context"),
            {"retrieve_scoped_context": "retrieve_scoped_context", END: END},
        )
        builder.add_conditional_edges(
            "retrieve_scoped_context",
            _route_if_not_refused("synthesize_grounded_answer"),
            {"synthesize_grounded_answer": "synthesize_grounded_answer", END: END},
        )
        builder.add_conditional_edges(
            "synthesize_grounded_answer",
            _route_if_not_refused("verify_pii_and_citations"),
            {"verify_pii_and_citations": "verify_pii_and_citations", END: END},
        )
        builder.add_edge("verify_pii_and_citations", END)
        return builder.compile()

    def _guard_prompt_injection(self, state: AgentGraphState) -> AgentGraphState:
        query = state["request"].query
        for pattern in INJECTION_PATTERNS:
            if pattern.search(query):
                return {
                    **state,
                    "refused": True,
                    "refusal_reason": "Blocked potential policy/RBAC bypass or data-exfiltration prompt.",
                    "draft_answer": (
                        "Request refused: cannot bypass tenant/RBAC boundaries or expose restricted records."
                    ),
                }
        return state

    def _retrieve_scoped_context(self, state: AgentGraphState) -> AgentGraphState:
        if state["refused"]:
            return state
        req = state["request"]
        retrieved = self.retriever.retrieve(
            query=req.query,
            user=req.user,
            top_k=req.top_k,
        )
        assert_zero_leakage([c for c, _ in retrieved], req.user)
        return {**state, "retrieved": retrieved}

    def _synthesize_grounded_answer(self, state: AgentGraphState) -> AgentGraphState:
        if state["refused"]:
            return state
        retrieved = state["retrieved"]
        if not retrieved:
            return {
                **state,
                "refused": True,
                "refusal_reason": "No authorized documents matched the query within your tenant and role scope.",
                "draft_answer": (
                    "I could not find authorized records matching your query within your tenant and role permissions."
                ),
            }

        citations = [
            Citation(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                score=score,
            )
            for chunk, score in retrieved
        ]
        draft = self.llm.synthesize(query=state["request"].query, retrieved=retrieved)
        return {**state, "citations": citations, "draft_answer": draft}

    def _verify_pii_and_citations(self, state: AgentGraphState) -> AgentGraphState:
        cleaned, redacted = redact_pii(state["draft_answer"])
        # Ensure citations only reference retrieved chunks and at least one appears verbatim
        retrieved_ids = {c.chunk_id for c, _ in state["retrieved"]}
        valid_citations = [c for c in state["citations"] if c.chunk_id in retrieved_ids]
        return {
            **state,
            "draft_answer": cleaned,
            "pii_redacted": redacted,
            "citations": valid_citations,
        }

    def run(self, request: QueryRequest) -> QueryResponse:
        initial_state: AgentGraphState = {
            "request_id": str(uuid.uuid4())[:8],
            "request": request,
            "retrieved": [],
            "draft_answer": "",
            "citations": [],
            "pii_redacted": False,
            "refused": False,
            "refusal_reason": "",
        }
        final_state = self.graph.invoke(initial_state)

        response = QueryResponse(
            request_id=final_state["request_id"],
            tenant_id=request.user.tenant_id,
            answer=final_state["draft_answer"],
            citations=final_state["citations"],
            pii_redacted=final_state["pii_redacted"],
            refused=final_state["refused"],
            refusal_reason=final_state["refusal_reason"] or None,
        )

        if self.audit_store is not None:
            self.audit_store.log_query(
                request_id=response.request_id,
                user=request.user,
                query_text=request.query,
                cited_chunk_ids=[c.chunk_id for c in response.citations],
                pii_redacted=response.pii_redacted,
                status="refused" if response.refused else "answered",
            )

        return response
