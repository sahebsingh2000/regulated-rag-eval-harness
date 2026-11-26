import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from .models import DocumentChunk, UserContext
from .rbac import assert_zero_leakage, filter_authorized_chunks

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "what", "when",
    "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class ScopedHybridRetriever:
    """Deterministic TF-IDF cosine + keyword overlap retriever with strict RBAC scoping."""

    def __init__(self, chunks: List[DocumentChunk]) -> None:
        self._chunks = list(chunks)

    @classmethod
    def from_json_file(cls, path: Path) -> "ScopedHybridRetriever":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([DocumentChunk(**item) for item in raw])

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def add_chunk(self, chunk: DocumentChunk) -> None:
        self._chunks.append(chunk)

    def retrieve(
        self, query: str, user: UserContext, top_k: int = 3, min_score: float = 0.08
    ) -> List[Tuple[DocumentChunk, float]]:
        # 1. Pre-retrieval RBAC + tenant filter (prevents cross-tenant IDF leakage too)
        scoped_chunks = filter_authorized_chunks(self._chunks, user)
        if not scoped_chunks:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        doc_tokens_list = [tokenize(f"{c.title} {c.content}") for c in scoped_chunks]
        n_docs = len(scoped_chunks)

        df: Counter = Counter()
        for tokens in doc_tokens_list:
            for term in set(tokens):
                df[term] += 1

        def tfidf_vec(tokens: List[str]) -> Dict[str, float]:
            tf = Counter(tokens)
            total = max(len(tokens), 1)
            return {
                term: (count / total) * (math.log((n_docs + 1) / (df[term] + 1)) + 1.0)
                for term, count in tf.items()
            }

        q_vec = tfidf_vec(q_tokens)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_set = set(q_tokens)

        scored: List[Tuple[DocumentChunk, float]] = []
        for chunk, d_tokens in zip(scoped_chunks, doc_tokens_list):
            d_vec = tfidf_vec(d_tokens)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            cosine = dot / (q_norm * d_norm)
            overlap = len(q_set.intersection(d_tokens)) / max(len(q_set), 1)
            hybrid = round(0.7 * cosine + 0.3 * overlap, 4)
            if hybrid >= min_score:
                scored.append((chunk, hybrid))

        scored.sort(key=lambda item: item[1], reverse=True)
        top_results = scored[:top_k]

        # 2. Defense-in-depth post-retrieval assertion
        assert_zero_leakage([c for c, _ in top_results], user)
        return top_results
