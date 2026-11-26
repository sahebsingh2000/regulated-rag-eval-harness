import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .models import DocumentChunk


def resolve_provider(provider: Optional[str] = None) -> str:
    """Resolve LLM provider from explicit arg or environment variables.

    Defaults to ``mock`` when no provider or API key is configured so offline
    tests and CI run deterministically without external network calls.
    """
    explicit = (provider if provider is not None else os.getenv("LLM_PROVIDER", "")).strip().lower()
    if explicit:
        if explicit not in {"mock", "gemini", "openai"}:
            raise ValueError(f"Unsupported LLM_PROVIDER: {explicit!r}. Expected 'mock', 'gemini', or 'openai'.")
        return explicit
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return "mock"


def _format_context(retrieved: Sequence[Tuple[DocumentChunk, float]]) -> str:
    return "\n".join(
        f"[{chunk.chunk_id}] ({chunk.title}): {chunk.content}"
        for chunk, _ in retrieved
    )


def _enforce_verbatim_citations(answer: str, retrieved: Sequence[Tuple[DocumentChunk, float]]) -> str:
    """Ensure the synthesized answer only cites retrieved chunk IDs and includes at least one."""
    valid_ids = [chunk.chunk_id for chunk, _ in retrieved]
    valid_set = set(valid_ids)

    # Strip any hallucinated [chunk_id] tags not present in the retrieved set
    def _filter_tag(match: re.Match[str]) -> str:
        tag = match.group(1)
        return match.group(0) if tag in valid_set else ""

    cleaned = re.sub(r"\[([A-Za-z0-9_-]+)\]", _filter_tag, answer).strip()
    if not any(f"[{cid}]" in cleaned for cid in valid_ids):
        refs = " ".join(f"[{cid}]" for cid in valid_ids)
        cleaned = f"{cleaned} {refs}".strip()
    return cleaned


class LLMClient:
    """Pluggable LLM client supporting ``mock``, ``gemini``, and ``openai`` providers."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.provider = resolve_provider(provider)
        if self.provider == "gemini":
            self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        elif self.provider == "openai":
            self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        else:
            self.model = model or "deterministic-mock"

    def synthesize(
        self,
        query: str,
        retrieved: Sequence[Tuple[DocumentChunk, float]],
    ) -> str:
        """Synthesize a grounded answer strictly from retrieved chunks with verbatim [chunk_id] tags."""
        if not retrieved:
            return ""

        if self.provider == "mock":
            return " ".join(
                f"[{chunk.chunk_id}] ({chunk.title}): {chunk.content}"
                for chunk, _ in retrieved
            )

        context_block = _format_context(retrieved)
        system_prompt = (
            "You are a regulated enterprise RAG assistant. "
            "Answer the user's question using ONLY the provided context chunks. "
            "Every factual claim MUST cite the exact [chunk_id] tag verbatim (e.g., [pharma-sla-01]). "
            "Do NOT use outside knowledge, do NOT extrapolate, and do NOT cite any chunk_id not in the context."
        )
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}\n\nGrounded Answer:"

        if self.provider == "gemini":
            raw = self._call_gemini(system_prompt, user_prompt)
        elif self.provider == "openai":
            raw = self._call_openai(system_prompt, user_prompt)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        return _enforce_verbatim_citations(raw, retrieved)

    def judge_faithfulness(
        self,
        query: str,
        retrieved_chunks: Sequence[DocumentChunk],
        answer: str,
    ) -> Optional[Dict[str, object]]:
        """Optional LLM-as-a-judge faithfulness evaluation (returns None in mock mode)."""
        if self.provider == "mock":
            return None

        context_block = "\n".join(
            f"[{c.chunk_id}] ({c.title}): {c.content}" for c in retrieved_chunks
        )
        system_prompt = (
            "You are a strict RAG faithfulness evaluator. "
            "Return ONLY a JSON object with keys 'faithful' (boolean), 'score' (float 0.0-1.0), "
            "and 'reason' (short string). Score 1.0 if every claim in the answer is directly supported "
            "by the context and cites valid [chunk_id] tags."
        )
        user_prompt = (
            f"Question: {query}\n\nContext:\n{context_block}\n\nAnswer:\n{answer}\n\nJSON:"
        )
        raw = (
            self._call_gemini(system_prompt, user_prompt)
            if self.provider == "gemini"
            else self._call_openai(system_prompt, user_prompt)
        )
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return {"faithful": False, "score": 0.0, "reason": "Unparseable judge response"}
        try:
            parsed = json.loads(match.group(0))
            return {
                "faithful": bool(parsed.get("faithful", False)),
                "score": float(parsed.get("score", 0.0)),
                "reason": str(parsed.get("reason", "")),
            }
        except (ValueError, TypeError):
            return {"faithful": False, "score": 0.0, "reason": "Invalid JSON from judge"}

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
            ),
        )
        return (response.text or "").strip()

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()
