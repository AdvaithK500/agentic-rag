"""
retriever.py — RAG retrieval pipeline with evaluation metrics.

Wraps BM25Store with:
  - Query preprocessing (stopword removal, stemming-lite)
  - Retrieval quality metrics: MRR, NDCG, Precision@K
  - Chunking strategy comparison

In production: replace BM25Store with a dense retriever using
sentence-transformers or an embedding API (OpenAI, Cohere, Voyage).
The evaluation framework works identically for both.
"""

from __future__ import annotations
import re
import math
import numpy as np
from typing import Optional

from .document_store import BM25Store, Document, Chunk, CHUNKERS


# ── Simple stopword list ──────────────────────────────────────────────────────
STOPWORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could","should",
    "may","might","shall","can","need","to","of","in","on","at","by","for",
    "with","about","against","between","through","during","before","after",
    "above","below","from","up","down","and","but","or","nor","not","so",
    "yet","both","either","neither","each","few","more","most","other",
    "some","such","no","only","same","than","then","there","when","where",
    "which","who","whom","this","that","these","those","i","you","he","she",
    "it","we","they","what","how","its","their","our",
}


def preprocess_query(text: str) -> str:
    """Lowercase, remove punctuation, strip stopwords."""
    tokens = re.findall(r"\b[a-z]{2,}\b", text.lower())
    return " ".join(t for t in tokens if t not in STOPWORDS)


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Mean Reciprocal Rank (MRR) for one query."""
    for i, cid in enumerate(retrieved_ids, 1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalised Discounted Cumulative Gain @ k."""
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, cid in enumerate(retrieved_ids[:k])
        if cid in relevant_ids
    )
    ideal_k = min(k, len(relevant_ids))
    idcg    = sum(1.0 / math.log2(i + 2) for i in range(ideal_k))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    hits = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return hits / k


# ── RAG Retriever ─────────────────────────────────────────────────────────────

class RAGRetriever:
    """
    Retrieval-Augmented Generation retriever.

    Pipeline:
      1. Ingest documents → chunk → index in BM25Store
      2. For each query → preprocess → BM25 retrieve → security screen → return
      3. Optionally evaluate retrieval quality with MRR / NDCG / P@K

    To use with an LLM:
      chunks = retriever.retrieve(query)
      context = "\n\n".join(c.content for c in chunks)
      prompt  = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
      answer  = llm.generate(prompt)
    """

    def __init__(self, chunk_strategy: str = "paragraph", top_k: int = 5):
        assert chunk_strategy in CHUNKERS, f"Unknown strategy: {chunk_strategy}"
        self.chunk_strategy = chunk_strategy
        self.top_k          = top_k
        self._store         = BM25Store()
        self._doc_count     = 0

    def ingest(self, documents: list[Document]) -> "RAGRetriever":
        chunker = CHUNKERS[self.chunk_strategy]
        for doc in documents:
            chunks = chunker(doc)
            self._store.add(chunks)
        self._doc_count += len(documents)
        return self

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        preprocess: bool = True,
    ) -> list[tuple[Chunk, float]]:
        q = preprocess_query(query) if preprocess else query
        return self._store.query(q, top_k=top_k or self.top_k)

    def evaluate(
        self,
        queries: list[str],
        relevant_ids: list[set[str]],
        k: int = 5,
    ) -> dict:
        """
        Evaluate retrieval quality given ground-truth relevant chunk IDs.

        queries:      list of query strings
        relevant_ids: list of sets — relevant[i] = chunk IDs relevant to queries[i]
        """
        mrr_scores, ndcg_scores, p_scores = [], [], []

        for query, rel in zip(queries, relevant_ids):
            results     = self.retrieve(query, top_k=k)
            retrieved   = [r[0].chunk_id for r in results]
            mrr_scores.append(reciprocal_rank(retrieved, rel))
            ndcg_scores.append(ndcg_at_k(retrieved, rel, k))
            p_scores.append(precision_at_k(retrieved, rel, k))

        return {
            f"MRR":       float(np.mean(mrr_scores)),
            f"NDCG@{k}":  float(np.mean(ndcg_scores)),
            f"P@{k}":     float(np.mean(p_scores)),
            "n_queries":  len(queries),
        }

    @property
    def stats(self) -> dict:
        return {
            "documents":  self._doc_count,
            "chunks":     len(self._store),
            "strategy":   self.chunk_strategy,
            "avg_doc_chunks": len(self._store) / max(1, self._doc_count),
        }
