"""
document_store.py — Document ingestion, chunking and retrieval.

Implements a lightweight vector store using TF-IDF + BM25 scoring.
Designed as a drop-in retrieval backend — swap out for a proper
embedding model (sentence-transformers, OpenAI, Cohere) in production.

Chunking strategies supported:
  - Fixed-size    : split every N tokens with overlap
  - Sentence      : split on sentence boundaries
  - Paragraph     : split on paragraph breaks (best for technical docs)
"""

from __future__ import annotations
import re
import math
import hashlib
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from collections import Counter


# ── Document / Chunk data model ───────────────────────────────────────────────

@dataclass
class Document:
    content:  str
    metadata: dict = field(default_factory=dict)
    doc_id:   str  = ""

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = hashlib.md5(self.content.encode()).hexdigest()[:8]


@dataclass
class Chunk:
    content:    str
    doc_id:     str
    chunk_idx:  int
    metadata:   dict = field(default_factory=dict)
    chunk_id:   str  = ""

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = f"{self.doc_id}_{self.chunk_idx}"


# ── Chunking strategies ───────────────────────────────────────────────────────

def chunk_fixed(doc: Document, size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Split into fixed-size token windows with overlap."""
    tokens = doc.content.split()
    chunks, i = [], 0
    while i < len(tokens):
        window = tokens[i:i + size]
        chunks.append(Chunk(
            content=" ".join(window),
            doc_id=doc.doc_id,
            chunk_idx=len(chunks),
            metadata={**doc.metadata, "strategy": "fixed",
                      "token_start": i, "token_end": i + len(window)},
        ))
        i += size - overlap
    return chunks


def chunk_paragraph(doc: Document, min_chars: int = 80) -> list[Chunk]:
    """Split on paragraph breaks — best for structured technical documents."""
    paras = [p.strip() for p in re.split(r"\n{2,}", doc.content)]
    paras = [p for p in paras if len(p) >= min_chars]
    return [
        Chunk(content=p, doc_id=doc.doc_id, chunk_idx=i,
              metadata={**doc.metadata, "strategy": "paragraph"})
        for i, p in enumerate(paras)
    ]


def chunk_sentence(doc: Document, window: int = 3, overlap: int = 1) -> list[Chunk]:
    """Sliding window over sentences — good for narrative text."""
    sents = re.split(r"(?<=[.!?])\s+", doc.content)
    sents = [s.strip() for s in sents if len(s.strip()) > 20]
    chunks, i = [], 0
    while i < len(sents):
        group = sents[i:i + window]
        chunks.append(Chunk(
            content=" ".join(group),
            doc_id=doc.doc_id,
            chunk_idx=len(chunks),
            metadata={**doc.metadata, "strategy": "sentence"},
        ))
        i += window - overlap
    return chunks


CHUNKERS = {
    "fixed":     chunk_fixed,
    "paragraph": chunk_paragraph,
    "sentence":  chunk_sentence,
}


# ── BM25 retrieval ────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-z]{2,}\b", text.lower())


class BM25Store:
    """
    BM25 document retrieval (Robertson et al., 1995).

    BM25 improves on TF-IDF by applying:
      - Term frequency saturation (k1 parameter) — prevents high-TF terms dominating
      - Document length normalisation (b parameter) — shorter docs not penalised

    k1=1.5, b=0.75 are empirically validated defaults for most corpora.

    For production: replace with dense embeddings (sentence-transformers,
    text-embedding-ada-002) for semantic retrieval. BM25 is keyword-exact;
    dense embeddings handle synonyms and paraphrases.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self._chunks:   list[Chunk] = []
        self._tf:       list[dict]  = []   # term frequencies per chunk
        self._idf:      dict        = {}   # inverse document frequency
        self._avg_len:  float       = 0.0

    def add(self, chunks: list[Chunk]) -> "BM25Store":
        self._chunks.extend(chunks)
        self._build_index()
        return self

    def _build_index(self):
        N   = len(self._chunks)
        self._tf = []
        df: dict[str, int] = {}

        for chunk in self._chunks:
            tokens = _tokenize(chunk.content)
            freq   = Counter(tokens)
            self._tf.append(freq)
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1

        self._avg_len = np.mean([
            sum(tf.values()) for tf in self._tf
        ]) if self._tf else 1.0

        self._idf = {
            t: math.log((N - cnt + 0.5) / (cnt + 0.5) + 1)
            for t, cnt in df.items()
        }

    def query(self, text: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Return top-k chunks with BM25 scores."""
        q_tokens = _tokenize(text)
        if not q_tokens or not self._chunks:
            return []

        scores = []
        for i, (chunk, tf) in enumerate(zip(self._chunks, self._tf)):
            dl    = sum(tf.values())
            score = 0.0
            for t in q_tokens:
                if t not in self._idf:
                    continue
                f = tf.get(t, 0)
                num   = f * (self.k1 + 1)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avg_len)
                score += self._idf[t] * (num / denom)
            scores.append((chunk, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def __len__(self) -> int:
        return len(self._chunks)

    def chunk_count(self) -> int:
        return len(self._chunks)
