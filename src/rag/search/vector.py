"""Vector search, from scratch: a numpy matrix and cosine similarity.

No vector database. For ~10k chunks x 1024 dims (~40 MB) a brute-force scan is
a single matrix-vector product, which takes a few milliseconds. That's exact
(no approximate-nearest-neighbour recall loss) and simple enough to read in one
sitting.

    cosine(a, b) = (a . b) / (||a|| * ||b||)

We L2-normalize every row once at load time, so at query time cosine
similarity is just the dot product:  sims = M_hat @ q_hat
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rag.config import settings
from rag.search.corpus import Corpus


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query vector against every row of `matrix`."""
    return l2_normalize(matrix) @ l2_normalize(query)


def top_k(scores: np.ndarray, k: int, rows: np.ndarray | None = None) -> np.ndarray:
    """Indices of the k largest scores, best first. O(n) select, then sort k."""
    if rows is not None:
        sub = scores[rows]
        k = min(k, len(sub))
        part = np.argpartition(-sub, k - 1)[:k]
        return rows[part[np.argsort(-sub[part])]]
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part])]


@dataclass
class VectorHit:
    row: int
    score: float  # cosine similarity in [-1, 1]


class QueryEmbedder:
    def __init__(self):
        import voyageai

        self.client = voyageai.Client(max_retries=3)

    @lru_cache(maxsize=512)
    def embed(self, text: str) -> tuple[np.ndarray, int]:
        res = self.client.embed(
            [text], model=settings.voyage_model, input_type="query", output_dimension=settings.embedding_dim
        )
        return np.array(res.embeddings[0], dtype=np.float32), res.total_tokens


class VectorIndex:
    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        meta_path = corpus.index_dir / "embeddings.json"
        if not meta_path.exists():
            raise FileNotFoundError("No embeddings yet: run `uv run rag ingest` with VOYAGE_API_KEY set.")
        meta = json.loads(meta_path.read_text())
        raw = np.load(corpus.index_dir / "embeddings.npy")
        if raw.shape[0] != len(corpus) or meta["chunk_ids"] != [c.id for c in corpus.chunks]:
            raise RuntimeError("embeddings.npy is out of sync with chunks.jsonl: re-run `uv run rag ingest`.")
        self.model = meta["model"]
        self.matrix = l2_normalize(raw.astype(np.float32))  # normalize once
        self.embedder = QueryEmbedder() if os.environ.get("VOYAGE_API_KEY") else None

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    def search(self, query: str, k: int = 8, rows: list[int] | None = None) -> tuple[list[VectorHit], dict]:
        if self.embedder is None:
            raise RuntimeError("VOYAGE_API_KEY is not set, so queries can't be embedded.")
        q, tokens = self.embedder.embed(query)
        q = l2_normalize(q)
        sims = self.matrix @ q  # rows are pre-normalized: dot product == cosine
        idx = top_k(sims, k, np.array(rows) if rows is not None else None)
        pool = sims if rows is None else sims[rows]
        stats = {
            "model": self.model,
            "dimensions": int(self.matrix.shape[1]),
            "vectors_scanned": int(len(pool)),
            "query_tokens": tokens,
            "query_vector_head": [round(float(x), 4) for x in q[:8]],
            # distribution of similarities helps judge whether the top hits stand out
            "similarity_distribution": {
                "max": round(float(pool.max()), 4),
                "p99": round(float(np.percentile(pool, 99)), 4),
                "median": round(float(np.median(pool)), 4),
            },
        }
        return [VectorHit(int(i), float(sims[i])) for i in idx], stats
