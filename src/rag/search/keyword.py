"""Keyword search: Okapi BM25 over chunks, implemented from scratch.

    score(D, Q) = sum over terms q in Q of
        IDF(q) * tf(q, D) * (k1 + 1) / (tf(q, D) + k1 * (1 - b + b * |D| / avgdl))

    IDF(q) = ln(1 + (N - df(q) + 0.5) / (df(q) + 0.5))

* tf saturates (k1): the 10th mention of "kafka" matters less than the 2nd.
* length normalization (b): a long chunk doesn't win just by being long.
* IDF: rare terms ("saga", "strangler") dominate common ones ("system").

Keyword search is precise for names, acronyms and exact phrases; it misses
paraphrases ("breaking up a monolith" vs "decomposition"), which is what the
vector index is for.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from rag.search.corpus import Corpus
from rag.text import norm_key, tokenize

_PHRASE = re.compile(r'"([^"]+)"')


@dataclass
class KeywordHit:
    row: int
    score: float
    term_scores: dict[str, float]  # per-term BM25 contribution: explains the rank


class BM25Index:
    def __init__(self, corpus: Corpus, k1: float = 1.4, b: float = 0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        docs = [tokenize(c.header + " " + c.text) for c in corpus.chunks]
        self.N = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.N else 0.0

        # Inverted index: term -> (doc ids, term frequencies)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, toks in enumerate(docs):
            for term, tf in Counter(toks).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(doc_id)
                tfs.append(tf)
        self.postings = {t: (np.array(ids, dtype=np.int32), np.array(tfs, dtype=np.float32)) for t, (ids, tfs) in postings.items()}
        self.idf = {t: math.log(1 + (self.N - len(ids) + 0.5) / (len(ids) + 0.5)) for t, (ids, _) in self.postings.items()}
        self._norm_cache: dict[int, str] = {}

    @property
    def vocabulary_size(self) -> int:
        return len(self.postings)

    def _phrase_filter(self, phrases: list[str], mask: np.ndarray) -> np.ndarray:
        """Keep only candidates containing every quoted phrase (checked on candidates only)."""
        keys = [norm_key(p) for p in phrases]
        out = np.zeros_like(mask)
        for r in np.flatnonzero(mask):
            text = self._norm_cache.get(r)
            if text is None:
                text = self._norm_cache[r] = norm_key(self.corpus.chunks[r].text)
            out[r] = all(k in text for k in keys)
        return out

    def search(self, query: str, k: int = 8, rows: list[int] | None = None, *,
               idf: dict[str, float] | None = None, avgdl: float | None = None) -> tuple[list[KeywordHit], dict]:
        """`idf` and `avgdl` override this index's own collection statistics, so a
        layer can be scored as part of a larger collection (see rag.search.layered)."""
        idf = self.idf if idf is None else idf
        avgdl = self.avgdl if avgdl is None else avgdl
        phrases = _PHRASE.findall(query)
        terms = list(dict.fromkeys(tokenize(query)))  # dedupe, keep order
        scores = np.zeros(self.N, dtype=np.float32)
        contrib: dict[str, np.ndarray] = {}
        for t in terms:
            if t not in self.postings:
                continue
            ids, tf = self.postings[t]
            denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[ids] / avgdl)
            s = idf[t] * tf * (self.k1 + 1) / denom
            scores[ids] += s
            contrib[t] = (ids, s)

        mask = scores > 0
        if rows is not None:
            allowed = np.zeros(self.N, dtype=bool)
            allowed[rows] = True
            mask &= allowed
        if phrases:
            mask = self._phrase_filter(phrases, mask)
        cand = np.flatnonzero(mask)
        top = cand[np.argsort(-scores[cand])[:k]]

        hits = []
        for r in top:
            ts = {}
            for t, (ids, s) in contrib.items():
                j = np.searchsorted(ids, r)
                if j < len(ids) and ids[j] == r:
                    ts[t] = round(float(s[j]), 3)
            hits.append(KeywordHit(int(r), float(scores[r]), ts))
        stats = {
            "query_terms": terms,
            "phrases": phrases,
            "idf": {t: round(idf[t], 3) for t in terms if t in self.postings},
            "unknown_terms": [t for t in terms if t not in self.postings],
            "matching_chunks": int(mask.sum()),
        }
        return hits, stats


def bm25_rank(texts: list[str], query: str, k1: float = 1.4, b: float = 0.75) -> list[tuple[int, float]]:
    """Rank a small ad-hoc list of texts (e.g. passages of one web page) against a query.

    Same Okapi BM25 as BM25Index, computed directly. Returns (index, score), best first.
    """
    docs = [Counter(tokenize(t)) for t in texts]
    if not docs:
        return []
    n = len(docs)
    lens = [sum(d.values()) for d in docs]
    avgdl = (sum(lens) / n) or 1.0
    terms = list(dict.fromkeys(tokenize(query)))
    df = {t: sum(1 for d in docs if t in d) for t in terms}
    scores = []
    for i, d in enumerate(docs):
        s = 0.0
        for t in terms:
            tf = d.get(t, 0)
            if tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[i] / avgdl))
        scores.append((i, s))
    return sorted(scores, key=lambda x: -x[1])
