"""An account's private books, layered over the shared library.

Each account's books get their own small index, built from its PDFs only (see
`rag.ingest.generations.build_and_publish_user`). When that account asks a
question, its toolkit searches both. The composites below have the same
interface as the shared classes (BM25Index, VectorIndex, ConceptGraph,
LibraryFS), so the Toolkit's tools don't change. Isolation comes by
construction: another account's index is never loaded into yours.

Row numbers: the combined corpus lists the shared chunks first, then the
account's, so an own-book row is its row in the own index plus `offset`, which
is the shared chunk count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, zip_longest
from pathlib import Path

from rag.ingest import generations
from rag.ingest.generations import USER_SLUG_PREFIX
from rag.search.corpus import Corpus
from rag.search.graph import ConceptGraph
from rag.search.keyword import BM25Index, KeywordHit
from rag.search.structure import LibraryFS
from rag.search.vector import VectorHit, VectorIndex
from rag.text import tokenize


@dataclass
class Overlay:
    """One account's published books, loaded for searching."""

    user_id: str
    generation: str
    corpus: Corpus
    bm25: BM25Index
    vectors: VectorIndex | None
    graph: ConceptGraph
    fs: LibraryFS
    pdf_root: Path

    @classmethod
    def load(cls, user_id: str) -> "Overlay | None":
        active = generations.user_active(user_id)
        if active is None:
            return None
        pointer, index_dir, library_dir = active
        corpus = Corpus(index_dir)
        try:
            vectors = VectorIndex(corpus)
        except (FileNotFoundError, RuntimeError):
            vectors = None  # built without a Voyage key: keyword, graph and chapter search still work
        graph = ConceptGraph(index_dir / "graph.json", {s: b.title for s, b in corpus.books.items()})
        return cls(user_id, pointer["generation"], corpus, BM25Index(corpus), vectors, graph,
                   LibraryFS(library_dir), generations.user_pdf_root(user_id))


def combine_corpus(shared: Corpus, own: Corpus) -> Corpus:
    """Shared chunks first, then the account's. Chunk objects are shared, not copied."""
    combined = Corpus(shared.index_dir, empty=True)
    offset = len(shared.chunks)
    combined.books = {**shared.books, **own.books}
    combined.chunks = shared.chunks + own.chunks
    combined.by_id = {**shared.by_id, **{cid: row + offset for cid, row in own.by_id.items()}}
    return combined


def _split(rows: list[int] | None, offset: int) -> tuple[list[int] | None, list[int] | None]:
    """Combined row ids -> (shared rows, own rows). None means every row of that layer."""
    if rows is None:
        return None, None
    return [r for r in rows if r < offset], [r - offset for r in rows if r >= offset]


def merge_keyword_hits(shared: list[KeywordHit], own: list[KeywordHit], k: int) -> list[KeywordHit]:
    """Merge the shared library's and the account's BM25 rankings into one, best first.

    Each list is already ranked and own rows are already shifted into the combined
    row space. LayeredBM25 scores both layers with the statistics of the two
    libraries together, so the scores compare exactly and sorting by them gives the
    ranking one index over both libraries would.
    """
    return sorted(chain(shared, own), key=lambda h: -h.score)[:k]


class LayeredBM25:
    """BM25 over the shared library plus the account's books, scored as one collection.

    Each index scores its own chunks, but with the IDF and average chunk length of
    the two libraries together: df(t) and N add up across layers. Scored on its
    own, the account's book would get a low IDF for the very terms it is about
    ("outbox" in a book on the outbox pattern sits in most of its few hundred
    chunks), and a passing mention in the shared library would outrank it.
    """

    def __init__(self, shared: BM25Index, own: BM25Index, offset: int):
        self.shared, self.own, self.offset = shared, own, offset
        self.N = shared.N + own.N
        self.avgdl = float(shared.doc_len.sum() + own.doc_len.sum()) / self.N if self.N else 0.0

    @cached_property
    def vocabulary_size(self) -> int:
        return len(self.shared.postings.keys() | self.own.postings.keys())

    def _idf(self, query: str) -> dict[str, float]:
        idf = {}
        for t in dict.fromkeys(tokenize(query)):
            df = sum(len(index.postings[t][0]) for index in (self.shared, self.own) if t in index.postings)
            if df:
                idf[t] = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
        return idf

    def search(self, query: str, k: int = 8, rows: list[int] | None = None) -> tuple[list[KeywordHit], dict]:
        shared_rows, own_rows = _split(rows, self.offset)
        stats = []
        shared_hits: list[KeywordHit] = []
        own_hits: list[KeywordHit] = []
        common = {"idf": self._idf(query), "avgdl": self.avgdl}
        if shared_rows != []:
            shared_hits, st = self.shared.search(query, k, shared_rows, **common)
            stats.append(st)
        if own_rows != []:
            hits, st = self.own.search(query, k, own_rows, **common)
            own_hits = [KeywordHit(h.row + self.offset, h.score, h.term_scores) for h in hits]
            stats.append(st)
        return merge_keyword_hits(shared_hits, own_hits, k), _merge_keyword_stats(stats)


def _merge_keyword_stats(parts: list[dict]) -> dict:
    first = parts[0]
    idf: dict[str, float] = {}
    for st in parts:  # the same combined IDF in every layer; union of the terms each one knows
        idf.update(st["idf"])
    idf = {t: idf[t] for t in first["query_terms"] if t in idf}
    unknown = [t for t in first["unknown_terms"] if all(t in st["unknown_terms"] for st in parts)]
    return {"query_terms": first["query_terms"], "phrases": first["phrases"], "idf": idf,
            "unknown_terms": unknown, "matching_chunks": sum(st["matching_chunks"] for st in parts)}


class LayeredVectors:
    def __init__(self, shared: VectorIndex, own: VectorIndex, offset: int):
        self.shared, self.own, self.offset = shared, own, offset
        self.model = shared.model
        # One query embedding serves both layers (QueryEmbedder caches by text).
        self.embedder = own.embedder = shared.embedder or own.embedder

    @staticmethod
    def compatible(shared: VectorIndex | None, own: VectorIndex | None) -> bool:
        return (shared is not None and own is not None and shared.model == own.model
                and shared.matrix.shape[1] == own.matrix.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.shared.shape[0] + self.own.shape[0], self.shared.shape[1])

    def search(self, query: str, k: int = 8, rows: list[int] | None = None) -> tuple[list[VectorHit], dict]:
        shared_rows, own_rows = _split(rows, self.offset)
        hits: list[VectorHit] = []
        stats = []
        if shared_rows != []:
            h, st = self.shared.search(query, k, shared_rows)
            hits += h
            stats.append(st)
        if own_rows != []:
            h, st = self.own.search(query, k, own_rows)
            hits += [VectorHit(x.row + self.offset, x.score) for x in h]
            stats.append(st)
        # Same model, same normalization: cosine similarities compare exactly across layers.
        hits = sorted(hits, key=lambda x: -x.score)[:k]
        merged = dict(stats[0])
        merged["vectors_scanned"] = sum(st["vectors_scanned"] for st in stats)
        merged["similarity_distribution"] = {**stats[0]["similarity_distribution"],
                                             "max": max(st["similarity_distribution"]["max"] for st in stats)}
        return hits, merged


class LayeredGraph:
    """Two concept graphs. A concept found in both merges its coverage and neighbours;
    a path is searched in the shared graph first, then in the account's."""

    def __init__(self, shared: ConceptGraph, own: ConceptGraph):
        self.shared, self.own = shared, own
        self.titles = {**shared.titles, **own.titles}

    @cached_property
    def concepts(self) -> dict[str, dict]:
        return {**self.shared.concepts, **self.own.concepts}

    @property
    def n_edges(self) -> int:
        return self.shared.n_edges + self.own.n_edges

    def _name(self, key: str) -> str:
        return (self.shared.concepts.get(key) or self.own.concepts[key])["name"]

    def resolve(self, name: str, limit: int = 8) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for g in (self.shared, self.own):
            for key, score in g.resolve(name, limit):
                scores[key] = max(scores.get(key, 0.0), score)
        return sorted(scores.items(), key=lambda kv: -kv[1])[:limit]

    def explore(self, name: str, book: str | None = None, max_neighbors: int = 15) -> dict:
        matches = self.resolve(name)
        if not matches:
            return {"found": False, "query": name}
        key, others = matches[0][0], [k for k, _ in matches[1:6]]
        parts = [g.explore_key(key, name, book, max_neighbors) for g in (self.shared, self.own) if key in g.concepts]
        r = dict(parts[0])
        if len(parts) == 2:
            a, b = parts
            r["concept"] = {**a["concept"], "aliases": list(dict.fromkeys(a["concept"]["aliases"] + b["concept"]["aliases"]))}
            r["n_books"] = a["n_books"] + b["n_books"]
            r["n_sections"] = a["n_sections"] + b["n_sections"]
            r["coverage"] = sorted(a["coverage"] + b["coverage"], key=lambda c: -c["n_pages"])
            neighbors = {}
            for kind in a["neighbors"]:
                best: dict[str, dict] = {}
                for n in a["neighbors"][kind] + b["neighbors"][kind]:
                    if n["key"] not in best or n["weight"] > best[n["key"]]["weight"]:
                        best[n["key"]] = n
                neighbors[kind] = sorted(best.values(), key=lambda n: -n["weight"])[:max_neighbors]
            r["neighbors"] = neighbors
        r["other_matches"] = [{"key": k, "name": self._name(k)} for k in others]
        return r

    def path(self, a: str, b: str, max_depth: int = 4) -> dict:
        r = self.shared.path(a, b, max_depth)
        if r.get("found"):
            return r
        mine = self.own.path(a, b, max_depth)
        return mine if mine.get("found") else r


def _interleave(a: list, b: list, limit: int) -> list:
    """Alternate two lists so neither library crowds the other out of a short result."""
    out = [x for pair in zip_longest(a, b) for x in pair if x is not None]
    return out[:limit]


class LayeredFS:
    """The shared library tree, with the account's book folders alongside.

    A path goes to the account's tree when its first component is one of the
    account's slugs (they all start with USER_SLUG_PREFIX), otherwise to the
    shared tree. Each tree keeps its own checks against leaving its root."""

    def __init__(self, shared: LibraryFS, own: LibraryFS):
        self.shared, self.own = shared, own
        self.root = shared.root

    @staticmethod
    def _norm(path: str) -> str:
        rel = (path or "").strip().lstrip("/")
        if rel in ("", ".", "library"):
            return ""
        return rel[len("library/"):] if rel.startswith("library/") else rel

    def _fs(self, path: str) -> tuple[LibraryFS, str]:
        rel = self._norm(path)
        return (self.own if rel.split("/", 1)[0].startswith(USER_SLUG_PREFIX) else self.shared), rel

    def rel(self, p: Path) -> str:
        return self.own.rel(p) if p.resolve().is_relative_to(self.own.root) else self.shared.rel(p)

    def list_dir(self, path: str = "") -> dict:
        fs, rel = self._fs(path)
        if rel:
            return fs.list_dir(rel)
        shared, own = self.shared.list_dir(""), self.own.list_dir("")
        dirs = sorted((e for e in shared["entries"] + own["entries"] if e["type"] == "dir"), key=lambda e: e["name"])
        files = [e for e in shared["entries"] if e["type"] == "file"]  # the shared catalog README
        return {"path": shared["path"], "entries": dirs + files}

    def read_file(self, path: str, start_line: int = 1, num_lines: int = 120, page: int | None = None) -> dict:
        fs, rel = self._fs(path)
        return fs.read_file(rel, start_line, num_lines, page)

    def grep(self, pattern: str, path: str = "", max_results: int = 30, context: int = 0, ignore_case: bool = True) -> dict:
        fs, rel = self._fs(path)
        if rel:
            return fs.grep(pattern, rel, max_results, context, ignore_case)
        a = self.shared.grep(pattern, "", max_results, context, ignore_case)
        b = self.own.grep(pattern, "", max_results, context, ignore_case)
        return {"pattern": pattern, "path": a["path"],
                "files_searched": a["files_searched"] + b["files_searched"],
                "files_matched": a["files_matched"] + b["files_matched"],
                "total_matches": a["total_matches"] + b["total_matches"],
                "matches": _interleave(b["matches"], a["matches"], max_results)}
