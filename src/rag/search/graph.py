"""Query the concept graph built by `rag.ingest.graph_build`.

Graph search answers questions similarity search is bad at:
  * coverage:   "which books discuss sagas, and where?"
  * neighbours: "what's related to bounded contexts?"
  * bridges:    "how does Conway's Law connect to microservices?"
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from rag.ingest.graph_build import concept_key
from rag.text import tokenize

EDGE_LABEL = {"subtopic": "sub-topic", "see_also": "see also", "related": "co-occurs"}


class ConceptGraph:
    def __init__(self, path: Path | None, book_titles: dict[str, str]):
        g = json.loads(path.read_text()) if path is not None else {"concepts": {}, "aliases": {}, "edges": {}, "sections": {}}
        self.concepts: dict[str, dict] = g["concepts"]
        self.aliases: dict[str, str] = g["aliases"]
        self.edges: dict[str, list] = g["edges"]
        self.sections: dict[str, list] = g["sections"]
        self.titles = book_titles
        self._tokens = {k: set(tokenize(c["name"] + " " + " ".join(c["aliases"]))) for k, c in self.concepts.items()}

    @property
    def n_edges(self) -> int:
        return sum(len(v) for v in self.edges.values()) // 2

    # -- lookup -------------------------------------------------------------
    def resolve(self, name: str, limit: int = 8) -> list[tuple[str, float]]:
        """Best-matching concept keys for free text, best first."""
        key = concept_key(name)
        key = self.aliases.get(key, key)
        out: dict[str, float] = {}
        if key in self.concepts:
            out[key] = 10.0
        want = set(tokenize(name))
        if want:
            for k, toks in self._tokens.items():
                inter = len(want & toks)
                if not inter:
                    continue
                # Prefer concepts that cover the query and aren't much longer than it,
                # breaking ties toward well-attested concepts.
                score = inter / len(want) + 0.5 * inter / len(toks) + 0.002 * min(len(self.concepts[k]["sections"]), 100)
                if key and key in k:
                    score += 0.3
                out[k] = max(out.get(k, 0), score)
        return sorted(out.items(), key=lambda kv: -kv[1])[:limit]

    def _book_coverage(self, c: dict, book: str | None) -> list[dict]:
        rows = []
        for slug, v in c["books"].items():
            if book and slug != book:
                continue
            secs = [self.sections[s] for s in c["sections"] if s.startswith(slug + "#")]
            rows.append(
                {
                    "book": slug,
                    "title": self.titles.get(slug, slug),
                    "pages": v["pages"],
                    "n_pages": len(v["pages"]),
                    # most-discussed aspects first
                    "aspects": dict(sorted(v["aspects"].items(), key=lambda kv: -len(kv[1]))[:8]),
                    "sections": [{"path": s[2], "page": s[3], "file": s[4]} for s in sorted(secs, key=lambda s: s[3])[:8]],
                }
            )
        return sorted(rows, key=lambda r: -r["n_pages"])

    def explore(self, name: str, book: str | None = None, max_neighbors: int = 15) -> dict:
        matches = self.resolve(name)
        if not matches:
            return {"found": False, "query": name}
        return self.explore_key(matches[0][0], name, book, max_neighbors, others=[k for k, _ in matches[1:6]])

    def explore_key(self, key: str, query: str, book: str | None = None, max_neighbors: int = 15,
                    others: list[str] | None = None) -> dict:
        """Everything about one resolved concept: coverage by book, neighbours by edge kind."""
        c = self.concepts[key]
        nbrs = self.edges.get(key, [])
        grouped: dict[str, list] = {"subtopic": [], "see_also": [], "related": []}
        for other, kind, weight, shared in sorted(nbrs, key=lambda e: -e[2]):
            oc = self.concepts[other]
            grouped[kind].append(
                {"key": other, "name": oc["name"], "weight": weight, "shared_sections": shared, "books": len(oc["books"])}
            )
        for k in grouped:
            grouped[k] = grouped[k][:max_neighbors]
        return {
            "found": True,
            "query": query,
            "concept": {"key": key, "name": c["name"], "kind": c["kind"], "aliases": c["aliases"]},
            "other_matches": [{"key": k, "name": self.concepts[k]["name"]} for k in (others or [])],
            "n_books": len(c["books"]),
            "n_sections": len(c["sections"]),
            "coverage": self._book_coverage(c, book),
            "neighbors": grouped,
        }

    def path(self, a: str, b: str, max_depth: int = 4) -> dict:
        """Shortest concept path between two concepts (BFS over all edge types)."""
        ra, rb = self.resolve(a, 1), self.resolve(b, 1)
        if not ra or not rb:
            return {"found": False, "reason": f"could not resolve {'a' if not ra else 'b'}"}
        src, dst = ra[0][0], rb[0][0]
        prev: dict[str, tuple[str, list] | None] = {src: None}
        q = deque([(src, 0)])
        while q:
            node, d = q.popleft()
            if node == dst or d >= max_depth:
                if node == dst:
                    break
                continue
            # strongest edges first so ties resolve toward meaningful links
            for other, kind, weight, shared in sorted(self.edges.get(node, []), key=lambda e: -e[2]):
                if other not in prev:
                    prev[other] = (node, [kind, weight, shared])
                    q.append((other, d + 1))
        if dst not in prev:
            return {"found": False, "from": self.concepts[src]["name"], "to": self.concepts[dst]["name"], "max_depth": max_depth}
        hops = []
        node = dst
        while prev[node] is not None:
            parent, (kind, weight, shared) = prev[node]
            # evidence: sections where both concepts are indexed
            both = sorted(set(self.concepts[parent]["sections"]) & set(self.concepts[node]["sections"]))[:3]
            hops.append(
                {
                    "from": self.concepts[parent]["name"],
                    "to": self.concepts[node]["name"],
                    "edge": kind,
                    "weight": weight,
                    "evidence": [
                        {"book": self.titles.get(self.sections[s][0]), "path": self.sections[s][2], "page": self.sections[s][3], "file": self.sections[s][4]}
                        for s in both
                    ],
                }
            )
            node = parent
        hops.reverse()
        return {"found": True, "from": self.concepts[src]["name"], "to": self.concepts[dst]["name"], "hops": hops}
