"""Read-only view of the ingested corpus (chunks + book metadata)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from rag.config import settings
from rag.ingest.chunking import Chunk
from rag.text import norm_key, tokenize


@dataclass
class BookInfo:
    slug: str
    title: str
    file: str
    page_count: int
    page_offset: int | None
    chapters: int


class Corpus:
    def __init__(self, index_dir: Path = settings.index_dir, *, empty: bool = False):
        self.index_dir = index_dir
        if empty:
            self.books = {}
            self.chunks = []
            self.by_id = {}
            return
        manifest = json.loads((index_dir / "manifest.json").read_text())
        self.books: dict[str, BookInfo] = {b["slug"]: BookInfo(**b) for b in manifest["books"]}
        self.chunks: list[Chunk] = []
        with open(index_dir / "chunks.jsonl") as f:
            for line in f:
                self.chunks.append(Chunk(**json.loads(line)))
        self.by_id = {c.id: i for i, c in enumerate(self.chunks)}

    def __len__(self) -> int:
        return len(self.chunks)

    @cached_property
    def book_rows(self) -> dict[str, list[int]]:
        rows: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            rows.setdefault(c.book, []).append(i)
        return rows

    def resolve_book(self, name: str | None) -> str | None:
        """Map a user/agent-supplied book name to a slug (fuzzy).

        Accepts the slug, the exact title, or a few distinctive words of it.
        Raises ValueError with the candidates when nothing matches, so the
        agent sees a useful error and can retry.
        """
        if not name:
            return None
        if name in self.books:  # an exact slug (an account's own books have "_" in theirs)
            return name
        key = norm_key(name).replace(" ", "-")
        if key in self.books:
            return key
        want = set(tokenize(name))
        best, best_score = None, 0.0
        for slug, b in self.books.items():
            have = set(tokenize(b.title)) | set(tokenize(slug.replace("-", " ")))
            if not want:
                break
            score = len(want & have) / len(want)
            if norm_key(name) in norm_key(b.title):
                score += 1
            if score > best_score:
                best, best_score = slug, score
        if best and best_score >= 0.6:
            return best
        raise ValueError(
            f"Unknown book {name!r}. Known books: " + "; ".join(f"{b.title} ({s})" for s, b in self.books.items())
        )

    def citation(self, c: Chunk) -> str:
        pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}"
        return f"{c.book_title}, {pages}"
