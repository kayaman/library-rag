"""Ingestion pipeline: PDFs -> library tree + chunks + concept graph + vectors.

    uv run rag ingest              # everything (embeddings need VOYAGE_API_KEY)
    uv run rag ingest --no-embed   # all local steps, no API calls

Each book's extraction (text, structure, index terms) is cached under
data/index/books/, keyed by file name, size and modification time, so adding
one PDF only extracts that PDF; the corpus-wide steps (chunks, graph,
embeddings) are cheap to redo and embeddings only run for new text.

Every step reports structured progress events (see progress.py): the terminal
prints them, and the web UI streams them while a new book is being added.
`focus` names the PDF being added, so its steps report details for that book.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rag.config import settings
from rag.ingest.chunking import chunk_book
from rag.ingest.extract import Book, extract_book
from rag.ingest.graph_build import build_graph
from rag.ingest.index_terms import IndexEntry, parse_index
from rag.ingest.library import assign_files, write_book, write_catalog
from rag.ingest.progress import Progress, printer

# Bump when extraction or index parsing changes, to invalidate cached books.
EXTRACT_VERSION = 2  # 2: running heads on index pages are no longer read as terms


def cache_file(cache_dir: Path, pdf: Path) -> Path:
    st = pdf.stat()
    key = hashlib.sha1(f"{EXTRACT_VERSION}|{pdf.name}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]
    return cache_dir / f"{pdf.stem[:40]}-{key}.json"


def _process(pdf: Path) -> tuple[dict, list[dict]]:
    """Per-book work for bulk extraction (runs in a worker process)."""
    book = extract_book(pdf)
    return book.to_dict(), [e.__dict__ for e in parse_index(pdf, book)]


def run(embed: bool = True, progress: Progress | None = None, focus: Path | None = None,
        pdf_dir: Path | None = None, index_dir: Path | None = None, library_dir: Path | None = None,
        pdfs: list[Path] | None = None, cache_dir: Path | None = None,
        embedding_cache_dir: Path | None = None, previous_index_dir: Path | None = None,
        slug_prefix: str = "", reserved_slugs: set[str] | frozenset[str] = frozenset()) -> dict:
    """Build every artifact for `pdfs` into `index_dir` and `library_dir`.

    `slug_prefix` and `reserved_slugs` keep new books' slugs apart from another
    library's (an account's private books are prefixed, and avoid shared slugs).
    """
    p = progress or Progress(printer)
    pdf_dir = pdf_dir or settings.pdf_dir
    index_dir = index_dir or settings.index_dir
    library_dir = library_dir or settings.library_dir
    cache_dir = cache_dir or index_dir / "books"
    for d in (index_dir, library_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(pdfs if pdfs is not None else pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"No PDFs found in {pdf_dir}")
    t0 = time.time()

    # ---- 1. extract (cached per book) + 2. index terms ----------------------
    raw: dict[Path, tuple[dict, list[dict]]] = {}
    fresh: dict[Path, Book] = {}
    with p.step("extract", f"Extract text and structure ({len(pdfs)} PDFs)") as st:
        missing = []
        for pdf in pdfs:
            cf = cache_file(cache_dir, pdf)
            if cf.exists():
                d = json.loads(cf.read_text())
                raw[pdf] = (d["book"], d["entries"])
            else:
                missing.append(pdf)
        if len(missing) <= 2:  # the usual "added a book" case: extract here, page by page
            for pdf in missing:
                st.log(f"reading {pdf.name}")
                fresh[pdf] = extract_book(pdf, on_page=lambda done, total, n=pdf.name: st.progress(done, total, f"pages of {n}"))
        else:  # first build: all cores, one progress tick per book (index parsing included)
            with ProcessPoolExecutor() as pool:
                for i, (pdf, res) in enumerate(zip(missing, pool.map(_process, missing)), 1):
                    raw[pdf] = res
                    cache_file(cache_dir, pdf).write_text(json.dumps({"book": res[0], "entries": res[1]}))
                    st.progress(i, len(missing), "books")
        st.done(f"{len(pdfs) - len(missing)} books from cache, {len(missing)} extracted",
                books=len(pdfs), from_cache=len(pdfs) - len(missing), extracted=[x.name for x in missing])
        if focus in fresh:
            st.detail.update(focus=_book_detail(fresh[focus]))

    if fresh:
        with p.step("index_terms", "Parse the back-of-book index") as st:
            for pdf, book in fresh.items():
                ents = parse_index(pdf, book)
                raw[pdf] = (book.to_dict(), [e.__dict__ for e in ents])
                cache_file(cache_dir, pdf).write_text(json.dumps({"book": raw[pdf][0], "entries": raw[pdf][1]}))
                if pdf == focus:
                    step = max(1, len(ents) // 10)
                    st.detail.update(entries=len(ents), with_pages=sum(1 for e in ents if e.pages),
                                     index_page=book.index_page, page_offset=book.page_offset,
                                     sample=[" > ".join(e.parents + [e.term]) for e in ents[::step][:10]])
                st.log(f"{pdf.name}: {len(ents)} index entries")
            if focus in fresh and not st.detail.get("entries"):
                st.done("no back-of-book index found, so this book adds no concepts to the graph")
            else:
                st.done(f"{sum(len(raw[x][1]) for x in fresh):,} index entries parsed")

    books: list[Book] = []
    entries: dict[str, list[IndexEntry]] = {}
    focus_slug = None
    previous_manifest = previous_index_dir / "manifest.json" if previous_index_dir else None
    previous = json.loads(previous_manifest.read_text()) if previous_manifest and previous_manifest.exists() else {}
    existing_slugs = {b["file"]: b["slug"] for b in previous.get("books", [])}
    reserved_slugs = set(existing_slugs.values()) | set(reserved_slugs)
    used_slugs: set[str] = set()
    for pdf in pdfs:
        book_d, ents = raw[pdf]
        book = Book.from_dict(book_d)
        book.file = str(pdf.relative_to(pdf_dir))
        base = slug_prefix + (book.slug or "book")
        if book.file in existing_slugs:
            book.slug = existing_slugs[book.file]
        else:
            book.slug = base
            n = 2
            while book.slug in reserved_slugs or book.slug in used_slugs or not book.slug:
                book.slug = f"{base}-{n}"
                n += 1
        used_slugs.add(book.slug)
        assign_files(book)
        books.append(book)
        entries[book.slug] = [IndexEntry(**e) for e in ents]
        if pdf == focus:
            focus_slug = book.slug
    focus_book = next((b for b in books if b.slug == focus_slug), None)

    # ---- 3. library tree ------------------------------------------------------
    with p.step("library", "Write chapter files (the library tree)") as st:
        for b in books:
            write_book(b, library_dir)
        write_catalog(books, library_dir)
        if focus_book:
            files = sorted({u.file for u in focus_book.units})
            st.done(f"{len(files)} chapter files in library/{focus_book.slug}/", folder=f"{focus_book.slug}/", files=files)
        else:
            st.done(f"{len(books)} books written")

    # ---- 4. chunks -------------------------------------------------------------
    with p.step("chunk", "Split into chunks") as st:
        chunks = [c for b in books for c in chunk_book(b)]
        if not chunks or (focus_slug and not any(c.book == focus_slug for c in chunks)):
            raise RuntimeError("The PDF did not produce searchable text.")
        with open(index_dir / "chunks.jsonl", "w") as f:
            for c in chunks:
                f.write(json.dumps(c.to_dict()) + "\n")
        words = np.array([c.words for c in chunks])
        st.done(f"{len(chunks):,} chunks in the library", total=len(chunks),
                median_words=int(np.median(words)), p95_words=int(np.percentile(words, 95)))
        mine = [c for c in chunks if c.book == focus_slug] if focus_slug else []
        if mine:
            w = np.array([c.words for c in mine])
            sample = mine[len(mine) // 3]
            st.done(f"{len(mine):,} chunks from this book ({len(chunks):,} in the library)", book_chunks=len(mine),
                    book_median_words=int(np.median(w)),
                    sample={"header": sample.header, "text": sample.text[:600], "pages": [sample.page_start, sample.page_end]})

    # ---- 5. concept graph ------------------------------------------------------
    with p.step("graph", "Rebuild the concept graph") as st:
        old_keys: set[str] = set()
        old_edges = 0
        old_graph = (previous_index_dir or index_dir) / "graph.json"
        if old_graph.exists():
            old = json.loads(old_graph.read_text())
            old_keys, old_edges = set(old["concepts"]), sum(len(v) for v in old["edges"].values()) // 2
        graph = build_graph(books, entries)
        (index_dir / "graph.json").write_text(json.dumps(graph))
        n_edges = sum(len(v) for v in graph["edges"].values()) // 2
        st.done(f"{len(graph['concepts']):,} concepts, {n_edges:,} edges", concepts_before=len(old_keys),
                concepts_after=len(graph["concepts"]), edges_before=old_edges, edges_after=n_edges)
        if focus_slug:
            mine_c = {k: c for k, c in graph["concepts"].items() if focus_slug in c["books"]}
            new = sorted((k for k in mine_c if k not in old_keys), key=lambda k: -len(mine_c[k]["sections"]))
            st.detail.update(book_concepts=len(mine_c), new_concepts=len(new),
                             shared_concepts=sum(1 for c in mine_c.values() if len(c["books"]) > 1),
                             new_sample=[mine_c[k]["name"] for k in new[:24]])

    # ---- 6. manifest -----------------------------------------------------------
    manifest = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "books": [
            {"slug": b.slug, "title": b.title, "file": b.file, "page_count": b.page_count, "page_offset": b.page_offset,
             "chapters": sum(1 for u in b.units if u.kind in ("chapter", "appendix"))}
            for b in books
        ],
        "chunks": len(chunks),
        "concepts": len(graph["concepts"]),
        "settings": {"chunk_target_words": settings.chunk_target_words, "chunk_overlap_words": settings.chunk_overlap_words,
                     "voyage_model": settings.voyage_model, "embedding_dim": settings.embedding_dim},
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ---- 7. embeddings ---------------------------------------------------------
    with p.step("embed", f"Embed new chunks ({settings.voyage_model})") as st:
        if not embed:
            st.skip("skipped (--no-embed)")
        elif not os.environ.get("VOYAGE_API_KEY"):
            st.skip("VOYAGE_API_KEY is not set; keyword and graph search remain available")
        else:
            from rag.ingest.embed import embed_chunks

            vecs, stats = embed_chunks(chunks, index_dir, cache_dir=embedding_cache_dir, log=lambda m: None,
                                       on_progress=lambda done, total, tokens: st.progress(done, total, f"chunks · {tokens:,} tokens"))
            np.save(index_dir / "embeddings.npy", vecs)
            (index_dir / "embeddings.json").write_text(json.dumps(
                {"model": settings.voyage_model, "dim": settings.embedding_dim, "chunk_ids": [c.id for c in chunks]}))
            st.done(f"{stats['embedded']:,} embedded, {stats['cached']:,} already cached", **stats)

    manifest["duration_s"] = round(time.time() - t0, 1)
    manifest["focus"] = focus_slug
    return manifest


def _book_detail(b: Book) -> dict:
    units = [u for u in b.units if u.kind != "part"]
    return {
        "title": b.title, "pages": b.page_count, "units": len(b.units), "sections": len(b.sections),
        "paragraphs": len(b.paragraphs), "page_offset": b.page_offset, "index_page": b.index_page,
        "kinds": dict(Counter(u.kind for u in b.units)),
        "outline": [{"title": u.title, "pages": [u.start_page, u.end_page], "part": u.part} for u in units[:40]],
    }
