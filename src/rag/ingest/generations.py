"""Build immutable library generations and publish them with one atomic pointer.

Readers pin both the index and library paths for a generation. Existing legacy
indexes remain usable until the first generation is published.

There are two kinds of scope, each with its own pointer, generations and lock:

* the shared library, rooted at `data/`;
* each account's private books, rooted at `data/users/<user id>/`. They are built
  from that account's PDFs only, and are layered over the shared library at
  question time (see rag.search.layered), so nobody else's index ever holds them.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

from rag.config import settings
from rag.ingest import pipeline
from rag.ingest.progress import Progress


# A user's book slugs start with this. `slugify` never emits "_", so they can
# never collide with a shared book's slug, and a path's first component tells
# which library it belongs to.
USER_SLUG_PREFIX = "my_"
_USER_ID = re.compile(r"[0-9a-f]{32}")


def user_root(user_id: str) -> Path:
    """Where one account's private books live. The id is validated: it becomes a path."""
    if not _USER_ID.fullmatch(user_id or ""):
        raise ValueError("invalid user id")
    return settings.data_dir / "users" / user_id


def user_pdf_root(user_id: str) -> Path:
    return user_root(user_id) / "pdfs"


def pointer_path(root: Path | None = None) -> Path:
    return (root or settings.data_dir) / "current.json"


def current(root: Path | None = None) -> dict | None:
    path = pointer_path(root)
    if not path.exists():
        return None
    pointer = json.loads(path.read_text())
    if not re.fullmatch(r"[0-9a-f]{32}", pointer.get("generation", "")):
        raise RuntimeError("Invalid library generation pointer")
    return pointer


def _generation_paths(root: Path, pointer: dict) -> tuple[Path, Path]:
    base = root / "generations" / pointer["generation"]
    if not (base / "index" / "manifest.json").is_file() or not (base / "library").is_dir():
        raise RuntimeError("The published library generation is incomplete")
    return base / "index", base / "library"


def active_paths() -> tuple[Path, Path]:
    pointer = current()
    if pointer is None:
        return settings.index_dir, settings.library_dir
    return _generation_paths(settings.data_dir, pointer)


def user_active(user_id: str) -> tuple[dict, Path, Path] | None:
    """(pointer, index dir, library dir) of an account's published books, or None."""
    root = user_root(user_id)
    pointer = current(root)
    if pointer is None:
        return None
    return (pointer, *_generation_paths(root, pointer))


@contextmanager
def writer_lock(root: Path | None = None):
    """The web worker and CLI must never rebuild the same library concurrently."""
    root = root or settings.data_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".ingest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _publish(root: Path, pointer: dict | None) -> None:
    """Swap the pointer atomically (or remove it: the scope has no books left)."""
    path = pointer_path(root)
    if pointer is None:
        path.unlink(missing_ok=True)
    else:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        with tmp.open("w") as f:
            json.dump(pointer, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _prune(root: Path, keep: set[str]) -> None:
    """Delete generations other than `keep` (the live one and the one before it:
    a request that started just before the swap may still be reading that)."""
    for d in (root / "generations").glob("*"):
        if d.is_dir() and d.name not in keep:
            shutil.rmtree(d, ignore_errors=True)


def _source_pdfs(previous_index: Path, focus: Path | None) -> list[Path]:
    root = settings.pdf_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = previous_index / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    paths = {(root / b["file"]).resolve() for b in previous.get("books", [])}
    paths.update(p.resolve() for p in root.glob("*.pdf"))
    if focus is not None:
        paths.add(focus.resolve())
    for path in paths:
        if not path.is_relative_to(root) or not path.is_file():
            raise RuntimeError(f"Published PDF is missing or outside the PDF directory: {path.name}")
    return sorted(paths)


def build_and_publish(*, focus: Path | None = None, job_id: str | None = None,
                      embed: bool = True, progress: Progress | None = None) -> dict:
    """Rebuild into a fresh directory; a failed build never changes live data."""
    with writer_lock():
        previous_index, _ = active_paths()
        root = settings.pdf_dir.resolve()
        focus = focus.resolve() if focus is not None else None
        pdfs = _source_pdfs(previous_index, focus)
        generation = uuid.uuid4().hex
        build = settings.data_dir / "generations" / generation
        index, library = build / "index", build / "library"
        manifest = pipeline.run(embed=embed, progress=progress, focus=focus, pdf_dir=root,
                                index_dir=index, library_dir=library, pdfs=pdfs,
                                cache_dir=settings.index_dir / "books",
                                embedding_cache_dir=settings.index_dir / "embedding_cache",
                                previous_index_dir=previous_index)
        manifest["job_id"] = job_id
        (index / "manifest.json").write_text(json.dumps(manifest, indent=2))
        _publish(settings.data_dir, {"generation": generation, "job_id": job_id, "focus": manifest.get("focus")})
        return manifest


def build_and_publish_user(user_id: str, *, focus: Path | None = None, remove: Path | None = None,
                           job_id: str | None = None, embed: bool = True,
                           progress: Progress | None = None) -> dict | None:
    """Rebuild one account's private books: the published ones, plus `focus`, minus `remove`.

    Returns the new manifest, or None when no books are left (the pointer is
    removed, so the account searches the shared library only). Caches live in
    the account's own folder, so deleting the account deletes every trace.
    """
    root = user_root(user_id)
    pdf_root = user_pdf_root(user_id).resolve()
    with writer_lock(root):
        pointer = current(root)
        previous_index = _generation_paths(root, pointer)[0] if pointer else None
        previous = json.loads((previous_index / "manifest.json").read_text()) if previous_index else {}
        paths = {(pdf_root / b["file"]).resolve() for b in previous.get("books", [])}
        if focus is not None:
            paths.add(focus.resolve())
        if remove is not None:
            paths.discard(remove.resolve())
            _forget_extraction(root, remove)
        for path in paths:
            if not path.is_relative_to(pdf_root) or not path.is_file():
                raise RuntimeError(f"Published PDF is missing or outside the account's folder: {path.name}")
        if not paths:
            _publish(root, None)
            _prune(root, set())
            return None
        shared_index, _ = active_paths()
        shared_manifest = shared_index / "manifest.json"
        reserved = {b["slug"] for b in json.loads(shared_manifest.read_text()).get("books", [])} if shared_manifest.exists() else set()
        generation = uuid.uuid4().hex
        build = root / "generations" / generation
        index, library = build / "index", build / "library"
        manifest = pipeline.run(embed=embed, progress=progress, focus=focus.resolve() if focus else None,
                                pdf_dir=pdf_root, index_dir=index, library_dir=library, pdfs=sorted(paths),
                                cache_dir=root / "cache" / "books", embedding_cache_dir=root / "cache" / "embeddings",
                                previous_index_dir=previous_index, slug_prefix=USER_SLUG_PREFIX, reserved_slugs=reserved)
        manifest["job_id"] = job_id
        (index / "manifest.json").write_text(json.dumps(manifest, indent=2))
        _publish(root, {"generation": generation, "job_id": job_id, "focus": manifest.get("focus")})
        _prune(root, {generation} | ({pointer["generation"]} if pointer else set()))
        return manifest


def _forget_extraction(root: Path, pdf: Path) -> None:
    """Drop a removed book's cached text, so removing a book removes its contents."""
    if pdf.is_file():
        pipeline.cache_file(root / "cache" / "books", pdf).unlink(missing_ok=True)
