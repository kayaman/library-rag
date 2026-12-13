"""Build immutable library generations and publish them with one atomic pointer.

Readers pin both the index and library paths for a generation. Existing legacy
indexes remain usable until the first generation is published.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import uuid
from contextlib import contextmanager
from pathlib import Path

from rag.config import settings
from rag.ingest import pipeline
from rag.ingest.progress import Progress


def pointer_path() -> Path:
    return settings.data_dir / "current.json"


def current() -> dict | None:
    path = pointer_path()
    if not path.exists():
        return None
    pointer = json.loads(path.read_text())
    if not re.fullmatch(r"[0-9a-f]{32}", pointer.get("generation", "")):
        raise RuntimeError("Invalid library generation pointer")
    return pointer


def active_paths() -> tuple[Path, Path]:
    pointer = current()
    if pointer is None:
        return settings.index_dir, settings.library_dir
    root = settings.data_dir / "generations" / pointer["generation"]
    if not (root / "index" / "manifest.json").is_file() or not (root / "library").is_dir():
        raise RuntimeError("The published library generation is incomplete")
    return root / "index", root / "library"


@contextmanager
def writer_lock():
    """The web worker and CLI must never rebuild the same library concurrently."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with (settings.data_dir / ".ingest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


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
        pointer = {"generation": generation, "job_id": job_id, "focus": manifest.get("focus")}
        path = pointer_path()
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
        return manifest
