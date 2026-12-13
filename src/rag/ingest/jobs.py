"""Durable, single-worker PDF ingestion queue and replayable progress events."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pymupdf

from rag.config import settings
from rag.ingest import generations
from rag.ingest.progress import Progress

MAX_UPLOAD_BYTES = 250 * 1024 * 1024


class UploadError(ValueError):
    """The upload can't be accepted; the message is shown to the user."""


@dataclass
class Job:
    id: str
    filename: str
    size: int
    status: str
    created: float
    path: str
    digest: str
    attempt: int = 0
    book: dict | None = None
    error: str | None = None

    def summary(self) -> dict:
        return {"id": self.id, "filename": self.filename, "size": self.size, "status": self.status,
                "created": self.created, "book": self.book, "error": self.error, "attempt": self.attempt}


def safe_filename(name: str) -> str:
    base = Path((name or "book.pdf").replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(base).stem).strip("-.")[:80] or "book"
    return f"{stem}.pdf"


def inspect_pdf(path: Path) -> dict:
    """Open the PDF and describe it; raise UploadError if it can't be ingested."""
    try:
        with pymupdf.open(path) as doc:
            if not doc.is_pdf:
                raise UploadError("that file isn't a PDF")
            if doc.needs_pass:
                raise UploadError("the PDF is password-protected")
            if doc.page_count == 0:
                raise UploadError("the PDF has no pages")
            # Scan all pages: sparse or short documents are still useful PDFs.
            chars = sum(len(page.get_text().strip()) for page in doc)
            if not chars:
                raise UploadError("the PDF has no text layer (a scanned book?); OCR isn't supported")
            meta, toc = doc.metadata or {}, doc.get_toc()
            return {"title": meta.get("title") or path.stem, "author": meta.get("author") or None,
                    "pages": doc.page_count, "outline_entries": len(toc),
                    "has_index": any(t.strip().lower() == "index" for _, t, _ in toc), "text_chars_sampled": chars}
    except UploadError:
        raise
    except Exception as e:
        raise UploadError(f"not a readable PDF ({e})") from None


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class JobManager:
    """SQLite queue. One worker owns the queue until it stops or the process exits."""

    def __init__(self, on_ready: Callable[[Callable[[str], None]], dict | None]):
        self.on_ready = on_ready
        self.pdf_dir = settings.pdf_dir.resolve()
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = settings.data_dir / "ingest-jobs.db"
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._worker_lock = (settings.data_dir / ".ingest-worker.lock").open("a")
        try:
            fcntl.flock(self._worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._worker_lock.close()
            raise RuntimeError("Another server already owns the ingestion worker for this data directory.") from None
        with self._connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, size INTEGER NOT NULL,
                    status TEXT NOT NULL, created REAL NOT NULL, path TEXT NOT NULL,
                    digest TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0, book TEXT, error TEXT
                );
                CREATE TABLE IF NOT EXISTS job_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL REFERENCES jobs(id),
                    event TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS job_events_job ON job_events(job_id, seq);
            """)
        self._recover()
        self._thread = threading.Thread(target=self._work, name="ingest-worker", daemon=True)
        self._thread.start()

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _job(row) -> Job | None:
        if row is None:
            return None
        d = dict(row)
        d["book"] = json.loads(d["book"]) if d["book"] else None
        return Job(**d)

    @staticmethod
    def _event(db, job_id: str, event: dict) -> None:
        db.execute("INSERT INTO job_events(job_id, event) VALUES (?, ?)",
                   (job_id, json.dumps(event, ensure_ascii=False, default=str)))

    def _recover(self) -> None:
        pointer = generations.current()
        with self._connect() as db:
            for row in db.execute("SELECT * FROM jobs WHERE status='running'").fetchall():
                job = self._job(row)
                if pointer and pointer.get("job_id") == job.id:
                    manifest = json.loads((generations.active_paths()[0] / "manifest.json").read_text())
                    book = next(({"slug": b["slug"], "title": b["title"]} for b in manifest["books"]
                                 if b["slug"] == pointer.get("focus")), None)
                    if book is None:
                        raise RuntimeError("Published ingestion job has no corresponding book")
                    db.execute("UPDATE jobs SET status='done', book=?, error=NULL WHERE id=?", (json.dumps(book), job.id))
                    self._event(db, job.id, {"type": "done", "book": book,
                                             "duration_s": round(time.time() - job.created, 1)})
                else:
                    db.execute("UPDATE jobs SET status='queued', error=NULL WHERE id=?", (job.id,))
                    self._event(db, job.id, {"type": "recovered", "message": "Resuming after server restart."})

    def list(self) -> list[Job]:
        with self._connect() as db:
            return [self._job(r) for r in db.execute("SELECT * FROM jobs ORDER BY created DESC, id DESC")]

    def get(self, job_id: str) -> Job | None:
        with self._connect() as db:
            return self._job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def events_after(self, job_id: str, after: int = 0) -> list[tuple[int, dict]]:
        with self._connect() as db:
            return [(r["seq"], json.loads(r["event"])) for r in db.execute(
                "SELECT seq, event FROM job_events WHERE job_id=? AND seq>? ORDER BY seq", (job_id, after))]

    def start(self, data: bytes, filename: str) -> Job:
        """Compatibility helper; HTTP uploads stream to disk before enqueueing."""
        if len(data) > MAX_UPLOAD_BYTES:
            raise UploadError(f"the file is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        if not data.startswith(b"%PDF"):
            raise UploadError("that file isn't a PDF")
        with tempfile.NamedTemporaryFile(dir=self.pdf_dir, prefix=".upload-", delete=False) as f:
            path = Path(f.name)
            try:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        try:
            return self.enqueue(path, filename, hashlib.sha256(data).hexdigest(), len(data))
        finally:
            path.unlink(missing_ok=True)

    def enqueue(self, temporary: Path, filename: str, digest: str, size: int) -> Job:
        if size > MAX_UPLOAD_BYTES:
            raise UploadError(f"the file is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        with temporary.open("rb") as f:
            if f.read(4) != b"%PDF":
                raise UploadError("that file isn't a PDF")
        # Also recognize PDFs that were added by the CLI before the queue existed.
        for existing in self.pdf_dir.glob("*.pdf"):
            if existing.stat().st_size == size and _digest(existing) == digest:
                raise UploadError(f"this PDF is already in the library ({existing.name})")
        job_id, name = uuid.uuid4().hex, safe_filename(filename)
        directory = self.pdf_dir / ".managed" / job_id
        target = directory / name
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM jobs WHERE digest=? AND status IN ('queued','running','done')", (digest,)).fetchone():
                raise UploadError("this PDF is already queued or in the library")
            directory.mkdir(parents=True)
            try:
                os.replace(temporary, target)
                job = Job(job_id, name, size, "queued", time.time(), str(target.relative_to(self.pdf_dir)), digest)
                db.execute("INSERT INTO jobs(id, filename, size, status, created, path, digest) VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (job.id, job.filename, job.size, job.status, job.created, job.path, job.digest))
                self._event(db, job.id, {"type": "queued", "message": "Waiting for the ingestion worker."})
            except BaseException:
                target.unlink(missing_ok=True)
                directory.rmdir()
                raise
        self._wake.set()
        return job

    def retry(self, job_id: str) -> Job:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            job = self._job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
            if not job:
                raise KeyError(job_id)
            if job.status != "error":
                raise UploadError("only failed jobs can be retried")
            if not (self.pdf_dir / job.path).is_file():
                raise UploadError("the uploaded PDF is no longer available")
            if db.execute("SELECT 1 FROM jobs WHERE id<>? AND digest=? AND status IN ('queued','running','done')",
                          (job.id, job.digest)).fetchone():
                raise UploadError("this PDF is already queued or in the library")
            db.execute("UPDATE jobs SET status='queued', error=NULL WHERE id=?", (job.id,))
            self._event(db, job.id, {"type": "retry", "message": "Retry queued."})
        self._wake.set()
        return self.get(job_id)

    def _claim(self) -> Job | None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created, id LIMIT 1").fetchone()
            if row is None:
                return None
            job = self._job(row)
            db.execute("UPDATE jobs SET status='running', attempt=attempt+1 WHERE id=?", (job.id,))
            self._event(db, job.id, {"type": "started", "attempt": job.attempt + 1})
            job.status, job.attempt = "running", job.attempt + 1
            return job

    def _emit(self, job: Job, event: dict) -> None:
        with self._connect() as db:
            self._event(db, job.id, event)

    def _finish(self, job: Job, status: str, event: dict, *, book: dict | None = None, error: str | None = None) -> None:
        with self._connect() as db:
            db.execute("UPDATE jobs SET status=?, book=?, error=? WHERE id=?",
                       (status, json.dumps(book) if book else None, error, job.id))
            self._event(db, job.id, event)

    def _work(self) -> None:
        while not self._stop.is_set():
            job = self._claim()
            if job is None:
                self._wake.wait(1)
                self._wake.clear()
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        current_step = None

        def emit(ev: dict) -> None:
            nonlocal current_step
            if ev.get("type") == "step" and ev.get("status") == "running":
                current_step = ev["step"]
            self._emit(job, ev)

        p = Progress(emit)
        path = (self.pdf_dir / job.path).resolve()
        try:
            if not path.is_relative_to(self.pdf_dir / ".managed" / job.id) or not path.is_file():
                raise UploadError("the uploaded PDF is missing")
            with p.step("validate", "Check the PDF") as st:
                info = inspect_pdf(path)
                st.done(f"{info['pages']} pages, {info['outline_entries']} outline entries"
                        + ("" if info["has_index"] else ", no back-of-book index"),
                        file=path.name, size=job.size, sha256=job.digest[:16], **info)
            pointer = generations.current()
            if pointer and pointer.get("job_id") == job.id:
                manifest = json.loads((generations.active_paths()[0] / "manifest.json").read_text())
            else:
                manifest = generations.build_and_publish(embed=True, progress=p, focus=path, job_id=job.id)
            slug = manifest.get("focus")
            book = next(({"slug": b["slug"], "title": b["title"]} for b in manifest["books"] if b["slug"] == slug), None)
            if not book:
                raise RuntimeError("The published library does not contain the uploaded PDF")
            with p.step("reload", "Reload the search indexes") as st:
                stats = self.on_ready(st.log)
                st.done("the new book is searchable now", **(stats or {}))
            self._finish(job, "done", {"type": "done", "book": book, "duration_s": round(time.time() - job.created, 1)}, book=book)
        except Exception as e:
            message = str(e) if isinstance(e, UploadError) else f"{type(e).__name__}: {e}"
            self._finish(job, "error", {"type": "error", "message": message, "step": current_step}, error=message)

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=5)
        if not self._thread.is_alive():
            fcntl.flock(self._worker_lock, fcntl.LOCK_UN)
            self._worker_lock.close()
