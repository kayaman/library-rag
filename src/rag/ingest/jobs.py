"""Durable, single-worker PDF ingestion queue and replayable progress events.

A job belongs to the shared library (owner "") or to one account (owner = its
user id). An account's books are private: its PDFs, index and caches live under
data/users/<id>/ (see generations.build_and_publish_user), duplicates are only
checked against the shared library and the account's own books, and its uploads
count toward a per-book size limit, a storage quota and a daily upload cap.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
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
# Statuses whose PDF is still on disk: they count toward an account's storage.
HOLDS_FILE = ("queued", "running", "done", "error")
log = logging.getLogger("rag.ingest")


class UploadError(ValueError):
    """The upload can't be accepted; the message is shown to the user.

    `status` is the HTTP status it maps to, `extra` any details for the client."""

    status = 400

    def __init__(self, message: str, **extra):
        super().__init__(message)
        self.extra = extra


class DuplicateUpload(UploadError):
    status = 409


class TooLarge(UploadError):
    status = 413


class QuotaExceeded(UploadError):
    status = 413


class UploadLimit(UploadError):
    status = 429


class BookLimit(UploadError):
    status = 409


def fmt_mb(n: int) -> str:
    mb = n / 2**20
    return f"{mb:.0f} MB" if mb >= 10 or mb == int(mb) else f"{mb:.1f} MB"


def fmt_tokens(n: int) -> str:
    """950, 7.2k, 184k, 1.2M: the same compact form as the web UI's fmtTokens."""
    if n < 1000:
        return str(max(0, n))
    if n < 10_000:
        return f"{n / 1000:.1f}".removesuffix(".0") + "k"
    if n < 999_500:
        return f"{round(n / 1000)}k"
    return f"{n / 1e6:.1f}".removesuffix(".0") + "M"


@dataclass(frozen=True)
class Limits:
    """What an upload may add (0 = no limit). The shared library has only the size limit."""

    book_bytes: int = MAX_UPLOAD_BYTES
    library_bytes: int = 0
    books: int = 0
    tokens: int = 0  # text in all of the owner's books, ~4 characters a token
    uploads_per_day: int = 0

    @classmethod
    def for_accounts(cls) -> Limits:
        return cls(book_bytes=settings.user_book_max_mb * 2**20, library_bytes=settings.user_library_max_mb * 2**20,
                   books=settings.user_books_max, tokens=settings.user_library_max_tokens,
                   uploads_per_day=settings.user_uploads_per_day)


def utc_day_start(at: float | None = None) -> float:
    now = time.time() if at is None else at
    return now - now % 86400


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
    owner: str = ""  # "" = the shared library, else the user id that owns this private book
    tokens: int = 0  # the PDF's text, measured when it is checked (counts toward the owner's limit)

    def summary(self) -> dict:
        return {"id": self.id, "filename": self.filename, "size": self.size, "status": self.status,
                "created": self.created, "book": self.book, "error": self.error, "attempt": self.attempt,
                "tokens": self.tokens}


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
                    "has_index": any(t.strip().lower() == "index" for _, t, _ in toc), "text_chars_sampled": chars,
                    "tokens": chars // 4}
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

    def __init__(self, on_ready: Callable[[Callable[[str], None]], dict | None],
                 on_user_ready: Callable[[str, Callable[[str], None]], dict | None] | None = None):
        """`on_ready(log)` swaps in the rebuilt shared library; `on_user_ready(user_id, log)`
        tells the server that an account's private books changed."""
        self.on_ready = on_ready
        self.on_user_ready = on_user_ready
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
            columns = {r[1] for r in db.execute("PRAGMA table_info(jobs)")}
            if "owner" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN owner TEXT NOT NULL DEFAULT ''")
            if "tokens" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN tokens INTEGER NOT NULL DEFAULT 0")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, status)")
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
        # A job can disappear mid-run (its account was deleted): then drop the event.
        db.execute("INSERT INTO job_events(job_id, event) SELECT ?, ? WHERE EXISTS (SELECT 1 FROM jobs WHERE id=?)",
                   (job_id, json.dumps(event, ensure_ascii=False, default=str), job_id))

    def _pdf_root(self, owner: str) -> Path:
        return generations.user_pdf_root(owner).resolve() if owner else self.pdf_dir

    def _job_dir(self, job: Job) -> Path:
        return self._pdf_root(job.owner) / job.id if job.owner else self.pdf_dir / ".managed" / job.id

    def upload_dir(self, owner: str = "") -> Path:
        """Where the server streams an upload before enqueueing it (same filesystem as its target)."""
        root = self._pdf_root(owner)
        root.mkdir(parents=True, exist_ok=True)
        return root

    @staticmethod
    def _published_book(owner: str, job_id: str) -> dict | None:
        """The book a job published, if its library's live pointer comes from that job."""
        if owner:
            active = generations.user_active(owner)
            if active is None or active[0].get("job_id") != job_id:
                return None
            pointer, index, _ = active
        else:
            pointer = generations.current()
            if not pointer or pointer.get("job_id") != job_id:
                return None
            index = generations.active_paths()[0]
        manifest = json.loads((index / "manifest.json").read_text())
        book = next(({"slug": b["slug"], "title": b["title"]} for b in manifest["books"]
                     if b["slug"] == pointer.get("focus")), None)
        if book is None:
            raise RuntimeError("Published ingestion job has no corresponding book")
        return book

    def _recover(self) -> None:
        with self._connect() as db:
            for row in db.execute("SELECT * FROM jobs WHERE status='running'").fetchall():
                job = self._job(row)
                try:
                    book = self._published_book(job.owner, job.id)
                except Exception:
                    if not job.owner:
                        raise  # the shared library must be sound before the server serves it
                    log.exception("could not read the published books of %s; requeueing job %s", job.owner, job.id)
                    book = None
                if book is not None:
                    db.execute("UPDATE jobs SET status='done', book=?, error=NULL WHERE id=?", (json.dumps(book), job.id))
                    self._event(db, job.id, {"type": "done", "book": book,
                                             "duration_s": round(time.time() - job.created, 1)})
                else:
                    db.execute("UPDATE jobs SET status='queued', error=NULL WHERE id=?", (job.id,))
                    self._event(db, job.id, {"type": "recovered", "message": "Resuming after server restart."})

    def list(self, owner: str = "") -> list[Job]:
        """The shared library's jobs, or one account's (removed books left out)."""
        with self._connect() as db:
            return [self._job(r) for r in db.execute(
                "SELECT * FROM jobs WHERE owner=? AND status<>'removed' ORDER BY created DESC, id DESC", (owner,))]

    def usage(self, owner: str) -> dict:
        with self._connect() as db:
            return self._usage(db, owner)

    @staticmethod
    def _usage(db, owner: str) -> dict:
        marks = ",".join("?" * len(HOLDS_FILE))
        used, books = db.execute(f"SELECT COALESCE(SUM(size), 0), COUNT(*) FROM jobs WHERE owner=? AND status IN ({marks})",
                                 (owner, *HOLDS_FILE)).fetchone()
        # Only searchable books count toward the token limit; a book being checked is added then.
        tokens = db.execute("SELECT COALESCE(SUM(tokens), 0) FROM jobs WHERE owner=? AND status='done'", (owner,)).fetchone()[0]
        day = utc_day_start()
        today = db.execute("SELECT COUNT(*) FROM jobs WHERE owner=? AND created>=?", (owner, day)).fetchone()[0]
        return {"used": int(used), "books": int(books), "tokens": int(tokens),
                "uploads_today": int(today), "uploads_reset_at": day + 86400}

    def check_room(self, owner: str, size: int, limits: Limits) -> None:
        """Fail early, before a body is streamed, when an upload of `size` bytes can't fit.
        (enqueue checks again inside its transaction.)"""
        with self._connect() as db:
            self._check_room(db, owner, size, limits)

    @classmethod
    def _check_room(cls, db, owner: str, size: int, limits: Limits) -> None:
        usage = cls._usage(db, owner)
        if limits.uploads_per_day and usage["uploads_today"] >= limits.uploads_per_day:
            raise UploadLimit(f"you can add {limits.uploads_per_day} books a day; try again after midnight UTC",
                              resets_at=usage["uploads_reset_at"])
        if limits.books and usage["books"] >= limits.books:
            raise BookLimit(f"you have {usage['books']} books, the most an account can have. "
                            "Remove a book to add another.", books=usage["books"], limit=limits.books)
        if limits.library_bytes and usage["used"] + size > limits.library_bytes:
            left = max(0, limits.library_bytes - usage["used"])
            raise QuotaExceeded(f"not enough space: this book is {fmt_mb(size)} and you have {fmt_mb(left)} "
                                f"of {fmt_mb(limits.library_bytes)} left. Remove a book to make room.",
                                used=usage["used"], limit=limits.library_bytes, size=size)

    def _take_tokens(self, job: Job, tokens: int, limit: int) -> None:
        """Count a checked book's text toward its owner's token limit, or refuse it.
        The single worker checks books one at a time, so the sum can't race."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            used = self._usage(db, job.owner)["tokens"]
            if limit and used + tokens > limit:
                raise QuotaExceeded(f"this book has about {fmt_tokens(tokens)} tokens of text and you have "
                                    f"{fmt_tokens(max(0, limit - used))} of {fmt_tokens(limit)} left. "
                                    "Remove a book to make room.")
            db.execute("UPDATE jobs SET tokens=? WHERE id=?", (tokens, job.id))
        job.tokens = tokens

    @staticmethod
    def _duplicate(db, owner: str, digest: str, exclude: str = "") -> str | None:
        """Why this PDF can't be added, if it duplicates one already there.

        Only the shared library and the uploader's own books are compared: an
        upload never reveals what another account has added."""
        if db.execute("SELECT 1 FROM jobs WHERE owner='' AND id<>? AND digest=? AND status IN ('queued','running','done')",
                      (exclude, digest)).fetchone():
            return "this PDF is already in the shared library" if owner else "this PDF is already queued or in the library"
        if owner:
            marks = ",".join("?" * len(HOLDS_FILE))
            if db.execute(f"SELECT 1 FROM jobs WHERE owner=? AND id<>? AND digest=? AND status IN ({marks})",
                          (owner, exclude, digest, *HOLDS_FILE)).fetchone():
                return "you have already added this PDF"
        return None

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

    def enqueue(self, temporary: Path, filename: str, digest: str, size: int, owner: str = "", *,
                limits: Limits = Limits()) -> Job:
        """Move an uploaded PDF into place and queue it.

        owner "" adds it to the shared library; a user id adds it to that
        account's private books, within `limits` (books, storage, uploads a day;
        the token limit is checked when the worker reads the text). They are
        checked inside the write transaction, so two uploads at once can't both
        slip past them."""
        if size > limits.book_bytes:
            raise TooLarge(f"the file is larger than {fmt_mb(limits.book_bytes)}", limit=limits.book_bytes)
        with temporary.open("rb") as f:
            if f.read(4) != b"%PDF":
                raise UploadError("that file isn't a PDF")
        # Also recognize PDFs that were added by the CLI before the queue existed.
        for existing in self.pdf_dir.glob("*.pdf"):
            if existing.stat().st_size == size and _digest(existing) == digest:
                raise DuplicateUpload("this PDF is already in the shared library" if owner
                                      else f"this PDF is already in the library ({existing.name})")
        root = self._pdf_root(owner)
        job_id, name = uuid.uuid4().hex, safe_filename(filename)
        directory = root / job_id if owner else root / ".managed" / job_id
        target = directory / name
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if reason := self._duplicate(db, owner, digest):
                raise DuplicateUpload(reason)
            if owner:
                self._check_room(db, owner, size, limits)
            directory.mkdir(parents=True)
            try:
                os.replace(temporary, target)
                job = Job(job_id, name, size, "queued", time.time(), str(target.relative_to(root)), digest, owner=owner)
                db.execute("INSERT INTO jobs(id, filename, size, status, created, path, digest, owner) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (job.id, job.filename, job.size, job.status, job.created, job.path, job.digest, job.owner))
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
            if not (self._pdf_root(job.owner) / job.path).is_file():
                raise UploadError("the uploaded PDF is no longer available")
            if reason := self._duplicate(db, job.owner, job.digest, exclude=job.id):
                raise DuplicateUpload(reason)
            db.execute("UPDATE jobs SET status='queued', error=NULL WHERE id=?", (job.id,))
            self._event(db, job.id, {"type": "retry", "message": "Retry queued."})
        self._wake.set()
        return self.get(job_id)

    def remove(self, job_id: str, owner: str) -> Job:
        """Take a book out of an account's library (and delete its PDF).

        A queued upload is cancelled at once; a published (or failed) one is
        marked `removing` and the worker rebuilds the account's index without it."""
        if not owner:
            raise UploadError("books in the shared library are removed by the administrator")
        cancelled = None
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            job = self._job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
            if job is None or job.owner != owner:
                raise KeyError(job_id)
            if job.status == "running":
                raise DuplicateUpload("this book is still being added; remove it once it has finished")
            if job.status == "queued":
                db.execute("UPDATE jobs SET status='removed' WHERE id=?", (job.id,))
                self._event(db, job.id, {"type": "removed", "message": "Cancelled before it was added."})
                cancelled = job
            elif job.status in ("done", "error"):
                db.execute("UPDATE jobs SET status='removing' WHERE id=?", (job.id,))
                self._event(db, job.id, {"type": "removing", "message": "Waiting for the ingestion worker."})
        if cancelled is not None:
            shutil.rmtree(self._job_dir(cancelled), ignore_errors=True)
        self._wake.set()
        return self.get(job_id)

    def delete_owner(self, owner: str) -> None:
        """An account was deleted: forget its jobs and delete its books, index and caches."""
        if not owner:
            raise ValueError("owner required")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM job_events WHERE job_id IN (SELECT id FROM jobs WHERE owner=?)", (owner,))
            db.execute("DELETE FROM jobs WHERE owner=?", (owner,))
        root = generations.user_root(owner)
        if root.exists():
            with generations.writer_lock(root):  # wait out a build in progress
                shutil.rmtree(root, ignore_errors=True)

    def _claim(self) -> Job | None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE status IN ('queued','removing') ORDER BY created, id LIMIT 1").fetchone()
            if row is None:
                return None
            job = self._job(row)
            if job.status == "removing":
                return job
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
            try:
                self._remove(job) if job.status == "removing" else self._run(job)
            except Exception:  # never let one job stop the worker
                log.exception("ingestion job %s failed outside its own error handling", job.id)
                if job.status == "removing":
                    self._finish(job, "error", {"type": "error", "message": "could not remove the book"},
                                 book=job.book, error="could not remove the book")

    def _remove(self, job: Job) -> None:
        path = (self._pdf_root(job.owner) / job.path).resolve()
        directory = self._job_dir(job)
        if not path.is_relative_to(directory):
            raise RuntimeError("job path outside its directory")
        try:
            active = generations.user_active(job.owner)
            published = active is not None and job.path in {
                b["file"] for b in json.loads((active[1] / "manifest.json").read_text())["books"]}
            if published:
                generations.build_and_publish_user(job.owner, remove=path, job_id=job.id)
                if self.on_user_ready:
                    self.on_user_ready(job.owner, lambda m: None)
        except Exception as e:
            message = f"could not remove the book ({type(e).__name__}: {e})"
            self._finish(job, "error", {"type": "error", "message": message}, book=job.book, error=message)
            return
        shutil.rmtree(directory, ignore_errors=True)
        self._finish(job, "removed", {"type": "removed", "book": job.book}, book=job.book)

    def _run(self, job: Job) -> None:
        current_step = None

        def emit(ev: dict) -> None:
            nonlocal current_step
            if ev.get("type") == "step" and ev.get("status") == "running":
                current_step = ev["step"]
            self._emit(job, ev)

        p = Progress(emit)
        path = (self._pdf_root(job.owner) / job.path).resolve()
        try:
            if not path.is_relative_to(self._job_dir(job)) or not path.is_file():
                raise UploadError("the uploaded PDF is missing")
            with p.step("validate", "Check the PDF") as st:
                info = inspect_pdf(path)
                if job.owner:
                    self._take_tokens(job, info["tokens"], Limits.for_accounts().tokens)
                st.done(f"{info['pages']} pages, {info['outline_entries']} outline entries"
                        + ("" if info["has_index"] else ", no back-of-book index"),
                        file=path.name, size=job.size, sha256=job.digest[:16], **info)
            book = self._published_book(job.owner, job.id)  # published before a restart?
            if book is None:
                if job.owner:
                    manifest = generations.build_and_publish_user(job.owner, focus=path, job_id=job.id, progress=p)
                else:
                    manifest = generations.build_and_publish(embed=True, progress=p, focus=path, job_id=job.id)
                slug = (manifest or {}).get("focus")
                book = next(({"slug": b["slug"], "title": b["title"]} for b in manifest["books"] if b["slug"] == slug), None)
            if not book:
                raise RuntimeError("The published library does not contain the uploaded PDF")
            with p.step("reload", "Reload the search indexes") as st:
                if job.owner:
                    stats = self.on_user_ready(job.owner, st.log) if self.on_user_ready else None
                    st.done("the book is searchable now, in your questions only", **(stats or {}))
                else:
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
