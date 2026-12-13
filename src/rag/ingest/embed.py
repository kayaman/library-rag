"""Embed every chunk with Voyage AI: batched, concurrent, resumable.

* **Token-aware batches.** Each request carries up to `embed_batch_size`
  chunks and stays under a per-request token cap, so one oversized batch
  can't fail the request.
* **Concurrent requests.** `embed_concurrency` batches are in flight at once
  (asyncio + a semaphore). On a paid Voyage account this embeds the whole
  corpus in a few minutes.
* **Retries with backoff.** Rate limits, 5xx errors, timeouts and dropped
  connections are retried with exponential backoff and jitter; anything else
  (a bad key, a bad request) fails fast.
* **Resumable cache.** Every vector is stored under a hash of
  (model, dimension, text) as soon as its batch returns, so re-running only
  embeds new or changed chunks, and an interrupted run resumes where it stopped.
* **One writer.** The cache is locked for the whole run; a second `rag ingest`
  started at the same time stops with a clear error instead of interleaving
  rows and attaching vectors to the wrong chunks.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from rag.config import settings
from rag.ingest.chunking import Chunk

# Voyage caps the total tokens in one request; stay well under it.
MAX_TOKENS_PER_REQUEST = 100_000
MAX_ATTEMPTS = 8


def _key(text: str) -> str:
    h = hashlib.sha1(f"{settings.voyage_model}|{settings.embedding_dim}|{text}".encode()).hexdigest()
    return h[:20]


def estimate_tokens(text: str) -> int:
    """Upper-bound estimate (~4 chars per token); only used to size batches."""
    return len(text) // 4 + 8


class CacheLockedError(RuntimeError):
    pass


class EmbeddingCache:
    """Append-only on-disk cache: keys.jsonl + vectors.f32, row-aligned.

    Use as a context manager: it holds an exclusive lock while open.
    """

    def __init__(self, path: Path, dim: int):
        self.dir = path
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.keys_file = self.dir / "keys.jsonl"
        self.vec_file = self.dir / "vectors.f32"
        self.index: dict[str, int] = {}
        self._lock = None

    def __enter__(self) -> "EmbeddingCache":
        self._lock = open(self.dir / ".lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise CacheLockedError(
                "another `rag ingest` is already writing embeddings; wait for it to finish or stop it first"
            ) from None
        self._load()
        return self

    def __exit__(self, *exc) -> None:
        if self._lock:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()

    def _load(self) -> None:
        keys = [json.loads(line) for line in self.keys_file.read_text().splitlines()] if self.keys_file.exists() else []
        rows = self.vec_file.stat().st_size // (4 * self.dim) if self.vec_file.exists() else 0
        n = min(len(keys), rows)
        if len(keys) != rows:
            # A torn write (killed mid-batch): keep only rows that have both halves.
            self._truncate(n)
        self.index = {k: i for i, k in enumerate(keys[:n])}
        self._rows = n

    def _truncate(self, n: int) -> None:
        if self.vec_file.exists():
            with open(self.vec_file, "r+b") as f:
                f.truncate(n * 4 * self.dim)
        if self.keys_file.exists():
            kept = self.keys_file.read_text().splitlines()[:n]
            self.keys_file.write_text("".join(k + "\n" for k in kept))

    def add(self, keys: list[str], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        assert vectors.shape == (len(keys), self.dim), vectors.shape
        with open(self.vec_file, "ab") as vf:
            vf.write(vectors.tobytes())
            vf.flush()
            os.fsync(vf.fileno())
        with open(self.keys_file, "a") as kf:
            kf.write("".join(json.dumps(k) + "\n" for k in keys))
        for i, k in enumerate(keys):
            self.index[k] = self._rows + i
        self._rows += len(keys)

    def get_many(self, keys: list[str]) -> np.ndarray:
        mm = np.memmap(self.vec_file, dtype=np.float32, mode="r").reshape(-1, self.dim)
        return np.stack([mm[self.index[k]] for k in keys])


def make_batches(texts: list[str], max_items: int, max_tokens: int = MAX_TOKENS_PER_REQUEST) -> list[list[int]]:
    """Group text positions into batches bounded by item count and estimated tokens."""
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_tokens = 0
    for i, t in enumerate(texts):
        n = estimate_tokens(t)
        if cur and (len(cur) >= max_items or cur_tokens + n > max_tokens):
            batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += n
    if cur:
        batches.append(cur)
    return batches


async def _embed_with_retry(client, texts: list[str], log) -> tuple[list[list[float]], int]:
    import voyageai.error as verr

    retryable = (verr.RateLimitError, verr.ServiceUnavailableError, verr.Timeout, verr.APIConnectionError, verr.TryAgain)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            res = await client.embed(
                texts, model=settings.voyage_model, input_type="document", output_dimension=settings.embedding_dim
            )
            return res.embeddings, res.total_tokens
        except retryable as e:
            if attempt == MAX_ATTEMPTS:
                raise
            delay = min(60.0, 2 ** attempt) * (0.5 + random.random() / 2)
            log(f"  {type(e).__name__} (attempt {attempt}/{MAX_ATTEMPTS}), retrying in {delay:.0f}s: {str(e)[:120]}")
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


async def _embed_missing(chunks: list[Chunk], keys: list[str], cache: EmbeddingCache, log, on_progress=None) -> dict:
    import voyageai

    todo = [i for i, k in enumerate(keys) if k not in cache.index]
    # The same text can appear twice (identical chunks); embed each key once.
    seen: set[str] = set()
    todo = [i for i in todo if not (keys[i] in seen or seen.add(keys[i]))]
    stats = {"total": len(chunks), "cached": len(chunks) - len(todo), "embedded": 0, "tokens": 0, "model": settings.voyage_model}
    log(f"embeddings: {stats['cached']} cached, {len(todo)} to embed with {settings.voyage_model} "
        f"({settings.embed_concurrency} requests in parallel)")
    if not todo:
        return stats

    texts = [chunks[i].embedding_text() for i in todo]
    batches = make_batches(texts, settings.embed_batch_size)
    client = voyageai.AsyncClient(max_retries=0)  # retries handled above, with logging
    sem = asyncio.Semaphore(settings.embed_concurrency)
    t0 = time.time()
    done = tokens = 0

    async def run(batch: list[int]):
        async with sem:
            vecs, n = await _embed_with_retry(client, [texts[j] for j in batch], log)
            return batch, vecs, n

    for fut in asyncio.as_completed([run(b) for b in batches]):
        batch, vecs, n = await fut
        cache.add([keys[todo[j]] for j in batch], np.array(vecs, dtype=np.float32))
        done += len(batch)
        tokens += n
        rate = done / max(time.time() - t0, 1e-6)
        log(f"  embedded {done}/{len(todo)} ({tokens:,} tokens, {rate:.0f} chunks/s, ~{(len(todo) - done) / rate:.0f}s left)")
        if on_progress:
            on_progress(done, len(todo), tokens)
    stats.update(embedded=done, tokens=tokens, requests=len(batches))
    return stats


def embed_chunks(chunks: list[Chunk], out_dir: Path, log=print, on_progress=None,
                 cache_dir: Path | None = None) -> tuple[np.ndarray, dict]:
    """Vectors for all chunks (row-aligned) and stats: cached / embedded / tokens.

    `on_progress(done, total, tokens)` is called after each batch that had to be embedded.
    """
    if not os.environ.get("VOYAGE_API_KEY"):
        raise RuntimeError("VOYAGE_API_KEY is not set (put it in .env). Skipping the vector index.")
    keys = [_key(c.embedding_text()) for c in chunks]
    with EmbeddingCache(cache_dir or out_dir / "embedding_cache", settings.embedding_dim) as cache:
        stats = asyncio.run(_embed_missing(chunks, keys, cache, log, on_progress))
        return cache.get_many(keys), stats
