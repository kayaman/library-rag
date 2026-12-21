"""Accounts' own books: private to their owner, size-limited, removable, and
searched together with the shared library (rag.search.layered)."""

import hashlib
import os
import time
from dataclasses import replace

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag import config, server
from rag.agent import tools
from rag.agent.callbacks import RunResult
from rag.agent.prompts import system_prompt
from rag.ingest import generations, jobs, pipeline
from rag.ingest.chunking import Chunk
from rag.search.corpus import Corpus
from rag.search.keyword import BM25Index, KeywordHit
from rag.search.layered import LayeredBM25, LayeredFS, _split, combine_corpus, merge_keyword_hits
from rag.search.structure import LibraryFS

ADMIN = {"x-rag-admin": "secret-token"}
MB = 2**20


@pytest.fixture
def public(tmp_path, monkeypatch):
    settings = replace(config.settings, data_dir=tmp_path / "data", pdf_dir=tmp_path / "data" / "pdfs",
                       public_mode=True, admin_token="secret-token", user_daily_tokens=0,
                       chat_requests_per_minute=1000, chat_requests_per_day=1000, max_concurrent_chats=5,
                       register_attempts_per_day=100, login_attempts=100,
                       user_book_max_mb=1, user_library_max_mb=2, user_uploads_per_day=10, user_overlay_cache=4)
    for module in (jobs, generations, pipeline, tools, server):
        monkeypatch.setattr(module, "settings", settings)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    server.state.conversations.clear()
    server.state.ui_runs.clear()
    server.state.locks.clear()
    server.state.rate_buckets.clear()
    server.state.login_failures.clear()
    server.state.active_chats = 0
    monkeypatch.setattr(server.state, "overlays", server.OverlayCache())
    return settings


def pdf_bytes(title="Saga Guide", word="saga", pad=0):
    """A one-page PDF about `word`; `pad` bytes of incompressible attachment make it bigger."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(40, 50, 550, 750),
                        f"A {word} coordinates a series of business transactions with compensation. " * 12, fontsize=11)
    doc.set_metadata({"title": title})
    if pad:
        doc.embfile_add("pad.bin", os.urandom(pad))
    data = doc.tobytes()
    doc.close()
    return data


def wait_status(manager, job_id, status, timeout=15):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        job = manager.get(job_id)
        if job.status == status:
            return job
        if job.status == "error" and status != "error":
            raise AssertionError(job.error)
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {status}: {manager.get(job_id)}")


def sign_up(client, email):
    client.cookies.clear()
    res = client.post("/api/auth/register", json={"email": email, "name": email.split("@")[0], "password": "correct-horse-9"})
    assert res.status_code == 201
    return res.json()["user"]["id"], client.cookies.get("rag_session")


def as_user(client, token):
    client.cookies.clear()
    if token:
        client.cookies.set("rag_session", token)


def upload(client, data, name="book.pdf", **kw):
    return client.post(f"/api/books?filename={name}", content=data, **kw)


def test_own_books_are_searched_by_their_owner_and_invisible_to_everyone_else(public, monkeypatch):
    seen = []

    async def fake_run(self, conversation, question, callbacks):
        seen.append((sorted(self.toolkit.own_books), self.system))
        result = RunResult(run_id="fake", question=question, model=self.model, answer="answer", stop_reason="end_turn")
        await callbacks.emit("on_run_end", result)
        return result

    monkeypatch.setattr(server.Agent, "run", fake_run)
    with TestClient(server.app) as client:
        shared = upload(client, pdf_bytes("Shared Saga Guide", "saga"), "shared.pdf", headers=ADMIN)
        assert shared.status_code == 202
        shared_job = wait_status(server.state.jobs, shared.json()["id"], "done")

        ada, ada_token = sign_up(client, "ada@example.com")
        bob, bob_token = sign_up(client, "bob@example.com")

        as_user(client, ada_token)
        data = pdf_bytes("Ada Notes on Outbox", "outbox")
        res = upload(client, data, "ada.pdf")
        assert res.status_code == 202
        job = wait_status(server.state.jobs, res.json()["id"], "done")
        slug = job.book["slug"]
        assert slug.startswith(generations.USER_SLUG_PREFIX) and job.book["title"] == "Ada Notes on Outbox"
        assert "only" in [e for _, e in server.state.jobs.events_after(job.id) if e.get("step") == "reload"][-1]["message"]

        info = client.get("/api/info").json()
        assert [b["slug"] for b in info["books"] if b["mine"]] == [slug]
        assert [b["slug"] for b in info["books"] if not b["mine"]] == [shared_job.book["slug"]]
        assert info["my_books"]["used"] == len(data) and info["my_books"]["limit"] == 2 * MB
        assert info["my_books"]["per_book_limit"] == MB and info["my_books"]["books"] == 1
        assert [j["id"] for j in client.get("/api/jobs").json()] == [job.id]
        assert client.get(f"/api/books/{slug}").json()["title"] == "Ada Notes on Outbox"
        assert "outbox" in client.get(f"/api/books/{slug}/pages/1").json()["passages"][0]["text"]
        assert client.get(f"/pdf/{slug}").content == data
        assert client.get(f"/pdf/{shared_job.book['slug']}").status_code == 401  # shared PDFs stay admin-only

        # Every search family sees both libraries.
        tk = server._toolkit_for({"id": ada})
        assert {s["book"] for s in tk.keyword_search("outbox").sources} == {slug}
        assert {s["book"] for s in tk.keyword_search("saga").sources} == {shared_job.book["slug"]}
        assert {s["book"] for s in tk.hybrid_search("compensation transactions").sources} == {slug, shared_job.book["slug"]}
        assert {s["book"] for s in tk.keyword_search("compensation", book=slug).sources} == {slug}
        assert {s["book"] for s in tk.keyword_search("compensation", book="Shared Saga").sources} == {shared_job.book["slug"]}
        listing = tk.list_dir("").text
        assert f"{slug}/" in listing and f"{shared_job.book['slug']}/" in listing
        chapter_file = next(e["name"] for e in tk.list_dir(slug).data["entries"] if e["name"].endswith(".md") and e["name"] != "README.md")
        assert "outbox" in tk.read_file(f"{slug}/{chapter_file}").text
        assert "Ada Notes on Outbox" in tk.read_file(f"library/{slug}").text  # a book folder reads as its README
        assert tk.grep("outbox").data["total_matches"] > 0
        assert "Ada Notes on Outbox" in system_prompt(tk)
        assert server._toolkit_for({"id": ada}) is tk  # cached until the books or the shared library change

        assert client.post("/api/chat", json={"message": "what is an outbox?"}).status_code == 200
        assert seen[-1][0] == [slug] and "Ada Notes on Outbox" in seen[-1][1]

        # Bob: no trace of Ada's book anywhere.
        as_user(client, bob_token)
        info = client.get("/api/info").json()
        assert all(b["slug"] != slug and not b["mine"] for b in info["books"])
        assert info["my_books"]["used"] == 0
        assert client.get(f"/api/books/{slug}").status_code == 404
        assert client.get(f"/api/books/{slug}/pages/1").status_code == 404
        assert client.get(f"/pdf/{slug}").status_code == 401
        assert client.get("/api/jobs").json() == []
        assert client.get(f"/api/jobs/{job.id}/events").status_code == 404
        assert client.post(f"/api/jobs/{job.id}/retry").status_code == 404
        assert client.delete(f"/api/jobs/{job.id}").status_code == 404
        assert not server._toolkit_for({"id": bob}).keyword_search("outbox").sources
        assert client.post("/api/chat", json={"message": "what is an outbox?"}).status_code == 200
        assert seen[-1][0] == [] and "Ada Notes" not in seen[-1][1]
        # The same PDF is Bob's to add too: uploads are never compared across accounts.
        assert upload(client, data, "mine-too.pdf").status_code == 202

        # Anonymous visitors and the administrator don't see it either.
        as_user(client, None)
        assert upload(client, data).status_code == 401
        assert client.get(f"/api/books/{slug}").status_code == 404
        assert client.get("/api/jobs").status_code == 401
        assert [j["id"] for j in client.get("/api/jobs", headers=ADMIN).json()] == [shared_job.id]
        assert client.get(f"/api/jobs/{job.id}/events", headers=ADMIN).status_code == 404
        assert client.get(f"/pdf/{slug}", headers=ADMIN).status_code == 404


def test_size_limit_quota_duplicates_daily_cap_and_removal(public, monkeypatch):
    with TestClient(server.app) as client:
        shared_pdf = pdf_bytes("Shared Book", "shared")
        wait_status(server.state.jobs, upload(client, shared_pdf, "s.pdf", headers=ADMIN).json()["id"], "done")
        ada, token = sign_up(client, "ada@example.com")
        as_user(client, token)

        big = pdf_bytes("Big", "big", pad=int(1.2 * MB))
        too_big = upload(client, big)
        assert too_big.status_code == 413 and "1 MB" in too_big.json()["detail"]
        # Without a Content-Length the streamed body is cut off at the limit too.
        streamed = client.post("/api/books", content=iter([big[: MB // 2], big[MB // 2:]]))
        assert streamed.status_code == 413
        assert upload(client, shared_pdf).status_code == 409  # already in the shared library

        one = pdf_bytes("One", "one", pad=int(0.7 * MB))
        first = upload(client, one, "one.pdf")
        assert first.status_code == 202
        first_job = wait_status(server.state.jobs, first.json()["id"], "done")
        dup = upload(client, one, "again.pdf")
        assert dup.status_code == 409 and "already added" in dup.json()["detail"]
        second = upload(client, pdf_bytes("Two", "two", pad=int(0.7 * MB)), "two.pdf")
        wait_status(server.state.jobs, second.json()["id"], "done")
        three = pdf_bytes("Three", "three", pad=int(0.7 * MB))
        full = upload(client, three, "three.pdf")
        assert full.status_code == 413 and "not enough space" in full.json()["detail"]
        assert client.get("/api/info").json()["my_books"]["books"] == 2

        # Removing a book takes it out of search, deletes its PDF and frees its space.
        pdf_path = generations.user_pdf_root(ada) / first_job.path
        assert pdf_path.is_file()
        removing = client.delete(f"/api/jobs/{first_job.id}")
        assert removing.status_code == 200 and removing.json()["status"] == "removing"
        wait_status(server.state.jobs, first_job.id, "removed")
        assert not pdf_path.exists() and not pdf_path.parent.exists()
        assert not server._toolkit_for({"id": ada}).keyword_search("one").sources
        assert [b["title"] for b in client.get("/api/info").json()["books"] if b["mine"]] == ["Two"]
        assert first_job.id not in [j["id"] for j in client.get("/api/jobs").json()]
        assert upload(client, three, "three.pdf").status_code == 202

        # Daily cap: one, two and three were added today.
        monkeypatch.setattr(jobs, "settings", replace(jobs.settings, user_uploads_per_day=3))  # limits live in the queue
        capped = upload(client, pdf_bytes("Four", "four"), "four.pdf")
        assert capped.status_code == 429 and "a day" in capped.json()["detail"]
        assert int(capped.headers["retry-after"]) >= 60


def test_removing_every_book_and_deleting_the_account(public):
    with TestClient(server.app) as client:
        ada, token = sign_up(client, "ada@example.com")
        as_user(client, token)
        data = pdf_bytes("Only Book", "only")
        job = wait_status(server.state.jobs, upload(client, data).json()["id"], "done")
        generation = generations.user_active(ada)[0]["generation"]
        client.delete(f"/api/jobs/{job.id}")
        wait_status(server.state.jobs, job.id, "removed")
        assert generations.user_active(ada) is None  # no books left: the shared library only
        assert server._toolkit_for({"id": ada}).own_books == frozenset()
        assert not (generations.user_root(ada) / "generations" / generation).exists()
        assert not list((generations.user_root(ada) / "cache" / "books").glob("*.json"))  # its text is gone too

        # The same PDF can come back after it was removed; old generations are pruned.
        again = wait_status(server.state.jobs, upload(client, data).json()["id"], "done")
        wait_status(server.state.jobs, upload(client, pdf_bytes("Second", "second")).json()["id"], "done")
        assert len(list((generations.user_root(ada) / "generations").iterdir())) == 2
        assert again.book["slug"] in server._toolkit_for({"id": ada}).own_books

        assert client.delete(f"/api/admin/users/{ada}", headers=ADMIN).status_code == 200
        assert not generations.user_root(ada).exists()
        assert server.state.jobs.list(ada) == []
        assert server.state.jobs.get(again.id) is None


def test_queued_upload_can_be_cancelled_and_a_running_one_resumes_after_restart(public):
    user = "a" * 32
    manager = jobs.JobManager(on_ready=lambda log: {}, on_user_ready=lambda uid, log: {})
    manager.close()  # no worker: jobs stay queued
    data = pdf_bytes("Queued", "queued")
    tmp = manager.upload_dir(user) / ".upload-test"
    tmp.write_bytes(data)
    job = manager.enqueue(tmp, "queued.pdf", hashlib.sha256(data).hexdigest(), len(data), user, limits=jobs.Limits(library_bytes=MB))
    assert (generations.user_pdf_root(user) / job.path).is_file()
    assert manager.remove(job.id, user).status == "removed"
    assert not (generations.user_pdf_root(user) / job.id).exists()
    with pytest.raises(KeyError):
        manager.remove(job.id, "b" * 32)  # another account's job doesn't exist for you

    tmp.write_bytes(data)
    job = manager.enqueue(tmp, "queued.pdf", hashlib.sha256(data).hexdigest(), len(data), user)
    with manager._connect() as db:
        db.execute("UPDATE jobs SET status='running', attempt=1 WHERE id=?", (job.id,))
    ready = []
    manager = jobs.JobManager(on_ready=lambda log: {}, on_user_ready=lambda uid, log: ready.append(uid) or {})
    try:
        done = wait_status(manager, job.id, "done")
        assert done.attempt == 2 and ready == [user]
        assert any(e["type"] == "recovered" for _, e in manager.events_after(job.id))
        assert generations.user_active(user)[0]["job_id"] == job.id
        assert generations.current() is None  # the shared library was never touched
    finally:
        manager.close()


def test_layered_rows_ranking_and_paths(tmp_path):
    assert _split(None, 10) == (None, None)
    assert _split([0, 5, 10, 12], 10) == ([0, 5], [0, 2])
    merged = merge_keyword_hits([KeywordHit(1, 3.0, {}), KeywordHit(2, 1.0, {})], [KeywordHit(11, 2.0, {})], 2)
    assert [h.row for h in merged] == [1, 11]

    def chapter(root, rel, text):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# Chapter\n> Book: X | PDF pp. 1-1\n\n[page 1]\n\n{text}\n")

    shared, own, secret = tmp_path / "shared", tmp_path / "own", tmp_path / "users" / ("b" * 32)
    chapter(shared, "book-a/01-a.md", "a saga in the shared library")
    (shared / "README.md").write_text("# Library catalog\n")
    chapter(own, "my_b/01-b.md", "a saga of my own")
    (own / "README.md").write_text("# Library catalog\n")
    chapter(secret, "my_c/01-c.md", "someone else's saga")
    fs = LayeredFS(LibraryFS(shared), LibraryFS(own))
    assert [e["name"] for e in fs.list_dir("")["entries"]] == ["book-a/", "my_b/", "README.md"]
    assert "of my own" in "\n".join(fs.read_file("library/my_b/01-b.md")["lines"])
    assert "shared library" in "\n".join(fs.read_file("book-a/01-a.md")["lines"])
    found = fs.grep("saga")
    assert found["total_matches"] == 2 and {m["file"] for m in found["matches"]} == {"book-a/01-a.md", "my_b/01-b.md"}
    assert fs.grep("saga", "my_b")["total_matches"] == 1
    for escape in ("my_b/../../users/" + "b" * 32 + "/my_c/01-c.md", "../users/" + "b" * 32 + "/my_c/01-c.md",
                   "/../own/my_b/01-b.md"):
        with pytest.raises(ValueError, match="outside the library"):
            fs.read_file(escape)


def test_a_damaged_private_index_falls_back_to_the_shared_library(public):
    with TestClient(server.app) as client:
        wait_status(server.state.jobs, upload(client, pdf_bytes("Shared", "shared"), headers=ADMIN).json()["id"], "done")
        ada, token = sign_up(client, "ada@example.com")
        as_user(client, token)
        wait_status(server.state.jobs, upload(client, pdf_bytes("Mine", "mine")).json()["id"], "done")
        generations.pointer_path(generations.user_root(ada)).write_text('{"generation": "' + "0" * 32 + '"}')
        server.state.overlays.drop(ada)
        info = client.get("/api/info")
        assert info.status_code == 200 and [b["title"] for b in info.json()["books"]] == ["Shared"]


def _corpus(slug, title, texts):
    corpus = Corpus(empty=True)
    corpus.chunks = [Chunk(f"{slug}:{i:05d}", slug, title, 1, "Ch", ["Ch"], i + 1, i + 1, None, None, t, len(t.split()), "")
                     for i, t in enumerate(texts)]
    corpus.by_id = {c.id: i for i, c in enumerate(corpus.chunks)}
    return corpus


def test_layered_keyword_scores_match_one_index_over_both_libraries():
    """The account's BM25 layer is scored with the statistics of both libraries
    together, so a merged ranking is exactly what one combined index would give."""
    filler = ["consensus and replication across nodes", "schema migrations in a monolith", "caching at the edge",
              "team topologies and conway's law", "the strangler fig pattern", "load shedding under pressure"] * 20
    shared = _corpus("big", "Big Book", filler + ["a short aside: the outbox table is one way to publish events"])
    own = _corpus("my_outbox", "Outbox Notes", [
        "the transactional outbox writes the message in the same transaction as the change",
        "a relay polls the outbox and publishes each row to the broker, then marks it sent",
        "consumers of the outbox relay must be idempotent: delivery is at least once",
        "deduplication keys let consumers drop a message the outbox relay sent twice"])
    layered = LayeredBM25(BM25Index(shared), BM25Index(own), len(shared))
    combined = BM25Index(combine_corpus(shared, own))
    for query in ("outbox relay idempotent", "outbox", "strangler fig", "publish events broker"):
        got, stats = layered.search(query, k=5)
        want, want_stats = combined.search(query, k=5)
        assert [h.row for h in got] == [h.row for h in want], query
        assert [round(h.score, 4) for h in got] == [round(h.score, 4) for h in want], query
        assert stats["idf"] == want_stats["idf"], query
    # Restricting to rows still uses the combined statistics.
    rows = [len(shared) + 2, len(shared) - 1]
    assert [(h.row, round(h.score, 4)) for h in layered.search("outbox", 5, rows)[0]] == \
           [(h.row, round(h.score, 4)) for h in combined.search("outbox", 5, rows)[0]]
    # The account's book about the outbox outranks the shared library's passing mention of it.
    assert layered.search("outbox", 1)[0][0].row >= len(shared)


def test_book_count_and_token_limits(public, tmp_path, monkeypatch):
    one, two, three = pdf_bytes("One", "one"), pdf_bytes("Two", "two"), pdf_bytes("Three", "three")
    tokens = []
    for i, data in enumerate((one, two)):
        (tmp_path / f"m{i}.pdf").write_bytes(data)
        tokens.append(jobs.inspect_pdf(tmp_path / f"m{i}.pdf")["tokens"])
    limit = tokens[0] + tokens[1] - 1  # room for the first book's text, not for the second's too
    monkeypatch.setattr(jobs, "settings", replace(jobs.settings, user_books_max=2, user_library_max_tokens=limit))
    with TestClient(server.app) as client:
        ada, token = sign_up(client, "ada@example.com")
        as_user(client, token)
        first = wait_status(server.state.jobs, upload(client, one, "one.pdf").json()["id"], "done")
        assert first.tokens == tokens[0] > 100
        mine = client.get("/api/info").json()["my_books"]
        assert (mine["tokens"], mine["tokens_limit"], mine["books"], mine["books_limit"]) == (tokens[0], limit, 1, 2)

        # Too much text: refused when the PDF is checked, before extraction and embedding.
        second = upload(client, two, "two.pdf").json()["id"]
        failed = wait_status(server.state.jobs, second, "error")
        assert "tokens of text" in failed.error and "Remove a book" in failed.error
        assert server.state.jobs.events_after(second)[-1][1]["step"] == "validate"
        info = client.get("/api/info").json()
        assert info["my_books"]["tokens"] == tokens[0]  # a refused book's text doesn't count
        assert [b["title"] for b in info["books"] if b["mine"]] == ["One"]

        # Too many books: the refused one keeps its place (its PDF stays, for a retry).
        third = upload(client, three, "three.pdf")
        assert third.status_code == 409 and "most an account can have" in third.json()["detail"]

        # Removing the first frees its place and its text; the refused one then goes through.
        assert client.delete(f"/api/jobs/{first.id}").status_code == 200
        wait_status(server.state.jobs, first.id, "removed")
        assert client.post(f"/api/jobs/{second}/retry").status_code == 202
        wait_status(server.state.jobs, second, "done")
        assert client.get("/api/info").json()["my_books"]["tokens"] == tokens[1]
        assert upload(client, three, "three.pdf").status_code == 202
