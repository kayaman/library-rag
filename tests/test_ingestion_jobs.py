"""Integration tests for empty libraries, durable jobs and generation publishing."""

import hashlib
import json
import time
from dataclasses import replace

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag import config, server
from rag.agent import tools
from rag.agent.callbacks import RunResult
from rag.ingest import generations, jobs, pipeline


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    settings = replace(config.settings, data_dir=tmp_path / "data", pdf_dir=tmp_path / "data" / "pdfs")
    for module in (jobs, generations, pipeline, tools, server):
        monkeypatch.setattr(module, "settings", settings)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    return settings


def pdf_bytes(title="Saga Guide", word="saga"):
    doc = pymupdf.open()
    page = doc.new_page()
    text = (f"A {word} coordinates a series of business transactions with compensation. " * 12)
    page.insert_textbox(pymupdf.Rect(40, 50, 550, 750), text, fontsize=11)
    doc.set_metadata({"title": title})
    result = doc.tobytes()
    doc.close()
    return result


def wait_status(manager, job_id, status, timeout=10):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        job = manager.get(job_id)
        if job.status == status:
            return job
        if job.status == "error" and status != "error":
            raise AssertionError(job.error)
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {status}: {manager.get(job_id)}")


def test_empty_library_can_start_and_first_upload_is_searchable(isolated):
    with TestClient(server.app) as client:
        assert client.get("/api/info").json()["stats"]["books"] == 0
        data = pdf_bytes()
        response = client.post("/api/books?filename=saga.pdf", content=data, headers={"content-type": "application/pdf"})
        assert response.status_code == 202
        job = wait_status(server.state.jobs, response.json()["id"], "done")
        assert job.book["title"] == "Saga Guide"
        assert server.state.toolkit.keyword_search("saga").sources
        assert client.get(f"/pdf/{job.book['slug']}").content == data
        detail = client.get(f"/api/books/{job.book['slug']}")
        assert detail.status_code == 200
        body = detail.json()
        assert body["title"] == "Saga Guide" and body["chunk_count"] >= 1
        assert body["chapter_list"] and body["chapter_list"][0]["page_start"] == 1
        page = client.get(f"/api/books/{job.book['slug']}/pages/1")
        assert page.status_code == 200
        assert page.json()["passages"] and "saga" in page.json()["passages"][0]["text"]
        assert client.get("/api/books/no-such-book").status_code == 404
        assert client.get(f"/api/books/{job.book['slug']}/pages/99").json()["passages"] == []
        assert client.post("/api/books?filename=duplicate.pdf", content=data).status_code == 409
        events = client.get(f"/api/jobs/{job.id}/events").text
        assert '"type": "done"' in events
        assert client.get("/api/info").json()["stats"]["books"] == 1


def test_queue_resumes_a_running_job_after_restart(isolated):
    manager = jobs.JobManager(on_ready=lambda log: {})
    manager.close()
    data = pdf_bytes()
    path = isolated.pdf_dir / ".managed" / "a" / "book.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    with manager._connect() as db:
        db.execute("INSERT INTO jobs(id, filename, size, status, created, path, digest, attempt) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   ("a", "book.pdf", len(data), "running", time.time(), str(path.relative_to(isolated.pdf_dir)),
                    hashlib.sha256(data).hexdigest(), 1))
    manager = jobs.JobManager(on_ready=lambda log: {})
    try:
        job = wait_status(manager, "a", "done")
        assert job.attempt == 2
        assert any(e["type"] == "recovered" for _, e in manager.events_after("a"))
        assert json.loads(generations.pointer_path().read_text())["job_id"] == "a"
    finally:
        manager.close()


def test_failed_build_does_not_replace_published_generation(isolated, monkeypatch):
    isolated.pdf_dir.mkdir(parents=True)
    (isolated.pdf_dir / "good.pdf").write_bytes(pdf_bytes())
    generations.build_and_publish(embed=False)
    before = generations.current()
    old_index, old_library = generations.active_paths()
    old_manifest = (old_index / "manifest.json").read_bytes()
    monkeypatch.setattr(pipeline, "run", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("build failed")))
    with pytest.raises(RuntimeError, match="build failed"):
        generations.build_and_publish(embed=False)
    assert generations.current() == before
    assert (old_index / "manifest.json").read_bytes() == old_manifest
    assert old_library.is_dir()


def test_public_mode_isolates_conversations_and_protects_admin_routes(isolated, monkeypatch):
    public = replace(isolated, public_mode=True, admin_token="secret-token",
                     chat_requests_per_minute=1, chat_requests_per_day=10,
                     research_requests_per_day=10, max_concurrent_chats=2,
                     user_daily_limit=10, register_attempts_per_day=100)
    monkeypatch.setattr(server, "settings", public)
    server.state.conversations.clear()
    server.state.ui_runs.clear()
    server.state.locks.clear()
    server.state.rate_buckets.clear()
    server.state.login_failures.clear()
    server.state.active_chats = 0

    async def fake_run(self, conversation, question, callbacks):
        result = RunResult(run_id="fake", question=question, model=self.model, answer="answer", stop_reason="end_turn")
        await callbacks.emit("on_run_end", result)
        return result

    monkeypatch.setattr(server.Agent, "run", fake_run)
    admin = {"x-rag-admin": "secret-token"}

    def sign_up_and_approve(client, email):
        res = client.post("/api/auth/register", json={"email": email, "name": email.split("@")[0],
                                                      "password": "correct-horse-9"})
        assert res.status_code == 201
        user_id = res.json()["user"]["id"]
        assert client.post(f"/api/admin/users/{user_id}/approve", headers=admin).status_code == 200
        return user_id

    with TestClient(server.app) as client:
        def as_visitor(value):
            client.cookies.clear()
            client.cookies.set("rag_visitor", value)

        as_visitor("a" * 32)
        assert client.post("/api/books", content=pdf_bytes()).status_code == 401
        assert client.post("/api/admin/session", json={"token": "wrong"}).status_code == 401
        assert client.post("/api/admin/session", json={"token": "secret-token"}).status_code == 200
        upload = client.post("/api/books?filename=saga.pdf", content=pdf_bytes())
        assert upload.status_code == 202
        job = wait_status(server.state.jobs, upload.json()["id"], "done")
        assert client.get(f"/pdf/{job.book['slug']}").status_code == 200

        as_visitor("b" * 32)
        assert client.get(f"/pdf/{job.book['slug']}").status_code == 401
        # ...but the cited passage itself is public, so citations are never dead ends.
        cited = client.get(f"/api/books/{job.book['slug']}/pages/1")
        assert cited.status_code == 200 and cited.json()["passages"]
        assert client.get("/api/jobs").status_code == 401
        assert client.get("/api/traces").status_code == 401
        # Anonymous execution is refused: only approved accounts may ask.
        anon = client.post("/api/chat", json={"message": "hello"})
        assert anon.status_code == 401 and anon.json()["detail"]["code"] == "sign_in_required"

        as_visitor("a" * 32)
        ada_id = sign_up_and_approve(client, "ada@example.com")
        answer = client.post("/api/chat", json={"message": "hello"})
        assert answer.status_code == 200
        # The per-minute IP limit fires next — and must not burn a daily slot.
        assert client.post("/api/chat", json={"message": "again"}).status_code == 429
        assert client.get("/api/auth/me").json()["user"]["usage"]["used"] == 1
        conv_id = next(iter(server.state.conversations))
        assert server.state.conversations[conv_id].owner == f"user:{ada_id}"
        assert [c["id"] for c in client.get("/api/conversations").json()] == [conv_id]
        assert client.get(f"/api/conversations/{conv_id}/runs/0/export").status_code == 200

        # A different account (registering replaces the session cookie) sees none of it.
        sign_up_and_approve(client, "bob@example.com")
        assert client.get("/api/conversations").json() == []
        assert client.get(f"/api/conversations/{conv_id}").status_code == 404
        assert client.get(f"/api/conversations/{conv_id}/runs/0/export").status_code == 404


def test_size_limit_and_invalid_pdf_are_rejected(isolated, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 10)
    with TestClient(server.app) as client:
        assert client.post("/api/books", content=b"x" * 11).status_code == 413
        assert client.post("/api/books", content=b"bad").status_code == 400
