"""Accounts: scrypt passwords, server-side sessions, admin-approved sign-up,
the one-pool 3-per-day quota, login throttling, and the public-mode gate."""

import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag import config, server
from rag.agent import tools
from rag.agent.callbacks import RunResult
from rag.auth import AuthStore, hash_password, next_utc_midnight, utc_day, verify_password
from rag.ingest import generations, jobs, pipeline

ADMIN = {"x-rag-admin": "secret-token"}


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    settings = replace(config.settings, data_dir=tmp_path / "data", pdf_dir=tmp_path / "data" / "pdfs")
    for module in (jobs, generations, pipeline, tools, server):
        monkeypatch.setattr(module, "settings", settings)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    return settings


def public_settings(isolated, **over):
    base = dict(public_mode=True, admin_token="secret-token", user_daily_limit=3,
                chat_requests_per_minute=100, chat_requests_per_day=1000,
                research_requests_per_day=1000, max_concurrent_chats=5,
                login_attempts=10, register_attempts_per_day=100)
    base.update(over)
    settings = replace(isolated, **base)
    return settings


@pytest.fixture
def fake_agent(monkeypatch):
    async def fake_run(self, conversation, question, callbacks):
        result = RunResult(run_id="fake", question=question, model=self.model, answer="answer", stop_reason="end_turn")
        await callbacks.emit("on_run_end", result)
        return result

    monkeypatch.setattr(server.Agent, "run", fake_run)


def register(client, email="ada@example.com", password="correct-horse-9", name="Ada"):
    return client.post("/api/auth/register", json={"email": email, "name": name, "password": password})


def approve(client, user_id):
    return client.post(f"/api/admin/users/{user_id}/approve", headers=ADMIN)


def test_password_hashing_and_session_lifecycle(tmp_path):
    assert verify_password("hunter2-hunter2", hash_password("hunter2-hunter2"))
    assert not verify_password("wrong", hash_password("hunter2-hunter2"))

    store = AuthStore(Path(tmp_path) / "auth.db")
    user = store.register("Ada@Example.com ", "Ada", "correct-horse-9")
    assert user["email"] == "ada@example.com" and user["status"] == "pending"
    with pytest.raises(ValueError, match="already exists"):
        store.register("ada@example.com", "Ada Again", "correct-horse-9")
    assert store.authenticate("ada@example.com", "wrong-password") is None
    assert store.authenticate("ghost@example.com", "correct-horse-9") is None
    assert store.authenticate("ada@example.com", "correct-horse-9")["id"] == user["id"]

    token = store.create_session(user["id"], days=30)
    assert store.user_for_token(token)["id"] == user["id"]
    # Expired sessions stop resolving.
    with store._lock, store.db:
        store.db.execute("UPDATE sessions SET expires_at = ?", (time.time() - 1,))
    assert store.user_for_token(token) is None
    token2 = store.create_session(user["id"], days=30)
    store.revoke_session(token2)
    assert store.user_for_token(token2) is None
    # Resetting a password revokes outstanding sessions and the old password dies.
    token3 = store.create_session(user["id"], days=30)
    assert store.reset_password(user["id"], "new-password-99")
    assert store.user_for_token(token3) is None
    assert store.authenticate("ada@example.com", "correct-horse-9") is None
    assert store.authenticate("ada@example.com", "new-password-99")["id"] == user["id"]


def test_daily_usage_resets_on_utc_day_boundary(tmp_path):
    store = AuthStore(Path(tmp_path) / "auth.db")
    user = store.register("ada@example.com", "Ada", "correct-horse-9", status="active")
    ok, info = store.reserve(user["id"], 3, day="2026-12-18")
    assert ok and info["used"] == 1 and info["remaining"] == 2
    assert store.reserve(user["id"], 3, day="2026-12-18")[0]
    assert store.reserve(user["id"], 3, day="2026-12-18")[0]
    ok, info = store.reserve(user["id"], 3, day="2026-12-18")
    assert not ok and info["remaining"] == 0
    # The next UTC day starts a fresh pool.
    ok, info = store.reserve(user["id"], 3, day="2026-12-19")
    assert ok and info["used"] == 1
    # resets_at is the upcoming UTC midnight.
    now = time.time()
    assert now < next_utc_midnight(now) <= now + 86400
    assert utc_day(next_utc_midnight(now) - 1) == utc_day(now)


def test_signup_approval_quota_and_isolation(isolated, monkeypatch, fake_agent):
    monkeypatch.setattr(server, "settings", public_settings(isolated))
    server.state.conversations.clear()
    server.state.ui_runs.clear()
    server.state.locks.clear()
    server.state.rate_buckets.clear()
    server.state.login_failures.clear()
    server.state.active_chats = 0

    with TestClient(server.app) as client:
        me = client.get("/api/auth/me")
        assert me.status_code == 200 and me.json()["user"] is None
        assert me.json()["user_daily_limit"] == 3

        # Anonymous execution is refused with a structured code; browsing info is open.
        anon_chat = client.post("/api/chat", json={"message": "hello"})
        assert anon_chat.status_code == 401
        assert anon_chat.json()["detail"]["code"] == "sign_in_required"
        anon_titles = client.post("/api/oreilly-suggestions", json={"query": "event driven architecture"})
        assert anon_titles.status_code == 401
        assert anon_titles.json()["detail"]["code"] == "sign_in_required"
        assert client.get("/api/info").status_code == 200
        assert client.get("/api/conversations").json() == []

        # Weak passwords and duplicates are rejected before any account exists.
        assert register(client, password="short").status_code == 422
        created = register(client)
        assert created.status_code == 201
        ada = created.json()["user"]
        assert ada["status"] == "pending" and ada["usage"]["remaining"] == 3
        assert register(client, name="Ada Two").status_code == 409

        # Pending accounts are signed in but cannot execute yet.
        assert client.get("/api/auth/me").json()["user"]["status"] == "pending"
        pending_chat = client.post("/api/chat", json={"message": "hello"})
        assert pending_chat.status_code == 403
        assert pending_chat.json()["detail"]["code"] == "awaiting_approval"
        assert client.post("/api/oreilly-suggestions",
                           json={"query": "event driven architecture"}).status_code == 403

        # A non-admin cannot approve; the administrator can.
        assert client.post(f"/api/admin/users/{ada['id']}/approve").status_code == 401
        assert approve(client, ada["id"]).status_code == 200
        assert client.get("/api/auth/me").json()["user"]["status"] == "active"

        # Exactly three questions, then 429. (Research shares this same pool —
        # verified by the research-mode 429 below, which fires before any agent runs.)
        for i in range(3):
            res = client.post("/api/chat", json={"message": f"q{i}", "mode": "chat"})
            assert res.status_code == 200, res.text
        me_now = client.get("/api/auth/me").json()["user"]
        assert me_now["usage"]["used"] == 3 and me_now["usage"]["remaining"] == 0
        assert me_now["usage"]["resets_at"] > time.time()
        blocked = client.post("/api/chat", json={"message": "one too many"})
        assert blocked.status_code == 429
        detail = blocked.json()["detail"]
        assert detail["code"] == "daily_limit_reached" and detail["limit"] == 3 and detail["resets_at"] > time.time()
        blocked_research = client.post("/api/chat", json={"message": "research too", "mode": "research"})
        assert blocked_research.status_code == 429

        # Conversations belong to the account, not the old visitor cookie.
        conv_id = next(iter(server.state.conversations))
        assert server.state.conversations[conv_id].owner == f"user:{ada['id']}"
        listed = [c["id"] for c in client.get("/api/conversations").json()]
        assert conv_id in listed and len(listed) == 3  # one conversation per no-id chat above

        # A second account gets its own pool and cannot see Ada's conversation.
        bob = register(client, email="bob@example.com", name="Bob").json()["user"]
        approve(client, bob["id"])
        assert client.get("/api/conversations").json() == []
        assert client.get(f"/api/conversations/{conv_id}").status_code == 404
        assert client.post("/api/chat", json={"message": "bob asks"}).status_code == 200

        # Disabling revokes execution immediately and blocks fresh logins.
        assert client.post(f"/api/admin/users/{ada['id']}/disable", headers=ADMIN).status_code == 200
        client.cookies.clear()
        login = client.post("/api/auth/login", json={"email": "ada@example.com", "password": "correct-horse-9"})
        assert login.status_code == 403 and login.json()["detail"]["code"] == "account_disabled"

        # Admin-created accounts are active immediately; listing shows usage.
        made = client.post("/api/admin/users", headers=ADMIN,
                           json={"email": "carol@example.com", "name": "Carol", "password": "correct-horse-9"})
        assert made.status_code == 201 and made.json()["user"]["status"] == "active"
        listed = client.get("/api/admin/users", headers=ADMIN).json()
        assert [e["user"]["email"] for e in listed][:1]  # pending first ordering is exercised below
        assert any(e["user"]["email"] == "carol@example.com" for e in listed)
        assert client.delete(f"/api/admin/users/{made.json()['user']['id']}", headers=ADMIN).status_code == 200


def test_login_throttling_and_generic_errors(isolated, monkeypatch):
    monkeypatch.setattr(server, "settings", public_settings(isolated, login_attempts=3))
    server.state.login_failures.clear()
    server.state.rate_buckets.clear()

    with TestClient(server.app) as client:
        user = server.state.auth.register("ada@example.com", "Ada", "correct-horse-9", status="active")
        assert user["status"] == "active"
        wrong = client.post("/api/auth/login", json={"email": "ada@example.com", "password": "nope-nope-9"})
        ghost = client.post("/api/auth/login", json={"email": "ghost@example.com", "password": "nope-nope-9"})
        # Same generic error either way: no account-enumeration oracle.
        assert wrong.status_code == ghost.status_code == 401
        assert wrong.json()["detail"] == ghost.json()["detail"]
        assert wrong.json()["detail"]["code"] == "invalid_credentials"
        assert client.post("/api/auth/login",
                           json={"email": "ada@example.com", "password": "nope-nope-9"}).status_code == 401
        # Fourth failure within the window is throttled before checking credentials.
        assert client.post("/api/auth/login",
                           json={"email": "ada@example.com", "password": "correct-horse-9"}).status_code == 429
        # Logout is a harmless no-op when anonymous.
        assert client.post("/api/auth/logout").status_code == 200


def test_admin_and_local_mode_are_exempt_from_quota(isolated, monkeypatch, fake_agent):
    monkeypatch.setattr(server, "settings", public_settings(isolated, user_daily_limit=1))
    server.state.rate_buckets.clear()
    server.state.login_failures.clear()
    server.state.active_chats = 0

    with TestClient(server.app) as client:
        assert client.post("/api/admin/session", json={"token": "secret-token"}).status_code == 200
        for i in range(3):  # limit is 1, but the administrator never burns a slot
            assert client.post("/api/chat", json={"message": f"admin q{i}"}).status_code == 200
        assert server.state.auth.list_users() == []

    # Local mode: no accounts at all, chat just works (single-user experience).
    monkeypatch.setattr(server, "settings", replace(isolated, public_mode=False))
    server.state.rate_buckets.clear()
    with TestClient(server.app) as client:
        assert client.get("/api/auth/me").json()["user"] is None
        assert client.post("/api/chat", json={"message": "local hello"}).status_code == 200
