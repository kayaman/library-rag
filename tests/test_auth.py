"""Accounts: scrypt passwords, server-side sessions, open sign-up, the per-day
LLM token budget, login throttling, Google sign-in, and the public-mode gate."""

import time
from dataclasses import replace
from types import SimpleNamespace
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
    base = dict(public_mode=True, admin_token="secret-token", user_daily_tokens=200_000,
                chat_requests_per_minute=100, chat_requests_per_day=1000,
                research_requests_per_day=1000, max_concurrent_chats=5,
                login_attempts=10, register_attempts_per_day=100)
    base.update(over)
    settings = replace(isolated, **base)
    return settings


@pytest.fixture
def fake_agent(monkeypatch):
    async def fake_run(self, conversation, question, callbacks):
        # One LLM call of 1,000 tokens (900 in + 100 out), as the real loop reports it.
        usage = SimpleNamespace(input_tokens=900, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        message = SimpleNamespace(usage=usage, stop_reason="end_turn", model=self.model, id="msg_fake", content=[])
        await callbacks.emit("on_llm_end", 1, message, 5)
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
    assert user["email"] == "ada@example.com" and user["status"] == "active"  # no approval step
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


def test_daily_token_budget_resets_on_utc_day_boundary(tmp_path):
    store = AuthStore(Path(tmp_path) / "auth.db")
    user = store.register("ada@example.com", "Ada", "correct-horse-9")
    ok, info = store.start_question(user["id"], 1000, day="2026-12-18")
    assert ok and info["used"] == 0 and info["remaining"] == 1000 and info["questions"] == 1
    store.add_tokens(user["id"], 600, day="2026-12-18")
    store.add_tokens(user["id"], 500, day="2026-12-18")  # a running question may overshoot
    ok, info = store.start_question(user["id"], 1000, day="2026-12-18")
    assert not ok and info["used"] == 1100 and info["remaining"] == 0 and info["questions"] == 1
    # The next UTC day starts a fresh budget.
    ok, info = store.start_question(user["id"], 1000, day="2026-12-19")
    assert ok and info["used"] == 0 and info["questions"] == 1
    # 0 means unlimited.
    ok, info = store.start_question(user["id"], 0, day="2026-12-18")
    assert ok and info["remaining"] is None and info["used"] == 1100
    assert store.add_tokens(user["id"], 0) is None and store.add_tokens(user["id"], -5) is None  # ignored
    # resets_at is the upcoming UTC midnight.
    now = time.time()
    assert now < next_utc_midnight(now) <= now + 86400
    assert utc_day(next_utc_midnight(now) - 1) == utc_day(now)


def test_open_signup_token_budget_and_isolation(isolated, monkeypatch, fake_agent):
    monkeypatch.setattr(server, "settings", public_settings(isolated, user_daily_tokens=2500))
    server.state.conversations.clear()
    server.state.ui_runs.clear()
    server.state.locks.clear()
    server.state.rate_buckets.clear()
    server.state.login_failures.clear()
    server.state.active_chats = 0

    with TestClient(server.app) as client:
        me = client.get("/api/auth/me")
        assert me.status_code == 200 and me.json()["user"] is None
        assert me.json()["user_daily_tokens"] == 2500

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
        # Signed up means ready: no approval step.
        assert ada["status"] == "active"
        assert ada["usage"]["used"] == 0 and ada["usage"]["remaining"] == 2500 and ada["usage"]["limit"] == 2500
        assert register(client, name="Ada Two").status_code == 409

        # Every LLM call's tokens count against the day's budget (1,000 per fake
        # question). A question that starts under budget runs to the end, even past
        # it; the next one is refused. Research shares the same budget.
        for i in range(3):
            res = client.post("/api/chat", json={"message": f"q{i}", "mode": "chat"})
            assert res.status_code == 200, res.text
        me_now = client.get("/api/auth/me").json()["user"]
        assert me_now["usage"]["used"] == 3000 and me_now["usage"]["remaining"] == 0
        assert me_now["usage"]["questions"] == 3 and me_now["usage"]["resets_at"] > time.time()
        blocked = client.post("/api/chat", json={"message": "one too many"})
        assert blocked.status_code == 429
        detail = blocked.json()["detail"]
        assert detail["code"] == "daily_limit_reached" and detail["limit"] == 2500 and detail["used"] == 3000
        assert detail["resets_at"] > time.time()
        blocked_research = client.post("/api/chat", json={"message": "research too", "mode": "research"})
        assert blocked_research.status_code == 429

        # Conversations belong to the account, not the old visitor cookie.
        conv_id = next(iter(server.state.conversations))
        assert server.state.conversations[conv_id].owner == f"user:{ada['id']}"
        listed = [c["id"] for c in client.get("/api/conversations").json()]
        assert conv_id in listed and len(listed) == 3  # one conversation per no-id chat above

        # A second account gets its own budget and cannot see Ada's conversation.
        bob = register(client, email="bob@example.com", name="Bob").json()["user"]
        assert bob["status"] == "active"
        assert client.get("/api/conversations").json() == []
        assert client.get(f"/api/conversations/{conv_id}").status_code == 404
        assert client.post("/api/chat", json={"message": "bob asks"}).status_code == 200

        # Disabling revokes execution immediately and blocks fresh logins.
        assert client.post(f"/api/admin/users/{ada['id']}/disable", headers=ADMIN).status_code == 200
        client.cookies.clear()
        login = client.post("/api/auth/login", json={"email": "ada@example.com", "password": "correct-horse-9"})
        assert login.status_code == 403 and login.json()["detail"]["code"] == "account_disabled"

        # Admin-created accounts are active too; listing shows each account's usage.
        made = client.post("/api/admin/users", headers=ADMIN,
                           json={"email": "carol@example.com", "name": "Carol", "password": "correct-horse-9"})
        assert made.status_code == 201 and made.json()["user"]["status"] == "active"
        listed = client.get("/api/admin/users", headers=ADMIN).json()
        by_email = {e["user"]["email"]: e for e in listed}
        assert by_email["ada@example.com"]["usage"]["used"] == 3000
        assert by_email["bob@example.com"]["usage"]["used"] == 1000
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
    monkeypatch.setattr(server, "settings", public_settings(isolated, user_daily_tokens=1))
    server.state.rate_buckets.clear()
    server.state.login_failures.clear()
    server.state.active_chats = 0

    with TestClient(server.app) as client:
        assert client.post("/api/admin/session", json={"token": "secret-token"}).status_code == 200
        for i in range(3):  # budget is 1 token, but the administrator is never counted
            assert client.post("/api/chat", json={"message": f"admin q{i}"}).status_code == 200
        assert server.state.auth.list_users() == []

    # Local mode: no accounts at all, chat just works (single-user experience).
    monkeypatch.setattr(server, "settings", replace(isolated, public_mode=False))
    server.state.rate_buckets.clear()
    with TestClient(server.app) as client:
        assert client.get("/api/auth/me").json()["user"] is None
        assert client.post("/api/chat", json={"message": "local hello"}).status_code == 200


# --- Google sign-in -------------------------------------------------------------

import base64
import hashlib
import json
import sqlite3
from urllib.parse import parse_qs, urlparse

GOOGLE = {"google_client_id": "cid.apps.googleusercontent.com", "google_client_secret": "shh"}


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def fake_id_token(claims: dict) -> str:
    return f"{_b64url(json.dumps({'alg': 'RS256'}).encode())}.{_b64url(json.dumps(claims).encode())}.sig"


def google_login(client, monkeypatch, *, sub="g-1", email="ada@example.com", name="Ada Lovelace",
                 verified=True, tamper=None, callback=None):
    """Run start → (fake) Google → callback. Returns (start response, auth query, exchange args, callback response)."""
    start = client.get("/api/auth/google/start", follow_redirects=False)
    assert start.status_code == 303, start.text
    q = parse_qs(urlparse(start.headers["location"]).query)
    claims = {"iss": "https://accounts.google.com", "aud": GOOGLE["google_client_id"], "sub": sub,
              "email": email, "email_verified": verified, "name": name, "nonce": q["nonce"][0],
              "iat": int(time.time()), "exp": int(time.time()) + 300}
    claims.update(tamper or {})
    seen = {}

    def fake_exchange(code, verifier, redirect_uri):
        seen.update(code=code, verifier=verifier, redirect_uri=redirect_uri)
        return {"id_token": fake_id_token(claims)}

    monkeypatch.setattr(server, "_google_token_exchange", fake_exchange)
    params = callback if callback is not None else {"code": "the-code", "state": q["state"][0]}
    res = client.get("/api/auth/google/callback", params=params, follow_redirects=False)
    return start, q, seen, res


def reset_server_state():
    server.state.rate_buckets.clear()
    server.state.login_failures.clear()
    server.state.active_chats = 0


def test_google_identity_creates_links_and_respects_signup(tmp_path):
    store = AuthStore(Path(tmp_path) / "auth.db")
    user, outcome = store.google_sign_in("g-1", "New@Example.com", "New Person", allow_create=True)
    assert outcome == "created" and user["status"] == "active"
    assert user["email"] == "new@example.com" and user["google"] and not user["password"]
    assert store.authenticate("new@example.com", "") is None  # no usable password

    again, outcome = store.google_sign_in("g-1", "renamed@example.com", "Renamed", allow_create=True)
    assert outcome == "existing" and again["id"] == user["id"] and again["email"] == "new@example.com"

    # A verified Google email takes over a password account with that email: the
    # never-verified password stops working and its sessions are revoked.
    ada = store.register("ada@example.com", "Ada", "correct-horse-9")
    token = store.create_session(ada["id"])
    linked, outcome = store.google_sign_in("g-2", "ADA@example.com", "Ada G", allow_create=False)
    assert outcome == "linked" and linked["id"] == ada["id"] and linked["google"] and not linked["password"]
    assert store.authenticate("ada@example.com", "correct-horse-9") is None
    assert store.user_for_token(token) is None
    # An administrator's password reset brings password sign-in back.
    store.reset_password(ada["id"], "another-horse-9")
    assert store.authenticate("ada@example.com", "another-horse-9")["id"] == ada["id"]
    assert store.get_user(ada["id"])["password"]

    # The email already belongs to a different Google identity: refuse, never re-link.
    clash, outcome = store.google_sign_in("g-9", "ada@example.com", "Impostor", allow_create=True)
    assert clash is None and outcome == "conflict"
    # Sign-up closed: an unknown identity is not created.
    ghost, outcome = store.google_sign_in("g-3", "ghost@example.com", "Ghost", allow_create=False)
    assert ghost is None and outcome == "signup_closed"


def test_auth_db_from_before_google_sign_in_is_migrated(tmp_path):
    path = Path(tmp_path) / "auth.db"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
            password_hash TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', created_at REAL NOT NULL, approved_at REAL);
        CREATE TABLE daily_usage (user_id TEXT NOT NULL, day TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, day));
    """)
    db.execute("INSERT INTO users VALUES ('u1', 'old@example.com', 'Old', ?, 'active', 1, 1)", (hash_password("correct-horse-9"),))
    db.execute("INSERT INTO users VALUES ('u2', 'waiting@example.com', 'Waiting', ?, 'pending', 2, NULL)", (hash_password("correct-horse-9"),))
    db.execute("INSERT INTO daily_usage VALUES ('u1', '2026-12-18', 2)")
    db.commit()
    db.close()
    store = AuthStore(path)
    old = store.get_user("u1")
    assert old["status"] == "active" and old["password"] and not old["google"]
    assert store.authenticate("old@example.com", "correct-horse-9")["id"] == "u1"
    # Approval no longer exists: accounts left waiting are let in.
    waiting = store.get_user("u2")
    assert waiting["status"] == "active" and waiting["approved_at"]
    # Old per-day rows keep their question count and start at zero tokens.
    ok, info = store.start_question("u1", 1000, day="2026-12-18")
    assert ok and info["used"] == 0 and info["questions"] == 3
    store.add_tokens("u1", 250, day="2026-12-18")
    assert store.start_question("u1", 1000, day="2026-12-18")[1]["used"] == 250
    linked, outcome = store.google_sign_in("g-1", "old@example.com", "Old", allow_create=False)
    assert outcome == "linked" and linked["id"] == "u1"


def test_google_sign_in_flow(isolated, monkeypatch, fake_agent):
    monkeypatch.setattr(server, "settings", public_settings(isolated, **GOOGLE))
    reset_server_state()
    with TestClient(server.app) as client:
        assert client.get("/api/info").json()["google_signin"] is True
        assert client.get("/api/auth/me").json()["google_signin"] is True

        start, q, seen, res = google_login(client, monkeypatch)
        auth_url = urlparse(start.headers["location"])
        assert (auth_url.scheme, auth_url.netloc) == ("https", "accounts.google.com")
        assert q["client_id"] == [GOOGLE["google_client_id"]] and q["response_type"] == ["code"]
        assert set(q["scope"][0].split()) == {"openid", "email", "profile"}
        assert q["redirect_uri"] == ["http://testserver/api/auth/google/callback"]
        assert q["code_challenge_method"] == ["S256"]
        # PKCE: the verifier sent to Google's token endpoint hashes to the challenge.
        assert _b64url(hashlib.sha256(seen["verifier"].encode()).digest()) == q["code_challenge"][0]
        assert seen["code"] == "the-code" and seen["redirect_uri"] == q["redirect_uri"][0]

        assert res.status_code == 303 and res.headers["location"] == "/?auth=google"
        me = client.get("/api/auth/me").json()["user"]
        assert me["email"] == "ada@example.com" and me["name"] == "Ada Lovelace"
        assert me["status"] == "active" and me["google"]
        # Signed in with Google means ready to ask, within the daily token budget.
        assert client.post("/api/chat", json={"message": "hello"}).status_code == 200
        assert client.get("/api/auth/me").json()["user"]["usage"]["used"] == 1000

        # The one-time state cookie is gone: replaying the callback fails.
        replay = client.get("/api/auth/google/callback", params={"code": "the-code", "state": q["state"][0]},
                            follow_redirects=False)
        assert replay.headers["location"] == "/?auth_error=google_state"

        # Signing in again later reaches the same account.
        client.post("/api/auth/logout")
        assert client.get("/api/auth/me").json()["user"] is None
        *_, res = google_login(client, monkeypatch, name="Someone Else")
        assert res.headers["location"] == "/?auth=google"
        assert client.get("/api/auth/me").json()["user"]["id"] == me["id"]
        assert len(server.state.auth.list_users()) == 1


@pytest.mark.parametrize("case, kwargs, expected", [
    ("cancelled", {"callback": {"error": "access_denied"}}, "google_cancelled"),
    ("state mismatch", {"callback": {"code": "c", "state": "forged"}}, "google_state"),
    ("unverified email", {"verified": False}, "google_unverified"),
    ("wrong nonce", {"tamper": {"nonce": "other"}}, "google_failed"),
    ("wrong audience", {"tamper": {"aud": "someone-else"}}, "google_failed"),
    ("wrong issuer", {"tamper": {"iss": "https://evil.example"}}, "google_failed"),
    ("expired token", {"tamper": {"exp": int(time.time()) - 3600}}, "google_failed"),
])
def test_google_callback_rejects_bad_responses(isolated, monkeypatch, case, kwargs, expected):
    monkeypatch.setattr(server, "settings", public_settings(isolated, **GOOGLE))
    reset_server_state()
    with TestClient(server.app) as client:
        *_, res = google_login(client, monkeypatch, **kwargs)
        assert res.status_code == 303 and res.headers["location"] == f"/?auth_error={expected}", case
        assert client.get("/api/auth/me").json()["user"] is None
        assert server.state.auth.list_users() == []


def test_google_sign_in_honours_signup_switch_and_disabled_accounts(isolated, monkeypatch):
    monkeypatch.setattr(server, "settings", public_settings(isolated, allow_signup=False, **GOOGLE))
    reset_server_state()
    with TestClient(server.app) as client:
        *_, res = google_login(client, monkeypatch)
        assert res.headers["location"] == "/?auth_error=signup_closed"
        assert server.state.auth.list_users() == []

        # Existing accounts still get in with Google while sign-up is closed.
        made = client.post("/api/admin/users", headers=ADMIN,
                           json={"email": "ada@example.com", "name": "Ada", "password": "correct-horse-9"})
        assert made.status_code in (200, 201)
        *_, res = google_login(client, monkeypatch)
        assert res.headers["location"] == "/?auth=google"
        user = client.get("/api/auth/me").json()["user"]
        assert user["status"] == "active" and user["google"]

        client.post("/api/auth/logout")
        assert client.post(f"/api/admin/users/{user['id']}/disable", headers=ADMIN).status_code == 200
        *_, res = google_login(client, monkeypatch)
        assert res.headers["location"] == "/?auth_error=account_disabled"
        assert client.get("/api/auth/me").json()["user"] is None


def test_google_sign_in_is_off_without_credentials(isolated, monkeypatch):
    monkeypatch.setattr(server, "settings", public_settings(isolated))
    reset_server_state()
    with TestClient(server.app) as client:
        assert client.get("/api/info").json()["google_signin"] is False
        assert client.get("/api/auth/google/start", follow_redirects=False).status_code == 404
        assert client.get("/api/auth/google/callback", params={"code": "c", "state": "s"},
                          follow_redirects=False).status_code == 404
