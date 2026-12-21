"""FastAPI app: chat API (Server-Sent Events), saved conversations, trace browser, static UI, PDFs."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import external_mcp
from rag.agent.callbacks import StreamingCallback
from rag.auth import AuthStore
from rag.agent.loop import Agent, Conversation
from rag.agent.runner import default_callbacks
from rag.agent.tools import Toolkit
from rag.config import settings
from rag.export import answer_markdown, markdown_to_pdf
from rag.ingest import generations
from rag.ingest.jobs import MAX_UPLOAD_BYTES, JobManager, UploadError, fmt_mb
from rag.logs import setup_logging
from rag.research.session import ResearchSession
from rag.search.layered import Overlay
from rag.store import Store
from rag.text import slugify

WEB_DIR = Path(__file__).parent / "web"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
RUN_ID = re.compile(r"^[0-9A-Za-z_-]{1,80}$")
log = logging.getLogger("rag.server")


class OverlayCache:
    """Accounts' private-book indexes in memory, least recently used evicted first.

    Each entry is (generation, Overlay, (shared toolkit, composed toolkit)): a
    new upload changes the generation, a reloaded shared library changes the
    toolkit, and either one makes the next request compose a fresh toolkit."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: OrderedDict[str, tuple] = OrderedDict()

    def toolkit(self, base: Toolkit, user_id: str) -> Toolkit:
        active = generations.user_active(user_id)
        if active is None:
            self.drop(user_id)
            return base
        overlay = None
        with self._lock:
            hit = self._items.get(user_id)
            if hit is not None and hit[0] == active[0]["generation"]:
                self._items.move_to_end(user_id)
                overlay, (composed_on, composed) = hit[1], hit[2]
                if composed_on is base:
                    return composed
        if overlay is None:
            overlay = Overlay.load(user_id)  # outside the lock: it reads files and builds BM25
            if overlay is None:
                return base
        tk = base.with_overlay(overlay)
        with self._lock:
            self._items[user_id] = (overlay.generation, overlay, (base, tk))
            self._items.move_to_end(user_id)
            while len(self._items) > max(1, settings.user_overlay_cache):
                self._items.popitem(last=False)
        return tk

    def drop(self, user_id: str) -> None:
        with self._lock:
            self._items.pop(user_id, None)


class State:
    toolkit: Toolkit
    store: Store
    jobs: JobManager
    overlays: OverlayCache = OverlayCache()
    auth: AuthStore | None = None
    conversations: dict[str, Conversation] = {}
    ui_runs: dict[str, list[dict]] = {}  # conversation id -> [{question, effort, asked_at, events}]
    locks: dict[str, asyncio.Lock] = {}
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)
    login_failures: dict[str, deque[float]] = defaultdict(deque)
    active_chats: int = 0


state = State()
VISITOR_COOKIE = "rag_visitor"
ADMIN_COOKIE = "rag_admin"
SESSION_COOKIE = "rag_session"
VISITOR_ID = re.compile(r"^[a-f0-9]{32}$")


def _secure(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"


def _admin_cookie_value(request: Request) -> str:
    expires = int(time.time()) + 30 * 24 * 60 * 60
    signature = hmac.new(settings.admin_token.encode(), str(expires).encode(), hashlib.sha256).hexdigest()
    return f"{expires}.{signature}"


def _valid_admin_cookie(value: str) -> bool:
    if not settings.admin_token or "." not in value:
        return False
    expires_text, signature = value.split(".", 1)
    try:
        expires = int(expires_text)
    except ValueError:
        return False
    expected = hmac.new(settings.admin_token.encode(), expires_text.encode(), hashlib.sha256).hexdigest()
    return expires >= int(time.time()) and hmac.compare_digest(signature, expected)


def _is_admin(request: Request) -> bool:
    if not settings.public_mode:
        return True
    if not settings.admin_token:
        return False
    supplied = request.headers.get("x-rag-admin", "")
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        supplied = authorization[7:]
    if supplied and hmac.compare_digest(supplied, settings.admin_token):
        return True
    return _valid_admin_cookie(request.cookies.get(ADMIN_COOKIE, ""))


def _require_admin(request: Request) -> None:
    if not _is_admin(request):
        raise HTTPException(401, "administrator access required")


def _visitor_id(request: Request) -> str:
    if not settings.public_mode:
        return "local"
    value = request.cookies.get(VISITOR_COOKIE, "")
    return value if VISITOR_ID.match(value) else ""


def _current_user(request: Request) -> dict | None:
    """The signed-in account for this request (cached per request), if any."""
    if getattr(state, "auth", None) is None:
        return None
    cached = getattr(request.state, "rag_user", None)
    if cached is not None:
        return cached or None
    user = state.auth.user_for_token(request.cookies.get(SESSION_COOKIE, ""))
    try:
        request.state.rag_user = user or False
    except Exception:
        pass
    return user


def _user_owner(user: dict) -> str:
    return f"user:{user['id']}"


def _owner(request: Request, user: dict | None = None) -> str:
    if _is_admin(request):
        return "admin"
    user = user or _current_user(request)
    if user:
        return _user_owner(user)
    return _visitor_id(request)


def _owns(request: Request, conv: Conversation | None, user: dict | None = None) -> bool:
    if conv is None or _is_admin(request) or not settings.public_mode:
        return conv is not None
    # Public mode: conversations belong to the signed-in account. Pre-login
    # visitor-cookie conversations are therefore visible only to administrators.
    user = user if user is not None else _current_user(request)
    return bool(user) and conv.owner == _user_owner(user)


def _detail_error(status: int, code: str, message: str, **extra) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message, **extra})


def _require_active_user(request: Request) -> dict | None:
    """Gate execution to signed-in accounts in public mode.

    Returns the user, or None when the caller is exempt (local mode or the
    administrator). Anonymous → 401 sign_in_required, disabled → 403
    account_disabled. (The daily token budget is checked when a question starts.)
    """
    if not settings.public_mode or _is_admin(request):
        return None
    user = _current_user(request)
    if user is None:
        raise _detail_error(401, "sign_in_required", "Sign in to ask questions.")
    if user["status"] == "disabled":
        raise _detail_error(403, "account_disabled", "This account is disabled.")
    return user


def _reader(request: Request) -> dict | None:
    """The signed-in, enabled account whose private books this request may read."""
    user = _current_user(request)
    return user if user is not None and user.get("status") != "disabled" else None


def _toolkit_for(user: dict | None) -> Toolkit:
    """The shared toolkit, plus this account's private books when it has any.
    (Blocking: may load an index from disk; call it in a thread.)"""
    if user is None:
        return state.toolkit
    try:
        return state.overlays.toolkit(state.toolkit, user["id"])
    except Exception:  # a damaged private index must not take the shared library down with it
        log.exception("could not load the private books of %s; serving the shared library", user["id"])
        return state.toolkit


def _book_owner(request: Request) -> str:
    """Whose library an upload goes to: "" (the shared library) for the administrator
    and in local mode, else the signed-in account's own, private books."""
    if _is_admin(request):
        return ""
    user = _current_user(request)
    if user is None:
        raise _detail_error(401, "sign_in_required", "Sign in to add your own books.")
    if user["status"] == "disabled":
        raise _detail_error(403, "account_disabled", "This account is disabled.")
    return user["id"]


def _upload_error(e: UploadError) -> HTTPException:
    err = HTTPException(e.status, str(e))
    if e.status == 429 and e.extra.get("resets_at"):
        err.headers = {"Retry-After": str(max(60, int(e.extra["resets_at"] - time.time())))}
    return err


def _my_books(user_id: str) -> dict:
    usage = state.jobs.usage(user_id)
    return {"used": usage["used"], "limit": settings.user_library_max_mb * 2**20,
            "per_book_limit": settings.user_book_max_mb * 2**20, "books": usage["books"],
            "uploads_today": usage["uploads_today"], "uploads_per_day": settings.user_uploads_per_day,
            "uploads_reset_at": usage["uploads_reset_at"]}


def _check_same_origin(request: Request) -> None:
    """Reject cross-site state-changing auth calls when the browser says where it is from."""
    if request.headers.get("sec-fetch-site", "").lower() == "cross-site":
        raise HTTPException(403, "cross-site request")
    origin = request.headers.get("origin", "")
    if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
        # Behind the proxy the public origin may differ in scheme/host spelling; only
        # block when it clearly names another host.
        from urllib.parse import urlparse
        if urlparse(origin).netloc and urlparse(origin).netloc != request.url.netloc:
            raise HTTPException(403, "cross-origin request")


def _login_throttled(request: Request) -> bool:
    limit = settings.login_attempts
    if limit <= 0 or not settings.public_mode:
        return False
    hits = state.login_failures[_client_ip(request)]
    now = time.time()
    while hits and now - hits[0] >= 900:
        hits.popleft()
    return len(hits) >= limit


def _record_login_failure(request: Request) -> None:
    state.login_failures[_client_ip(request)].append(time.time())


def _clear_login_failures(request: Request) -> None:
    state.login_failures.pop(_client_ip(request), None)


def _set_session_cookie(response: Response, request: Request, raw_token: str) -> None:
    response.set_cookie(SESSION_COOKIE, raw_token, max_age=settings.session_days * 86400,
                        path="/", secure=_secure(request), httponly=True, samesite="lax")


def _user_view(user: dict | None) -> dict | None:
    if user is None:
        return None
    out = dict(user)
    if state.auth is not None:
        out["usage"] = state.auth.usage_info(user["id"], settings.user_daily_tokens)
    return out


def _client_ip(request: Request) -> str:
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",", 1)[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_allow(request: Request, bucket: str, limit: int, window_seconds: int) -> bool:
    if not settings.public_mode or _is_admin(request) or limit <= 0:
        return True
    key = f"{bucket}:{_client_ip(request)}"
    now = time.time()
    hits = state.rate_buckets[key]
    while hits and now - hits[0] >= window_seconds:
        hits.popleft()
    if len(hits) >= limit:
        return False
    hits.append(now)
    return True


def _too_many(message: str) -> HTTPException:
    return HTTPException(429, message, headers={"Retry-After": "60"})


async def security_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy",
                                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                "style-src-attr 'unsafe-inline'; img-src 'self' data:; font-src 'self'; "
                                "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if _secure(request):
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    if settings.public_mode and not _visitor_id(request) and request.url.path.startswith(("/api/", "/")):
        response.set_cookie(VISITOR_COOKIE, uuid.uuid4().hex, max_age=365 * 24 * 60 * 60,
                            path="/", secure=_secure(request), httponly=True, samesite="lax")
    return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    if settings.public_mode and not settings.admin_token:
        log.warning("public mode is enabled without RAG_ADMIN_TOKEN; administrator routes will remain unavailable")
    state.toolkit = await asyncio.to_thread(Toolkit.load, log.info)
    state.auth = AuthStore(settings.data_dir / "auth.db")
    state.store = Store(settings.data_dir / "rag.db")
    state.jobs = JobManager(on_ready=_reload_toolkit, on_user_ready=_user_books_changed)
    convs, runs = state.store.load()
    for c in convs:
        state.conversations[c["id"]] = Conversation(id=c["id"], messages=c["messages"], title=c["title"], created=c["created"], owner=c.get("owner", ""))
    state.ui_runs.update(runs)
    log.info("loaded %d saved conversations from %s", len(convs), state.store.path)
    try:
        yield
    finally:
        await asyncio.to_thread(state.jobs.close)


app = FastAPI(title="Library RAG", lifespan=lifespan)
app.middleware("http")(security_middleware)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
@app.get("/library")
@app.get("/settings")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/traces")
async def traces_page(request: Request):
    _require_admin(request)
    return FileResponse(WEB_DIR / "traces.html")


class AdminSessionRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)


@app.post("/api/admin/session")
async def admin_session(req: AdminSessionRequest, request: Request):
    if not settings.public_mode:
        return {"ok": True, "admin": True}
    if not settings.admin_token or not hmac.compare_digest(req.token, settings.admin_token):
        raise HTTPException(401, "invalid administrator token")
    response = JSONResponse({"ok": True, "admin": True})
    response.set_cookie(ADMIN_COOKIE, _admin_cookie_value(request), max_age=30 * 24 * 60 * 60,
                        path="/", secure=_secure(request), httponly=True, samesite="lax")
    return response


# --- accounts -----------------------------------------------------------------

class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


def _me_payload(request: Request) -> dict:
    return {"user": _user_view(_current_user(request)), "admin": _is_admin(request),
            "public_mode": settings.public_mode, "allow_signup": settings.allow_signup,
            "user_daily_tokens": settings.user_daily_tokens, "google_signin": settings.google_signin}


@app.get("/api/auth/me")
async def auth_me(request: Request):
    return _me_payload(request)


@app.post("/api/auth/register", status_code=201)
async def auth_register(req: RegisterRequest, request: Request):
    _check_same_origin(request)
    if settings.public_mode and not settings.allow_signup and not _is_admin(request):
        raise HTTPException(403, "sign-up is currently closed")
    if not _rate_allow(request, "register-day", settings.register_attempts_per_day, 86400):
        raise _too_many("too many sign-up attempts from this address today")
    try:
        user = await asyncio.to_thread(state.auth.register, req.email, req.name, req.password)
    except ValueError as e:
        msg = str(e)
        raise HTTPException(409 if "already exists" in msg else 422, msg) from None
    raw = await asyncio.to_thread(state.auth.create_session, user["id"], settings.session_days)
    response = JSONResponse({"user": _user_view(user)}, status_code=201)
    _set_session_cookie(response, request, raw)
    return response


@app.post("/api/auth/login")
async def auth_login(req: LoginRequest, request: Request):
    _check_same_origin(request)
    if _login_throttled(request):
        raise _too_many("too many failed sign-in attempts; wait 15 minutes and try again")
    user = await asyncio.to_thread(state.auth.authenticate, req.email, req.password)
    if user is None:
        _record_login_failure(request)
        raise _detail_error(401, "invalid_credentials", "Invalid email or password.")
    if user["status"] == "disabled":
        raise _detail_error(403, "account_disabled", "This account is disabled.")
    _clear_login_failures(request)
    raw = await asyncio.to_thread(state.auth.create_session, user["id"], settings.session_days)
    response = JSONResponse({"user": _user_view(user)})
    _set_session_cookie(response, request, raw)
    return response


@app.post("/api/auth/logout")
async def auth_logout(request: Request):
    _check_same_origin(request)
    await asyncio.to_thread(state.auth.revoke_session, request.cookies.get(SESSION_COOKIE, ""))
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/", secure=_secure(request), httponly=True, samesite="lax")
    return response


# --- Sign in with Google (OAuth 2.0 authorization code flow with PKCE) ------------

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")
OAUTH_COOKIE = "rag_oauth"
OAUTH_COOKIE_PATH = "/api/auth/google"


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _google_redirect_uri(request: Request) -> str:
    """Must match an "Authorized redirect URI" of the OAuth client exactly."""
    scheme = "https" if _secure(request) else request.url.scheme
    return f"{scheme}://{request.url.netloc}/api/auth/google/callback"


def _google_token_exchange(code: str, verifier: str, redirect_uri: str) -> dict:
    """Trade the authorization code for tokens at Google's token endpoint (blocking)."""
    body = urlencode({"code": code, "client_id": settings.google_client_id,
                      "client_secret": settings.google_client_secret, "redirect_uri": redirect_uri,
                      "grant_type": "authorization_code", "code_verifier": verifier}).encode()
    req = urllib.request.Request(GOOGLE_TOKEN_URL, data=body, method="POST",
                                 headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def _google_claims(id_token: str, nonce: str) -> dict:
    """The ID token's claims, checked.

    The token came straight from Google's token endpoint over TLS, so (OpenID
    Connect Core 3.1.3.7) the TLS server check stands in for a signature check;
    issuer, audience, expiry and the nonce bound to this browser are verified.
    """
    try:
        payload = id_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError) as e:
        raise ValueError("malformed ID token") from e
    if not isinstance(claims, dict):
        raise ValueError("malformed ID token")
    if claims.get("iss") not in GOOGLE_ISSUERS:
        raise ValueError("ID token from an unexpected issuer")
    if claims.get("aud") != settings.google_client_id:
        raise ValueError("ID token issued to another client")
    exp = claims.get("exp")
    if not isinstance(exp, (int, float)) or exp < time.time() - 60:
        raise ValueError("ID token expired")
    if not isinstance(claims.get("nonce"), str) or not hmac.compare_digest(claims["nonce"], nonce):
        raise ValueError("ID token nonce mismatch")
    if not claims.get("sub"):
        raise ValueError("ID token without a subject")
    return claims


def _auth_redirect(request: Request, query: str) -> RedirectResponse:
    """Back to the app after the Google round trip; the one-time OAuth cookie is spent."""
    response = RedirectResponse(f"/?{query}", status_code=303)
    response.delete_cookie(OAUTH_COOKIE, path=OAUTH_COOKIE_PATH, secure=_secure(request), httponly=True, samesite="lax")
    return response


@app.get("/api/auth/google/start")
async def google_start(request: Request):
    if not settings.google_signin:
        raise HTTPException(404, "Google sign-in is not configured")
    oauth_state, verifier, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(48), secrets.token_urlsafe(24)
    params = {"client_id": settings.google_client_id, "redirect_uri": _google_redirect_uri(request),
              "response_type": "code", "scope": "openid email profile", "state": oauth_state, "nonce": nonce,
              "code_challenge": _b64url(hashlib.sha256(verifier.encode()).digest()),
              "code_challenge_method": "S256", "prompt": "select_account"}
    response = RedirectResponse(f"{GOOGLE_AUTH_URL}?{urlencode(params)}", status_code=303)
    # Ties the round trip to this browser (login-CSRF protection) and keeps the
    # PKCE verifier off the URL. token_urlsafe never produces ".".
    response.set_cookie(OAUTH_COOKIE, f"{oauth_state}.{verifier}.{nonce}", max_age=600, path=OAUTH_COOKIE_PATH,
                        secure=_secure(request), httponly=True, samesite="lax")
    return response


@app.get("/api/auth/google/callback")
async def google_callback(request: Request, code: str = "", oauth_state: str = Query("", alias="state"),
                          error: str = ""):
    """Google sends the browser back here. Every outcome redirects into the app:
    `/?auth=google` on success, `/?auth_error=<code>` otherwise."""
    if not settings.google_signin:
        raise HTTPException(404, "Google sign-in is not configured")
    if error:
        return _auth_redirect(request, "auth_error=google_cancelled")
    parts = request.cookies.get(OAUTH_COOKIE, "").split(".")
    if len(parts) != 3 or not code or not oauth_state or not hmac.compare_digest(parts[0], oauth_state):
        return _auth_redirect(request, "auth_error=google_state")
    _, verifier, nonce = parts
    try:
        tokens = await asyncio.to_thread(_google_token_exchange, code, verifier, _google_redirect_uri(request))
        claims = _google_claims(str(tokens.get("id_token", "")), nonce)
    except Exception as e:  # network, Google's error responses, or a token that fails the checks
        log.warning("Google sign-in failed: %s", e)
        return _auth_redirect(request, "auth_error=google_failed")
    if claims.get("email_verified") not in (True, "true") or not claims.get("email"):
        return _auth_redirect(request, "auth_error=google_unverified")
    sub, email, name = str(claims["sub"]), str(claims["email"]), str(claims.get("name") or "")
    allow_create = settings.allow_signup
    if allow_create and not await asyncio.to_thread(state.auth.has_google_identity, sub, email):
        if not _rate_allow(request, "register-day", settings.register_attempts_per_day, 86400):
            return _auth_redirect(request, "auth_error=too_many")
    try:
        user, outcome = await asyncio.to_thread(state.auth.google_sign_in, sub, email, name, allow_create=allow_create)
    except ValueError as e:
        log.warning("Google sign-in refused: %s", e)
        return _auth_redirect(request, "auth_error=google_failed")
    if user is None:  # signup_closed | conflict
        return _auth_redirect(request, f"auth_error={outcome}")
    if user["status"] == "disabled":
        return _auth_redirect(request, "auth_error=account_disabled")
    log.info("Google sign-in: %s account %s", outcome, user["id"])
    raw = await asyncio.to_thread(state.auth.create_session, user["id"], settings.session_days)
    response = _auth_redirect(request, "auth=google")
    _set_session_cookie(response, request, raw)
    return response


class AdminCreateUserRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=8, max_length=128)


class AdminResetPasswordRequest(BaseModel):
    password: str = Field(min_length=8, max_length=128)


@app.get("/api/admin/users")
async def list_users(request: Request):
    _require_admin(request)
    return [{"user": _user_view(u), "usage": state.auth.usage_info(u["id"], settings.user_daily_tokens)}
            for u in state.auth.list_users()]


@app.post("/api/admin/users", status_code=201)
async def create_user(req: AdminCreateUserRequest, request: Request):
    _require_admin(request)
    _check_same_origin(request)
    try:
        user = await asyncio.to_thread(state.auth.register, req.email, req.name, req.password, status="active")
    except ValueError as e:
        msg = str(e)
        raise HTTPException(409 if "already exists" in msg else 422, msg) from None
    return {"user": _user_view(user)}


@app.post("/api/admin/users/{user_id}/approve")
async def approve_user(user_id: str, request: Request):
    _require_admin(request)
    user = await asyncio.to_thread(state.auth.approve, user_id)
    if user is None:
        raise HTTPException(404, "no such user")
    return {"user": _user_view(user)}


@app.post("/api/admin/users/{user_id}/disable")
async def disable_user(user_id: str, request: Request):
    _require_admin(request)
    user = await asyncio.to_thread(state.auth.set_status, user_id, "disabled")
    if user is None:
        raise HTTPException(404, "no such user")
    return {"user": _user_view(user)}


@app.post("/api/admin/users/{user_id}/enable")
async def enable_user(user_id: str, request: Request):
    _require_admin(request)
    user = await asyncio.to_thread(state.auth.approve, user_id)
    if user is None:
        raise HTTPException(404, "no such user")
    return {"user": _user_view(user)}


@app.post("/api/admin/users/{user_id}/reset-password")
async def reset_user_password(user_id: str, req: AdminResetPasswordRequest, request: Request):
    _require_admin(request)
    _check_same_origin(request)
    try:
        ok = await asyncio.to_thread(state.auth.reset_password, user_id, req.password)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    if not ok:
        raise HTTPException(404, "no such user")
    return {"ok": True}


@app.delete("/api/admin/users/{user_id}")
async def delete_user(user_id: str, request: Request):
    _require_admin(request)
    _check_same_origin(request)
    if not await asyncio.to_thread(state.auth.delete_user, user_id):
        raise HTTPException(404, "no such user")
    # Their private books, index and caches go too.
    await asyncio.to_thread(state.jobs.delete_owner, user_id)
    state.overlays.drop(user_id)
    # Their conversations go too (in memory and on disk); the admin keeps theirs.
    for cid, conv in list(state.conversations.items()):
        if conv.owner == _user_owner({"id": user_id}):
            state.conversations.pop(cid, None)
            state.ui_runs.pop(cid, None)
            state.locks.pop(cid, None)
            await asyncio.to_thread(state.store.delete, cid)
    return {"ok": True}


def _reload_toolkit(log) -> dict:
    """Build fresh search indexes from data/ and swap them in (runs in the ingest thread).

    Requests already running keep the toolkit they started with; new ones get the new one.
    """
    tk = Toolkit.load(log)
    state.toolkit = tk
    st = tk.stats()
    return {"books": st["books"], "chunks": st["chunks"], "bm25_vocabulary": st["bm25_vocabulary"],
            "vectors": st["vector_index"]["shape"] if st["vector_index"] else None,
            "concepts": st["graph"]["concepts"], "edges": st["graph"]["edges"]}


def _user_books_changed(user_id: str, log) -> dict:
    """An account's private books were rebuilt (runs in the ingest thread): load them now."""
    state.overlays.drop(user_id)
    tk = state.overlays.toolkit(state.toolkit, user_id)
    if tk.overlay is None:
        return {"books": 0}
    ov = tk.overlay  # the same shape as the shared library's reload stats, for the account's books alone
    return {"books": len(ov.corpus.books), "chunks": len(ov.corpus), "bm25_vocabulary": ov.bm25.vocabulary_size,
            "vectors": list(ov.vectors.shape) if ov.vectors is not None else None, "concepts": len(ov.graph.concepts)}


async def _reload_toolkit_now() -> None:
    """Swap in a fresh toolkit after an MCP-settings change (tools offered to chat change)."""
    try:
        await asyncio.to_thread(_reload_toolkit, log.info)
    except Exception:
        log.exception("reloading toolkit after MCP settings change failed")


class McpServerCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(min_length=1, max_length=2000)
    transport: Literal["http", "sse"] = "http"
    token: str | None = ""
    enabled: bool = True


class McpServerUpdate(BaseModel):
    name: str | None = None
    url: str | None = None
    transport: Literal["http", "sse"] | None = None
    token: str | None = None  # None keeps the stored token; "" clears it
    enabled: bool | None = None


class McpTestRequest(BaseModel):
    id: str | None = None  # when set, missing fields fall back to the stored server
    url: str | None = None
    transport: Literal["http", "sse"] | None = None
    token: str | None = None  # None + id reuses the stored token; "" means no token


@app.get("/api/mcp-servers")
async def list_mcp_servers(request: Request):
    _require_admin(request)
    return [external_mcp.public_view(s) for s in external_mcp.load_servers()]


@app.post("/api/mcp-servers", status_code=201)
async def create_mcp_server(req: McpServerCreate, request: Request):
    _require_admin(request)
    try:
        entry = await asyncio.to_thread(external_mcp.add_server, req.name, req.url, req.transport, req.token or "", req.enabled)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    await _reload_toolkit_now()
    return external_mcp.public_view(entry)


@app.put("/api/mcp-servers/{server_id}")
async def update_mcp_server(server_id: str, req: McpServerUpdate, request: Request):
    _require_admin(request)
    try:
        entry = await asyncio.to_thread(external_mcp.update_server, server_id, req.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    if entry is None:
        raise HTTPException(404, "no such MCP server")
    await _reload_toolkit_now()
    return external_mcp.public_view(entry)


@app.delete("/api/mcp-servers/{server_id}")
async def delete_mcp_server(server_id: str, request: Request):
    _require_admin(request)
    if not await asyncio.to_thread(external_mcp.delete_server, server_id):
        raise HTTPException(404, "no such MCP server")
    await _reload_toolkit_now()
    return {"ok": True}


@app.post("/api/mcp-servers/test")
async def test_mcp_server(req: McpTestRequest, request: Request):
    """Connect to a server (form values, or the stored config when `id` is given), list its tools.

    Always 200 with an `ok` flag: a failed connection is a result to show, not an API error.
    A successful test against a stored server caches its tools for the chat toolkit.
    """
    _require_admin(request)
    stored = external_mcp.get_server(req.id) if req.id else None
    if req.id and stored is None:
        raise HTTPException(404, "no such MCP server")
    url = req.url or (stored or {}).get("url")
    if not url:
        raise HTTPException(422, "a URL is required")
    try:
        url = external_mcp.validate_url(url)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    config = {
        "url": url,
        "transport": req.transport or (stored or {}).get("transport", "http"),
        "token": req.token if req.token is not None else ((stored or {}).get("token", "") if stored else ""),
    }
    result = await external_mcp.test_connection(config)
    if stored:
        await asyncio.to_thread(external_mcp.record_test_result, stored["id"], result)
        if result["ok"]:
            await _reload_toolkit_now()
    return result


class OreillySuggestionsRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    n_items: int = Field(default=5, ge=1, le=10)


@app.post("/api/oreilly-suggestions")
async def oreilly_suggestions(req: OreillySuggestionsRequest, request: Request):
    """Titles on a subject from the configured O'Reilly MCP server (for the per-answer panel)."""
    _require_active_user(request)  # same account gate as chat; the lookup itself does not burn a question slot
    if not _is_admin(request):
        if not _rate_allow(request, "oreilly-minute", settings.chat_requests_per_minute, 60):
            raise _too_many("too many title lookups; wait a minute and try again")
        if not _rate_allow(request, "oreilly-day", settings.chat_requests_per_day, 86400):
            raise _too_many("daily title-lookup limit reached")
    entry = external_mcp.find_oreilly_search_server()
    if entry is None:
        raise HTTPException(404, "O'Reilly search is not configured (Settings → MCP servers, then Test)")
    try:
        text = await external_mcp.call_mcp_tool(entry, "search_oreilly_content",
                                                {"query": req.query, "n_items": req.n_items})
    except Exception as e:
        raise HTTPException(502, f"O'Reilly search failed: {external_mcp._error_text(e)}") from None
    return {"query": req.query, "titles": external_mcp.parse_oreilly_results(text)}


@app.post("/api/books", status_code=202)
async def add_book(request: Request, filename: str = "book.pdf"):
    """Upload a PDF (raw request body) and start adding it.

    The administrator adds it to the shared library. A signed-in account adds it
    to its own books, which only its questions search, within a per-book size
    limit, a storage quota and a daily upload cap."""
    owner = _book_owner(request)
    if owner:
        _check_same_origin(request)
    limit = settings.user_book_max_mb * 2**20 if owner else MAX_UPLOAD_BYTES
    quota = settings.user_library_max_mb * 2**20 if owner else 0
    per_day = settings.user_uploads_per_day if owner else 0
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        raise HTTPException(400, "invalid content length") from None
    if declared < 0:
        raise HTTPException(400, "invalid content length")
    if declared > limit:
        raise HTTPException(413, f"the file is larger than {fmt_mb(limit)}")
    temporary = None
    try:
        if owner:  # fail before the body is streamed, not after
            await asyncio.to_thread(state.jobs.check_room, owner, declared, quota, per_day)
        directory = await asyncio.to_thread(state.jobs.upload_dir, owner)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".upload-", delete=False) as f:
            temporary = Path(f.name)
            digest = hashlib.sha256()
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"the file is larger than {fmt_mb(limit)}")
                digest.update(chunk)
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        job = await asyncio.to_thread(state.jobs.enqueue, temporary, filename, digest.hexdigest(), size, owner,
                                      max_bytes=limit, quota_bytes=quota, uploads_per_day=per_day)
    except UploadError as e:
        raise _upload_error(e) from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return job.summary()


def _jobs_scope(request: Request) -> str:
    """The administrator sees the shared library's jobs; an account sees its own."""
    return "" if _is_admin(request) else _book_owner(request)


async def _visible_job(request: Request, job_id: str):
    """A job the caller may see: a shared one for the administrator, or the caller's own.
    Anything else is 404, so another account's uploads can't even be confirmed to exist."""
    job = await asyncio.to_thread(state.jobs.get, job_id)
    if job is not None:
        if job.owner == "" and _is_admin(request):
            return job
        user = _current_user(request)
        if job.owner and user is not None and user["id"] == job.owner:
            return job
    raise HTTPException(404, "no such job")


@app.get("/api/jobs")
async def list_jobs(request: Request):
    owner = _jobs_scope(request)
    return [j.summary() for j in await asyncio.to_thread(state.jobs.list, owner)]


@app.post("/api/jobs/{job_id}/retry", status_code=202)
async def retry_job(job_id: str, request: Request):
    _jobs_scope(request)
    job = await _visible_job(request, job_id)
    if job.owner:
        _check_same_origin(request)
    try:
        return (await asyncio.to_thread(state.jobs.retry, job_id)).summary()
    except KeyError:
        raise HTTPException(404, "no such job") from None
    except UploadError as e:
        raise HTTPException(409, str(e)) from None


@app.delete("/api/jobs/{job_id}")
async def remove_my_book(job_id: str, request: Request):
    """Remove one of your own books (or cancel its upload). Frees its space once the
    worker has rebuilt your index without it."""
    owner = _book_owner(request)
    if not owner:
        raise HTTPException(400, "books in the shared library can't be removed here")
    _check_same_origin(request)
    try:
        return (await asyncio.to_thread(state.jobs.remove, job_id, owner)).summary()
    except KeyError:
        raise HTTPException(404, "no such job") from None
    except UploadError as e:
        raise _upload_error(e) from None


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request, after: int = 0):
    job = await _visible_job(request, job_id)

    async def stream():
        cursor = max(0, after)
        last_keepalive = time.monotonic()
        yield _sse({"type": "job", **job.summary()})
        while True:
            for seq, ev in await asyncio.to_thread(state.jobs.events_after, job_id, cursor):
                cursor = seq
                yield f"id: {seq}\n" + _sse({**ev, "seq": seq})
            job_now = await asyncio.to_thread(state.jobs.get, job_id)
            if job_now is None:
                return
            if job_now.status in ("done", "error", "removed"):
                # The terminal event and status commit together. Read once more
                # after the status check to cover a commit between the queries.
                for seq, ev in await asyncio.to_thread(state.jobs.events_after, job_id, cursor):
                    cursor = seq
                    yield f"id: {seq}\n" + _sse({**ev, "seq": seq})
                yield _sse({"type": "job", **job_now.summary()})
                return
            if time.monotonic() - last_keepalive >= 15:
                yield ": keepalive\n\n"
                last_keepalive = time.monotonic()
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/info")
async def info(request: Request):
    reader = _reader(request)
    tk = await asyncio.to_thread(_toolkit_for, reader)
    my_books = await asyncio.to_thread(_my_books, reader["id"]) if reader is not None and settings.public_mode else None
    return {
        "model": settings.model,
        "provider": settings.llm_provider,
        "admin": _is_admin(request),
        "user": _user_view(_current_user(request)),
        "public_mode": settings.public_mode,
        "allow_signup": settings.allow_signup,
        "google_signin": settings.google_signin,
        "user_daily_tokens": settings.user_daily_tokens,
        "my_books": my_books,
        "effort": "low" if settings.llm_provider == "bedrock" else settings.effort,
        "efforts": ("low",) if settings.llm_provider == "bedrock" else EFFORTS,
        "web_search": settings.web_search,
        "anthropic_key": bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")),
        "voyage_key": bool(os.environ.get("VOYAGE_API_KEY")),
        "stats": tk.stats(),
        "books": [{"slug": b.slug, "title": b.title, "pages": b.page_count, "chapters": b.chapters, "mine": b.slug in tk.own_books}
                  for b in sorted(tk.corpus.books.values(), key=lambda b: b.title)],
        "tools": [{"name": t.name, "family": t.family, "description": t.description} for t in tk.tools.values()],
    }


@app.get("/api/books/{slug}")
async def book_detail(slug: str, request: Request):
    """One book with its chapter outline (public: metadata and structure, never the PDF).
    An account's private books resolve for that account only."""
    corpus = (await asyncio.to_thread(_toolkit_for, _reader(request))).corpus
    book = corpus.books.get(slug)
    if book is None:
        raise HTTPException(404, "no such book")
    rows = corpus.book_rows.get(slug, [])
    chapters: dict[int, dict] = {}
    for row in rows:
        chunk = corpus.chunks[row]
        entry = chapters.setdefault(chunk.unit, {
            "title": chunk.chapter, "page_start": chunk.page_start, "page_end": chunk.page_end,
            "sections": [],
        })
        entry["page_end"] = max(entry["page_end"], chunk.page_end)
        entry["page_start"] = min(entry["page_start"], chunk.page_start)
        leaf = chunk.section_path[-1] if chunk.section_path else chunk.chapter
        if leaf not in entry["sections"]:
            entry["sections"].append(leaf)
    return {
        "slug": book.slug, "title": book.title, "pages": book.page_count,
        "chapters": book.chapters, "chunk_count": len(rows),
        "chapter_list": [chapters[k] for k in sorted(chapters)],
    }


@app.get("/api/books/{slug}/pages/{page}")
async def book_page(slug: str, page: int, request: Request):
    """Indexed passages on one printed/PDF page — what a citation chip opens."""
    corpus = (await asyncio.to_thread(_toolkit_for, _reader(request))).corpus
    book = corpus.books.get(slug)
    if book is None:
        raise HTTPException(404, "no such book")
    if page < 1:
        raise HTTPException(422, "page must be positive")
    passages = []
    for row in corpus.book_rows.get(slug, []):
        chunk = corpus.chunks[row]
        if chunk.page_start <= page <= chunk.page_end:
            passages.append({
                "chunk_id": chunk.id, "chapter": chunk.chapter,
                "section_path": chunk.section_path,
                "page_start": chunk.page_start, "page_end": chunk.page_end,
                "printed_start": chunk.printed_start, "printed_end": chunk.printed_end,
                "text": chunk.text,
            })
        if len(passages) >= 24:
            break
    return {"slug": slug, "title": book.title, "page": page, "passages": passages}


@app.get("/api/conversations")
async def list_conversations(request: Request):
    convs = [c for c in state.conversations.values() if _owns(request, c)]
    convs.sort(key=lambda c: -c.created)
    return [{"id": c.id, "title": c.title, "created": c.created, "turns": len(state.ui_runs.get(c.id, []))} for c in convs]


@app.get("/api/conversations/{cid}")
async def get_conversation(cid: str, request: Request):
    conv = state.conversations.get(cid)
    if not _owns(request, conv):
        raise HTTPException(404, "no such conversation")
    return {"id": cid, "title": conv.title, "runs": state.ui_runs.get(cid, [])}


@app.delete("/api/conversations/{cid}")
async def delete_conversation(cid: str, request: Request):
    conv = state.conversations.get(cid)
    if not _owns(request, conv):
        raise HTTPException(404, "no such conversation")
    if state.locks.get(cid) and state.locks[cid].locked():
        raise HTTPException(409, "this conversation is still answering a question")
    state.conversations.pop(cid, None)
    state.ui_runs.pop(cid, None)
    await asyncio.to_thread(state.store.delete, cid)
    return {"ok": True}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    effort: str | None = None
    web: bool | None = None  # allow web search for this question (default: RAG_WEB_SEARCH)
    oreilly: bool | None = None  # suggest O'Reilly titles for the subject (default: on when configured)
    mode: Literal["chat", "research"] = "chat"  # research: the choreographed team of subagents


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    effort = "low" if settings.llm_provider == "bedrock" else (req.effort if req.effort in EFFORTS else settings.effort)
    user = _require_active_user(request)  # public mode: only signed-in accounts may ask
    if not _is_admin(request):
        if not _rate_allow(request, "chat-minute", settings.chat_requests_per_minute, 60):
            raise _too_many("too many questions; wait a minute and try again")
        if not _rate_allow(request, "chat-day", settings.chat_requests_per_day, 86400):
            raise _too_many("daily question limit reached")
        # No separate research allowance: chat and research share the account's daily pool.
    conv = state.conversations.get(req.conversation_id or "")
    if conv is not None and not _owns(request, conv, user):
        raise HTTPException(404, "no such conversation")
    if conv is None and req.conversation_id and settings.public_mode and not _is_admin(request):
        raise HTTPException(404, "no such conversation")
    lock = state.locks.get(conv.id) if conv is not None else None
    if lock is not None and lock.locked():
        raise HTTPException(409, "this conversation is already answering a question")
    counted = not _is_admin(request)
    if counted and state.active_chats >= max(1, settings.max_concurrent_chats):
        raise _too_many("the assistant is busy; try again shortly")
    # The shared library plus the account's own books (loaded from disk on first use).
    toolkit = await asyncio.to_thread(_toolkit_for, _reader(request))
    # Check the day's token budget only now: ownership, lock and concurrency
    # have all passed, so a rejected request is not counted as a question. Chat
    # and research share the budget; administrators (and local mode) are exempt.
    if user is not None:
        allowed, usage = await asyncio.to_thread(state.auth.start_question, user["id"], settings.user_daily_tokens)
        if not allowed:
            err = _detail_error(429, "daily_limit_reached",
                                f"Daily token limit reached ({usage['used']:,} of {usage['limit']:,} tokens used). "
                                f"It resets at {time.strftime('%H:%M UTC', time.gmtime(usage['resets_at']))}.",
                                used=usage["used"], limit=usage["limit"], remaining=0, resets_at=usage["resets_at"])
            err.headers = {"Retry-After": str(max(60, int(usage["resets_at"] - time.time())))}
            raise err
    if conv is None:
        conv = Conversation(owner=_owner(request, user))
        state.conversations[conv.id] = conv
    lock = state.locks.setdefault(conv.id, asyncio.Lock())
    if counted:
        state.active_chats += 1

    queue: asyncio.Queue = asyncio.Queue()
    record = {"question": req.message, "effort": effort, "asked_at": time.time(), "events": [], "mode": req.mode}
    web = settings.web_search if req.web is None else req.web
    # Register the run now so the browser learns its index (used for export).
    runs = state.ui_runs.setdefault(conv.id, [])
    runs.append(record)
    run_index = len(runs) - 1

    async def run():
        async with lock:
            try:
                sink = _run_sink(record, user)
                if req.mode == "research":
                    root = StreamingCallback(queue, sink=sink)
                    session = ResearchSession(
                        toolkit, web=web, oreilly=True if req.oreilly is None else req.oreilly, effort=effort, emit=root.emit,
                        scoped_emitters=lambda scope: [StreamingCallback(queue, sink=sink, scope=scope, t0=root.t0)])
                    await session.run(conv, req.message)
                else:
                    streaming = StreamingCallback(queue, sink=sink)
                    await Agent(toolkit, effort=effort, web_search=web,
                                oreilly_titles=True if req.oreilly is None else req.oreilly).run(conv, req.message, default_callbacks(streaming))
            finally:
                # Saved even if the browser went away; a cancelled run was already rolled back.
                try:
                    await asyncio.to_thread(state.store.save, conv, run_index, record)
                except Exception:
                    log.exception("could not save conversation %s", conv.id)
                if counted:
                    state.active_chats = max(0, state.active_chats - 1)
                await queue.put(None)

    async def events():
        yield _sse({"type": "conversation", "id": conv.id, "run_index": run_index})
        task = asyncio.create_task(run())
        try:
            while (ev := await queue.get()) is not None:
                yield _sse(ev)
        finally:
            if not task.done():  # client went away: stop the run (history is rolled back)
                task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/conversations/{cid}/runs/{idx}/export")
async def export_run(cid: str, idx: int, request: Request, format: Literal["md", "pdf"] = "md"):
    """Download one answer as Markdown or PDF."""
    if not _owns(request, state.conversations.get(cid)):
        raise HTTPException(404, "no such conversation")
    runs = state.ui_runs.get(cid, [])
    if not 0 <= idx < len(runs):
        raise HTTPException(404, "no such answer")
    run = runs[idx]
    try:
        md = answer_markdown(run)
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    name = slugify(run["question"], 60) or "answer"
    if format == "md":
        return Response(md, media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}.md"'})
    pdf_bytes = await asyncio.to_thread(markdown_to_pdf, md, run["question"])
    return Response(pdf_bytes, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'})


def _trace_summary(path: Path) -> dict | None:
    """First and last line of a trace file: enough for the list view."""
    try:
        with open(path, "rb") as f:
            first = json.loads(f.readline())
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            last = json.loads(f.read().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None
    done = last.get("event") == "run_end"
    usage = (last.get("extras") or {}).get("usage") or {}
    return {
        "run_id": first.get("run_id") or path.stem,
        "question": first.get("question"),
        "started_at": first.get("started_at") or path.stat().st_mtime,
        "model": (first.get("config") or {}).get("model"),
        "status": (last.get("stop_reason") or "done") if done else ("error" if last.get("event") == "error" else "incomplete"),
        "duration_ms": last.get("duration_ms") if done else None,
        "llm_calls": last.get("iterations") if done else None,
        "tool_calls": last.get("tool_calls") if done else None,
        "cost_usd": usage.get("cost_usd"),
        "bytes": size,
    }


@app.get("/api/traces")
async def list_traces(request: Request, limit: int = 200):
    _require_admin(request)
    def scan():
        files = sorted(settings.traces_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        return [t for t in (_trace_summary(p) for p in files) if t]
    return await asyncio.to_thread(scan) if settings.traces_dir.exists() else []


@app.get("/api/traces/{run_id}")
async def get_trace(run_id: str, request: Request):
    _require_admin(request)
    if not RUN_ID.match(run_id):
        raise HTTPException(400, "bad run id")
    path = settings.traces_dir / f"{run_id}.jsonl"
    if not path.exists():
        raise HTTPException(404, "no such trace")
    lines = (await asyncio.to_thread(path.read_text)).splitlines()
    return {"run_id": run_id, "events": [json.loads(line) for line in lines if line.strip()]}


def _llm_tokens(ev: dict) -> int:
    """Tokens one LLM call used: input, output and cache, as the budget counts them."""
    u = ev.get("usage") or {}
    return sum(int(u.get(k) or 0) for k in ("input_tokens", "output_tokens",
                                             "cache_read_input_tokens", "cache_creation_input_tokens"))


def _run_sink(record: dict, user: dict | None) -> Callable[[dict], None]:
    """Record every event of a run, charging each LLM call's tokens to the asker's day.

    Charged per call as it ends, not once at the end, so a run that is cut off
    or fails midway still counts what it used. Every research agent shares it.
    """
    def sink(ev: dict) -> None:
        _record(record["events"], ev)
        if user is not None and ev.get("type") == "llm_end":
            try:
                state.auth.add_tokens(user["id"], _llm_tokens(ev))
            except Exception:
                log.exception("could not charge tokens to user %s", user["id"])
    return sink


def _record(events: list[dict], ev: dict) -> None:
    """Keep a replayable copy of the run, merging streamed deltas into one event."""
    # Research subagents stream concurrently, so a delta merges only into the
    # latest delta of the same subagent run (scope) and LLM call.
    if ev["type"] in ("thinking_delta", "text_delta"):
        run = (ev.get("scope") or {}).get("run")
        for last in reversed(events[-12:]):
            if (last.get("scope") or {}).get("run") != run:
                continue
            if last["type"] == ev["type"] and last["iteration"] == ev["iteration"]:
                last["text"] += ev["text"]
                return
            break
        events.append(dict(ev))
    else:
        events.append(dict(ev))


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False, default=str)}\n\n"


@app.get("/pdf/{slug}")
async def pdf(slug: str, request: Request):
    tk = await asyncio.to_thread(_toolkit_for, _reader(request))
    if slug in tk.own_books:  # an account may open its own PDFs
        root = tk.overlay.pdf_root.resolve()
        path = (root / tk.corpus.books[slug].file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "pdf not found")
        return FileResponse(path, media_type="application/pdf")
    _require_admin(request)
    book = state.toolkit.corpus.books.get(slug)
    if not book:
        raise HTTPException(404, "unknown book")
    path = (settings.pdf_dir / book.file).resolve()
    if not path.is_relative_to(settings.pdf_dir.resolve()) or not path.exists():
        raise HTTPException(404, "pdf not found")
    return FileResponse(path, media_type="application/pdf")
