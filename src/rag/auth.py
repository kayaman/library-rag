"""Accounts, sessions and the per-day question quota (SQLite, stdlib only).

Passwords are hashed with scrypt; sessions are random 32-byte tokens whose
SHA-256 hashes are stored server-side, so logout/revocation is immediate.
Accounts may instead (or also) be tied to a Google identity (its stable `sub`).
Usage is counted per user per UTC day in the same database, so a restart
cannot reset the daily limit.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LEN = 8
STATUSES = ("pending", "active", "disabled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'pending',
    created_at    REAL NOT NULL,
    approved_at   REAL,
    google_sub    TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_usage (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    day     TEXT NOT NULL,
    count   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);
"""

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1
# Stored instead of a hash when an account has no usable password (Google-only,
# or a password account taken over by a verified Google email). It never
# verifies; an administrator's password reset replaces it.
NO_PASSWORD = "!"


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R,
                          p=_SCRYPT_P, dklen=32, maxmem=64 * 1024 * 1024)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt${salt.hex()}${_scrypt(password, salt).hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, digest_hex = stored.split("$", 2)
        if scheme != "scrypt":
            return False
        candidate = _scrypt(password, bytes.fromhex(salt_hex)).hex()
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, digest_hex)


_dummy_hash: str | None = None


def _dummy() -> str:
    """A throwaway hash to verify against for unknown emails (equalises timing)."""
    global _dummy_hash
    if _dummy_hash is None:
        _dummy_hash = hash_password(secrets.token_urlsafe(16))
    return _dummy_hash


def _token_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def utc_day(at: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if at is None else at, tz=timezone.utc).strftime("%Y-%m-%d")


def next_utc_midnight(at: float | None = None) -> float:
    dt = datetime.fromtimestamp(time.time() if at is None else at, tz=timezone.utc)
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    from datetime import timedelta
    return (midnight + timedelta(days=1)).timestamp()


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


class AuthStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        with self._lock, self.db:
            self.db.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Bring databases created before Google sign-in up to the current schema."""
        columns = {r["name"] for r in self.db.execute("PRAGMA table_info(users)")}
        if "google_sub" not in columns:
            self.db.execute("ALTER TABLE users ADD COLUMN google_sub TEXT")
        self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_google_sub ON users(google_sub)")

    # --- row helpers ---------------------------------------------------------

    @staticmethod
    def _public(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        return {"id": row["id"], "email": row["email"], "name": row["name"], "status": row["status"],
                "created_at": row["created_at"], "approved_at": row["approved_at"],
                "google": bool(row["google_sub"]), "password": row["password_hash"].startswith("scrypt$")}

    def _by_email(self, email: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM users WHERE email = ?", (normalize_email(email),)).fetchone()

    def get_user(self, user_id: str) -> dict | None:
        with self._lock:
            return self._public(self.db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())

    def list_users(self) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM users ORDER BY created_at").fetchall()
            users = [self._public(r) for r in rows]
        order = {s: i for i, s in enumerate(STATUSES)}
        users.sort(key=lambda u: (order.get(u["status"], 9), u["created_at"]))
        return users

    # --- accounts --------------------------------------------------------------

    def register(self, email: str, name: str, password: str, *, status: str = "pending") -> dict:
        email = normalize_email(email)
        name = (name or "").strip()
        if not EMAIL_RE.match(email):
            raise ValueError("a valid email address is required")
        if not name:
            raise ValueError("your name is required")
        if len(password or "") < MIN_PASSWORD_LEN:
            raise ValueError(f"password must be at least {MIN_PASSWORD_LEN} characters")
        if status not in STATUSES:
            raise ValueError("invalid status")
        user_id = uuid.uuid4().hex
        now = time.time()
        with self._lock, self.db:
            if self._by_email(email) is not None:
                raise ValueError("an account with this email already exists")
            self.db.execute(
                "INSERT INTO users(id, email, name, password_hash, status, created_at, approved_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (user_id, email, name, hash_password(password), status, now, now if status == "active" else None))
        return self.get_user(user_id)

    def authenticate(self, email: str, password: str) -> dict | None:
        """The user if the password matches (any status), else None. Constant-work for unknown emails."""
        with self._lock:
            row = self._by_email(email)
        if row is None:
            verify_password(password or "", _dummy())
            return None
        if not verify_password(password or "", row["password_hash"]):
            return None
        return self._public(row)

    def google_sign_in(self, sub: str, email: str, name: str, *, allow_create: bool) -> tuple[dict | None, str]:
        """Resolve a verified Google identity to an account.

        Returns (user, outcome). Outcomes: "existing" (identity already linked),
        "linked" (an account with this email now carries the identity),
        "created" (a new pending account), or, with no user, "signup_closed"
        (unknown identity while sign-up is off) and "conflict" (the email
        belongs to an account linked to a different Google identity).

        Only call this for emails Google reports as verified: linking takes over
        a password account with the same email, and since sign-up never verified
        that email, its password is disabled and its sessions are revoked.
        """
        email = normalize_email(email)
        if not sub or not EMAIL_RE.match(email):
            raise ValueError("a Google identity with a valid email is required")
        name = (name or "").strip()[:80] or email.split("@", 1)[0]
        with self._lock, self.db:
            row = self.db.execute("SELECT * FROM users WHERE google_sub = ?", (sub,)).fetchone()
            if row is not None:
                return self._public(row), "existing"
            row = self._by_email(email)
            if row is not None:
                if row["google_sub"]:
                    return None, "conflict"
                self.db.execute("UPDATE users SET google_sub = ?, password_hash = ? WHERE id = ?",
                                (sub, NO_PASSWORD, row["id"]))
                self.db.execute("DELETE FROM sessions WHERE user_id = ?", (row["id"],))
                user_id, outcome = row["id"], "linked"
            elif not allow_create:
                return None, "signup_closed"
            else:
                user_id, outcome = uuid.uuid4().hex, "created"
                self.db.execute(
                    "INSERT INTO users(id, email, name, password_hash, status, created_at, google_sub) "
                    "VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                    (user_id, email, name, NO_PASSWORD, time.time(), sub))
            user = self._public(self.db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())
        return user, outcome

    def has_google_identity(self, sub: str, email: str) -> bool:
        """Whether signing in with this identity would reach an existing account."""
        with self._lock:
            return (self.db.execute("SELECT 1 FROM users WHERE google_sub = ?", (sub,)).fetchone() is not None
                    or self._by_email(email) is not None)

    def set_status(self, user_id: str, status: str) -> dict | None:
        if status not in STATUSES:
            raise ValueError("invalid status")
        with self._lock, self.db:
            row = self.db.execute("SELECT status FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                return None
            approved_at = time.time() if (status == "active" and row["status"] != "active") else None
            if approved_at is not None:
                self.db.execute("UPDATE users SET status = ?, approved_at = ? WHERE id = ?", (status, approved_at, user_id))
            else:
                self.db.execute("UPDATE users SET status = ? WHERE id = ?", (status, user_id))
            if status == "disabled":
                self.db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        return self.get_user(user_id)

    def approve(self, user_id: str) -> dict | None:
        return self.set_status(user_id, "active")

    def reset_password(self, user_id: str, password: str) -> bool:
        if len(password or "") < MIN_PASSWORD_LEN:
            raise ValueError(f"password must be at least {MIN_PASSWORD_LEN} characters")
        with self._lock, self.db:
            cur = self.db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(password), user_id))
            if cur.rowcount:
                self.db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            return bool(cur.rowcount)

    def delete_user(self, user_id: str) -> bool:
        with self._lock, self.db:
            cur = self.db.execute("DELETE FROM users WHERE id = ?", (user_id,))
            return bool(cur.rowcount)

    # --- sessions --------------------------------------------------------------

    def create_session(self, user_id: str, days: int = 30) -> str:
        raw = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock, self.db:
            self.db.execute("INSERT INTO sessions(token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                            (_token_hash(raw), user_id, now, now + max(1, days) * 86400))
        return raw

    def user_for_token(self, raw: str) -> dict | None:
        if not raw:
            return None
        with self._lock:
            row = self.db.execute(
                "SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id "
                "WHERE sessions.token_hash = ? AND sessions.expires_at > ?",
                (_token_hash(raw), time.time())).fetchone()
            if row is None:
                self.db.execute("DELETE FROM sessions WHERE expires_at <= ?", (time.time(),))
                self.db.commit()
            return self._public(row)

    def revoke_session(self, raw: str) -> None:
        if not raw:
            return
        with self._lock, self.db:
            self.db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(raw),))

    # --- daily usage -------------------------------------------------------------

    def usage(self, user_id: str, day: str | None = None) -> int:
        with self._lock:
            row = self.db.execute("SELECT count FROM daily_usage WHERE user_id = ? AND day = ?",
                                  (user_id, day or utc_day())).fetchone()
        return int(row[0]) if row else 0

    def usage_info(self, user_id: str, limit: int) -> dict:
        used = self.usage(user_id)
        return {"used": used, "limit": limit, "remaining": max(0, limit - used) if limit > 0 else None,
                "resets_at": next_utc_midnight(), "day": utc_day()}

    def reserve(self, user_id: str, limit: int, day: str | None = None) -> tuple[bool, dict]:
        """Atomically consume one question slot for today. Returns (allowed, usage_info)."""
        day = day or utc_day()
        with self._lock, self.db:
            row = self.db.execute("SELECT count FROM daily_usage WHERE user_id = ? AND day = ?", (user_id, day)).fetchone()
            used = int(row[0]) if row else 0
            if limit > 0 and used >= limit:
                return False, {"used": used, "limit": limit, "remaining": 0,
                               "resets_at": next_utc_midnight(), "day": day}
            used += 1
            self.db.execute("INSERT INTO daily_usage(user_id, day, count) VALUES (?, ?, ?) "
                            "ON CONFLICT(user_id, day) DO UPDATE SET count = excluded.count",
                            (user_id, day, used))
        return True, {"used": used, "limit": limit,
                      "remaining": max(0, limit - used) if limit > 0 else None,
                      "resets_at": next_utc_midnight(), "day": day}
