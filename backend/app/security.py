"""Authentication (argon2 + server-side sessions), CSRF, rate limiting, security headers."""
from __future__ import annotations

import datetime as dt
import secrets
import threading
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response

from .config import settings
from .db import SessionLocal, Session as DBSession, User, now

ph = PasswordHasher()
COOKIE = "tl_session"


def hash_password(p: str) -> str:
    return ph.hash(p)


def verify_password(h: str, p: str) -> bool:
    try:
        return ph.verify(h, p)
    except (VerifyMismatchError, InvalidHashError):
        return False


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_session(db, user: User, response: Response) -> DBSession:
    s = DBSession(id=secrets.token_urlsafe(32), user_id=user.id, csrf=secrets.token_urlsafe(24),
                  expires_at=now() + dt.timedelta(hours=settings.session_hours))
    db.add(s)
    db.commit()
    response.set_cookie(COOKIE, s.id, httponly=True, secure=settings.cookie_secure, samesite="lax",
                        max_age=settings.session_hours * 3600, path="/")
    return s


def _aware(d):
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)


def current_session(request: Request, db=Depends(get_db)) -> DBSession:
    sid = request.cookies.get(COOKIE)
    if not sid:
        raise HTTPException(401, "Not signed in.")
    s = db.get(DBSession, sid)
    if s is None or _aware(s.expires_at) < now():
        raise HTTPException(401, "Your session has expired. Please sign in again.")
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        tok = request.headers.get("x-csrf-token", "")
        if not secrets.compare_digest(tok, s.csrf):
            raise HTTPException(403, "Invalid or missing CSRF token. Reload the page and try again.")
    return s


def current_user(s: DBSession = Depends(current_session), db=Depends(get_db)) -> User:
    u = db.get(User, s.user_id)
    if u is None:
        raise HTTPException(401, "Not signed in.")
    return u


class RateLimiter:
    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str, limit: int, window: float = 60.0):
        t = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and q[0] <= t - window:
                q.popleft()
            if len(q) >= limit:
                retry = int(window - (t - q[0])) + 1
                raise HTTPException(429, f"Too many requests. Please wait {retry} seconds.", headers={"Retry-After": str(retry)})
            q.append(t)

    def reset(self):
        with self.lock:
            self.hits.clear()


limiter = RateLimiter()


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                               "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'",
}
