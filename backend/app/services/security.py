"""Authentication, password hashing, JWT + refresh token utilities, and Redis-backed rate limiting."""

from __future__ import annotations

import hashlib
import logging
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database.session import get_db
from backend.app.models.entities import User

logger = logging.getLogger("agrovision.security")
bearer_scheme = HTTPBearer(auto_error=False)
DbSession = Annotated[Session, Depends(get_db)]
BearerCredentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)]


def _resolve_rate_limiter_uri() -> str:
    if settings.redis_url:
        try:
            import redis
            from redis.exceptions import RedisError

            try:
                with redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1) as client:
                    client.ping()
                return settings.redis_url
            except (RedisError, OSError, ValueError, RuntimeError) as exc:
                logger.warning(
                    "Redis rate limiter unavailable (%s); falling back to in-memory storage.", exc
                )
        except ImportError as exc:
            logger.warning("Redis client not installed (%s); falling back to memory storage.", exc)
    elif settings.environment.lower() == "production":
        logger.warning("REDIS_URL not set in production; rate limiting uses process memory.")
    return "memory://"


limiter = Limiter(key_func=get_remote_address, storage_uri=_resolve_rate_limiter_uri())


def hash_password(plain_password: str) -> str:
    """Hash a password using bcrypt with a random per-user salt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against its stored bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), hashed_password.encode("utf-8")
        )
    except ValueError:
        return False


def generate_opaque_token(nbytes: int = 32) -> str:
    """Generate a cryptographically random URL-safe opaque token."""
    return secrets.token_urlsafe(nbytes)


def hash_opaque_token(token: str) -> str:
    """Hash an opaque token with SHA-256 before database storage."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token(user_id: int, email: str, role: str) -> str:
    """Issue a signed JWT access token with expiration."""
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_token_expire_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict:
    """Decode and validate a JWT access token."""
    try:
        return jwt.decode(
            token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm]
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: BearerCredentials,
    db: DbSession,
) -> User:
    """Resolve and validate the authenticated active user from the Bearer JWT."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials)
    sub = payload.get("sub")
    if not sub or not str(sub).isdigit():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token subject.",
        )

    user = db.get(User, int(sub))
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or deactivated.",
        )
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_agronomist(current_user: CurrentUser) -> User:
    """Restrict route access to certified agronomists and administrators."""
    if current_user.role not in {"agronomist", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agronomist or administrator privileges required.",
        )
    return current_user


ReviewerUser = Annotated[User, Depends(require_agronomist)]


def require_admin(current_user: CurrentUser) -> User:
    """Restrict route access to administrator accounts."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges required.",
        )
    return current_user


AdminUser = Annotated[User, Depends(require_admin)]
