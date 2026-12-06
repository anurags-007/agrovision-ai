"""Authentication routes: register, login, refresh rotation, email verification, and password reset."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Cookie, HTTPException, Request, Response, status
from sqlalchemy import select

from backend.app.config import settings
from backend.app.models.entities import PasswordResetToken, RefreshToken, User
from backend.app.schemas.api_schemas import (
    EmailVerifyRequest,
    ForgotPasswordRequest,
    LoginRequest,
    MessageResponse,
    RegisterRequest,
    ResetPasswordRequest,
    TokenResponse,
    UserResponse,
)
from backend.app.services.mailer import send_auth_email
from backend.app.services.security import (
    CurrentUser,
    DbSession,
    create_access_token,
    generate_opaque_token,
    hash_opaque_token,
    hash_password,
    limiter,
    verify_csrf_and_origin,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])
REFRESH_COOKIE_NAME = "agrovision_refresh"
CSRF_COOKIE_NAME = "agrovision_csrf"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _issue_session(response: Response, user: User, db: DbSession) -> TokenResponse:
    access = create_access_token(
        user_id=user.id,
        email=user.email,
        role=user.role,
        token_version=getattr(user, "token_version", 1),
    )
    raw_refresh = generate_opaque_token(32)
    csrf_token = generate_opaque_token(24)
    refresh_row = RefreshToken(
        user_id=user.id,
        token_hash=hash_opaque_token(raw_refresh),
        expires_at=_utcnow() + timedelta(days=settings.refresh_token_expire_days),
        revoked=False,
    )
    db.add(refresh_row)
    db.commit()

    is_prod = settings.environment.lower() == "production"
    max_age = settings.refresh_token_expire_days * 86400
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=raw_refresh,
        httponly=True,
        samesite="lax",
        secure=is_prod,
        max_age=max_age,
        path="/api/auth",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        samesite="lax",
        secure=is_prod,
        max_age=max_age,
        path="/",
    )
    return TokenResponse(access_token=access, user=UserResponse.model_validate(user))


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.rate_limit_auth)
def register(
    request: Request,
    response: Response,
    payload: RegisterRequest,
    db: DbSession,
) -> TokenResponse:
    """Register a new farmer account, send verification email, and issue JWT + refresh cookie."""
    normalized_email = payload.email.strip().lower()
    existing = db.scalar(select(User).where(User.email == normalized_email))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    verify_token = generate_opaque_token(24)
    user = User(
        email=normalized_email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role="farmer",
        is_active=True,
        email_verified=False,
        verification_token_hash=hash_opaque_token(verify_token),
        verification_expires_at=_utcnow() + timedelta(hours=24),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    send_auth_email(
        to_email=user.email,
        subject="Verify your AgroVision AI email",
        body=f"Use verification token: {verify_token}",
        token=verify_token,
    )
    return _issue_session(response, user, db)


@router.post("/login", response_model=TokenResponse)
@limiter.limit(settings.rate_limit_auth)
def login(
    request: Request,
    response: Response,
    payload: LoginRequest,
    db: DbSession,
) -> TokenResponse:
    """Authenticate user and issue access JWT + rotating HTTP-only refresh cookie."""
    normalized_email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == normalized_email))
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated. Contact an administrator.",
        )
    return _issue_session(response, user, db)


@router.post("/refresh", response_model=TokenResponse)
@limiter.limit(settings.rate_limit_auth)
def refresh_session(
    request: Request,
    response: Response,
    db: DbSession,
    refresh_cookie: str | None = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
    csrf_cookie: str | None = Cookie(default=None, alias=CSRF_COOKIE_NAME),
) -> TokenResponse:
    """Rotate HTTP-only refresh token after Origin + double-submit CSRF validation."""
    if not refresh_cookie:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token missing.",
        )
    verify_csrf_and_origin(request, csrf_cookie, require_double_submit=True)

    token_hash = hash_opaque_token(refresh_cookie)
    row = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == token_hash))
    exp = _as_utc(row.expires_at) if row else None
    if row is None or row.revoked or (exp is not None and exp < _utcnow()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token is invalid or expired.",
        )

    user = db.get(User, row.user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account unavailable.",
        )

    row.revoked = True
    db.commit()
    return _issue_session(response, user, db)


@router.post("/logout", response_model=MessageResponse)
@limiter.limit(settings.rate_limit_auth)
def logout(
    request: Request,
    response: Response,
    db: DbSession,
    refresh_cookie: str | None = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
    csrf_cookie: str | None = Cookie(default=None, alias=CSRF_COOKIE_NAME),
) -> MessageResponse:
    """Revoke current refresh token and clear session + CSRF cookies."""
    verify_csrf_and_origin(
        request,
        csrf_cookie,
        require_double_submit=bool(refresh_cookie or csrf_cookie),
    )
    if refresh_cookie:
        row = db.scalar(
            select(RefreshToken).where(
                RefreshToken.token_hash == hash_opaque_token(refresh_cookie)
            )
        )
        if row is not None:
            row.revoked = True
            db.commit()
    response.delete_cookie(key=REFRESH_COOKIE_NAME, path="/api/auth")
    response.delete_cookie(key=CSRF_COOKIE_NAME, path="/")
    return MessageResponse(message="Logged out successfully.")


@router.post("/verify-email", response_model=MessageResponse)
@limiter.limit(settings.rate_limit_auth)
def verify_email(
    request: Request,
    payload: EmailVerifyRequest,
    db: DbSession,
) -> MessageResponse:
    """Verify a user's email address with a time-limited token."""
    token_hash = hash_opaque_token(payload.token.strip())
    user = db.scalar(select(User).where(User.verification_token_hash == token_hash))
    exp = _as_utc(user.verification_expires_at) if user else None
    if user is None or (exp is not None and exp < _utcnow()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired verification token.",
        )
    user.email_verified = True
    user.verification_token_hash = None
    user.verification_expires_at = None
    db.commit()
    return MessageResponse(message="Email verified successfully.")


@router.post("/resend-verification", response_model=MessageResponse)
@limiter.limit(settings.rate_limit_auth)
def resend_verification(
    request: Request,
    current_user: CurrentUser,
    db: DbSession,
) -> MessageResponse:
    """Re-issue an email verification token for the signed-in user."""
    if current_user.email_verified:
        return MessageResponse(message="Email is already verified.")
    token = generate_opaque_token(24)
    current_user.verification_token_hash = hash_opaque_token(token)
    current_user.verification_expires_at = _utcnow() + timedelta(hours=24)
    db.commit()
    send_auth_email(
        to_email=current_user.email,
        subject="Verify your AgroVision AI email",
        body=f"Use verification token: {token}",
        token=token,
    )
    return MessageResponse(message="Verification email sent.")


@router.post("/forgot-password", response_model=MessageResponse)
@limiter.limit(settings.rate_limit_auth)
def forgot_password(
    request: Request,
    payload: ForgotPasswordRequest,
    db: DbSession,
) -> MessageResponse:
    """Issue a single-use password reset token without enumerating whether an email exists."""
    normalized = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == normalized))
    if user is not None and user.is_active:
        raw_reset = generate_opaque_token(24)
        db.add(
            PasswordResetToken(
                user_id=user.id,
                token_hash=hash_opaque_token(raw_reset),
                expires_at=_utcnow() + timedelta(minutes=30),
                used=False,
            )
        )
        db.commit()
        send_auth_email(
            to_email=user.email,
            subject="AgroVision AI Password Reset",
            body=f"Use password reset token (valid 30 min): {raw_reset}",
            token=raw_reset,
        )
    return MessageResponse(
        message="If an account exists for that email, password reset instructions have been sent."
    )


@router.post("/reset-password", response_model=MessageResponse)
@limiter.limit(settings.rate_limit_auth)
def reset_password(
    request: Request,
    payload: ResetPasswordRequest,
    db: DbSession,
) -> MessageResponse:
    """Reset user password with a valid single-use reset token and revoke active refresh tokens."""
    token_hash = hash_opaque_token(payload.token.strip())
    reset_row = db.scalar(
        select(PasswordResetToken).where(PasswordResetToken.token_hash == token_hash)
    )
    exp = _as_utc(reset_row.expires_at) if reset_row else None
    if reset_row is None or reset_row.used or (exp is not None and exp < _utcnow()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired password reset token.",
        )

    user = db.get(User, reset_row.user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    user.hashed_password = hash_password(payload.new_password)
    user.token_version = int(getattr(user, "token_version", 1)) + 1
    reset_row.used = True
    # Revoke existing refresh sessions on password change
    active_tokens = db.scalars(
        select(RefreshToken).where(RefreshToken.user_id == user.id, RefreshToken.revoked.is_(False))
    ).all()
    for rt in active_tokens:
        rt.revoked = True
    db.commit()
    return MessageResponse(message="Password updated successfully. Please sign in.")


@router.get("/me", response_model=UserResponse)
def get_me(current_user: CurrentUser) -> UserResponse:
    """Return the authenticated user's profile."""
    return UserResponse.model_validate(current_user)
