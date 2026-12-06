"""ORM models for AgroVision AI users, auth lifecycle tokens, and leaf scan history."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="farmer", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    token_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
    email_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    verification_token_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    verification_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    predictions: Mapped[list[PredictionRecord]] = relationship(
        "PredictionRecord",
        back_populates="user",
        foreign_keys="PredictionRecord.user_id",
        cascade="all, delete-orphan",
    )
    refresh_tokens: Mapped[list[RefreshToken]] = relationship(
        "RefreshToken", back_populates="user", cascade="all, delete-orphan"
    )


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[User] = relationship("User", back_populates="refresh_tokens")


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class PredictionRecord(Base):
    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    image_object_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    overlay_object_key: Mapped[str | None] = mapped_column(String(255), nullable=True)

    status: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    label: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    crop: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    disease: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    is_healthy: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    confidence_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    top_predictions_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    severity_category: Mapped[str | None] = mapped_column(String(40), nullable=True)
    visible_damage_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    healthy_leaf_area_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    affected_leaf_area_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    segmentation_method: Mapped[str | None] = mapped_column(String(40), nullable=True)
    segmentation_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    leaf_coverage_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    co_infections_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    ood_diagnostics_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    review_status: Mapped[str] = mapped_column(
        String(32), default="pending_review", server_default="pending_review", nullable=False, index=True
    )
    reviewed_by_user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    agronomist_diagnosis: Mapped[str | None] = mapped_column(String(160), nullable=True)
    agronomist_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    model_version: Mapped[str] = mapped_column(String(80), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True, nullable=False
    )

    user: Mapped[User] = relationship(
        "User", back_populates="predictions", foreign_keys=[user_id]
    )
    reviewer: Mapped[User | None] = relationship("User", foreign_keys=[reviewed_by_user_id])

    __table_args__ = (
        Index("ix_prediction_records_user_created", "user_id", "created_at"),
        Index("ix_prediction_records_review_created", "review_status", "created_at"),
    )
