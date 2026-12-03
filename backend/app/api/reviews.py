"""Agronomist scan-review workflow endpoints (queue & expert verification/override)."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import desc, func, select

from backend.app.api.history import _serialize_record
from backend.app.models.entities import PredictionRecord
from backend.app.schemas.api_schemas import (
    HistoryItemResponse,
    HistoryListResponse,
    ReviewSubmitRequest,
)
from backend.app.services.security import DbSession, ReviewerUser

router = APIRouter(prefix="/reviews", tags=["Agronomist Reviews"])


@router.get("/queue", response_model=HistoryListResponse)
def list_review_queue(
    _: ReviewerUser,
    db: DbSession,
    review_status: str | None = Query(
        default="pending_review", pattern="^(pending_review|verified|overridden|all)$"
    ),
    max_confidence: float | None = Query(default=None, ge=0.0, le=100.0),
    severity: str | None = Query(default=None, max_length=40),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
) -> HistoryListResponse:
    """Return SQL-paginated scans queued for agronomist verification or override."""
    filters = []
    if review_status and review_status != "all":
        filters.append(PredictionRecord.review_status == review_status)
    if max_confidence is not None:
        filters.append(PredictionRecord.confidence_pct <= max_confidence)
    if severity:
        filters.append(PredictionRecord.severity_category == severity)

    total = int(db.scalar(select(func.count(PredictionRecord.id)).where(*filters)) or 0)
    offset = (page - 1) * page_size
    rows = db.scalars(
        select(PredictionRecord)
        .where(*filters)
        .order_by(desc(PredictionRecord.created_at), desc(PredictionRecord.id))
        .offset(offset)
        .limit(page_size)
    ).all()

    return HistoryListResponse(
        total=total,
        items=[_serialize_record(r, include_recommendations=False) for r in rows],
    )


@router.post("/{prediction_id}", response_model=HistoryItemResponse)
def submit_scan_review(
    prediction_id: int,
    payload: ReviewSubmitRequest,
    reviewer: ReviewerUser,
    db: DbSession,
) -> HistoryItemResponse:
    """Verify an AI diagnosis or record an agronomist diagnosis override with expert notes."""
    record = db.get(PredictionRecord, prediction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scan record not found.",
        )

    cleaned_diagnosis = (
        payload.agronomist_diagnosis.strip() if payload.agronomist_diagnosis else None
    )
    if payload.review_status == "overridden" and not cleaned_diagnosis:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Agronomist diagnosis is required when overriding an AI prediction.",
        )

    record.review_status = payload.review_status
    record.reviewed_by_user_id = reviewer.id
    record.reviewed_at = datetime.now(UTC)
    record.agronomist_diagnosis = (
        cleaned_diagnosis
        if payload.review_status == "overridden"
        else (cleaned_diagnosis or record.label or record.disease)
    )
    record.agronomist_notes = payload.agronomist_notes.strip() if payload.agronomist_notes else None
    db.commit()
    db.refresh(record)
    return _serialize_record(record, include_recommendations=True)
