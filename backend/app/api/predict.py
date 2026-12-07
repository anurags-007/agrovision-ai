"""Prediction service singleton and /api/predict endpoint with threadpool offload and storage."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from backend.app.config import settings
from backend.app.models.entities import PredictionRecord
from backend.app.schemas.api_schemas import (
    PredictionResponse,
    QualitySchema,
    RecommendationSchema,
    SeveritySchema,
    TopPredictionSchema,
)
from backend.app.services.recommendation_engine import (
    get_recommendation,
    normalize_lang,
)
from backend.app.services.security import CurrentUser, DbSession, limiter
from backend.app.services.storage import storage_service
from ml.inference.predictor import DiseasePredictor
from ml.preprocessing.image_utils import (
    InvalidImageError,
    detect_image_magic,
    validate_and_load_image,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Prediction"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_predictor_instance: DiseasePredictor | None = None
_predictor_lock = threading.Lock()


def get_predictor() -> DiseasePredictor:
    """Thread-safe lazy loader for the calibrated ONNX/PyTorch predictor."""
    global _predictor_instance
    if _predictor_instance is None:
        with _predictor_lock:
            if _predictor_instance is None:
                meta_path = Path(settings.model_metadata_path)
                model_path = Path(settings.model_path) if settings.model_path else None
                _predictor_instance = DiseasePredictor(
                    metadata_path=meta_path,
                    model_path=model_path if model_path and model_path.exists() else None,
                    confidence_threshold=settings.confidence_threshold,
                    entropy_threshold=settings.entropy_threshold,
                )
    return _predictor_instance


def reset_predictor_cache() -> None:
    """Allow tests or model reloads to clear the cached predictor."""
    global _predictor_instance
    with _predictor_lock:
        _predictor_instance = None


def _run_inference(raw_bytes: bytes):
    """Synchronous CPU inference executed in FastAPI AnyIO threadpool without duplicate JPEG decoding."""
    pil_img = validate_and_load_image(raw_bytes)
    predictor = get_predictor()
    result = predictor.predict(pil_img)

    overlay_bytes = None
    severity = result.severity
    if severity and severity.get("overlay_mask_base64"):
        b64_part = severity["overlay_mask_base64"].split(",", 1)[-1]
        try:
            overlay_bytes = base64.b64decode(b64_part)
        except ValueError:
            overlay_bytes = None
    return result, overlay_bytes


@router.post("/predict", response_model=PredictionResponse)
@limiter.limit(settings.rate_limit_predict)
async def predict_disease(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    current_user: CurrentUser,
    db: DbSession,
) -> PredictionResponse:
    """Validate uploaded leaf image, offload ML inference & storage to threadpool, and persist history."""
    if settings.enforce_email_verification and not current_user.email_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Email verification is required before running leaf scans.",
        )

    safe_name = Path(file.filename or "upload.jpg").name[:120]
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file extension. Allowed formats: JPG, JPEG, PNG, WEBP, BMP.",
        )

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid MIME type. Please upload an image file.",
        )

    max_bytes = settings.max_upload_bytes
    raw_bytes = await file.read(max_bytes + 1)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    if detect_image_magic(raw_bytes) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file signature. Upload a valid JPG, PNG, WEBP, or BMP image.",
        )

    try:
        result, overlay_bytes = await run_in_threadpool(_run_inference, raw_bytes)
        scan_uuid = uuid.uuid4().hex
        image_key = f"scans/{current_user.id}/{scan_uuid}{ext}"
        overlay_key = f"overlays/{current_user.id}/{scan_uuid}.png" if overlay_bytes else None

        save_tasks = [
            asyncio.to_thread(
                storage_service.save_bytes,
                image_key,
                raw_bytes,
                content_type=file.content_type or "image/jpeg",
            )
        ]
        if overlay_key is not None and overlay_bytes is not None:
            save_tasks.append(
                asyncio.to_thread(
                    storage_service.save_bytes,
                    overlay_key,
                    overlay_bytes,
                    content_type="image/png",
                )
            )
        await asyncio.gather(*save_tasks)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except FileNotFoundError:
        logger.exception("ML model artifacts are missing.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is not currently loaded on the server.",
        )
    except Exception:
        logger.exception("Unexpected inference failure.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process image at this time.",
        )

    lang_header = normalize_lang(request.headers.get("Accept-Language"))
    recommendation = (
        get_recommendation(result.label, lang=lang_header)
        if result.is_supported and result.label
        else None
    )
    severity = result.severity

    record = PredictionRecord(
        user_id=current_user.id,
        filename=safe_name,
        image_width=result.quality["width"],
        image_height=result.quality["height"],
        image_object_key=image_key,
        overlay_object_key=overlay_key,
        status=result.status,
        rejection_reason=result.rejection_reason,
        label=result.label,
        crop=result.crop,
        disease=result.disease,
        is_healthy=result.is_healthy,
        confidence_pct=result.confidence_pct,
        top_predictions_json=json.dumps(result.top_predictions),
        co_infections_json=json.dumps(result.co_infections),
        ood_diagnostics_json=json.dumps(result.ood_diagnostics) if result.ood_diagnostics else None,
        severity_category=severity["severity_category"] if severity else None,
        visible_damage_pct=severity["visible_damage_pct"] if severity else None,
        healthy_leaf_area_pct=severity["healthy_leaf_area_pct"] if severity else None,
        affected_leaf_area_pct=severity["affected_leaf_area_pct"] if severity else None,
        segmentation_method=severity["segmentation_method"] if severity else None,
        segmentation_confidence=severity["segmentation_confidence"] if severity else None,
        leaf_coverage_pct=severity["leaf_coverage_pct"] if severity else None,
        model_version=result.model_version,
    )
    db.add(record)
    try:
        db.commit()
    except Exception:
        db.rollback()
        storage_service.delete_key(image_key)
        storage_service.delete_key(overlay_key)
        raise
    db.refresh(record)

    return PredictionResponse(
        scan_id=record.id,
        filename=record.filename,
        is_supported=result.is_supported,
        status=result.status,
        rejection_reason=result.rejection_reason,
        label=result.label,
        crop=result.crop,
        disease=result.disease,
        is_healthy=result.is_healthy,
        confidence_pct=result.confidence_pct,
        top_predictions=[TopPredictionSchema(**p) for p in result.top_predictions],
        co_infections=[TopPredictionSchema(**p) for p in result.co_infections],
        severity=SeveritySchema(**severity) if severity else None,
        saliency_map_base64=result.saliency_map_base64,
        quality=QualitySchema(**result.quality),
        ood_diagnostics=result.ood_diagnostics,
        recommendations=RecommendationSchema(**recommendation) if recommendation else None,
        has_saved_image=bool(image_key),
        has_saved_overlay=bool(overlay_key),
        review_status=record.review_status,
        reviewed_by_user_id=record.reviewed_by_user_id,
        reviewed_at=record.reviewed_at,
        agronomist_diagnosis=record.agronomist_diagnosis,
        agronomist_notes=record.agronomist_notes,
        model_version=result.model_version,
        created_at=record.created_at,
    )
