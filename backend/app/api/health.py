"""Health check endpoint verifying DB, Redis, MinIO/local storage, and ML runtime telemetry."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.predict import get_predictor
from backend.app.config import settings
from backend.app.schemas.api_schemas import HealthResponse
from backend.app.services.security import DbSession
from backend.app.services.storage import storage_service

router = APIRouter(tags=["Health"])


def _check_redis() -> str:
    if not settings.redis_url:
        return "fallback_memory"
    try:
        import redis
        from redis.exceptions import RedisError
    except ImportError:
        return "error"
    try:
        with redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1) as client:
            return "ok" if client.ping() else "error"
    except (RedisError, OSError, ValueError, RuntimeError):
        return "error"


def _check_storage() -> tuple[str, str]:
    configured = settings.storage_backend.lower().strip()
    if configured == "minio":
        if storage_service._minio_client is None:
            return "error", "minio"
        try:
            from minio.error import MinioException
            from urllib3.exceptions import HTTPError
        except ImportError:
            return "error", "minio"
        try:
            ok = storage_service._minio_client.bucket_exists(settings.minio_bucket)
            return ("ok" if ok else "error"), "minio"
        except (MinioException, HTTPError, OSError, RuntimeError, ValueError):
            return "error", "minio"

    try:
        storage_service.local_root.mkdir(parents=True, exist_ok=True)
        return ("ok" if storage_service.local_root.exists() else "error"), "local"
    except OSError:
        return "error", "local"


@router.get("/health", response_model=HealthResponse)
def health_check(response: Response, db: DbSession) -> HealthResponse:
    """Return service health, DB/Redis/Storage telemetry, and ML runtime status."""
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        db_status = "error"

    redis_status = _check_redis()
    storage_status, active_storage_backend = _check_storage()

    model_loaded = False
    model_version = None
    supported_classes = 0
    model_dir = (
        Path(settings.model_path).parent
        if settings.model_path
        else Path(settings.model_metadata_path).parent
    )
    ml_runtime: dict = {
        "loaded": False,
        "arch": None,
        "model_version": None,
        "runtime_backend": None,
        "supported_classes": 0,
        "leaf_detector_mode": None,
        "severity_mode": (
            "learned_unet_onnx"
            if (model_dir / "severity_unet.onnx").exists()
            else (
                "learned_unet"
                if (model_dir / "severity_unet.pt").exists()
                else "opencv_hsv_fallback"
            )
        ),
    }
    try:
        predictor = get_predictor()
        model_loaded = True
        model_version = predictor.model_version
        supported_classes = len(predictor.labels)
        ml_runtime.update(
            {
                "loaded": True,
                "arch": predictor.arch,
                "model_version": predictor.model_version,
                "runtime_backend": predictor.runtime_backend,
                "supported_classes": supported_classes,
                "leaf_detector_mode": predictor.leaf_filter.mode,
            }
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError):
        model_loaded = False

    critical_ok = (
        db_status == "ok"
        and storage_status == "ok"
        and (redis_status in {"ok", "fallback_memory"})
    )
    if not critical_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    overall = "healthy" if (critical_ok and model_loaded) else "degraded"

    return HealthResponse(
        status=overall,
        database=db_status,
        redis=redis_status,
        storage=storage_status,
        storage_backend=active_storage_backend,
        model_loaded=model_loaded,
        model_version=model_version,
        supported_classes=supported_classes,
        ml_runtime=ml_runtime,
    )
