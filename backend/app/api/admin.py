"""Admin dashboard endpoints: user management, SQL-aggregated stats, model & confusion matrix telemetry."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import case, desc, func, select

from backend.app.config import settings
from backend.app.models.entities import PredictionRecord, User
from backend.app.schemas.api_schemas import AdminUserUpdate, UserResponse
from backend.app.services.security import AdminUser, DbSession

router = APIRouter(prefix="/admin", tags=["Administration"])


def _read_json_safe(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None


@router.get("/users", response_model=list[UserResponse])
def list_users(
    _: AdminUser,
    db: DbSession,
) -> list[UserResponse]:
    """List all registered user accounts (admin only)."""
    users = db.scalars(select(User).order_by(desc(User.created_at))).all()
    return [UserResponse.model_validate(u) for u in users]


@router.patch("/users/{user_id}", response_model=UserResponse)
def update_user(
    user_id: int,
    payload: AdminUserUpdate,
    admin_user: AdminUser,
    db: DbSession,
) -> UserResponse:
    """Update a user's active status or role (admin only)."""
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    if user.id == admin_user.id and payload.is_active is False:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot deactivate their own active session.",
        )
    if payload.role is not None:
        user.role = payload.role
    if payload.is_active is not None:
        user.is_active = payload.is_active
    db.commit()
    db.refresh(user)
    return UserResponse.model_validate(user)


@router.get("/confusion-matrix")
def get_confusion_matrix_image(
    _: AdminUser,
) -> Response:
    """Stream the active model's evaluated confusion matrix PNG heatmap."""
    meta_dir = Path(settings.model_metadata_path).parent
    model_meta = _read_json_safe(Path(settings.model_metadata_path))
    arch = model_meta.get("arch", "mobilenet_v3_large") if model_meta else "mobilenet_v3_large"
    cm_path = meta_dir / f"confusion_matrix_{arch}.png"
    if not cm_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Confusion matrix not found.")
    return Response(content=cm_path.read_bytes(), media_type="image/png")


@router.get("/overview")
def admin_overview(
    _: AdminUser,
    db: DbSession,
) -> dict:
    """Return SQL-aggregated global system metrics, ML evaluation summary, per-class F1, and dataset info."""
    user_row = db.execute(
        select(
            func.count(User.id).label("total_users"),
            func.coalesce(func.sum(case((User.is_active.is_(True), 1), else_=0)), 0).label("active_users"),
            func.coalesce(func.sum(case((User.role == "admin", 1), else_=0)), 0).label("admin_users"),
        )
    ).one()

    pred_row = db.execute(
        select(
            func.count(PredictionRecord.id).label("total_scans"),
            func.coalesce(
                func.sum(case((PredictionRecord.status == "predicted", 1), else_=0)), 0
            ).label("supported_scans"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (PredictionRecord.status == "predicted")
                            & (PredictionRecord.is_healthy.is_(True)),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("healthy_scans"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (PredictionRecord.status == "predicted")
                            & (PredictionRecord.is_healthy.is_(False)),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("diseased_scans"),
        )
    ).one()

    meta_path = Path(settings.model_metadata_path)
    model_meta = _read_json_safe(meta_path)
    dataset_report = _read_json_safe(Path(settings.dataset_report_path))
    ood_bench = _read_json_safe(meta_path.parent / "ood_benchmark.json")
    arch = model_meta.get("arch") if model_meta else None
    eval_report = _read_json_safe(meta_path.parent / f"evaluation_{arch}.json") if arch else None

    total_scans = int(pred_row.total_scans or 0)
    supported_scans = int(pred_row.supported_scans or 0)

    return {
        "user_stats": {
            "total_users": int(user_row.total_users or 0),
            "active_users": int(user_row.active_users or 0),
            "admin_users": int(user_row.admin_users or 0),
        },
        "prediction_stats": {
            "total_scans": total_scans,
            "supported_scans": supported_scans,
            "rejected_scans": total_scans - supported_scans,
            "healthy_scans": int(pred_row.healthy_scans or 0),
            "diseased_scans": int(pred_row.diseased_scans or 0),
        },
        "model_info": {
            "model_version": model_meta.get("model_version") if model_meta else None,
            "arch": arch,
            "temperature": model_meta.get("temperature") if model_meta else None,
            "confidence_threshold": model_meta.get("confidence_threshold") if model_meta else None,
            "entropy_threshold": model_meta.get("entropy_threshold") if model_meta else None,
            "test_metrics": model_meta.get("test_metrics") if model_meta else None,
            "per_class": eval_report.get("per_class") if eval_report else None,
            "has_confusion_matrix": bool(arch and (meta_path.parent / f"confusion_matrix_{arch}.png").exists()),
            "ood_benchmark": ood_bench,
            "supported_classes": len(model_meta.get("labels", [])) if model_meta else 0,
        },
        "dataset_info": {
            "dataset_version": dataset_report.get("dataset_version") if dataset_report else None,
            "total_images": dataset_report.get("total_images") if dataset_report else None,
            "split_totals": dataset_report.get("split_totals") if dataset_report else None,
            "corrupted_images_removed": (
                dataset_report.get("corrupted_images_removed") if dataset_report else None
            ),
            "leakage_verified_zero_overlap": (
                dataset_report.get("leakage_verified_zero_overlap") if dataset_report else None
            ),
        },
    }
