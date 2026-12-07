"""User scan history (SQL paginated), image/overlay streaming, PDF/CSV export, bulk delete, and SQL analytics."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from fpdf import FPDF
from sqlalchemy import case, desc, func, or_, select
from sqlalchemy.orm import Session

from backend.app.models.entities import PredictionRecord, User
from backend.app.schemas.api_schemas import (
    AnalyticsResponse,
    BulkDeleteRequest,
    HistoryItemResponse,
    HistoryListResponse,
    MessageResponse,
    RecommendationSchema,
    TopPredictionSchema,
)
from backend.app.services.recommendation_engine import (
    get_recommendation,
    normalize_lang,
)
from backend.app.services.security import CurrentUser, DbSession
from backend.app.services.storage import storage_service

router = APIRouter(tags=["History & Analytics"])
FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
FONT_LATIN_PATH = FONT_DIR / "NotoSans-Regular.ttf"
FONT_DEVA_PATH = FONT_DIR / "NotoSansDevanagari-Regular.ttf"

_PDF_LABELS = {
    "en": {
        "title": "AgroVision AI - Crop Leaf Diagnostic Report",
        "diagnosis": "Diagnosis",
        "unsupported": "Diagnosis: Unsupported or Low-Quality Image",
        "confidence": "Calibrated Confidence",
        "severity": "Severity Estimate",
        "symptoms": "Symptoms",
        "prevention": "Prevention Methods",
        "cultural": "Cultural Controls",
        "treatment": "IPM & Treatment Guidance",
    },
    "hi": {
        "title": "AgroVision AI - फसल पत्ती रोग निदान रिपोर्ट",
        "diagnosis": "निदान",
        "unsupported": "निदान: असमर्थित या कम गुणवत्ता वाली छवि",
        "confidence": "कैलिब्रेटेड विश्वास स्तर",
        "severity": "रोग गंभीरता अनुमान",
        "symptoms": "प्रमुख लक्षण",
        "prevention": "रोकथाम के उपाय",
        "cultural": "कृषि एवं सस्य प्रबंधन",
        "treatment": "IPM एवं उपचार मार्गदर्शन",
    },
    "mr": {
        "title": "AgroVision AI - पीक पान रोग निदान अहवाल",
        "diagnosis": "निदान",
        "unsupported": "निदान: असमर्थित किंवा कमी गुणवत्तेची प्रतिमा",
        "confidence": "कॅलिब्रेटेड विश्वास पातळी",
        "severity": "रोग तीव्रता अंदाज",
        "symptoms": "लक्षणे",
        "prevention": "प्रतिबंधात्मक उपाय",
        "cultural": "पीक व्यवस्थापन व स्वच्छता",
        "treatment": "IPM व उपचार मार्गदर्शन",
    },
}


def _parse_json_list(raw: str | None) -> list[dict]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _parse_json_dict(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _serialize_record(
    record: PredictionRecord,
    include_recommendations: bool = False,
    lang: str = "en",
) -> HistoryItemResponse:
    top_preds = _parse_json_list(record.top_predictions_json)
    co_infs = _parse_json_list(getattr(record, "co_infections_json", "[]"))
    ood_diag = _parse_json_dict(getattr(record, "ood_diagnostics_json", None))

    rec = None
    if include_recommendations and record.label and record.status == "predicted":
        rec = get_recommendation(record.label, lang=lang)

    return HistoryItemResponse(
        id=record.id,
        filename=record.filename,
        status=record.status,
        rejection_reason=record.rejection_reason,
        label=record.label,
        crop=record.crop,
        disease=record.disease,
        is_healthy=record.is_healthy,
        confidence_pct=record.confidence_pct,
        top_predictions=[TopPredictionSchema(**p) for p in top_preds],
        co_infections=[TopPredictionSchema(**p) for p in co_infs],
        severity_category=record.severity_category,
        visible_damage_pct=record.visible_damage_pct,
        healthy_leaf_area_pct=record.healthy_leaf_area_pct,
        affected_leaf_area_pct=record.affected_leaf_area_pct,
        segmentation_method=getattr(record, "segmentation_method", None),
        segmentation_confidence=getattr(record, "segmentation_confidence", None),
        leaf_coverage_pct=getattr(record, "leaf_coverage_pct", None),
        ood_diagnostics=ood_diag,
        has_saved_image=bool(record.image_object_key),
        has_saved_overlay=bool(record.overlay_object_key),
        review_status=getattr(record, "review_status", "pending_review"),
        reviewed_by_user_id=getattr(record, "reviewed_by_user_id", None),
        reviewed_at=getattr(record, "reviewed_at", None),
        agronomist_diagnosis=getattr(record, "agronomist_diagnosis", None),
        agronomist_notes=getattr(record, "agronomist_notes", None),
        model_version=record.model_version,
        created_at=record.created_at,
        recommendations=RecommendationSchema(**rec) if rec else None,
    )


def _get_owned_record(
    scan_id: int,
    current_user: User,
    db: Session,
    allow_reviewer: bool = False,
) -> PredictionRecord:
    record = db.get(PredictionRecord, scan_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scan record not found.",
        )
    allowed_roles = {"admin", "agronomist"} if allow_reviewer else {"admin"}
    if record.user_id != current_user.id and current_user.role not in allowed_roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this scan record.",
        )
    return record


def _safe_pdf_text(text: str, unicode_ready: bool) -> str:
    if unicode_ready:
        return text
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _sanitize_csv_cell(value: object) -> str | int | float:
    """Neutralize spreadsheet formula injection payloads (=, +, -, @, tab, CR)."""
    if isinstance(value, (int, float)):
        return value
    s = "" if value is None else str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{s}"
    return s


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    current_user: CurrentUser,
    db: DbSession,
    q: str | None = Query(default=None, max_length=100),
    crop: str | None = Query(default=None, max_length=80),
    status_filter: str | None = Query(default=None, alias="status", max_length=40),
    health: str | None = Query(default=None, pattern="^(healthy|diseased)$"),
    page: int | None = Query(default=None, ge=1),
    page_size: int | None = Query(default=None, ge=1, le=200),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> HistoryListResponse:
    """Return SQL-paginated scan history belonging to the authenticated user (or all scans if admin)."""
    filters = []
    if current_user.role != "admin":
        filters.append(PredictionRecord.user_id == current_user.id)

    if q:
        pattern = f"%{q.strip()}%"
        filters.append(
            or_(
                PredictionRecord.crop.ilike(pattern),
                PredictionRecord.disease.ilike(pattern),
                PredictionRecord.filename.ilike(pattern),
            )
        )
    if crop:
        filters.append(PredictionRecord.crop == crop)
    if status_filter:
        filters.append(PredictionRecord.status == status_filter)
    if health == "healthy":
        filters.append(PredictionRecord.is_healthy.is_(True))
    elif health == "diseased":
        filters.append(PredictionRecord.is_healthy.is_(False))

    effective_limit = page_size if page_size is not None else limit
    effective_offset = ((page - 1) * effective_limit) if page is not None else offset

    count_stmt = select(func.count(PredictionRecord.id)).where(*filters)
    total = int(db.scalar(count_stmt) or 0)

    data_stmt = (
        select(PredictionRecord)
        .where(*filters)
        .order_by(desc(PredictionRecord.created_at), desc(PredictionRecord.id))
        .offset(effective_offset)
        .limit(effective_limit)
    )
    paged = db.scalars(data_stmt).all()

    return HistoryListResponse(
        total=total,
        items=[_serialize_record(r, include_recommendations=False) for r in paged],
    )


@router.get("/history/export/csv")
def export_history_csv(
    current_user: CurrentUser,
    db: DbSession,
):
    """Stream the authenticated user's scan history as a formula-safe downloadable CSV."""
    stmt = select(PredictionRecord)
    if current_user.role != "admin":
        stmt = stmt.where(PredictionRecord.user_id == current_user.id)
    ordered_stmt = stmt.order_by(desc(PredictionRecord.created_at))

    def _row_generator():
        line_buf = io.StringIO()
        writer = csv.writer(line_buf)
        writer.writerow(
            [
                "Scan ID",
                "Date (UTC)",
                "Filename",
                "Status",
                "Crop",
                "Disease",
                "Healthy",
                "Confidence (%)",
                "Severity Category",
                "Visible Damage (%)",
                "Segmentation Method",
                "Model Version",
            ]
        )
        yield line_buf.getvalue()
        line_buf.seek(0)
        line_buf.truncate(0)

        for r in db.scalars(ordered_stmt.execution_options(yield_per=200)):
            writer.writerow(
                [
                    r.id,
                    _sanitize_csv_cell(r.created_at.isoformat()),
                    _sanitize_csv_cell(r.filename),
                    _sanitize_csv_cell(r.status),
                    _sanitize_csv_cell(r.crop or ""),
                    _sanitize_csv_cell(r.disease or ""),
                    r.is_healthy if r.is_healthy is not None else "",
                    round(r.confidence_pct, 2),
                    _sanitize_csv_cell(r.severity_category or ""),
                    r.visible_damage_pct if r.visible_damage_pct is not None else "",
                    _sanitize_csv_cell(getattr(r, "segmentation_method", None) or ""),
                    _sanitize_csv_cell(r.model_version),
                ]
            )
            yield line_buf.getvalue()
            line_buf.seek(0)
            line_buf.truncate(0)

    return StreamingResponse(
        _row_generator(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="agrovision_scan_history.csv"'},
    )


@router.delete("/history/bulk", response_model=MessageResponse)
def bulk_delete_history(
    payload: BulkDeleteRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> MessageResponse:
    """Batch-delete owned scan records in a single DB transaction + storage cleanup."""
    stmt = select(PredictionRecord).where(PredictionRecord.id.in_(payload.ids))
    if current_user.role != "admin":
        stmt = stmt.where(PredictionRecord.user_id == current_user.id)
    records = db.scalars(stmt).all()

    if not records:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No matching owned scan records found for deletion.",
        )

    keys_to_delete: list[str] = []
    for rec in records:
        if rec.image_object_key:
            keys_to_delete.append(rec.image_object_key)
        if rec.overlay_object_key:
            keys_to_delete.append(rec.overlay_object_key)
        db.delete(rec)

    db.commit()
    for key in keys_to_delete:
        storage_service.delete_key(key)

    return MessageResponse(message=f"Deleted {len(records)} scan record(s).")


@router.get("/history/{scan_id}", response_model=HistoryItemResponse)
def get_history_detail(
    scan_id: int,
    request: Request,
    current_user: CurrentUser,
    db: DbSession,
    lang: str | None = Query(default=None, pattern="^(en|hi|mr)$"),
) -> HistoryItemResponse:
    """Retrieve a single scan record with full recommendations, enforcing user ownership."""
    record = _get_owned_record(scan_id, current_user, db, allow_reviewer=True)
    resolved_lang = normalize_lang(lang or request.headers.get("Accept-Language"))
    return _serialize_record(record, include_recommendations=True, lang=resolved_lang)


@router.get("/history/{scan_id}/image")
def get_history_image(
    scan_id: int,
    current_user: CurrentUser,
    db: DbSession,
) -> Response:
    """Stream the stored leaf photograph for an owned scan."""
    record = _get_owned_record(scan_id, current_user, db, allow_reviewer=True)
    data = storage_service.load_bytes(record.image_object_key)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image asset not found.")
    media = "image/png" if (record.image_object_key or "").endswith(".png") else "image/jpeg"
    return Response(content=data, media_type=media)


@router.get("/history/{scan_id}/overlay")
def get_history_overlay(
    scan_id: int,
    current_user: CurrentUser,
    db: DbSession,
) -> Response:
    """Stream the stored lesion segmentation overlay PNG for an owned scan."""
    record = _get_owned_record(scan_id, current_user, db, allow_reviewer=True)
    data = storage_service.load_bytes(record.overlay_object_key)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Overlay asset not found.")
    return Response(content=data, media_type="image/png")


@router.get("/history/{scan_id}/report.pdf")
def export_scan_pdf(
    scan_id: int,
    request: Request,
    current_user: CurrentUser,
    db: DbSession,
    lang: str | None = Query(default=None, pattern="^(en|hi|mr)$"),
) -> Response:
    """Generate a branded Unicode PDF diagnostic report for a scan."""
    record = _get_owned_record(scan_id, current_user, db, allow_reviewer=True)
    resolved_lang = normalize_lang(lang or request.headers.get("Accept-Language"))
    rec = get_recommendation(record.label, lang=resolved_lang) if record.label else None

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    unicode_ready = False
    font_family = "Helvetica"
    if FONT_DEVA_PATH.exists():
        try:
            pdf.add_font("NotoDeva", "", str(FONT_DEVA_PATH))
            pdf.add_font("NotoDeva", "B", str(FONT_DEVA_PATH))
            if FONT_LATIN_PATH.exists():
                pdf.add_font("NotoSans", "", str(FONT_LATIN_PATH))
                pdf.add_font("NotoSans", "B", str(FONT_LATIN_PATH))
                font_family = "NotoSans"
                pdf.set_fallback_fonts(["NotoDeva"])
            else:
                font_family = "NotoDeva"
            unicode_ready = True
        except (OSError, ValueError, RuntimeError):
            font_family = "Helvetica"
            unicode_ready = False

    labels_i18n = _PDF_LABELS.get(resolved_lang, _PDF_LABELS["en"])

    pdf.set_font(font_family, "B", 18)
    pdf.set_text_color(22, 101, 52)
    pdf.cell(pdf.epw, 10, _safe_pdf_text(labels_i18n["title"], unicode_ready), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_family, "", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        pdf.epw,
        6,
        _safe_pdf_text(
            f"Scan #{record.id} | File: {record.filename} | Date: {record.created_at.strftime('%Y-%m-%d %H:%M UTC')}",
            unicode_ready,
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    y_cursor = pdf.get_y()
    img_bytes = storage_service.load_bytes(record.image_object_key)
    ov_bytes = storage_service.load_bytes(record.overlay_object_key)
    if img_bytes:
        with io.BytesIO(img_bytes) as img_buf:
            pdf.image(img_buf, x=12, y=y_cursor, w=50)
    if ov_bytes:
        with io.BytesIO(ov_bytes) as ov_buf:
            pdf.image(ov_buf, x=68, y=y_cursor, w=50)
    if img_bytes or ov_bytes:
        pdf.set_y(y_cursor + 54)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font(font_family, "B", 13)
    crop_disp = rec["crop"] if rec else (record.crop or "")
    disease_disp = rec["disease"] if rec else (record.disease or "")
    title_line = (
        f"{labels_i18n['diagnosis']}: {crop_disp} - {disease_disp}"
        if record.status == "predicted"
        else labels_i18n["unsupported"]
    )
    pdf.cell(pdf.epw, 8, _safe_pdf_text(title_line, unicode_ready), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_family, "", 11)
    pdf.cell(
        pdf.epw,
        7,
        _safe_pdf_text(
            f"{labels_i18n['confidence']}: {record.confidence_pct:.1f}% | Model: {record.model_version}",
            unicode_ready,
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    if record.severity_category:
        pdf.cell(
            pdf.epw,
            7,
            _safe_pdf_text(
                f"{labels_i18n['severity']}: {record.severity_category} "
                f"(Healthy: {(record.healthy_leaf_area_pct or 0.0):.1f}%, "
                f"Affected: {(record.affected_leaf_area_pct or 0.0):.1f}%)",
                unicode_ready,
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
    pdf.ln(3)

    if rec:
        for heading, items in [
            (labels_i18n["symptoms"], rec["symptoms"]),
            (labels_i18n["prevention"], rec["prevention_methods"]),
            (labels_i18n["cultural"], rec["cultural_controls"]),
            (labels_i18n["treatment"], rec["ipm_recommendations"] + rec["treatment_options"]),
        ]:
            pdf.set_x(pdf.l_margin)
            pdf.set_font(font_family, "B", 11)
            pdf.cell(pdf.epw, 7, _safe_pdf_text(heading, unicode_ready), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font(font_family, "", 10)
            for item in items:
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(
                    pdf.epw, 5.5, _safe_pdf_text(f"- {item}", unicode_ready), new_x="LMARGIN", new_y="NEXT"
                )
            pdf.ln(2)
        pdf.set_x(pdf.l_margin)
        pdf.set_font(font_family, "", 9)
        pdf.multi_cell(
            pdf.epw, 5, _safe_pdf_text(rec["disclaimer"], unicode_ready), new_x="LMARGIN", new_y="NEXT"
        )

    pdf_bytes = bytes(pdf.output())
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="agrovision_scan_{record.id}.pdf"'},
    )


@router.delete("/history/{scan_id}", response_model=MessageResponse)
def delete_history_scan(
    scan_id: int,
    current_user: CurrentUser,
    db: DbSession,
) -> MessageResponse:
    """Delete a scan record and clean up stored leaf image & overlay objects."""
    record = _get_owned_record(scan_id, current_user, db)
    storage_service.delete_key(record.image_object_key)
    storage_service.delete_key(record.overlay_object_key)
    db.delete(record)
    db.commit()
    return MessageResponse(message=f"Scan #{scan_id} deleted.")


@router.get("/analytics", response_model=AnalyticsResponse)
def get_analytics(
    current_user: CurrentUser,
    db: DbSession,
) -> AnalyticsResponse:
    """Aggregate scan counts, health breakdown, and crop/disease distributions via SQL."""
    owner_filter = [] if current_user.role == "admin" else [PredictionRecord.user_id == current_user.id]

    summary_row = db.execute(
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
            ).label("healthy_count"),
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
            ).label("diseased_count"),
            func.coalesce(
                func.avg(
                    case(
                        (PredictionRecord.status == "predicted", PredictionRecord.confidence_pct),
                        else_=None,
                    )
                ),
                0.0,
            ).label("avg_conf"),
        ).where(*owner_filter)
    ).one()

    total_scans = int(summary_row.total_scans or 0)
    supported_scans = int(summary_row.supported_scans or 0)

    crop_disease_rows = db.execute(
        select(
            PredictionRecord.crop,
            PredictionRecord.disease,
            func.count(PredictionRecord.id).label("cnt"),
        )
        .where(*owner_filter, PredictionRecord.status == "predicted")
        .group_by(PredictionRecord.crop, PredictionRecord.disease)
        .order_by(desc("cnt"))
    ).all()

    crop_totals: dict[str, int] = {}
    by_disease: list[dict] = []
    for row in crop_disease_rows:
        cnt = int(row.cnt)
        if row.crop is not None:
            crop_totals[row.crop] = crop_totals.get(row.crop, 0) + cnt
            if row.disease is not None:
                by_disease.append({"name": f"{row.crop} — {row.disease}", "count": cnt})

    by_crop = [
        {"name": crop_name, "count": cnt}
        for crop_name, cnt in sorted(crop_totals.items(), key=lambda x: x[1], reverse=True)
    ]

    severity_rows = db.execute(
        select(PredictionRecord.severity_category, func.count(PredictionRecord.id).label("cnt"))
        .where(
            *owner_filter,
            PredictionRecord.status == "predicted",
            PredictionRecord.severity_category.is_not(None),
        )
        .group_by(PredictionRecord.severity_category)
        .order_by(desc("cnt"))
    ).all()

    recent_rows = db.scalars(
        select(PredictionRecord)
        .where(*owner_filter)
        .order_by(desc(PredictionRecord.created_at), desc(PredictionRecord.id))
        .limit(8)
    ).all()

    return AnalyticsResponse(
        total_scans=total_scans,
        supported_scans=supported_scans,
        rejected_scans=total_scans - supported_scans,
        healthy_count=int(summary_row.healthy_count or 0),
        diseased_count=int(summary_row.diseased_count or 0),
        average_confidence_pct=round(float(summary_row.avg_conf or 0.0), 2),
        by_crop=by_crop,
        by_disease=by_disease,
        by_severity=[
            {"name": row.severity_category, "count": int(row.cnt)} for row in severity_rows
        ],
        recent_scans=[_serialize_record(r, include_recommendations=False) for r in recent_rows],
    )
