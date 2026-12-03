"""Catalog endpoints listing supported crops and disease recommendation knowledge base."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from backend.app.schemas.api_schemas import CropSummary, RecommendationSchema
from backend.app.services.recommendation_engine import (
    list_all_diseases,
    list_supported_crops,
)

router = APIRouter(tags=["Catalog"])


def _resolve_lang(request: Request, lang: str | None) -> str:
    return lang or request.headers.get("Accept-Language", "en").split(",")[0].split("-")[0].lower()


@router.get("/crops", response_model=list[CropSummary])
def get_crops(
    request: Request,
    lang: str | None = Query(default=None, pattern="^(en|hi|mr)$"),
    active_only: bool = Query(default=False),
) -> list[CropSummary]:
    """List supported crops and whether each is active in the loaded model checkpoint."""
    return [
        CropSummary(**c)
        for c in list_supported_crops(lang=_resolve_lang(request, lang), active_only=active_only)
    ]


@router.get("/diseases", response_model=list[RecommendationSchema])
def get_diseases(
    request: Request,
    lang: str | None = Query(default=None, pattern="^(en|hi|mr)$"),
    active_only: bool = Query(default=False),
) -> list[RecommendationSchema]:
    """List supported diseases with verified agricultural guidance and active/coming-soon gating."""
    return [
        RecommendationSchema(**d)
        for d in list_all_diseases(lang=_resolve_lang(request, lang), active_only=active_only)
    ]
