"""Pydantic v2 request and response schemas for AgroVision AI REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class EmailVerifyRequest(BaseModel):
    token: str = Field(min_length=10, max_length=256)


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=10, max_length=256)
    new_password: str = Field(min_length=8, max_length=128)


class MessageResponse(BaseModel):
    message: str


class UserResponse(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool
    email_verified: bool = False
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class AdminUserUpdate(BaseModel):
    role: Literal["farmer", "agronomist", "admin"] | None = None
    is_active: bool | None = None


class BulkDeleteRequest(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=200)


class TopPredictionSchema(BaseModel):
    label: str
    crop: str
    disease: str
    is_healthy: bool
    confidence_pct: float


class SeveritySchema(BaseModel):
    healthy_leaf_area_pct: float
    affected_leaf_area_pct: float
    visible_damage_pct: float
    severity_category: str
    leaf_coverage_pct: float
    segmentation_method: str = "opencv_hsv_fallback"
    segmentation_confidence: float = 0.0
    overlay_mask_base64: str | None = None
    is_experimental: bool = True
    disclaimer: str


class QualitySchema(BaseModel):
    width: int
    height: int
    laplacian_variance: float
    mean_brightness: float
    std_brightness: float
    plant_pixel_ratio: float
    is_acceptable: bool
    rejection_reason: str | None = None


class RecommendationSchema(BaseModel):
    label: str
    crop: str
    disease: str
    is_healthy: bool
    description: str
    symptoms: list[str]
    possible_causes: list[str]
    prevention_methods: list[str]
    cultural_controls: list[str]
    ipm_recommendations: list[str]
    treatment_options: list[str]
    suitable_practices: list[str]
    sources: list[str]
    disclaimer: str
    is_supported: bool = True
    status: Literal["active", "coming_soon"] = "active"


class PredictionResponse(BaseModel):
    scan_id: int
    filename: str
    is_supported: bool
    status: str
    rejection_reason: str | None = None
    label: str | None = None
    crop: str | None = None
    disease: str | None = None
    is_healthy: bool | None = None
    confidence_pct: float
    top_predictions: list[TopPredictionSchema]
    co_infections: list[TopPredictionSchema] = []
    severity: SeveritySchema | None = None
    saliency_map_base64: str | None = None
    quality: QualitySchema
    ood_diagnostics: dict | None = None
    recommendations: RecommendationSchema | None = None
    has_saved_image: bool = False
    has_saved_overlay: bool = False
    review_status: str = "pending_review"
    reviewed_by_user_id: int | None = None
    reviewed_at: datetime | None = None
    agronomist_diagnosis: str | None = None
    agronomist_notes: str | None = None
    model_version: str
    created_at: datetime


class HistoryItemResponse(BaseModel):
    id: int
    filename: str
    status: str
    rejection_reason: str | None = None
    label: str | None = None
    crop: str | None = None
    disease: str | None = None
    is_healthy: bool | None = None
    confidence_pct: float
    top_predictions: list[TopPredictionSchema]
    co_infections: list[TopPredictionSchema] = []
    severity_category: str | None = None
    visible_damage_pct: float | None = None
    healthy_leaf_area_pct: float | None = None
    affected_leaf_area_pct: float | None = None
    segmentation_method: str | None = None
    segmentation_confidence: float | None = None
    leaf_coverage_pct: float | None = None
    ood_diagnostics: dict | None = None
    has_saved_image: bool = False
    has_saved_overlay: bool = False
    review_status: str = "pending_review"
    reviewed_by_user_id: int | None = None
    reviewed_at: datetime | None = None
    agronomist_diagnosis: str | None = None
    agronomist_notes: str | None = None
    model_version: str
    created_at: datetime
    recommendations: RecommendationSchema | None = None


class ReviewSubmitRequest(BaseModel):
    review_status: Literal["verified", "overridden"]
    agronomist_diagnosis: str | None = Field(default=None, max_length=160)
    agronomist_notes: str | None = Field(default=None, max_length=2000)


class HistoryListResponse(BaseModel):
    total: int
    items: list[HistoryItemResponse]


class CropSummary(BaseModel):
    crop: str
    disease_count: int
    diseases: list[str]
    is_supported: bool = True
    status: Literal["active", "coming_soon"] = "active"


class AnalyticsResponse(BaseModel):
    total_scans: int
    supported_scans: int
    rejected_scans: int
    healthy_count: int
    diseased_count: int
    average_confidence_pct: float
    by_crop: list[dict]
    by_disease: list[dict]
    by_severity: list[dict]
    recent_scans: list[HistoryItemResponse]


class HealthResponse(BaseModel):
    status: str
    database: str
    redis: str = "fallback_memory"
    storage: str = "ok"
    storage_backend: str = "local"
    model_loaded: bool
    model_version: str | None = None
    supported_classes: int = 0
    ml_runtime: dict = Field(default_factory=dict)
