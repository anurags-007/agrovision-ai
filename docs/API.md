# AgroVision AI — REST API Documentation

Base URL (local): `http://127.0.0.1:8000/api`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

Protected routes accept an `Authorization: Bearer <access_jwt>` header. Short-lived access JWTs are kept in memory on the frontend and seamlessly refreshed via the HTTP-only `agrovision_refresh` cookie.

---

## 1. Health & Service Telemetry
### `GET /api/health`
Performs live checks across the database (`SELECT 1`), Redis rate limiter (`PING` when `REDIS_URL` is configured), object storage (`minio` bucket or local filesystem), and loaded ML runtime.

- Returns `200 OK` when critical dependencies (DB, storage, configured Redis) are healthy (`status: "healthy"` when the model is also loaded, `"degraded"` otherwise).
- Returns `503 Service Unavailable` when DB or a configured Redis/MinIO dependency is unreachable.

**Example Response (`200 OK`)**:
```json
{
  "status": "healthy",
  "database": "ok",
  "redis": "fallback_memory",
  "storage": "ok",
  "storage_backend": "local",
  "model_loaded": true,
  "model_version": "mobilenet_v3_large-v1.0.0",
  "supported_classes": 11,
  "ml_runtime": {
    "loaded": true,
    "arch": "mobilenet_v3_large",
    "model_version": "mobilenet_v3_large-v1.0.0",
    "runtime_backend": "onnxruntime",
    "supported_classes": 11,
    "leaf_detector_mode": "contour_foliage_prefilter",
    "severity_mode": "opencv_hsv_fallback"
  }
}
```

---

## 2. Authentication & Account Lifecycle
### `POST /api/auth/register`
Registers a new `farmer` user (`8–128` char bcrypt-hashed password), dispatches an email verification token, and sets the `agrovision_refresh` cookie (`Path=/api/auth`, `HttpOnly`, `SameSite=Lax`). Rate limit: `20/minute`.

### `POST /api/auth/login`
Authenticates an active user and issues an access JWT + rotating HTTP-only `agrovision_refresh` cookie. Rate limit: `20/minute`.

### `POST /api/auth/refresh`
Rotates the `agrovision_refresh` cookie (`401` if missing, revoked, or expired) and returns a fresh `TokenResponse`.

### `POST /api/auth/logout`
Revokes the active refresh token row in the database and clears the `agrovision_refresh` cookie.

### `POST /api/auth/verify-email` / `POST /api/auth/resend-verification`
Consumes `{ "token": "..." }` to mark `email_verified = true`, or re-issues a 24h verification token for the signed-in user.

### `POST /api/auth/forgot-password` / `POST /api/auth/reset-password`
Issues a 30-minute single-use password reset token (without email enumeration) and updates the password while revoking active refresh sessions.

### `GET /api/auth/me`
Returns the authenticated `UserResponse` (`id`, `email`, `full_name`, `role`, `is_active`, `email_verified`, `created_at`).

---

## 3. Disease Prediction & Severity
### `POST /api/predict`
- **Auth**: Bearer JWT required (`farmer`, `agronomist`, or `admin`; enforces `email_verified` if `ENFORCE_EMAIL_VERIFICATION=true`).
- **Rate limit**: `30/minute` (`RATE_LIMIT_PREDICT`).
- **Localization**: Reads `Accept-Language` header (`en`, `hi`, `mr`) for localized disease guidance.
- **Body**: `multipart/form-data` field `file` (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, max `10 MB`).

**Validation & Execution**:
- Checks extension, MIME type, byte limit (`413`), Pillow decoding + EXIF orientation (`400`), and visual quality (blur, exposure, uniform frames).
- Offloads validation, Stage-1 leaf prefilter, Stage-2 Energy/Mahalanobis/Cosine OOD gate, ONNX inference + adaptive TTA, Stage-4 severity segmentation, and object storage persistence to FastAPI's AnyIO threadpool (`run_in_threadpool`).

**Response (`200 OK`)**:
```json
{
  "scan_id": 12,
  "filename": "tomato_leaf.jpg",
  "is_supported": true,
  "status": "predicted",
  "rejection_reason": null,
  "label": "Tomato___Early_blight",
  "crop": "Tomato",
  "disease": "Early Blight",
  "is_healthy": false,
  "confidence_pct": 95.4,
  "top_predictions": [
    { "label": "Tomato___Early_blight", "crop": "Tomato", "disease": "Early Blight", "is_healthy": false, "confidence_pct": 95.4 }
  ],
  "co_infections": [],
  "severity": {
    "healthy_leaf_area_pct": 81.4,
    "affected_leaf_area_pct": 18.6,
    "visible_damage_pct": 18.6,
    "severity_category": "Moderate",
    "leaf_coverage_pct": 52.3,
    "segmentation_method": "opencv_hsv_fallback",
    "segmentation_confidence": 0.0,
    "overlay_mask_base64": "data:image/png;base64,...",
    "is_experimental": true,
    "disclaimer": "Visual severity estimate..."
  },
  "quality": { "width": 256, "height": 256, "laplacian_variance": 412.5, "mean_brightness": 118.4, "std_brightness": 42.1, "plant_pixel_ratio": 0.61, "is_acceptable": true, "rejection_reason": null },
  "ood_diagnostics": { "energy_score": -5.1, "mahalanobis_distance": 310.2, "cosine_similarity": 0.91 },
  "recommendations": { "label": "Tomato___Early_blight", "crop": "Tomato", "disease": "Early Blight", "is_healthy": false, "description": "...", "symptoms": [], "possible_causes": [], "prevention_methods": [], "cultural_controls": [], "ipm_recommendations": [], "treatment_options": [], "suitable_practices": [], "sources": [], "disclaimer": "...", "is_supported": true, "status": "active" },
  "has_saved_image": true,
  "has_saved_overlay": true,
  "review_status": "pending_review",
  "reviewed_by_user_id": null,
  "reviewed_at": null,
  "agronomist_diagnosis": null,
  "agronomist_notes": null,
  "model_version": "mobilenet_v3_large-v1.0.0",
  "created_at": "2026-12-03T14:30:00Z"
}
```

---

## 4. Localized Crop & Disease Catalog
- `GET /api/crops?lang=en|hi|mr&active_only=false`: Lists all crops in the knowledge base, dynamically tagged with `is_supported` (`true`/`false`) and `status` (`"active"` vs `"coming_soon"`) against the active `model_metadata.json` labels.
- `GET /api/diseases?lang=en|hi|mr&active_only=false`: Lists full ICAR/extension disease guidance entries localized to `en`, `hi`, or `mr` (reads `?lang=` or `Accept-Language`), with dynamic active-checkpoint gating.

---

## 5. History, Analytics & Reporting
- `GET /api/history?q=&crop=&health=&status=&page=1&page_size=25`: SQL-paginated scan history (`limit`/`offset` also supported). Owners see their scans; `admin` sees all.
- `GET /api/history/{id}?lang=en|hi|mr`: Returns full scan record + localized recommendations and agronomist review metadata (`403` unless owner, `agronomist`, or `admin`).
- `GET /api/history/{id}/image`: Streams the persisted leaf image from MinIO/local object storage (owner, `agronomist`, or `admin`).
- `GET /api/history/{id}/overlay`: Streams the persisted lesion segmentation overlay PNG (owner, `agronomist`, or `admin`).
- `GET /api/history/{id}/report.pdf?lang=en|hi|mr`: Streams a Unicode Devanagari + Latin PDF diagnostic report (`NotoSans` + `NotoSansDevanagari`).
- `GET /api/history/export/csv`: Downloads scan history as CSV.
- `DELETE /api/history/{id}` (alias `DELETE /api/v1/predictions/{id}`): Deletes an owned/admin scan and cleans up stored image & overlay objects.
- `DELETE /api/history/bulk`: Accepts `{ "ids": [1, 2, ...] }` to batch-delete owned scans in one DB transaction + storage cleanup.
- `GET /api/analytics`: SQL-aggregated (`GROUP BY`, `COUNT`, `AVG`) dashboard statistics and recent scans.

---

## 6. Agronomist Scan-Review Workflow (`role=agronomist` or `admin`)
- `GET /api/reviews/queue?review_status=pending_review&max_confidence=&severity=&page=1&page_size=25`: Returns SQL-paginated scans queued for expert review (`review_status` in `pending_review`, `verified`, `overridden`, `all`).
- `POST /api/reviews/{prediction_id}`: Accepts `{ "review_status": "verified" | "overridden", "agronomist_diagnosis": "...", "agronomist_notes": "..." }` (diagnosis required on `overridden`) and persists expert review metadata visible on the farmer's `/results/:id` and `/history` views.

---

## 7. Administration (`role=admin` required)
- `GET /api/admin/overview`: SQL-aggregated user & scan counts, active model evaluation metrics, calibration temperature/ECE, OOD benchmark, `per_class` Precision/Recall/F1 table, `has_confusion_matrix`, and dataset split/leakage telemetry.
- `GET /api/admin/confusion-matrix`: Streams the active model's confusion matrix heatmap PNG.
- `GET /api/admin/users`: Lists all registered accounts.
- `PATCH /api/admin/users/{id}`: Updates user `role` (`"farmer"` | `"agronomist"` | `"admin"`) or `is_active` status.
