"""End-to-end FastAPI REST API, authentication, authorization, and database tests."""

from __future__ import annotations

import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.config import settings
from backend.app.database.session import Base, get_db
from backend.app.main import app
from backend.app.models.entities import User
from backend.app.services.mailer import DEV_OUTBOX
from backend.app.services.security import hash_password
from backend.app.services.storage import ObjectStorageService, storage_service

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "ml" / "saved_models" / "model_metadata.json"
MANIFEST_PATH = ROOT_DIR / "ml" / "dataset" / "processed" / "splits_manifest.csv"


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_agrovision.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    # Seed one admin account directly in test DB
    with TestingSession() as db:
        admin = User(
            email="admin@agrovision.ai",
            full_name="Test Admin",
            hashed_password=hash_password("AdminPass123!"),
            role="admin",
            is_active=True,
        )
        db.add(admin)
        db.commit()

    def _override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    prev_storage_root = storage_service.local_root
    storage_service.local_root = (tmp_path / "storage").resolve()
    storage_service.local_root.mkdir(parents=True, exist_ok=True)
    DEV_OUTBOX.clear()

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()
    storage_service.local_root = prev_storage_root
    engine.dispose()


def _register_and_login(client: TestClient, email: str, name: str = "Farmer User") -> str:
    res = client.post(
        "/api/auth/register",
        json={"email": email, "full_name": name, "password": "StrongPassword123"},
    )
    assert res.status_code == 201, res.text
    return res.json()["access_token"]


def _sample_test_leaf_path() -> Path:
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test" and row["is_healthy"] == "False":
                return ROOT_DIR / row["filepath"]
    raise AssertionError("No diseased test image found in splits_manifest.csv")


def test_catalog_and_health_endpoints(client: TestClient):
    crops = client.get("/api/crops")
    assert crops.status_code == 200
    assert len(crops.json()) >= 3

    diseases = client.get("/api/diseases")
    assert diseases.status_code == 200
    assert len(diseases.json()) >= 11

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["database"] == "ok"


def test_auth_flow_and_rbac(client: TestClient):
    token = _register_and_login(client, "farmer1@example.com")

    # Duplicate email returns 409
    dup = client.post(
        "/api/auth/register",
        json={"email": "farmer1@example.com", "full_name": "Dup", "password": "StrongPassword123"},
    )
    assert dup.status_code == 409

    # Wrong password returns 401
    bad_login = client.post(
        "/api/auth/login",
        json={"email": "farmer1@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    # Me endpoint works
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["role"] == "farmer"

    # Farmer cannot access admin overview
    forbidden = client.get("/api/admin/overview", headers={"Authorization": f"Bearer {token}"})
    assert forbidden.status_code == 403

    # Admin login & overview works
    admin_login = client.post(
        "/api/auth/login",
        json={"email": "admin@agrovision.ai", "password": "AdminPass123!"},
    )
    assert admin_login.status_code == 200
    admin_token = admin_login.json()["access_token"]
    ov = client.get("/api/admin/overview", headers={"Authorization": f"Bearer {admin_token}"})
    assert ov.status_code == 200
    assert ov.json()["user_stats"]["total_users"] >= 2


def test_auth_lifecycle_refresh_verify_and_password_reset(client: TestClient):
    reg = client.post(
        "/api/auth/register",
        json={
            "email": "lifecycle@example.com",
            "full_name": "Lifecycle Farmer",
            "password": "InitialPassword123",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    assert reg.json()["user"]["email_verified"] is False

    # Verify email using token captured in DEV_OUTBOX
    verify_tok = DEV_OUTBOX[-1]["token"]
    ver_resp = client.post("/api/auth/verify-email", json={"token": verify_tok})
    assert ver_resp.status_code == 200
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["email_verified"] is True

    # Refresh token rotation requires valid X-CSRF-Token + allowed Origin
    assert client.post("/api/auth/refresh").status_code == 403
    csrf_tok = client.cookies.get("agrovision_csrf") or ""
    assert csrf_tok
    assert (
        client.post(
            "/api/auth/refresh",
            headers={"X-CSRF-Token": csrf_tok, "Origin": "https://evil.example.com"},
        ).status_code
        == 403
    )
    ref_resp = client.post("/api/auth/refresh", headers={"X-CSRF-Token": csrf_tok})
    assert ref_resp.status_code == 200
    rotated_token = ref_resp.json()["access_token"]
    assert rotated_token
    csrf_tok = client.cookies.get("agrovision_csrf") or csrf_tok

    # Forgot password & reset -> revokes BOTH refresh cookie AND previously issued access JWT (tv bump)
    fp = client.post("/api/auth/forgot-password", json={"email": "lifecycle@example.com"})
    assert fp.status_code == 200
    reset_tok = DEV_OUTBOX[-1]["token"]
    rp = client.post(
        "/api/auth/reset-password",
        json={"token": reset_tok, "new_password": "UpdatedPassword456"},
    )
    assert rp.status_code == 200

    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {rotated_token}"}).status_code == 401
    assert client.post("/api/auth/refresh", headers={"X-CSRF-Token": csrf_tok}).status_code == 401

    # Login succeeds with new password, logout checks CSRF and revokes refresh cookie
    new_login = client.post(
        "/api/auth/login",
        json={"email": "lifecycle@example.com", "password": "UpdatedPassword456"},
    )
    assert new_login.status_code == 200
    new_csrf = client.cookies.get("agrovision_csrf") or ""
    assert client.post("/api/auth/logout").status_code == 403
    assert client.post("/api/auth/logout", headers={"X-CSRF-Token": new_csrf}).status_code == 200
    assert client.post("/api/auth/refresh", headers={"X-CSRF-Token": new_csrf}).status_code == 401


def test_predict_validation_errors(client: TestClient):
    # Unauthenticated request rejected
    unauth = client.post("/api/predict")
    assert unauth.status_code == 401

    token = _register_and_login(client, "validator@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    # Unsupported extension rejected
    bad_ext = client.post(
        "/api/predict",
        headers=headers,
        files={"file": ("script.py", b"print('hi')", "text/plain")},
    )
    assert bad_ext.status_code == 400

    # Corrupted image bytes with valid extension rejected
    bad_img = client.post(
        "/api/predict",
        headers=headers,
        files={"file": ("corrupt.jpg", b"not-real-jpeg-data", "image/jpeg")},
    )
    assert bad_img.status_code == 400

    # Oversized payload rejected with 413
    oversized = b"\x00" * (settings.max_upload_bytes + 10)
    too_big = client.post(
        "/api/predict",
        headers=headers,
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert too_big.status_code == 413


@pytest.mark.skipif(
    not (METADATA_PATH.exists() and MANIFEST_PATH.exists()),
    reason="Trained model metadata or dataset manifest not available yet.",
)
def test_predict_history_ownership_and_analytics(client: TestClient):
    token_a = _register_and_login(client, "farmer_a@example.com", "Farmer A")
    token_b = _register_and_login(client, "farmer_b@example.com", "Farmer B")

    test_img_path = _sample_test_leaf_path()

    # Predict diseased leaf image
    res = client.post(
        "/api/predict",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("leaf_test.jpg", test_img_path.read_bytes(), "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["is_supported"] is True
    assert body["crop"] is not None
    assert body["recommendations"] is not None
    assert isinstance(body["severity"]["is_experimental"], bool)
    scan_id = body["scan_id"]

    # Unrelated image returns 200 with unknown_or_unsupported status
    non_leaf = np.zeros((224, 224, 3), dtype=np.uint8)
    non_leaf[:, :112] = [20, 40, 220]
    non_leaf[:, 112:] = [210, 30, 30]
    buf = io.BytesIO()
    Image.fromarray(non_leaf).save(buf, format="PNG")
    res_ood = client.post(
        "/api/predict",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("non_leaf.png", buf.getvalue(), "image/png")},
    )
    assert res_ood.status_code == 200
    assert res_ood.json()["is_supported"] is False
    assert res_ood.json()["status"] == "unknown_or_unsupported"

    # Farmer A sees scans in history & analytics
    hist_a = client.get("/api/history", headers={"Authorization": f"Bearer {token_a}"})
    assert hist_a.status_code == 200
    assert hist_a.json()["total"] == 2

    analytics_a = client.get("/api/analytics", headers={"Authorization": f"Bearer {token_a}"})
    assert analytics_a.status_code == 200
    assert analytics_a.json()["total_scans"] == 2

    # Farmer B cannot view Farmer A's scan detail (403)
    forbidden_detail = client.get(
        f"/api/history/{scan_id}",
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert forbidden_detail.status_code == 403

    # Farmer A can fetch stored leaf image, segmentation overlay, PDF report, and CSV export
    img_resp = client.get(
        f"/api/history/{scan_id}/image",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert img_resp.status_code == 200
    assert len(img_resp.content) > 100

    ov_resp = client.get(
        f"/api/history/{scan_id}/overlay",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert ov_resp.status_code == 200
    assert ov_resp.headers["content-type"] == "image/png"

    pdf_resp = client.get(
        f"/api/history/{scan_id}/report.pdf",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")

    csv_resp = client.get(
        "/api/history/export/csv",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert csv_resp.status_code == 200
    assert "Tomato" in csv_resp.text

    # Deleting scan removes DB record and stored assets
    del_resp = client.delete(
        f"/api/v1/predictions/{scan_id}",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert del_resp.status_code == 200
    assert (
        client.get(
            f"/api/history/{scan_id}",
            headers={"Authorization": f"Bearer {token_a}"},
        ).status_code
        == 404
    )


def test_storage_path_traversal_is_relative_to(tmp_path: Path):
    svc = ObjectStorageService()
    svc.backend = "local"
    svc._minio_client = None
    svc.local_root = (tmp_path / "uploads").resolve()
    svc.local_root.mkdir(parents=True, exist_ok=True)

    sibling = tmp_path / "uploads_secret" / "token.txt"
    sibling.parent.mkdir(parents=True, exist_ok=True)
    sibling.write_text("secret", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid object storage key path"):
        svc._safe_local_path("../uploads_secret/token.txt")
    with pytest.raises(ValueError, match="Invalid object storage key path"):
        svc._safe_local_path("../../etc/passwd")

    safe = svc._safe_local_path("scans/1/leaf.jpg")
    assert safe.is_relative_to(svc.local_root)


def test_localized_recommendations_and_catalog(client: TestClient):
    hi_diseases = client.get("/api/diseases?lang=hi")
    assert hi_diseases.status_code == 200
    items_hi = hi_diseases.json()
    assert len(items_hi) >= 25
    tomato_hi = next(d for d in items_hi if d["label"] == "Tomato___Early_blight")
    assert "टमाटर" in tomato_hi["crop"]
    assert "सलाह अस्वीकरण" in tomato_hi["disclaimer"]

    mr_crops = client.get("/api/crops", headers={"Accept-Language": "mr-IN,mr;q=0.9"})
    assert mr_crops.status_code == 200
    crop_names = [c["crop"] for c in mr_crops.json()]
    assert "टोमॅटो" in crop_names
    assert "कापूस" in crop_names


@pytest.mark.skipif(
    not (METADATA_PATH.exists() and MANIFEST_PATH.exists()),
    reason="Trained model metadata or dataset manifest not available yet.",
)
def test_sql_pagination_bulk_delete_concurrency_and_devanagari_pdf(client: TestClient):
    token = _register_and_login(client, "farmer_bulk@example.com", "Bulk Farmer")
    headers = {"Authorization": f"Bearer {token}"}

    raw_img = _sample_test_leaf_path().read_bytes()

    def _submit_one(idx: int):
        return client.post(
            "/api/predict",
            headers={**headers, "Accept-Language": "hi"},
            files={"file": (f"leaf_{idx}.jpg", raw_img, "image/jpeg")},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(_submit_one, [1, 2, 3]))

    assert all(r.status_code == 200 for r in responses)
    scan_ids = [r.json()["scan_id"] for r in responses]
    assert len(set(scan_ids)) == 3
    first = responses[0].json()
    assert first["severity"]["segmentation_method"] is not None
    assert "टमाटर" in (first["recommendations"]["crop"] if first["recommendations"] else "")

    # SQL pagination check
    p1 = client.get("/api/history?page=1&page_size=2", headers=headers)
    p2 = client.get("/api/history?page=2&page_size=2", headers=headers)
    assert p1.status_code == 200 and p2.status_code == 200
    assert p1.json()["total"] == 3 and len(p1.json()["items"]) == 2
    assert p2.json()["total"] == 3 and len(p2.json()["items"]) == 1

    # Hindi detail & Devanagari Unicode PDF generation
    detail_hi = client.get(f"/api/history/{scan_ids[0]}?lang=hi", headers=headers)
    assert detail_hi.status_code == 200
    assert detail_hi.json()["segmentation_method"] is not None

    pdf_hi = client.get(f"/api/history/{scan_ids[0]}/report.pdf?lang=hi", headers=headers)
    assert pdf_hi.status_code == 200
    assert pdf_hi.content.startswith(b"%PDF-")

    # Bulk delete 2 scans in single request
    bulk_del = client.request("DELETE", "/api/history/bulk", headers=headers, json={"ids": scan_ids[:2]})
    assert bulk_del.status_code == 200
    remaining = client.get("/api/history", headers=headers)
    assert remaining.json()["total"] == 1


@pytest.mark.skipif(
    not METADATA_PATH.exists(),
    reason="Trained model metadata not available yet.",
)
def test_admin_confusion_matrix_and_agronomist_role(client: TestClient):
    from sqlalchemy import select

    # Seed admin directly using app dependency override session
    db_gen = app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        admin_user = db.scalar(select(User).where(User.email == "root_admin@example.com"))
        if admin_user is None:
            admin_user = User(
                email="root_admin@example.com",
                full_name="Root Admin",
                hashed_password=hash_password("AdminPass123!"),
                role="admin",
                is_active=True,
                email_verified=True,
            )
            db.add(admin_user)
            db.commit()
    finally:
        db.close()

    _register_and_login(client, "field_agronomist@example.com", "Agronomist User")
    admin_login = client.post(
        "/api/auth/login",
        json={"email": "root_admin@example.com", "password": "AdminPass123!"},
    )
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    users = client.get("/api/admin/users", headers=admin_headers).json()
    target_user = next(u for u in users if u["email"] == "field_agronomist@example.com")
    patched = client.patch(
        f"/api/admin/users/{target_user['id']}",
        headers=admin_headers,
        json={"role": "agronomist"},
    )
    assert patched.status_code == 200
    assert patched.json()["role"] == "agronomist"

    ov = client.get("/api/admin/overview", headers=admin_headers)
    assert ov.status_code == 200
    ov_json = ov.json()
    assert "per_class" in ov_json["model_info"]
    if ov_json["model_info"].get("has_confusion_matrix"):
        cm_img = client.get("/api/admin/confusion-matrix", headers=admin_headers)
        assert cm_img.status_code == 200
        assert cm_img.headers["content-type"] == "image/png"


def test_health_telemetry_crop_gating_and_seed_admin(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Active crop gating checks (all 10 crops / 38 classes active, plus subset coming_soon helper check)
    from backend.app.services.recommendation_engine import list_supported_crops

    all_crops = client.get("/api/crops").json()
    active_crops = client.get("/api/crops?active_only=true").json()
    assert len(all_crops) == 10
    assert len(active_crops) == 10
    assert all(c["status"] == "active" and c["is_supported"] is True for c in all_crops)
    assert all(c["is_supported"] is True for c in active_crops)
    subset_crops = list_supported_crops(active_labels={"Tomato___healthy"})
    assert any(c["status"] == "coming_soon" and c["is_supported"] is False for c in subset_crops)

    # /api/health reports telemetry & returns 503 when configured Redis is unreachable
    ok_health = client.get("/api/health")
    assert ok_health.status_code == 200
    h_json = ok_health.json()
    assert h_json["redis"] == ("ok" if settings.redis_url else "fallback_memory")
    assert h_json["storage"] == "ok"
    assert h_json["storage_backend"] == "local"
    assert "ml_runtime" in h_json

    monkeypatch.setattr(settings, "redis_url", "")
    fallback_health = client.get("/api/health")
    assert fallback_health.status_code == 200
    assert fallback_health.json()["redis"] == "fallback_memory"

    monkeypatch.setattr(settings, "redis_url", "redis://127.0.0.1:6399/9")
    bad_health = client.get("/api/health")
    assert bad_health.status_code == 503
    assert bad_health.json()["redis"] == "error"

    # seed_admin sets email_verified=True on both new and promoted admin users
    from sqlalchemy import select

    from backend.app.services.seed_admin import ensure_admin

    db_gen = app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        farmer_token = _register_and_login(client, "promote_me@example.com", "Promote Me")
        assert farmer_token
        farmer_row = db.scalar(select(User).where(User.email == "promote_me@example.com"))
        assert farmer_row is not None and farmer_row.email_verified is False

        # Test ensure_admin helper against app DB session engine directly
        import backend.app.services.seed_admin as sa_mod

        monkeypatch.setattr(sa_mod, "SessionLocal", lambda: next(app.dependency_overrides[get_db]()))
        monkeypatch.setattr(sa_mod, "init_db", lambda: None)
        sa_mod.ensure_admin("promote_me@example.com", "Promote Me", "AdminPass123!")
        sa_mod.ensure_admin("fresh_admin@example.com", "Fresh Admin", "AdminPass123!")

        db.expire_all()
        promoted = db.scalar(select(User).where(User.email == "promote_me@example.com"))
        fresh = db.scalar(select(User).where(User.email == "fresh_admin@example.com"))
        assert promoted is not None and promoted.role == "admin" and promoted.email_verified is True
        assert fresh is not None and fresh.role == "admin" and fresh.email_verified is True
        assert ensure_admin is not None
    finally:
        db.close()


@pytest.mark.skipif(
    not (METADATA_PATH.exists() and MANIFEST_PATH.exists()),
    reason="Trained model metadata or dataset manifest not available yet.",
)
def test_agronomist_scan_review_workflow(client: TestClient):
    from sqlalchemy import select

    farmer_token = _register_and_login(client, "farmer_rev@example.com", "Farmer Review")
    agron_token = _register_and_login(client, "agron_rev@example.com", "Agron Reviewer")
    farmer_headers = {"Authorization": f"Bearer {farmer_token}"}
    agron_headers = {"Authorization": f"Bearer {agron_token}"}

    # Elevate second user to agronomist in DB
    db_gen = app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        u = db.scalar(select(User).where(User.email == "agron_rev@example.com"))
        assert u is not None
        u.role = "agronomist"
        db.commit()
    finally:
        db.close()

    test_img_path = _sample_test_leaf_path()

    pred = client.post(
        "/api/predict",
        headers=farmer_headers,
        files={"file": ("review_leaf.jpg", test_img_path.read_bytes(), "image/jpeg")},
    )
    assert pred.status_code == 200
    scan_id = pred.json()["scan_id"]
    assert pred.json()["review_status"] == "pending_review"

    # Farmer cannot access agronomist queue or submit review (403)
    assert client.get("/api/reviews/queue", headers=farmer_headers).status_code == 403
    assert (
        client.post(
            f"/api/reviews/{scan_id}",
            headers=farmer_headers,
            json={"review_status": "verified"},
        ).status_code
        == 403
    )

    # Agronomist lists queue & submits an expert diagnosis override
    queue = client.get("/api/reviews/queue?review_status=pending_review", headers=agron_headers)
    assert queue.status_code == 200
    assert any(item["id"] == scan_id for item in queue.json()["items"])

    override = client.post(
        f"/api/reviews/{scan_id}",
        headers=agron_headers,
        json={
            "review_status": "overridden",
            "agronomist_diagnosis": "Tomato___Septoria_leaf_spot",
            "agronomist_notes": "Confirmed pycnidia under field hand lens.",
        },
    )
    assert override.status_code == 200
    assert override.json()["review_status"] == "overridden"
    assert override.json()["agronomist_diagnosis"] == "Tomato___Septoria_leaf_spot"

    # Farmer sees updated review status & expert notes on scan detail + agronomist can export PDF
    detail = client.get(f"/api/history/{scan_id}", headers=farmer_headers)
    assert detail.status_code == 200
    assert detail.json()["review_status"] == "overridden"
    assert "pycnidia" in (detail.json()["agronomist_notes"] or "")
    agron_pdf = client.get(f"/api/history/{scan_id}/report.pdf", headers=agron_headers)
    assert agron_pdf.status_code == 200
    assert agron_pdf.headers["content-type"] == "application/pdf"

    # Admin overview telemetry & active-learning ZIP export + CSV formula escaping check
    admin_token = client.post(
        "/api/auth/login",
        json={"email": "admin@agrovision.ai", "password": "AdminPass123!"},
    ).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    ov = client.get("/api/admin/overview", headers=admin_headers).json()
    assert ov["review_telemetry"]["overridden_count"] >= 1
    assert ov["review_telemetry"]["override_rate_pct"] > 0.0

    zip_resp = client.get("/api/admin/active-learning/export", headers=admin_headers)
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"] == "application/zip"
    import zipfile

    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        assert "manifest.jsonl" in zf.namelist()
        manifest_text = zf.read("manifest.jsonl").decode("utf-8")
        assert "Tomato___Septoria_leaf_spot" in manifest_text

    # Spoofed CSV formula filename injection check
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (40, 120, 40)).save(buf, format="JPEG")
    inj = client.post(
        "/api/predict",
        headers=farmer_headers,
        files={"file": ("=CMD('calc').jpg", buf.getvalue(), "image/jpeg")},
    )
    assert inj.status_code == 200
    csv_text = client.get("/api/history/export/csv", headers=farmer_headers).text
    assert "'=CMD('calc').jpg" in csv_text


def test_admin_deactivation_revokes_access_jwt_immediately(client: TestClient):
    farmer_tok = _register_and_login(client, "revoke_target@example.com", "Target Farmer")
    farmer_headers = {"Authorization": f"Bearer {farmer_tok}"}
    assert client.get("/api/auth/me", headers=farmer_headers).status_code == 200

    admin_tok = client.post(
        "/api/auth/login",
        json={"email": "admin@agrovision.ai", "password": "AdminPass123!"},
    ).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_tok}"}
    users = client.get("/api/admin/users", headers=admin_headers).json()
    target_id = next(u["id"] for u in users if u["email"] == "revoke_target@example.com")

    patch_resp = client.patch(
        f"/api/admin/users/{target_id}",
        headers=admin_headers,
        json={"is_active": False},
    )
    assert patch_resp.status_code == 200
    assert client.get("/api/auth/me", headers=farmer_headers).status_code == 401
