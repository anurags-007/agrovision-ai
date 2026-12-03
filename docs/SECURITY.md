# AgroVision AI — Security Review & Hardening Report

## 1. Authentication & Authorization
- **Password Hashing**: Passwords are salted and hashed with `bcrypt` (`rounds=12`) via `backend/app/services/security.py`. Plaintext passwords are never persisted or logged.
- **JWT Session Management**: Signed HS256 JWT tokens include `sub`, `email`, `role`, `iat`, and `exp` claims (`ACCESS_TOKEN_EXPIRE_MINUTES=60`).
- **Role-Based Access Control (RBAC)**:
  - Public registration (`POST /api/auth/register`) hardcodes `role="farmer"` and ignores any client-supplied role field, preventing privilege escalation.
  - Admin endpoints (`/api/admin/*`) enforce `require_admin` dependency (`403 Forbidden` for non-admin accounts).
  - Scan detail endpoint (`GET /api/history/{id}`) enforces record ownership (`record.user_id == current_user.id` or `admin`).

## 2. File Upload & Input Validation
- **Extension & MIME Gate**: Rejects non-image extensions and non-`image/*` MIME types (`400 Bad Request`).
- **Memory-Bounded Read**: `POST /api/predict` reads at most `MAX_UPLOAD_SIZE_MB + 1` bytes and returns `413` if exceeded.
- **Image Integrity Verification**: Decodes strictly in-memory via `PIL.Image.verify()`, validates image format (`JPEG`, `PNG`, `WEBP`, `BMP`), and enforces dimension bounds (`64x64` to `8192x8192`).
- **Zero Disk Execution**: Uploaded files are never written as executables or served from static disk paths.

## 3. API & Infrastructure Protections
- **SQL Injection Prevention**: All database queries use SQLAlchemy 2.0 ORM parameterized statements.
- **Rate Limiting**: `slowapi` rate-limits authentication (`20/minute`) and prediction (`30/minute`) endpoints.
- **CORS Restriction**: Restricted to explicit `CORS_ORIGINS` list with explicit methods (`GET`, `POST`, `PATCH`, `DELETE`, `OPTIONS`) and headers (`Authorization`, `Content-Type`).
- **Security Headers Middleware**: Adds `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: strict-origin-when-cross-origin`.
- **Error Sanitization**: Global exception handler logs details server-side and returns generic error payloads to clients (`500`) without stack traces.
- **Container Hardening**: Backend Docker image runs as non-root user `agrouser` (`UID 10001`).

## 4. Production Deployment Checklist
- Replace `JWT_SECRET_KEY` in `.env` with a cryptographically random 48+ byte secret.
- Terminate TLS/HTTPS at a reverse proxy (Nginx / Cloudflare / Load Balancer) in front of the Nginx/FastAPI stack.
- Restrict `CORS_ORIGINS` to your production domain only.
