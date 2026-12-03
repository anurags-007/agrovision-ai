"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE_URL = f"sqlite:///{(ROOT_DIR / 'agrovision_dev.db').as_posix()}"


class Settings(BaseSettings):
    app_name: str = "AgroVision AI"
    environment: str = "development"
    debug: bool = False
    api_prefix: str = "/api"

    jwt_secret_key: str = "dev-only-insecure-secret-override-via-env-variable-agrovision"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 14
    enforce_email_verification: bool = False

    database_url: str = DEFAULT_SQLITE_URL
    redis_url: str = ""
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,https://localhost"

    # Object storage (minio | local)
    storage_backend: str = "local"
    local_storage_dir: str = str(ROOT_DIR / "storage_uploads")
    minio_endpoint: str = "minio:9000"
    minio_access_key: str = "agrovision_minio"
    minio_secret_key: str = "agrovision_minio_secret"
    minio_bucket: str = "agrovision-scans"
    minio_secure: bool = False

    # Email adapter (optional SMTP; defaults to console/dev outbox)
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "noreply@agrovision.ai"

    max_upload_size_mb: int = 10
    rate_limit_predict: str = "30/minute"
    rate_limit_auth: str = "20/minute"

    model_metadata_path: str = str(ROOT_DIR / "ml" / "saved_models" / "model_metadata.json")
    model_path: str = str(ROOT_DIR / "ml" / "saved_models" / "best_mobilenet_v3_large.pt")
    dataset_report_path: str = str(ROOT_DIR / "ml" / "dataset" / "processed" / "dataset_report.json")
    confidence_threshold: float = 0.55
    entropy_threshold: float = 0.65

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


settings = Settings()
