"""Persistent object storage service supporting MinIO (S3) and safe local filesystem fallback."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from backend.app.config import settings

logger = logging.getLogger(__name__)


class ObjectStorageService:
    """Stores and retrieves uploaded leaf images and segmentation overlays cleanly."""

    def __init__(self) -> None:
        self.backend = settings.storage_backend.lower().strip()
        self.local_root = Path(settings.local_storage_dir).resolve()
        self._minio_client = None

        if self.backend == "minio":
            try:
                from minio import Minio
                from minio.error import MinioException
                from urllib3.exceptions import HTTPError

                self._minio_errors: tuple[type[BaseException], ...] = (
                    MinioException,
                    HTTPError,
                    OSError,
                    RuntimeError,
                    ValueError,
                )
                try:
                    self._minio_client = Minio(
                        settings.minio_endpoint,
                        access_key=settings.minio_access_key,
                        secret_key=settings.minio_secret_key,
                        secure=settings.minio_secure,
                    )
                    if not self._minio_client.bucket_exists(settings.minio_bucket):
                        self._minio_client.make_bucket(settings.minio_bucket)
                except self._minio_errors as exc:
                    logger.warning("MinIO unavailable (%s); falling back to local storage.", exc)
                    self._minio_client = None
                    self.backend = "local"
            except ImportError as exc:
                logger.warning("MinIO client unavailable (%s); falling back to local storage.", exc)
                self._minio_errors = (OSError, RuntimeError, ValueError)
                self._minio_client = None
                self.backend = "local"
        else:
            self._minio_errors = (OSError, RuntimeError, ValueError)

        if self.backend != "minio":
            self.local_root.mkdir(parents=True, exist_ok=True)

    def _safe_local_path(self, key: str) -> Path:
        clean_key = key.lstrip("/\\")
        target = (self.local_root / clean_key).resolve()
        if not target.is_relative_to(self.local_root):
            raise ValueError("Invalid object storage key path.")
        return target

    def save_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        if self._minio_client is not None:
            try:
                self._minio_client.put_object(
                    settings.minio_bucket,
                    key,
                    io.BytesIO(data),
                    length=len(data),
                    content_type=content_type,
                )
                return key
            except self._minio_errors as exc:
                logger.exception("Failed to write object %s to MinIO.", key)
                raise OSError(f"Object storage write failed for {key}: {exc}") from exc

        path = self._safe_local_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def load_bytes(self, key: str | None) -> bytes | None:
        if not key:
            return None
        if self._minio_client is not None:
            try:
                resp = self._minio_client.get_object(settings.minio_bucket, key)
                try:
                    return resp.read()
                finally:
                    resp.close()
                    resp.release_conn()
            except self._minio_errors as exc:
                logger.warning("Failed to read object %s from MinIO (%s).", key, exc)
                return None

        path = self._safe_local_path(key)
        if not path.exists():
            return None
        return path.read_bytes()

    def delete_key(self, key: str | None) -> None:
        if not key:
            return
        if self._minio_client is not None:
            try:
                self._minio_client.remove_object(settings.minio_bucket, key)
            except self._minio_errors as exc:
                logger.warning("Failed to delete object %s from MinIO (%s).", key, exc)
            return

        path = self._safe_local_path(key)
        if path.exists():
            path.unlink(missing_ok=True)


storage_service = ObjectStorageService()
