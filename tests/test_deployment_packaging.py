"""Tests for model weight bundling, safe download extraction, and production Compose assets."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Self

import pytest

from scripts.download_models import CORE_REQUIRED_FILES, download_and_install_models
from scripts.package_models import (
    REQUIRED_RUNTIME_FILES,
    compute_sha256,
    package_model_bundle,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


class _BytesHTTPResponse:
    """Minimal context-managed byte stream mock for urllib.request.urlopen."""

    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._buf.close()


def test_package_and_safe_download_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src_models"
    out_dir = tmp_path / "dist"
    src_dir.mkdir()

    for name in [*REQUIRED_RUNTIME_FILES, "best_convnext_tiny.int8.onnx"]:
        content = b'{"ok": true}' if name.endswith(".json") else f"stub-{name}".encode()
        (src_dir / name).write_bytes(content)

    summary = package_model_bundle(source_dir=src_dir, output_dir=out_dir, version="v1.0.0")
    archive_path = Path(str(summary["archive"]))
    sha_path = Path(str(summary["sha256_file"]))
    assert archive_path.is_file()
    assert sha_path.is_file()
    expected_sha = compute_sha256(archive_path)
    assert sha_path.read_text(encoding="utf-8").startswith(expected_sha)

    archive_bytes = archive_path.read_bytes()
    monkeypatch.setattr(
        "scripts.download_models.urllib.request.urlopen",
        lambda url, timeout=300: _BytesHTTPResponse(archive_bytes),
    )

    dest_bad = tmp_path / "dest_bad"
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        download_and_install_models(
            url="https://example.com/agrovision-models-v1.0.0.tar.gz",
            dest_dir=dest_bad,
            expected_sha256="0" * 64,
        )
    assert not dest_bad.exists()

    with pytest.raises(ValueError, match="Unsupported model bundle URL"):
        download_and_install_models(
            url="file:///etc/passwd",
            dest_dir=dest_bad,
        )

    dest_ok = tmp_path / "dest_ok"
    res1 = download_and_install_models(
        url="https://example.com/agrovision-models-v1.0.0.tar.gz",
        dest_dir=dest_ok,
        expected_sha256=expected_sha,
    )
    assert res1["status"] == "downloaded"
    assert res1["sha256_verified"] is True
    assert all((dest_ok / req).is_file() for req in CORE_REQUIRED_FILES)
    assert json.loads((dest_ok / "model_metadata.json").read_text(encoding="utf-8")) == {"ok": True}

    res2 = download_and_install_models(
        url="https://example.com/agrovision-models-v1.0.0.tar.gz",
        dest_dir=dest_ok,
    )
    assert res2["status"] == "already_present"


def test_download_rejects_tar_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evil_buf = io.BytesIO()
    with tarfile.open(fileobj=evil_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        payload = b"bad"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    evil_bytes = evil_buf.getvalue()

    monkeypatch.setattr(
        "scripts.download_models.urllib.request.urlopen",
        lambda url, timeout=300: _BytesHTTPResponse(evil_bytes),
    )

    with pytest.raises(ValueError, match="Unsafe archive path rejected"):
        download_and_install_models(
            url="https://example.com/evil.tar.gz",
            dest_dir=tmp_path / "dest_evil",
        )


def test_production_compose_and_caddy_files_present() -> None:
    compose_prod = (ROOT_DIR / "docker-compose.prod.yml").read_text(encoding="utf-8")
    caddyfile = (ROOT_DIR / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    env_prod = (ROOT_DIR / ".env.prod.example").read_text(encoding="utf-8")

    assert "pgsty/minio:latest" in compose_prod
    assert "caddy:2-alpine" in compose_prod
    assert "./ml/saved_models:/app/ml/saved_models:ro" in compose_prod
    assert "reverse_proxy backend:8000" in caddyfile
    assert "reverse_proxy frontend:8080" in caddyfile
    assert "JWT_SECRET_KEY=" in env_prod
