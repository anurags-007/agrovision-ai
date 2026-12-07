"""Download and safely verify production ONNX model artifacts from a release tarball."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DEST_DIR = ROOT_DIR / "ml" / "saved_models"

CORE_REQUIRED_FILES: tuple[str, ...] = (
    "best_convnext_tiny.onnx",
    "best_convnext_tiny.onnx.data",
    "leaf_detector.onnx",
    "leaf_detector.onnx.data",
    "severity_unet.onnx",
    "severity_unet.onnx.data",
    "ood_stats.npz",
    "model_metadata.json",
)


def _validate_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported model bundle URL (expected http/https): {url!r}")
    return url.strip()


def _compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_tar_safely(archive_path: Path, dest_dir: Path) -> list[str]:
    """Extract regular files from archive_path into dest_dir while rejecting path traversal/links."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[str] = []

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsafe non-regular archive entry rejected: {member.name}")
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive path rejected: {member.name}")
            if rel.parts and rel.parts[0] == "saved_models":
                rel = Path(*rel.parts[1:])
            if not rel.parts:
                continue

            target = (dest_resolved / rel).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Archive path escapes destination: {member.name}")

            src_file = tf.extractfile(member)
            if src_file is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with src_file, target.open("wb") as out:
                shutil.copyfileobj(src_file, out)
            extracted.append(str(rel).replace("\\", "/"))

    return extracted


def _fetch_expected_sha256(sha256_url: str) -> str:
    validated = _validate_http_url(sha256_url)
    with urllib.request.urlopen(validated, timeout=30) as resp:
        raw = resp.read().decode("utf-8").strip()
    token = raw.split()[0].lower() if raw else ""
    if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError(f"Invalid SHA-256 file contents at {sha256_url!r}")
    return token


def download_and_install_models(
    url: str,
    dest_dir: Path = DEFAULT_DEST_DIR,
    expected_sha256: str = "",
    sha256_url: str = "",
    force: bool = False,
) -> dict[str, object]:
    """Ensure required ONNX models exist in dest_dir, downloading and verifying when needed."""
    all_present = all((dest_dir / name).is_file() for name in CORE_REQUIRED_FILES)
    if all_present and not force:
        return {
            "status": "already_present",
            "dest_dir": str(dest_dir),
            "checked_files": list(CORE_REQUIRED_FILES),
        }

    bundle_url = _validate_http_url(url)
    resolved_sha = expected_sha256.strip().lower()
    if not resolved_sha and sha256_url.strip():
        resolved_sha = _fetch_expected_sha256(sha256_url)

    with tempfile.TemporaryDirectory(prefix="agrovision_models_") as tmpdir:
        archive_path = Path(tmpdir) / "models_bundle.tar.gz"
        with urllib.request.urlopen(bundle_url, timeout=300) as resp, archive_path.open("wb") as out:
            shutil.copyfileobj(resp, out)

        actual_sha = _compute_sha256(archive_path)
        if resolved_sha and actual_sha != resolved_sha:
            raise ValueError(
                f"SHA-256 checksum mismatch: expected {resolved_sha}, got {actual_sha}"
            )

        extracted = _extract_tar_safely(archive_path, dest_dir)

    missing_after = [name for name in CORE_REQUIRED_FILES if not (dest_dir / name).is_file()]
    if missing_after:
        raise FileNotFoundError(
            f"Bundle extracted but missing required artifacts: {', '.join(missing_after)}"
        )

    return {
        "status": "downloaded",
        "dest_dir": str(dest_dir),
        "sha256": actual_sha,
        "sha256_verified": bool(resolved_sha),
        "extracted_count": len(extracted),
        "extracted_files": extracted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AgroVision AI production ONNX models.")
    parser.add_argument("--url", default=os.getenv("MODEL_BUNDLE_URL", ""))
    parser.add_argument("--sha256", default=os.getenv("MODEL_BUNDLE_SHA256", ""))
    parser.add_argument("--sha256-url", default=os.getenv("MODEL_BUNDLE_SHA256_URL", ""))
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.url and all((args.dest / name).is_file() for name in CORE_REQUIRED_FILES):
        print(
            json.dumps(
                {
                    "status": "already_present",
                    "dest_dir": str(args.dest),
                    "checked_files": list(CORE_REQUIRED_FILES),
                },
                indent=2,
            )
        )
        return

    if not args.url:
        raise SystemExit(
            "Missing --url (or MODEL_BUNDLE_URL) and local ONNX models are incomplete."
        )

    summary = download_and_install_models(
        url=args.url,
        dest_dir=args.dest,
        expected_sha256=args.sha256,
        sha256_url=args.sha256_url,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
