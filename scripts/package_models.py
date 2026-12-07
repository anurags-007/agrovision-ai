"""Package production ONNX inference weights and metadata into a release tarball + SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = ROOT_DIR / "ml" / "saved_models"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "dist"

REQUIRED_RUNTIME_FILES: tuple[str, ...] = (
    "best_convnext_tiny.onnx",
    "best_convnext_tiny.onnx.data",
    "leaf_detector.onnx",
    "leaf_detector.onnx.data",
    "severity_unet.onnx",
    "severity_unet.onnx.data",
    "ood_stats.npz",
    "model_metadata.json",
    "dataset_report.json",
    "evaluation_convnext_tiny.json",
    "confusion_matrix_convnext_tiny.png",
)

OPTIONAL_RUNTIME_FILES: tuple[str, ...] = (
    "best_convnext_tiny.int8.onnx",
)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file using buffered reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def package_model_bundle(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    version: str = "v1.0.0",
    include_int8: bool = True,
) -> dict[str, object]:
    """Bundle verified production ONNX artifacts into a compressed archive and SHA-256 file."""
    missing = [name for name in REQUIRED_RUNTIME_FILES if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required model artifacts in {source_dir}: {', '.join(missing)}"
        )

    files_to_pack: list[Path] = [source_dir / name for name in REQUIRED_RUNTIME_FILES]
    if include_int8:
        for name in OPTIONAL_RUNTIME_FILES:
            opt_path = source_dir / name
            if opt_path.is_file():
                files_to_pack.append(opt_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"agrovision-models-{version}.tar.gz"
    archive_path = output_dir / archive_name
    sha_path = output_dir / f"{archive_name}.sha256"

    with tarfile.open(archive_path, "w:gz", compresslevel=6) as tf:
        for src in files_to_pack:
            tf.add(src, arcname=src.name, recursive=False)

    sha256_hex = compute_sha256(archive_path)
    sha_path.write_text(f"{sha256_hex}  {archive_name}\n", encoding="utf-8")

    return {
        "archive": str(archive_path),
        "sha256_file": str(sha_path),
        "sha256": sha256_hex,
        "size_mb": round(archive_path.stat().st_size / (1024 * 1024), 2),
        "files": [p.name for p in files_to_pack],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle AgroVision AI production ONNX models.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--no-int8", action="store_true")
    args = parser.parse_args()

    result = package_model_bundle(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        version=args.version,
        include_int8=not args.no_int8,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
