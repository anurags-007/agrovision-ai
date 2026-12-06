"""Install GPU-trained artifacts from a Colab/Kaggle zip into ml/saved_models/ and verify live wiring."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SAVED_MODELS_DIR = ROOT_DIR / "ml" / "saved_models"


def install_weights_archive(
    zip_path: Path,
    target_dir: Path = SAVED_MODELS_DIR,
    verify_predictor: bool = True,
) -> dict:
    """Safely extract trained weights/metadata zip into target_dir and verify active runtime."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    extracted_files: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if rel.parts and rel.parts[0] == "saved_models":
                rel = Path(*rel.parts[1:])
            if not rel.parts:
                continue
            dest = (target_resolved / rel).resolve()
            if not dest.is_relative_to(target_resolved):
                raise ValueError(f"Unsafe zip entry rejected: {member.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, dest.open("wb") as out:
                out.write(src.read())
            extracted_files.append(str(rel).replace("\\", "/"))

    meta_path = target_resolved / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError("Extracted archive is missing model_metadata.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    # Sync dataset_report.json between packaged weights and ml/dataset/processed/
    packaged_report = target_resolved / "dataset_report.json"
    dest_report = ROOT_DIR / "ml" / "dataset" / "processed" / "dataset_report.json"
    if packaged_report.exists():
        dest_report.parent.mkdir(parents=True, exist_ok=True)
        dest_report.write_bytes(packaged_report.read_bytes())
    elif dest_report.exists():
        packaged_report.write_bytes(dest_report.read_bytes())

    summary: dict = {
        "extracted_count": len(extracted_files),
        "arch": metadata.get("arch"),
        "supported_classes": len(metadata.get("labels", [])),
        "test_metrics": metadata.get("test_metrics"),
        "runtime_backend": None,
        "leaf_detector_mode": None,
        "has_severity_unet_onnx": (target_resolved / "severity_unet.onnx").exists(),
        "has_leaf_detector_onnx": (target_resolved / "leaf_detector.onnx").exists(),
    }

    if verify_predictor:
        from ml.inference.predictor import DiseasePredictor

        predictor = DiseasePredictor(metadata_path=meta_path)
        summary["runtime_backend"] = predictor.runtime_backend
        summary["leaf_detector_mode"] = predictor.leaf_filter.mode

        from fastapi.testclient import TestClient

        from backend.app.api.predict import reset_predictor_cache
        from backend.app.config import settings
        from backend.app.main import app

        prev_meta = settings.model_metadata_path
        prev_model = settings.model_path
        settings.model_metadata_path = str(meta_path)
        if metadata.get("checkpoint_path"):
            ckpt_name = Path(metadata["checkpoint_path"]).name
            if (target_resolved / ckpt_name).exists():
                settings.model_path = str(target_resolved / ckpt_name)
        reset_predictor_cache()
        try:
            with TestClient(app) as tc:
                health = tc.get("/api/health")
                crops = tc.get("/api/crops?active_only=true")
                summary["health_status_code"] = health.status_code
                summary["active_crops_count"] = len(crops.json()) if crops.status_code == 200 else 0
        finally:
            settings.model_metadata_path = prev_meta
            settings.model_path = prev_model
            reset_predictor_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install GPU-trained AgroVision AI artifacts zip and verify live wiring."
    )
    parser.add_argument("--zip-path", type=Path, required=True, help="Path to artifacts .zip")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=SAVED_MODELS_DIR,
        help="Destination directory for extracted weights (default: ml/saved_models)",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip live predictor/API checks")
    args = parser.parse_args()

    res = install_weights_archive(
        args.zip_path,
        target_dir=args.target_dir,
        verify_predictor=not args.no_verify,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
