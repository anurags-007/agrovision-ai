"""Ensure CI / clean checkouts have valid ML weights, sample E2E fixtures, and dataset manifests."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.evaluation.export_onnx import export_checkpoint
from ml.training.models import build_model
from ml.training.unet_severity import LeafLesionUNet


def _make_synthetic_leaf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    rng = np.random.default_rng(7)
    img = Image.new("RGB", (256, 256), (225, 225, 225))
    draw = ImageDraw.Draw(img)
    # Leaf blade in natural foliage green
    draw.ellipse([36, 28, 220, 228], fill=(56, 138, 62), outline=(38, 100, 44), width=3)
    # Leaf midrib + early blight lesions for severity segmentation contrast
    draw.line([(128, 34), (128, 224)], fill=(92, 165, 86), width=3)
    for cx, cy, r in [(95, 95, 16), (156, 132, 19), (112, 168, 14)]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(120, 74, 34), outline=(72, 42, 18))
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.integers(-6, 7, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, format="JPEG", quality=92)


def _make_synthetic_ood(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    # Smooth gradient (low Laplacian variance, zero green foliage) so quality/OOD gates reject reliably
    grad = np.linspace(60, 140, 256, dtype=np.uint8)[:, None]
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :, 0] = 35
    arr[:, :, 1] = grad // 2
    arr[:, :, 2] = grad
    Image.fromarray(arr).save(path, format="JPEG", quality=92)


def _download_bundle_if_configured(save_dir: Path) -> bool:
    bundle_url = os.environ.get("MODEL_BUNDLE_URL", "").strip()
    if not bundle_url:
        return False
    from scripts.install_trained_weights import install_weights_archive

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        print("[CI Fixtures] Downloading model bundle from MODEL_BUNDLE_URL...")
        urllib.request.urlretrieve(bundle_url, tmp_path)
        install_weights_archive(tmp_path, target_dir=save_dir, verify_predictor=False)
        return True
    finally:
        tmp_path.unlink(missing_ok=True)


def ensure_ci_fixtures() -> dict:
    save_dir = ROOT_DIR / "ml" / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = ROOT_DIR / "ml" / "dataset" / "raw"
    ood_dir = ROOT_DIR / "ml" / "dataset" / "ood"
    proc_dir = ROOT_DIR / "ml" / "dataset" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    test_leaf = raw_dir / "Tomato___Early_blight" / "pv_00594.jpg"
    healthy_leaf = raw_dir / "Tomato___healthy" / "pv_00001.jpg"
    ood_leaf = ood_dir / "Peach___Bacterial_spot" / "ood_000.jpg"
    _make_synthetic_leaf(test_leaf)
    _make_synthetic_leaf(healthy_leaf)
    _make_synthetic_ood(ood_leaf)

    # Sync dataset_report.json between ml/dataset/processed/ and ml/saved_models/
    proc_report = proc_dir / "dataset_report.json"
    saved_report = save_dir / "dataset_report.json"
    if proc_report.exists() and not saved_report.exists():
        shutil.copy2(proc_report, saved_report)
    elif saved_report.exists() and not proc_report.exists():
        shutil.copy2(saved_report, proc_report)

    # Ensure splits_manifest.csv has at least minimal test rows if gitignored in CI
    manifest_path = proc_dir / "splits_manifest.csv"
    if not manifest_path.exists():
        with manifest_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label", "crop", "disease", "is_healthy", "split", "source"])
            writer.writerow(
                [
                    "ml/dataset/raw/Tomato___Early_blight/pv_00594.jpg",
                    "Tomato___Early_blight",
                    "Tomato",
                    "Early Blight",
                    "False",
                    "test",
                    "plantvillage",
                ]
            )
            writer.writerow(
                [
                    "ml/dataset/raw/Tomato___healthy/pv_00001.jpg",
                    "Tomato___healthy",
                    "Tomato",
                    "Healthy",
                    "True",
                    "test",
                    "plantvillage",
                ]
            )

    meta_path = save_dir / "model_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    arch = meta["arch"]
    labels = meta["labels"]
    ckpt_path = ROOT_DIR / meta["checkpoint_path"]

    if not ckpt_path.exists() or not ckpt_path.with_suffix(".onnx").exists():
        _download_bundle_if_configured(save_dir)

    generated_models = False
    if not ckpt_path.exists() or not ckpt_path.with_suffix(".onnx").exists():
        print(f"[CI Fixtures] Generating deterministic lightweight CI ONNX weights for {arch}...")
        model = build_model(arch=arch, num_classes=len(labels), pretrained=False)
        model.eval()
        # Bias penultimate linear layer cleanly toward Tomato___Early_blight for deterministic CI smoke E2E
        target_idx = (
            labels.index("Tomato___Early_blight") if "Tomato___Early_blight" in labels else 0
        )
        with torch.no_grad():
            for name, param in reversed(list(model.named_parameters())):
                if "bias" in name and param.ndim == 1 and param.shape[0] == len(labels):
                    param.zero_()
                    param[target_idx] = 6.0
                elif "weight" in name and param.ndim == 2 and param.shape[0] == len(labels):
                    param.zero_()
                    break
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": arch,
                "labels": labels,
                "image_size": int(meta.get("image_size", 224)),
                "loss_mode": meta.get("loss_mode", "focal_multi_label"),
                "model_state_dict": model.state_dict(),
            },
            ckpt_path,
        )
        export_checkpoint(ckpt_path, output_dir=save_dir)
        generated_models = True

    ld_pt = save_dir / "leaf_detector.pt"
    if not ld_pt.with_suffix(".onnx").exists():
        ld_model = build_model("mobilenet_v3_small", num_classes=2, pretrained=False).eval()
        # Ensure Stage-1 ONNX approves valid images while HSV visual_quality rejects pure blue/magenta OOD
        with torch.no_grad():
            for name, param in reversed(list(ld_model.named_parameters())):
                if "bias" in name and param.ndim == 1 and param.shape[0] == 2:
                    param.copy_(torch.tensor([-3.0, 3.0]))
                elif "weight" in name and param.ndim == 2 and param.shape[0] == 2:
                    param.zero_()
                    break
        torch.save({"arch": "mobilenet_v3_small", "model_state_dict": ld_model.state_dict()}, ld_pt)
        dummy_ld = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            ld_model,
            (dummy_ld,),
            str(ld_pt.with_suffix(".onnx")),
            input_names=["image"],
            output_names=["logits"],
            opset_version=18,
        )
        generated_models = True

    seg_pt = save_dir / "severity_unet.pt"
    if not seg_pt.with_suffix(".onnx").exists():
        unet = LeafLesionUNet(num_classes=3, pretrained_encoder=False).eval()
        torch.save(
            {"arch": "mobilenet_v3_small_unet", "image_size": 256, "model_state_dict": unet.state_dict()},
            seg_pt,
        )
        dummy_seg = torch.randn(1, 3, 256, 256)
        torch.onnx.export(
            unet,
            (dummy_seg,),
            str(seg_pt.with_suffix(".onnx")),
            input_names=["image"],
            output_names=["mask_logits"],
            opset_version=18,
        )
        generated_models = True

    ood_npz = save_dir / "ood_stats.npz"
    if not ood_npz.exists():
        feat_dim = 768 if "convnext" in arch or "swin" in arch else 1280
        np.savez_compressed(
            ood_npz,
            class_means=np.zeros((len(labels), feat_dim), dtype=np.float32),
            precision_matrix=np.eye(feat_dim, dtype=np.float32),
            temperature=np.array([float(meta.get("temperature", 1.0))], dtype=np.float32),
            energy_threshold=np.array([50.0], dtype=np.float32),
            mahalanobis_threshold=np.array([500.0], dtype=np.float32),
            energy_mean=np.array([0.0], dtype=np.float32),
            energy_std=np.array([10.0], dtype=np.float32),
            mahal_mean=np.array([0.0], dtype=np.float32),
            mahal_std=np.array([50.0], dtype=np.float32),
            cos_mean=np.array([0.5], dtype=np.float32),
            cos_std=np.array([0.5], dtype=np.float32),
            normalize_features=np.array([1], dtype=np.int32),
            combined_threshold=np.array([50.0], dtype=np.float32),
        )
        generated_models = True

    return {
        "status": "ok",
        "generated_ci_models": generated_models,
        "onnx_present": ckpt_path.with_suffix(".onnx").exists(),
        "test_leaf": str(test_leaf),
    }


if __name__ == "__main__":
    print(json.dumps(ensure_ci_fixtures(), indent=2))
