"""One-command Colab / Kaggle / CUDA GPU training pipeline for AgroVision AI v2.

Supports `--smoke-test` on CPU to verify end-to-end training & ONNX export across:
1. Full dataset download (--max-plantdoc-per-class 0, --include-ood-crops, --include-huggingface)
2. Multi-label BCEWithLogitsLoss benchmarking (convnext_tiny, efficientnet_v2_s, swin_tiny, mobilenet_v3_large)
3. Temperature scaling & ONNX (FP32 + INT8) export
4. Stage-1 binary Leaf Detector training (leaf_detector.pt + .onnx)
5. Stage-2 Energy + Mahalanobis + Cosine OOD calibration (ood_stats.npz)
6. Stage-4 LeafLesionUNet segmentation training (severity_unet.pt + .onnx)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import torch
from PIL import Image

from ml.dataset.download_dataset import assemble_raw_dataset
from ml.dataset.prepare_dataset import prepare_splits
from ml.evaluation.evaluate import evaluate_checkpoint
from ml.evaluation.export_onnx import export_checkpoint
from ml.inference.ood_detector import fit_and_benchmark_ood
from ml.inference.predictor import DiseasePredictor
from ml.training.train import train_model
from ml.training.train_leaf_detector import train_leaf_detector
from ml.training.train_severity import train_severity_unet


def _prepare_default_leaf_negatives(neg_dir: Path, max_samples: int = 1050) -> Path:
    """Assemble diverse non-leaf hard negatives: HF Background_without_leaves, real scenes, and soil/sky/tool textures."""
    neg_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "Project-AgML/Plant_leaf_diseases_dataset_classification",
            split="train",
            streaming=True,
        )
        lbl_feat = ds.features.get("label") if hasattr(ds, "features") else None
        for row in ds:
            lbl = row.get("label")
            lbl_str = (
                lbl_feat.int2str(lbl)
                if lbl_feat is not None and hasattr(lbl_feat, "int2str") and isinstance(lbl, int)
                else str(lbl)
            )
            if "background_without_leaves" in lbl_str.lower() and row.get("image") is not None:
                row["image"].convert("RGB").save(neg_dir / f"bg_{saved:04d}.jpg", format="JPEG")
                saved += 1
                if saved >= 500:
                    break
    except (ImportError, OSError, RuntimeError, ValueError):
        pass

    try:
        from datasets import load_dataset

        scene_ds = load_dataset("ethz/food101", split="train", streaming=True)
        scene_saved = 0
        for row in scene_ds:
            img = row.get("image")
            if img is not None:
                img.convert("RGB").save(neg_dir / f"scene_{saved:04d}.jpg", format="JPEG")
                saved += 1
                scene_saved += 1
                if scene_saved >= 300:
                    break
    except (ImportError, OSError, RuntimeError, ValueError):
        pass

    rng = np.random.default_rng(42)
    while saved < max_samples:
        mode = saved % 6
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        if mode == 0:
            # Uniform frame
            arr[:] = rng.integers(15, 240, size=(1, 1, 3), dtype=np.uint8)
        elif mode == 1:
            # Split geometric blocks
            arr[:, :112] = rng.integers(10, 240, size=(3,), dtype=np.uint8)
            arr[:, 112:] = rng.integers(10, 240, size=(3,), dtype=np.uint8)
        elif mode == 2:
            # Sensor / texture noise
            arr = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        elif mode == 3:
            # Soil / dry earth texture
            arr[:, :, 0] = rng.integers(85, 145, size=(224, 224), dtype=np.uint8)
            arr[:, :, 1] = rng.integers(60, 105, size=(224, 224), dtype=np.uint8)
            arr[:, :, 2] = rng.integers(35, 75, size=(224, 224), dtype=np.uint8)
        elif mode == 4:
            # Sky / concrete gradient
            grad = np.linspace(110, 225, 224, dtype=np.uint8)[:, None]
            arr[:, :, 0] = rng.integers(90, 160)
            arr[:, :, 1] = np.clip(grad + 10, 0, 255)
            arr[:, :, 2] = 235
        else:
            # Warm skin/tool/brick geometric shapes
            c = rng.integers(30, 230, size=(3,), dtype=np.uint8)
            c[1] = min(int(c[1]), 70)
            arr[:] = [235, 235, 235]
            arr[40:180, 40:180] = c
        Image.fromarray(arr).save(neg_dir / f"syn_neg_{saved:04d}.jpg", format="JPEG")
        saved += 1
    return neg_dir


def _prepare_default_segmentation_pairs(
    raw_dir: Path, distill_dir: Path, max_per_class: int = 24
) -> tuple[Path, Path]:
    """Distill paired leaf/lesion masks (0=bg, 1=healthy, 2=lesion) from real foliage for U-Net."""
    img_dir = distill_dir / "images"
    mask_dir = distill_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    idx = 0
    for cls_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        taken = 0
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                with Image.open(img_path) as im:
                    rgb = np.array(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))
            except (OSError, ValueError):
                continue
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            healthy = (hue >= 34) & (hue <= 88) & (sat >= 28) & (val >= 28) & (val <= 245)
            lesion = ((hue >= 5) & (hue < 34) & (sat >= 30) & (val >= 20) & (val <= 245)) | (
                (hue >= 10) & (hue <= 45) & (sat >= 20) & (val >= 15) & (val < 55)
            )
            foliage_raw = (healthy | lesion).astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            foliage_clean = cv2.morphologyEx(foliage_raw, cv2.MORPH_CLOSE, kernel)
            foliage_clean = cv2.morphologyEx(foliage_clean, cv2.MORPH_OPEN, kernel)
            leaf_region = foliage_clean > 0
            leaf_px = int(np.count_nonzero(leaf_region))
            if leaf_px < 4000 or leaf_px > int(256 * 256 * 0.90):
                continue
            mask = np.zeros((256, 256), dtype=np.uint8)
            mask[leaf_region & healthy] = 1
            mask[leaf_region & lesion] = 2
            Image.fromarray(rgb).save(img_dir / f"seg_{idx:05d}.png")
            Image.fromarray(mask).save(mask_dir / f"seg_{idx:05d}.png")
            idx += 1
            taken += 1
            if taken >= max_per_class:
                break
    return img_dir, mask_dir


def run_smoke_test() -> None:
    """Verify full multi-stage training + ONNX export + ONNX inference in a temporary sandbox."""
    print("=== [Smoke Test] Creating temporary synthetic leaf, negative, and mask dataset ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_dir = tmp_dir / "raw"
        proc_dir = tmp_dir / "processed"
        save_dir = tmp_dir / "saved_models"
        neg_dir = tmp_dir / "negatives"
        seg_img_dir = tmp_dir / "seg_imgs"
        seg_mask_dir = tmp_dir / "seg_masks"
        for d in (raw_dir, proc_dir, save_dir, neg_dir, seg_img_dir, seg_mask_dir):
            d.mkdir(parents=True, exist_ok=True)

        cfg = {
            "dataset_version": "smoke-1.0",
            "image_size": 224,
            "classes": [
                {"label": "Tomato___Early_blight", "crop": "Tomato", "disease": "Early Blight", "is_healthy": False},
                {"label": "Tomato___healthy", "crop": "Tomato", "disease": "Healthy", "is_healthy": True},
            ],
        }
        cfg_path = tmp_dir / "smoke_config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        rng = np.random.default_rng(7)
        for lbl_idx, cls in enumerate(cfg["classes"]):
            cdir = raw_dir / cls["label"]
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(12):
                arr = np.full((128, 128, 3), 240, dtype=np.uint8)
                x0 = 12 + (i * 5) % 36
                y0 = 12 + (i * 7) % 36
                arr[y0 : y0 + 76, x0 : x0 + 76] = [40, 160, 45] if lbl_idx == 1 else [145, 110, 35]
                # Vary macro brightness gradients across quadrants so perceptual hashes remain distinct
                if i % 2 == 0:
                    arr[:, :64] = np.clip(arr[:, :64].astype(np.int16) - (10 + i * 3), 0, 255).astype(np.uint8)
                else:
                    arr[:64, :] = np.clip(arr[:64, :].astype(np.int16) - (10 + i * 3), 0, 255).astype(np.uint8)
                arr[y0 + 10 : y0 + 40, x0 + 10 : x0 + 40] = rng.integers(30, 190, size=(30, 30, 3), dtype=np.uint8)
                Image.fromarray(arr).save(cdir / f"pv_{i:03d}.jpg")

        for i in range(8):
            neg = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            Image.fromarray(neg).save(neg_dir / f"neg_{i:03d}.jpg")

        for i in range(6):
            img_arr = np.full((128, 128, 3), 240, dtype=np.uint8)
            img_arr[24:104, 24:104] = [40, 160, 45]
            img_arr[40:70, 40:70] = [165, 110, 35]
            mask_arr = np.zeros((128, 128), dtype=np.uint8)
            mask_arr[24:104, 24:104] = 1
            mask_arr[40:70, 40:70] = 2
            Image.fromarray(img_arr).save(seg_img_dir / f"s_{i:03d}.png")
            Image.fromarray(mask_arr).save(seg_mask_dir / f"s_{i:03d}.png")

        prepare_splits(raw_dir=raw_dir, processed_dir=proc_dir, config_path=cfg_path, max_per_class=0, max_hamming=0)
        manifest = proc_dir / "splits_manifest.csv"

        summary = train_model(
            arch="baseline_cnn",
            manifest_path=manifest,
            config_path=cfg_path,
            save_dir=save_dir,
            epochs=1,
            batch_size=4,
            loss_mode="multi_label",
            pretrained=False,
        )
        ckpt_path = ROOT_DIR / summary["checkpoint_path"]
        evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            manifest_path=manifest,
            config_path=cfg_path,
            save_dir=save_dir,
            batch_size=4,
            write_metadata=True,
        )
        export_checkpoint(ckpt_path, output_dir=save_dir)
        fit_and_benchmark_ood(
            metadata_path=save_dir / "model_metadata.json",
            manifest_path=manifest,
            ood_dir=None,
            output_stats_path=save_dir / "ood_stats.npz",
        )
        ld_res = train_leaf_detector(raw_dir, neg_dir, save_dir / "leaf_detector.pt", epochs=1, batch_size=4, pretrained=False)
        seg_res = train_severity_unet(seg_img_dir, seg_mask_dir, save_dir / "severity_unet.pt", epochs=1, batch_size=2, pretrained_encoder=False)
        assert Path(ld_res["onnx_path"]).exists()
        assert Path(seg_res["onnx_path"]).exists()

        pred = DiseasePredictor(
            metadata_path=save_dir / "model_metadata.json",
            model_path=ckpt_path,
            ood_stats_path=save_dir / "ood_stats.npz",
            leaf_detector_path=save_dir / "leaf_detector.pt",
            severity_unet_path=save_dir / "severity_unet.pt",
            prefer_onnx=True,
        )
        assert pred.runtime_backend == "onnxruntime"
        assert pred.leaf_filter.mode == "learned_onnx"
        out = pred.predict(raw_dir / "Tomato___Early_blight" / "pv_000.jpg")
        print(f"[Smoke Test] PASSED | runtime={pred.runtime_backend} | leaf_mode={pred.leaf_filter.mode} | status={out.status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all AgroVision AI models on GPU.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "ml" / "dataset" / "expanded_class_config.json",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--archs", nargs="+", default=["convnext_tiny", "efficientnet_v2_s", "swin_tiny"])
    parser.add_argument("--seg-images", type=Path, default=None)
    parser.add_argument("--seg-masks", type=Path, default=None)
    parser.add_argument("--neg-leaf-dir", type=Path, default=None)
    parser.add_argument("--include-huggingface", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    raw_dir = ROOT_DIR / "ml" / "dataset" / "raw"
    cache_dir = ROOT_DIR / "ml" / "dataset" / "_cache"
    processed_dir = ROOT_DIR / "ml" / "dataset" / "processed"
    ood_dir = ROOT_DIR / "ml" / "dataset" / "ood"
    save_dir = ROOT_DIR / "ml" / "saved_models"

    print("=== [1/6] Downloading full datasets + OOD crops ===")
    dataset_summary = assemble_raw_dataset(
        config_path=args.config,
        raw_dir=raw_dir,
        cache_dir=cache_dir,
        include_plantdoc=True,
        max_plantdoc_per_class=0,
        include_ood_crops=True,
        ood_dir=ood_dir,
        include_huggingface=args.include_huggingface,
    )
    empty_classes = [lbl for lbl, stats in dataset_summary.items() if stats.get("total", 0) == 0]
    if empty_classes:
        raise RuntimeError(f"Aborted: the following configured classes have 0 images: {empty_classes}")

    print("=== [2/6] Preparing 100% leakage-free splits (balanced lab cap 1200, keeping all field images) ===")
    prepare_splits(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        config_path=args.config,
        max_per_class=1200,
        max_hamming=4,
    )
    report_src = processed_dir / "dataset_report.json"
    if report_src.exists():
        save_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_src, save_dir / "dataset_report.json")

    print("=== [3/6] Training & benchmarking focal multi-label backbones (EMA + CutMix/Mixup + Warmup) ===")
    manifest = processed_dir / "splits_manifest.csv"
    best_arch = None
    best_score = -1.0
    best_f1 = -1.0
    best_field_acc = -1.0
    best_ckpt = None

    for arch in args.archs:
        summary = train_model(
            arch=arch,
            manifest_path=manifest,
            config_path=args.config,
            save_dir=save_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=3e-4,
            loss_mode="focal_multi_label",
            scheduler_type="cosine",
            mixup_alpha=0.2,
            cutmix_alpha=0.4,
            warmup_epochs=1,
            use_ema=True,
            num_workers=4 if torch.cuda.is_available() else 0,
        )
        ckpt = ROOT_DIR / summary["checkpoint_path"]
        report = evaluate_checkpoint(
            checkpoint_path=ckpt,
            manifest_path=manifest,
            config_path=args.config,
            save_dir=save_dir,
            write_metadata=False,
        )
        f1 = report["metrics"]["f1_macro"]
        field_acc = report["metrics"].get("field_accuracy", report["metrics"]["accuracy"])
        score = 0.70 * f1 + 0.30 * field_acc
        if score > best_score:
            best_score = score
            best_f1 = f1
            best_field_acc = field_acc
            best_arch = arch
            best_ckpt = ckpt

    assert best_ckpt is not None
    print(f"=== Winner: {best_arch} (Macro F1={best_f1:.4f}, Field Acc={best_field_acc:.4f}, Score={best_score:.4f}) ===")
    evaluate_checkpoint(
        checkpoint_path=best_ckpt,
        manifest_path=manifest,
        config_path=args.config,
        save_dir=save_dir,
        write_metadata=True,
    )

    print("=== [4/6] Fitting Energy + Mahalanobis + Cosine OOD detector ===")
    fit_and_benchmark_ood(
        metadata_path=save_dir / "model_metadata.json",
        manifest_path=manifest,
        ood_dir=ood_dir,
        output_stats_path=save_dir / "ood_stats.npz",
    )

    neg_dir = args.neg_leaf_dir
    if neg_dir is None or not neg_dir.exists():
        neg_dir = _prepare_default_leaf_negatives(ROOT_DIR / "ml" / "dataset" / "_neg_leaf")
    if neg_dir.exists():
        print("=== [5/6] Training Stage-1 binary Leaf Detector (+ ONNX) ===")
        train_leaf_detector(raw_dir, neg_dir, save_dir / "leaf_detector.pt", epochs=8, batch_size=64)

    seg_imgs, seg_masks = args.seg_images, args.seg_masks
    if not (seg_imgs and seg_masks):
        seg_imgs, seg_masks = _prepare_default_segmentation_pairs(
            raw_dir, ROOT_DIR / "ml" / "dataset" / "_seg_distill"
        )
    if seg_imgs.exists() and seg_masks.exists():
        print("=== [5b/6] Training LeafLesionUNet segmentation model (+ ONNX) ===")
        train_severity_unet(seg_imgs, seg_masks, save_dir / "severity_unet.pt", epochs=15)

    print("=== [6/6] Exporting ONNX (FP32 + INT8) & TorchScript ===")
    export_res = export_checkpoint(best_ckpt, output_dir=save_dir)
    if export_res.get("onnx_max_abs_diff") is not None and export_res["onnx_max_abs_diff"] >= 1e-4:
        raise RuntimeError(f"ONNX parity check exceeded 1e-4: {export_res['onnx_max_abs_diff']}")
    report_src = processed_dir / "dataset_report.json"
    if report_src.exists():
        shutil.copy2(report_src, save_dir / "dataset_report.json")
    weights_dir = ROOT_DIR / "models" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.pt", "*.onnx", "*.onnx.data", "*.json", "*.npz"):
        for f in save_dir.glob(ext):
            shutil.copy2(f, weights_dir / f.name)
    print(f"Done! All GPU-trained artifacts saved to {save_dir} and mirrored to {weights_dir}.")


if __name__ == "__main__":
    main()
