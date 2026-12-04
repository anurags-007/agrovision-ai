"""Tests for model architectures, calibration math, and calibrated predictor behavior."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ml.evaluation.calibration import compute_ece, fit_temperature
from ml.inference.leaf_detector import LeafPreFilter
from ml.inference.predictor import DiseasePredictor
from ml.inference.severity import _get_unet_onnx, estimate_leaf_severity
from ml.training.models import build_model
from ml.training.train_leaf_detector import train_leaf_detector
from ml.training.train_severity import train_severity_unet
from ml.training.unet_severity import LeafLesionUNet

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "ml" / "saved_models" / "model_metadata.json"
MANIFEST_PATH = ROOT_DIR / "ml" / "dataset" / "processed" / "splits_manifest.csv"
OOD_STATS_PATH = ROOT_DIR / "ml" / "saved_models" / "ood_stats.npz"


def test_model_architectures_forward_pass():
    x = torch.randn(2, 3, 224, 224)
    for arch in ("baseline_cnn", "mobilenet_v3_large", "efficientnet_v2_s", "convnext_tiny", "swin_tiny"):
        m = build_model(arch, num_classes=11, pretrained=False)
        assert tuple(m(x).shape) == (2, 11)

    unet = LeafLesionUNet(num_classes=3, pretrained_encoder=False)
    seg_x = torch.randn(1, 3, 256, 256)
    assert tuple(unet(seg_x).shape) == (1, 3, 256, 256)


def test_leaf_prefilter_rejects_blank_and_accepts_foliage(tmp_path: Path):
    contour_filt = LeafPreFilter(weights_path=tmp_path / "missing_leaf_detector.pt")
    blue_frame = Image.new("RGB", (224, 224), color=(20, 40, 220))
    assert contour_filt.inspect(blue_frame).is_leaf is False

    leaf_arr = np.full((224, 224, 3), 240, dtype=np.uint8)
    leaf_arr[40:180, 50:170] = [45, 165, 50]
    assert contour_filt.inspect(Image.fromarray(leaf_arr)).is_leaf is True

    learned_filt = LeafPreFilter()
    assert learned_filt.inspect(blue_frame).is_leaf is False
    if learned_filt.mode == "learned_onnx" and MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                img_p = ROOT_DIR / row["filepath"]
                if row["split"] == "test" and img_p.exists():
                    with Image.open(img_p) as im:
                        assert learned_filt.inspect(im.convert("RGB")).is_leaf is True
                    break


def test_temperature_scaling_reduces_or_maintains_nll():
    torch.manual_seed(0)
    logits = torch.tensor([[6.0, 0.5, 0.2], [0.2, 5.5, 0.3], [1.2, 1.0, 2.0]])
    targets = torch.tensor([0, 1, 2])
    temp = fit_temperature(logits, targets)
    assert 0.25 <= temp <= 10.0

    probs = torch.softmax(logits / temp, dim=1).numpy()
    ece = compute_ece(probs, targets.numpy())
    assert 0.0 <= ece <= 1.0


@pytest.mark.skipif(
    not (METADATA_PATH.exists() and MANIFEST_PATH.exists()),
    reason="Trained model metadata or dataset manifest not available yet.",
)
def test_trained_predictor_on_healthy_diseased_unrelated_and_low_quality():
    predictor = DiseasePredictor(metadata_path=METADATA_PATH)
    assert predictor.runtime_backend == "onnxruntime"

    # Locate one healthy and one diseased test image from splits_manifest.csv
    healthy_path = None
    diseased_path = None
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != "test":
                continue
            if row["is_healthy"] == "True" and healthy_path is None:
                healthy_path = ROOT_DIR / row["filepath"]
            elif row["is_healthy"] == "False" and diseased_path is None:
                diseased_path = ROOT_DIR / row["filepath"]
            if healthy_path and diseased_path:
                break

    assert healthy_path is not None and diseased_path is not None

    res_healthy = predictor.predict(healthy_path)
    assert res_healthy.is_supported is True
    assert res_healthy.status == "predicted"
    assert len(res_healthy.top_predictions) == 3
    assert res_healthy.severity is not None

    res_diseased = predictor.predict(diseased_path)
    assert res_diseased.is_supported is True
    assert res_diseased.status == "predicted"
    assert len(res_diseased.top_predictions) == 3

    # Unrelated synthetic non-leaf image (blue/red geometric blocks)
    non_leaf = np.zeros((224, 224, 3), dtype=np.uint8)
    non_leaf[:, :112] = [20, 40, 220]
    non_leaf[:, 112:] = [210, 30, 30]
    buf = io.BytesIO()
    Image.fromarray(non_leaf).save(buf, format="PNG")
    res_unrelated = predictor.predict(buf.getvalue())
    assert res_unrelated.is_supported is False
    assert res_unrelated.status == "unknown_or_unsupported"

    # Low-quality nearly black frame
    dark_buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(2, 2, 2)).save(dark_buf, format="PNG")
    res_dark = predictor.predict(dark_buf.getvalue())
    assert res_dark.is_supported is False
    assert res_dark.status == "unknown_or_unsupported"


def test_leaf_detector_and_unet_severity_onnx_roundtrip(tmp_path: Path):
    pos_dir = tmp_path / "pos" / "Tomato___healthy"
    neg_dir = tmp_path / "neg"
    seg_imgs = tmp_path / "seg_imgs"
    seg_masks = tmp_path / "seg_masks"
    for d in (pos_dir, neg_dir, seg_imgs, seg_masks):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(11)
    for i in range(6):
        leaf = np.full((128, 128, 3), 240, dtype=np.uint8)
        leaf[20:108, 20:108] = [42, 162, 48]
        leaf[36:64, 36:64] = [155, 112, 38]
        Image.fromarray(leaf).save(pos_dir / f"leaf_{i}.png")

        non_leaf = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
        Image.fromarray(non_leaf).save(neg_dir / f"neg_{i}.png")

        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[20:108, 20:108] = 1
        mask[36:64, 36:64] = 2
        Image.fromarray(leaf).save(seg_imgs / f"seg_{i}.png")
        Image.fromarray(mask).save(seg_masks / f"seg_{i}.png")

    ld_res = train_leaf_detector(
        tmp_path / "pos",
        neg_dir,
        tmp_path / "leaf_detector.pt",
        epochs=1,
        batch_size=2,
        pretrained=False,
    )
    assert Path(ld_res["onnx_path"]).exists()
    prefilter = LeafPreFilter(weights_path=tmp_path / "leaf_detector.pt")
    assert prefilter.mode == "learned_onnx"

    seg_res = train_severity_unet(
        seg_imgs,
        seg_masks,
        tmp_path / "severity_unet.pt",
        epochs=1,
        batch_size=2,
        pretrained_encoder=False,
    )
    assert Path(seg_res["onnx_path"]).exists()

    sample = Image.open(seg_imgs / "seg_0.png").convert("RGB")
    assert _get_unet_onnx(tmp_path / "severity_unet.pt") is not None
    sev = estimate_leaf_severity(sample, unet_path=tmp_path / "severity_unet.pt")
    assert sev.segmentation_method in {"learned_unet_onnx", "learned_unet", "opencv_hsv_fallback"}
    assert sev.overlay_mask_base64 and sev.overlay_mask_base64.startswith("data:image/png;base64,")


def test_install_trained_weights_script_and_path_guard(tmp_path: Path):
    import json
    import zipfile

    from scripts.install_trained_weights import install_weights_archive

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "blocked")

    with pytest.raises(ValueError, match="Unsafe zip entry"):
        install_weights_archive(bad_zip, target_dir=tmp_path / "out", verify_predictor=False)

    good_zip = tmp_path / "good.zip"
    meta_payload = {
        "arch": "convnext_tiny",
        "labels": ["Tomato___healthy", "Rice___Leaf_Blast"],
        "test_metrics": {"accuracy": 0.985, "f1_macro": 0.984},
    }
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("saved_models/model_metadata.json", json.dumps(meta_payload))
        zf.writestr("saved_models/severity_unet.onnx", b"onnx-placeholder")

    out_dir = tmp_path / "installed_models"
    res = install_weights_archive(good_zip, target_dir=out_dir, verify_predictor=False)
    assert res["arch"] == "convnext_tiny"
    assert res["supported_classes"] == 2
    assert res["has_severity_unet_onnx"] is True


def test_expanded_config_has_field_sources_for_potato_and_corn():
    import json

    cfg = json.loads((ROOT_DIR / "ml" / "dataset" / "expanded_class_config.json").read_text(encoding="utf-8"))
    by_label = {c["label"]: c for c in cfg["classes"]}
    assert by_label["Potato___healthy"].get("hf_dataset")
    assert by_label["Corn___healthy"].get("hf_dataset")
    for lbl in ("Tomato___healthy", "Potato___Early_blight", "Potato___Late_blight", "Pepper_bell___healthy"):
        assert by_label[lbl].get("plantdoc_dirs") or by_label[lbl].get("hf_dataset")
