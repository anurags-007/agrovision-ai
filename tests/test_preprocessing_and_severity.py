"""Unit tests for preprocessing, quality gates, duplicate clustering, and experimental severity."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageFilter

from ml.dataset.prepare_dataset import cluster_near_duplicates
from ml.inference.severity import categorize_severity, estimate_leaf_severity
from ml.preprocessing.image_utils import (
    InvalidImageError,
    assess_visual_quality,
    compute_dhash,
    get_eval_transforms,
    get_train_transforms,
    hamming_distance,
    validate_and_load_image,
)


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_validate_and_load_image_accepts_valid_and_rejects_invalid():
    valid = Image.new("RGB", (256, 256), color=(40, 140, 50))
    loaded = validate_and_load_image(_to_png_bytes(valid))
    assert loaded.size == (256, 256)
    assert loaded.mode == "RGB"

    tiny = Image.new("RGB", (32, 32), color=(40, 140, 50))
    with pytest.raises(InvalidImageError):
        validate_and_load_image(_to_png_bytes(tiny))

    with pytest.raises(InvalidImageError):
        validate_and_load_image(b"not-a-valid-image-payload")


def test_visual_quality_rejects_dark_uniform_and_blurry_frames():
    dark = Image.new("RGB", (224, 224), color=(3, 3, 3))
    assert not assess_visual_quality(dark).is_acceptable

    # High-frequency textured leaf-like patch passes quality gate
    rng = np.random.default_rng(7)
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :, 1] = rng.integers(90, 180, size=(224, 224), dtype=np.uint8)
    arr[:, :, 0] = rng.integers(20, 60, size=(224, 224), dtype=np.uint8)
    arr[:, :, 2] = rng.integers(20, 60, size=(224, 224), dtype=np.uint8)
    sharp_leaf = Image.fromarray(arr)
    report = assess_visual_quality(sharp_leaf)
    assert report.is_acceptable
    assert report.plant_pixel_ratio > 0.5

    # Heavily blurred smooth gradient fails sharpness gate
    smooth = sharp_leaf.filter(ImageFilter.GaussianBlur(radius=14))
    blur_report = assess_visual_quality(smooth)
    assert not blur_report.is_acceptable


def test_dhash_near_duplicate_clustering():
    img1 = Image.new("RGB", (128, 128), color=(30, 150, 40))
    arr = np.array(img1)
    arr[:64, :64] = [200, 180, 40]
    img_a = Image.fromarray(arr)
    img_b = img_a.resize((120, 120))  # scaled near-duplicate
    img_c = Image.new("RGB", (128, 128), color=(180, 20, 20))
    arr_c = np.array(img_c)
    arr_c[64:, 64:] = [20, 20, 220]
    img_c = Image.fromarray(arr_c)

    ha, hb, hc = compute_dhash(img_a), compute_dhash(img_b), compute_dhash(img_c)
    assert hamming_distance(ha, hb) <= 4
    clusters = cluster_near_duplicates([ha, hb, hc], max_hamming=4)
    assert clusters[0] == clusters[1]


def test_transforms_output_shape():
    img = Image.new("RGB", (300, 240), color=(50, 140, 60))
    t_train = get_train_transforms(224)(img)
    t_eval = get_eval_transforms(224)(img)
    assert tuple(t_train.shape) == (3, 224, 224)
    assert tuple(t_eval.shape) == (3, 224, 224)


def test_experimental_severity_estimation(tmp_path):
    # Healthy green leaf on white background (explicit HSV fallback + active ONNX/default path)
    arr = np.full((256, 256, 3), 245, dtype=np.uint8)
    arr[40:216, 40:216] = [40, 160, 45]
    hsv_healthy = estimate_leaf_severity(Image.fromarray(arr), unet_path=tmp_path / "missing_unet.pt")
    assert hsv_healthy.is_experimental is True
    assert hsv_healthy.segmentation_method == "opencv_hsv_fallback"
    assert hsv_healthy.severity_category == "Healthy"
    assert hsv_healthy.affected_leaf_area_pct < 2.0

    healthy_est = estimate_leaf_severity(Image.fromarray(arr))
    assert healthy_est.severity_category == "Healthy"
    assert healthy_est.affected_leaf_area_pct < 2.0
    assert healthy_est.overlay_mask_base64 is not None
    assert healthy_est.overlay_mask_base64.startswith("data:image/png;base64,")

    # Add 30% brown/yellow necrotic lesions inside leaf region
    arr[60:150, 60:150] = [165, 110, 30]
    diseased_est = estimate_leaf_severity(Image.fromarray(arr))
    assert diseased_est.affected_leaf_area_pct > 15.0
    assert diseased_est.severity_category in {"Moderate", "Severe"}
    assert categorize_severity(1.0) == "Healthy"
    assert categorize_severity(10.0) == "Mild"
    assert categorize_severity(25.0) == "Moderate"
    assert categorize_severity(55.0) == "Severe"
