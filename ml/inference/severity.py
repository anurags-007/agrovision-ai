"""Leaf severity assessment module: ONNX U-Net -> PyTorch U-Net -> OpenCV HSV fallback & mask overlay."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from ml.preprocessing.image_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    encode_rgb_png_base64,
    pil_to_normalized_chw,
)
from ml.training.unet_severity import LeafLesionUNet

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_UNET_PATH = ROOT_DIR / "ml" / "saved_models" / "severity_unet.pt"

SEVERITY_DISCLAIMER = (
    "Visual severity estimate based on leaf vs. lesion segmentation. "
    "This is not a laboratory diagnosis and is independent of classification confidence."
)


@dataclass(frozen=True)
class SeverityEstimate:
    healthy_leaf_area_pct: float
    affected_leaf_area_pct: float
    visible_damage_pct: float
    severity_category: str
    leaf_coverage_pct: float
    segmentation_method: str
    segmentation_confidence: float
    overlay_mask_base64: str | None
    is_experimental: bool
    disclaimer: str

    def to_dict(self) -> dict:
        return asdict(self)


def categorize_severity(damage_pct: float) -> str:
    """Map percentage of visible symptomatic leaf area to an agricultural severity tier."""
    if damage_pct < 2.0:
        return "Healthy"
    if damage_pct < 15.0:
        return "Mild"
    if damage_pct < 40.0:
        return "Moderate"
    return "Severe"


_SEVERITY_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def _render_overlay_base64(
    rgb: np.ndarray,
    healthy_mask: np.ndarray,
    lesion_mask: np.ndarray,
) -> str:
    """Blend translucent green (healthy) and crimson/amber (lesion) segmentation masks onto leaf preview."""
    overlay = rgb.astype(np.float32)
    healthy_only = healthy_mask & (~lesion_mask)

    overlay[healthy_only] = overlay[healthy_only] * 0.65 + np.array([22, 163, 74], dtype=np.float32) * 0.35
    overlay[lesion_mask] = overlay[lesion_mask] * 0.45 + np.array([225, 29, 72], dtype=np.float32) * 0.55

    leaf_u8 = (healthy_mask | lesion_mask).astype(np.uint8) * 255
    contours, _ = cv2.findContours(leaf_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    cv2.drawContours(out_u8, contours, -1, (255, 255, 255), 1)
    resized_u8 = cv2.resize(out_u8, (200, 200), interpolation=cv2.INTER_LINEAR)
    return encode_rgb_png_base64(resized_u8)


_unet_pt_cache: dict[str, tuple[LeafLesionUNet, int, torch.device]] = {}
_unet_onnx_cache: dict[str, object] = {}


def _get_unet_onnx(unet_path: Path):
    onnx_path = unet_path.with_suffix(".onnx")
    if not onnx_path.exists():
        return None
    key = str(onnx_path.resolve())
    if key not in _unet_onnx_cache:
        try:
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, min(os.cpu_count() or 4, 4))
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            _unet_onnx_cache[key] = ort.InferenceSession(
                key, sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
        except (ImportError, OSError, RuntimeError, ValueError):
            return None
    return _unet_onnx_cache[key]


def _get_unet_pt(unet_path: Path):
    if not unet_path.exists():
        return None
    key = str(unet_path.resolve())
    if key not in _unet_pt_cache:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(unet_path, map_location=device, weights_only=True)
        img_size = int(ckpt.get("image_size", 256))
        model = LeafLesionUNet(num_classes=3, pretrained_encoder=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _unet_pt_cache[key] = (model, img_size, device)
    return _unet_pt_cache[key]


def _mask_probs_to_estimate(
    image: Image.Image,
    probs: np.ndarray,
    img_size: int,
    method: str,
) -> SeverityEstimate | None:
    pred_mask = np.argmax(probs, axis=0)
    seg_conf = float(np.mean(np.max(probs, axis=0)))
    if seg_conf < 0.60:
        return None
    healthy_mask = pred_mask == 1
    lesion_mask = pred_mask == 2
    leaf_mask = healthy_mask | lesion_mask
    leaf_pixels = int(np.count_nonzero(leaf_mask))
    total_pixels = int(img_size * img_size)
    if leaf_pixels < 150:
        return None

    affected_pixels = int(np.count_nonzero(lesion_mask))
    affected_pct = round((affected_pixels / leaf_pixels) * 100.0, 2)
    healthy_pct = round(100.0 - affected_pct, 2)
    rgb = np.array(image.resize((img_size, img_size), Image.Resampling.BILINEAR))
    return SeverityEstimate(
        healthy_leaf_area_pct=healthy_pct,
        affected_leaf_area_pct=affected_pct,
        visible_damage_pct=affected_pct,
        severity_category=categorize_severity(affected_pct),
        leaf_coverage_pct=round((leaf_pixels / total_pixels) * 100.0, 2),
        segmentation_method=method,
        segmentation_confidence=round(seg_conf, 4),
        overlay_mask_base64=_render_overlay_base64(rgb, healthy_mask, lesion_mask),
        is_experimental=False,
        disclaimer=SEVERITY_DISCLAIMER,
    )


def estimate_leaf_severity(
    image: Image.Image,
    unet_path: Path = DEFAULT_UNET_PATH,
) -> SeverityEstimate:
    """Estimate visible leaf damage via ONNX U-Net, PyTorch U-Net, or OpenCV HSV fallback."""
    img_size = 256
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")

    onnx_sess = _get_unet_onnx(unet_path)
    if onnx_sess is not None:
        tensor_np = pil_to_normalized_chw(rgb_img, img_size)
        logits = onnx_sess.run(["mask_logits"], {"image": tensor_np})[0][0]
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp, axis=0, keepdims=True)
        est = _mask_probs_to_estimate(rgb_img, probs, img_size, method="learned_unet_onnx")
        if est is not None:
            return est

    loaded_pt = _get_unet_pt(unet_path)
    if loaded_pt is not None:
        model, pt_size, device = loaded_pt
        tensor = _SEVERITY_TRANSFORM(rgb_img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
        est = _mask_probs_to_estimate(rgb_img, probs, pt_size, method="learned_unet")
        if est is not None:
            return est

    # Emergency fallback: OpenCV HSV foliage vs chlorotic/necrotic lesion segmentation
    src_rgb = np.asarray(rgb_img, dtype=np.uint8)
    rgb = (
        src_rgb
        if src_rgb.shape[0] == 256 and src_rgb.shape[1] == 256
        else cv2.resize(src_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    )
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    healthy_mask = (hue >= 34) & (hue <= 88) & (sat >= 28) & (val >= 28) & (val <= 245)
    chlorotic_mask = (hue >= 18) & (hue < 34) & (sat >= 35) & (val >= 35) & (val <= 245)
    necrotic_mask = (hue >= 5) & (hue < 18) & (sat >= 30) & (val >= 20) & (val <= 210)
    dark_lesion_mask = (hue >= 10) & (hue <= 45) & (sat >= 20) & (val >= 15) & (val < 55)

    lesion_raw = chlorotic_mask | necrotic_mask | dark_lesion_mask
    foliage_raw = (healthy_mask | lesion_raw).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    foliage_clean = cv2.morphologyEx(foliage_raw, cv2.MORPH_CLOSE, kernel)
    foliage_clean = cv2.morphologyEx(foliage_clean, cv2.MORPH_OPEN, kernel)

    leaf_mask = foliage_clean > 0
    leaf_pixels = int(np.count_nonzero(leaf_mask))
    total_pixels = int(rgb.shape[0] * rgb.shape[1])

    if leaf_pixels < 150:
        return SeverityEstimate(
            healthy_leaf_area_pct=0.0,
            affected_leaf_area_pct=0.0,
            visible_damage_pct=0.0,
            severity_category="Healthy",
            leaf_coverage_pct=0.0,
            segmentation_method="opencv_hsv_fallback",
            segmentation_confidence=0.0,
            overlay_mask_base64=None,
            is_experimental=True,
            disclaimer=SEVERITY_DISCLAIMER,
        )

    affected_mask = leaf_mask & lesion_raw & (~healthy_mask)
    healthy_leaf_only = leaf_mask & (~affected_mask)
    affected_pixels = int(np.count_nonzero(affected_mask))

    affected_pct = round((affected_pixels / leaf_pixels) * 100.0, 2)
    healthy_pct = round(100.0 - affected_pct, 2)
    leaf_cov_pct = round((leaf_pixels / total_pixels) * 100.0, 2)

    return SeverityEstimate(
        healthy_leaf_area_pct=healthy_pct,
        affected_leaf_area_pct=affected_pct,
        visible_damage_pct=affected_pct,
        severity_category=categorize_severity(affected_pct),
        leaf_coverage_pct=leaf_cov_pct,
        segmentation_method="opencv_hsv_fallback",
        segmentation_confidence=round(min(1.0, leaf_cov_pct / 40.0), 4),
        overlay_mask_base64=_render_overlay_base64(rgb, healthy_leaf_only, affected_mask),
        is_experimental=True,
        disclaimer=SEVERITY_DISCLAIMER,
    )
