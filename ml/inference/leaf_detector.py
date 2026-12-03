"""Stage-1 Leaf Pre-Filter: ONNX Runtime (primary), PyTorch (.pt), or botanical contour fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ml.preprocessing.image_utils import get_eval_transforms
from ml.training.models import build_model

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_LEAF_DETECTOR_PATH = ROOT_DIR / "ml" / "saved_models" / "leaf_detector.pt"


@dataclass(frozen=True)
class LeafDetectionResult:
    is_leaf: bool
    leaf_probability: float
    mode: str
    crop_box: tuple[int, int, int, int] | None
    cropped_image: Image.Image
    rejection_reason: str | None = None

    def to_meta_dict(self) -> dict:
        data = asdict(self)
        data.pop("cropped_image", None)
        return data


class LeafPreFilter:
    """Three-tier Stage-1 leaf gate: ONNX Runtime -> PyTorch .pt -> contour foliage fallback."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_LEAF_DETECTOR_PATH,
        threshold: float = 0.50,
    ) -> None:
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.onnx_session = None
        self.transform = get_eval_transforms(224)
        self.mode = "contour_foliage_prefilter"

        onnx_path = weights_path.with_suffix(".onnx")
        if onnx_path.exists():
            try:
                import onnxruntime as ort

                self.onnx_session = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"]
                )
                self.mode = "learned_onnx"
            except (ImportError, OSError, RuntimeError, ValueError):
                self.onnx_session = None

        if self.onnx_session is None and weights_path.exists():
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
            arch = ckpt.get("arch", "mobilenet_v3_small")
            self.model = build_model(arch=arch, num_classes=2, pretrained=False).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.mode = f"learned_{arch}"

    def _find_primary_leaf_box(
        self, pil_img: Image.Image
    ) -> tuple[tuple[int, int, int, int] | None, float]:
        """Locate the dominant foliage contour bounding box to strip distracting edge clutter."""
        w, h = pil_img.size
        rgb = np.array(pil_img.resize((256, 256), Image.Resampling.BILINEAR))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        foliage = ((hue >= 10) & (hue <= 95) & (sat >= 22) & (val >= 20) & (val <= 245)).astype(
            np.uint8
        ) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        foliage_closed = cv2.morphologyEx(foliage, cv2.MORPH_CLOSE, kernel)
        foliage_clean = cv2.morphologyEx(foliage_closed, cv2.MORPH_OPEN, kernel)

        foliage_ratio = float(np.count_nonzero(foliage_clean)) / float(256 * 256)
        contours, _ = cv2.findContours(foliage_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, foliage_ratio

        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / float(256 * 256)
        if area_ratio < 0.08 or area_ratio > 0.88:
            return None, foliage_ratio

        x, y, bw, bh = cv2.boundingRect(largest)
        pad_x = int(bw * 0.12)
        pad_y = int(bh * 0.12)
        x1 = max(0, int((x - pad_x) * (w / 256.0)))
        y1 = max(0, int((y - pad_y) * (h / 256.0)))
        x2 = min(w, int((x + bw + pad_x) * (w / 256.0)))
        y2 = min(h, int((y + bh + pad_y) * (h / 256.0)))

        if (x2 - x1) < 64 or (y2 - y1) < 64:
            return None, foliage_ratio
        return (x1, y1, x2, y2), foliage_ratio

    def inspect(self, pil_img: Image.Image) -> LeafDetectionResult:
        """Verify foliage presence and crop to primary leaf region when beneficial."""
        crop_box, foliage_ratio = self._find_primary_leaf_box(pil_img)
        cropped = pil_img.crop(crop_box) if crop_box is not None else pil_img

        if self.onnx_session is not None:
            tensor_np = self.transform(pil_img).unsqueeze(0).numpy().astype(np.float32)
            logits = self.onnx_session.run(["logits"], {"image": tensor_np})[0][0]
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
            leaf_prob = float(probs[1])
            is_leaf = leaf_prob >= self.threshold
            return LeafDetectionResult(
                is_leaf=is_leaf,
                leaf_probability=round(leaf_prob, 4),
                mode=self.mode,
                crop_box=crop_box,
                cropped_image=cropped,
                rejection_reason=(
                    None
                    if is_leaf
                    else "Stage-1 Leaf Detector (ONNX) did not detect a plant leaf in the image."
                ),
            )

        if self.model is not None:
            tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs_t = torch.softmax(self.model(tensor), dim=1).squeeze(0)
                leaf_prob = float(probs_t[1].item())
            is_leaf = leaf_prob >= self.threshold
            return LeafDetectionResult(
                is_leaf=is_leaf,
                leaf_probability=round(leaf_prob, 4),
                mode=self.mode,
                crop_box=crop_box,
                cropped_image=cropped,
                rejection_reason=(
                    None
                    if is_leaf
                    else "Stage-1 Leaf Detector did not detect a plant leaf in the image."
                ),
            )

        pseudo_prob = min(1.0, foliage_ratio / 0.35)
        is_leaf = foliage_ratio >= 0.05
        return LeafDetectionResult(
            is_leaf=is_leaf,
            leaf_probability=round(pseudo_prob, 4),
            mode=self.mode,
            crop_box=crop_box,
            cropped_image=cropped,
            rejection_reason=(
                None
                if is_leaf
                else "No coherent leaf foliage detected. Please upload a clear close-up leaf photo."
            ),
        )
