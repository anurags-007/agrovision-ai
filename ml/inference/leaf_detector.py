"""Stage-1 Leaf Pre-Filter: ONNX Runtime (primary), PyTorch (.pt), or botanical contour fallback."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from ml.preprocessing.image_utils import get_eval_transforms, pil_to_normalized_chw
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
        self.model: nn.Module | None = None
        self.onnx_session = None
        self.onnx_output_names: list[str] = []
        self.transform = get_eval_transforms(224)
        self.mode = "contour_foliage_prefilter"

        onnx_path = weights_path.with_suffix(".onnx")
        if onnx_path.exists():
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_opts.intra_op_num_threads = max(1, min(os.cpu_count() or 4, 4))
                sess_opts.inter_op_num_threads = 1
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self.onnx_session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self.onnx_output_names = [o.name for o in self.onnx_session.get_outputs()]
                self.mode = "learned_onnx"
            except (ImportError, OSError, RuntimeError, ValueError):
                self.onnx_session = None

        if self.onnx_session is None and weights_path.exists():
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
            arch = ckpt.get("arch", "mobilenet_v3_small")
            if arch == "leaf_spatial_v1":
                from ml.training.train_leaf_detector import LeafSpatialDetector

                self.model = LeafSpatialDetector(pretrained=False).to(self.device)
            else:
                self.model = build_model(arch=arch, num_classes=2, pretrained=False).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.mode = f"learned_{arch}"

    def _find_primary_leaf_box(
        self, pil_img: Image.Image
    ) -> tuple[tuple[int, int, int, int] | None, float]:
        """Locate the dominant foliage contour bounding box to strip distracting edge clutter."""
        w, h = pil_img.size
        src_rgb = np.asarray(pil_img, dtype=np.uint8)
        rgb = (
            src_rgb
            if src_rgb.shape[0] == 256 and src_rgb.shape[1] == 256
            else cv2.resize(src_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        )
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

    @staticmethod
    def _decode_learned_bbox(
        pil_img: Image.Image,
        norm_box: np.ndarray,
    ) -> tuple[int, int, int, int] | None:
        """Convert normalized [x1, y1, x2, y2] predictions to a validated pixel crop box."""
        w, h = pil_img.size
        nx1, ny1, nx2, ny2 = [float(v) for v in norm_box[:4]]
        if nx2 <= nx1 or ny2 <= ny1:
            return None
        area_ratio = (nx2 - nx1) * (ny2 - ny1)
        if area_ratio < 0.06 or area_ratio > 0.90:
            return None
        pad = 0.06
        x1 = max(0, int((nx1 - pad) * w))
        y1 = max(0, int((ny1 - pad) * h))
        x2 = min(w, int((nx2 + pad) * w))
        y2 = min(h, int((ny2 + pad) * h))
        if (x2 - x1) < 64 or (y2 - y1) < 64:
            return None
        return (x1, y1, x2, y2)

    def inspect(self, pil_img: Image.Image) -> LeafDetectionResult:
        """Verify foliage presence and crop to primary leaf region using learned bbox or fallback."""
        hsv_box, foliage_ratio = self._find_primary_leaf_box(pil_img)

        if self.onnx_session is not None:
            tensor_np = pil_to_normalized_chw(pil_img, 224)
            out_names = ["logits", "bbox"] if "bbox" in self.onnx_output_names else ["logits"]
            outputs = self.onnx_session.run(out_names, {"image": tensor_np})
            logits = outputs[0][0]
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
            leaf_prob = float(probs[1])
            is_leaf = leaf_prob >= self.threshold
            crop_box = hsv_box
            if len(outputs) > 1 and is_leaf:
                learned_box = self._decode_learned_bbox(pil_img, outputs[1][0])
                if learned_box is not None:
                    crop_box = learned_box
            cropped = pil_img.crop(crop_box) if crop_box is not None else pil_img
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
            crop_box = hsv_box
            with torch.no_grad():
                out = self.model(tensor)
                if isinstance(out, tuple):
                    logits_t, bbox_t = out
                    probs_t = torch.softmax(logits_t, dim=1).squeeze(0)
                    leaf_prob = float(probs_t[1].item())
                    if leaf_prob >= self.threshold:
                        learned_box = self._decode_learned_bbox(
                            pil_img, bbox_t.squeeze(0).cpu().numpy()
                        )
                        if learned_box is not None:
                            crop_box = learned_box
                else:
                    probs_t = torch.softmax(out, dim=1).squeeze(0)
                    leaf_prob = float(probs_t[1].item())
            is_leaf = leaf_prob >= self.threshold
            cropped = pil_img.crop(crop_box) if crop_box is not None else pil_img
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

        cropped = pil_img.crop(hsv_box) if hsv_box is not None else pil_img
        pseudo_prob = min(1.0, foliage_ratio / 0.35)
        is_leaf = foliage_ratio >= 0.05
        return LeafDetectionResult(
            is_leaf=is_leaf,
            leaf_probability=round(pseudo_prob, 4),
            mode=self.mode,
            crop_box=hsv_box,
            cropped_image=cropped,
            rejection_reason=(
                None
                if is_leaf
                else "No coherent leaf foliage detected. Please upload a clear close-up leaf photo."
            ),
        )
