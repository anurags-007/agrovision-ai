"""Production inference engine using ONNX Runtime (primary) or PyTorch fallback, adaptive TTA, two-stage OOD, and severity."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ml.inference.leaf_detector import DEFAULT_LEAF_DETECTOR_PATH, LeafPreFilter
from ml.inference.ood_detector import DEFAULT_OOD_STATS, FeatureOODDetector
from ml.inference.severity import (
    DEFAULT_UNET_PATH,
    _get_unet_onnx,
    estimate_leaf_severity,
)
from ml.preprocessing.image_utils import (
    assess_visual_quality,
    encode_rgb_png_base64,
    get_eval_transforms,
    get_tta_views,
    pil_to_normalized_chw,
    validate_and_load_image,
)
from ml.training.models import build_model, forward_with_features_and_cam

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_METADATA_PATH = ROOT_DIR / "ml" / "saved_models" / "model_metadata.json"

DOCUMENTED_CONFUSION_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"Corn___Gray_Leaf_Spot", "Corn___Northern_Leaf_Blight"}),
        frozenset({"Tomato___Late_blight", "Potato___Late_blight"}),
        frozenset({"Potato___Early_blight", "Potato___Late_blight"}),
        frozenset({"Tomato___Septoria_leaf_spot", "Tomato___Early_blight"}),
        frozenset({"Rice___Bacterial_Leaf_Blight", "Rice___Leaf_Blast"}),
        frozenset({"Tomato___Bacterial_spot", "Tomato___Septoria_leaf_spot"}),
        frozenset({"Tomato___Septoria_leaf_spot", "Pepper_bell___Bacterial_spot"}),
    }
)


@dataclass
class TopPrediction:
    label: str
    crop: str
    disease: str
    is_healthy: bool
    confidence_pct: float


@dataclass
class PredictionResult:
    is_supported: bool
    status: str  # "predicted" | "unknown_or_unsupported"
    rejection_reason: str | None
    label: str | None
    crop: str | None
    disease: str | None
    is_healthy: bool | None
    confidence_pct: float
    top_predictions: list[dict]
    co_infections: list[dict] = field(default_factory=list)
    severity: dict | None = None
    saliency_map_base64: str | None = None
    quality: dict = field(default_factory=dict)
    ood_diagnostics: dict | None = None
    model_version: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class DiseasePredictor:
    """ONNX-accelerated, two-stage OOD-hardened, adaptive-TTA crop disease predictor."""

    def __init__(
        self,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        model_path: Path | None = None,
        confidence_threshold: float | None = None,
        entropy_threshold: float | None = None,
        ood_stats_path: Path = DEFAULT_OOD_STATS,
        leaf_detector_path: Path = DEFAULT_LEAF_DETECTOR_PATH,
        severity_unet_path: Path | None = None,
        use_tta: bool = True,
        adaptive_tta: bool = True,
        prefer_onnx: bool = True,
        prefer_int8: bool = False,
        include_saliency: bool = True,
    ) -> None:
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {metadata_path}. Train and evaluate a model first."
            )

        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.labels: list[str] = self.metadata["labels"]
        self.class_lookup = {c["label"]: c for c in self.metadata["classes"]}
        self.arch: str = self.metadata["arch"]
        self.loss_mode: str = self.metadata.get("loss_mode", "single_label")
        self.image_size: int = int(self.metadata.get("image_size", 224))
        self.temperature: float = float(self.metadata.get("temperature", 1.0))
        self.model_version: str = self.metadata.get("model_version", f"{self.arch}-v1.0.0")
        self.use_tta = use_tta
        self.adaptive_tta = adaptive_tta
        self.include_saliency = include_saliency
        self.severity_unet_path = severity_unet_path

        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else float(self.metadata.get("confidence_threshold", 0.55))
        )
        self.entropy_threshold = (
            entropy_threshold
            if entropy_threshold is not None
            else float(self.metadata.get("entropy_threshold", 0.65))
        )

        ckpt_rel = model_path or (ROOT_DIR / self.metadata["checkpoint_path"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_eval_transforms(self.image_size)

        # Prefer ONNX Runtime session when available (optional INT8 + single-pass spatial_cam)
        self.onnx_session = None
        self._onnx_out_names: list[str] = ["logits", "features"]
        self._onnx_has_cam = False
        self.runtime_backend = "pytorch"
        int8_candidate = ckpt_rel.with_name(f"{ckpt_rel.stem}.int8.onnx")
        onnx_candidate = (
            int8_candidate
            if (prefer_int8 and int8_candidate.exists())
            else ckpt_rel.with_suffix(".onnx")
        )
        if prefer_onnx and onnx_candidate.exists():
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_opts.intra_op_num_threads = max(1, min(os.cpu_count() or 4, 4))
                sess_opts.inter_op_num_threads = 1
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if torch.cuda.is_available()
                    else ["CPUExecutionProvider"]
                )
                sess = ort.InferenceSession(
                    str(onnx_candidate), sess_options=sess_opts, providers=providers
                )
                out_names = [o.name for o in sess.get_outputs()]
                if "logits" in out_names and "features" in out_names:
                    self.onnx_session = sess
                    self._onnx_has_cam = "spatial_cam" in out_names
                    self._onnx_out_names = (
                        ["logits", "features", "spatial_cam"]
                        if self._onnx_has_cam
                        else ["logits", "features"]
                    )
                    self.runtime_backend = "onnxruntime"
                    # Pre-warm session once so first live request pays zero allocator jitter
                    dummy_in = np.zeros((1, 3, self.image_size, self.image_size), dtype=np.float32)
                    sess.run(self._onnx_out_names, {"image": dummy_in})
            except (ImportError, OSError, RuntimeError, ValueError):
                self.onnx_session = None

        self.model = None
        if self.onnx_session is None:
            ckpt = torch.load(ckpt_rel, map_location=self.device, weights_only=True)
            self.loss_mode = ckpt.get("loss_mode", self.loss_mode)
            self.model = build_model(
                arch=self.arch, num_classes=len(self.labels), pretrained=False
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()

        self.leaf_filter = LeafPreFilter(weights_path=leaf_detector_path)
        _ = _get_unet_onnx(self.severity_unet_path or DEFAULT_UNET_PATH)
        self.ood_detector = (
            FeatureOODDetector(stats_path=ood_stats_path) if ood_stats_path.exists() else None
        )

    def _run_onnx_np(self, arr_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        assert self.onnx_session is not None
        outputs = self.onnx_session.run(self._onnx_out_names, {"image": arr_in})
        cam_np = outputs[2] if self._onnx_has_cam and len(outputs) > 2 else None
        return outputs[0], outputs[1], cam_np

    def _run_batch(self, batch_tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Execute a forward pass via ONNX Runtime (preferred) or PyTorch fallback."""
        if self.onnx_session is not None:
            arr_in = np.ascontiguousarray(batch_tensor.numpy(), dtype=np.float32)
            logits_np, feats_np, _ = self._run_onnx_np(arr_in)
            return logits_np, feats_np

        assert self.model is not None
        with torch.no_grad():
            logits_t, feats_t, _ = forward_with_features_and_cam(
                self.model, self.arch, batch_tensor.to(self.device)
            )
        return logits_t.cpu().numpy(), feats_t.cpu().numpy()

    @staticmethod
    def _normalized_entropy(norm_dist: np.ndarray, num_classes: int) -> float:
        eps = 1e-12
        return -float(np.sum(norm_dist * np.log(np.clip(norm_dist, eps, 1.0)))) / math.log(
            max(num_classes, 2)
        )

    def _render_saliency_overlay(
        self,
        infer_img: Image.Image,
        primary_tensor: torch.Tensor | None,
        target_idx: int,
        base_logit: float,
        spatial_cam: np.ndarray | None = None,
    ) -> str | None:
        """Generate a 200x200 classifier saliency overlay via single-pass spatial CAM or fallback."""
        try:
            heat: np.ndarray | None = None
            if spatial_cam is not None:
                cam_2d = np.maximum(0.0, spatial_cam[0, target_idx]).astype(np.float32)
                heat = cv2.resize(cam_2d, (200, 200), interpolation=cv2.INTER_CUBIC)
            elif self.model is not None and primary_tensor is not None:
                inp = primary_tensor.clone().detach().to(self.device).requires_grad_(True)
                self.model.zero_grad(set_to_none=True)
                logits_t, _, _ = forward_with_features_and_cam(self.model, self.arch, inp)
                logits_t[0, target_idx].backward()
                if inp.grad is None:
                    return None
                grad = inp.grad.detach().abs().max(dim=1).values[0].cpu().numpy()
                grad = cv2.GaussianBlur(grad.astype(np.float32), (17, 17), sigmaX=4.0)
                heat = cv2.resize(grad, (200, 200), interpolation=cv2.INTER_CUBIC)
            elif self.onnx_session is not None and primary_tensor is not None:
                h_t, w_t = int(primary_tensor.shape[2]), int(primary_tensor.shape[3])
                yy, xx = np.mgrid[0:h_t, 0:w_t].astype(np.float32)
                centers = [
                    (h_t * 0.30, w_t * 0.30),
                    (h_t * 0.30, w_t * 0.70),
                    (h_t * 0.70, w_t * 0.30),
                    (h_t * 0.70, w_t * 0.70),
                ]
                sigma = max(h_t, w_t) * 0.28
                masks = []
                masked_tensors = []
                base_t = primary_tensor[0]
                for cy, cx in centers:
                    gauss = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma)))
                    masks.append(gauss)
                    keep = torch.from_numpy((1.0 - 0.85 * gauss)[None, :, :]).float()
                    masked_tensors.append(base_t * keep)
                batch_t = torch.stack(masked_tensors, dim=0)
                occ_logits, _ = self._run_batch(batch_t)
                drops = np.maximum(0.0, base_logit - occ_logits[:, target_idx])
                accum = np.zeros((h_t, w_t), dtype=np.float32)
                for drop, m in zip(drops, masks):
                    accum += float(drop) * m
                heat = cv2.resize(accum, (200, 200), interpolation=cv2.INTER_CUBIC)

            if heat is None:
                return None
            h_min, h_max = float(np.min(heat)), float(np.max(heat))
            if (h_max - h_min) < 1e-6:
                norm_u8 = np.zeros((200, 200), dtype=np.uint8)
            else:
                norm_u8 = np.clip(((heat - h_min) / (h_max - h_min)) * 255.0, 0, 255).astype(np.uint8)
            heatmap_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            base_arr = np.asarray(infer_img, dtype=np.uint8)
            base_rgb = cv2.resize(base_arr, (200, 200), interpolation=cv2.INTER_LINEAR).astype(
                np.float32
            )
            blended = np.clip(base_rgb * 0.58 + heatmap_rgb * 0.42, 0, 255).astype(np.uint8)
            return encode_rgb_png_base64(blended)
        except (OSError, RuntimeError, ValueError, cv2.error):
            return None

    def _logits_to_probs(self, logits_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaled = logits_np / max(self.temperature, 0.25)
        shifted = scaled - np.max(scaled)
        exp = np.exp(shifted)
        softmax_dist = exp / np.sum(exp)
        if self.loss_mode in {"multi_label", "focal_multi_label"}:
            probs = 1.0 / (1.0 + np.exp(-np.clip(scaled, -40.0, 40.0)))
            return probs, softmax_dist
        return softmax_dist, softmax_dist

    def predict(self, image_source: str | Path | bytes | Image.Image) -> PredictionResult:
        """Run quality gate -> Stage-1 leaf filter -> ONNX/PyTorch adaptive TTA -> Stage-2 OOD -> severity."""
        pil_img = (
            image_source.convert("RGB")
            if isinstance(image_source, Image.Image)
            else validate_and_load_image(image_source)
        )
        quality = assess_visual_quality(pil_img)
        quality_dict = asdict(quality)

        if not quality.is_acceptable:
            return PredictionResult(
                is_supported=False,
                status="unknown_or_unsupported",
                rejection_reason=quality.rejection_reason,
                label=None,
                crop=None,
                disease=None,
                is_healthy=None,
                confidence_pct=0.0,
                top_predictions=[],
                co_infections=[],
                severity=None,
                quality=quality_dict,
                ood_diagnostics={"stage": "visual_quality_gate", "runtime": self.runtime_backend},
                model_version=self.model_version,
            )

        leaf_res = self.leaf_filter.inspect(pil_img)
        if not leaf_res.is_leaf:
            return PredictionResult(
                is_supported=False,
                status="unknown_or_unsupported",
                rejection_reason=leaf_res.rejection_reason,
                label=None,
                crop=None,
                disease=None,
                is_healthy=None,
                confidence_pct=0.0,
                top_predictions=[],
                co_infections=[],
                severity=None,
                quality=quality_dict,
                ood_diagnostics={
                    "stage": "leaf_prefilter",
                    "runtime": self.runtime_backend,
                    "leaf_filter": leaf_res.to_meta_dict(),
                },
                model_version=self.model_version,
            )

        infer_img = leaf_res.cropped_image
        primary_tensor: torch.Tensor | None = None
        primary_cam: np.ndarray | None = None
        if self.onnx_session is not None:
            primary_arr = pil_to_normalized_chw(infer_img, self.image_size)
            primary_logits, primary_feats, primary_cam = self._run_onnx_np(primary_arr)
        else:
            primary_tensor = self.transform(infer_img).unsqueeze(0)
            primary_logits, primary_feats = self._run_batch(primary_tensor)
        probs_1, norm_1 = self._logits_to_probs(primary_logits[0])
        num_classes = len(self.labels)
        entropy_1 = self._normalized_entropy(norm_1, num_classes)
        max_p1 = float(np.max(probs_1))

        # Adaptive TTA: fast 1-view path when primary scan is already very confident & low-entropy
        tta_views_used = 1
        final_logits = primary_logits[0]
        final_feats = primary_feats[0]
        if self.use_tta and (not self.adaptive_tta or max_p1 < 0.92 or entropy_1 > 0.25):
            tta_tensors = torch.stack(get_tta_views(infer_img, self.image_size)[1:], dim=0)
            extra_logits, extra_feats = self._run_batch(tta_tensors)
            all_logits = np.concatenate([primary_logits, extra_logits], axis=0)
            all_feats = np.concatenate([primary_feats, extra_feats], axis=0)
            final_logits = np.mean(all_logits, axis=0)
            final_feats = np.mean(all_feats, axis=0)
            tta_views_used = int(all_logits.shape[0])

        probs, norm_dist = self._logits_to_probs(final_logits)
        max_idx = int(np.argmax(probs))
        max_prob = float(probs[max_idx])
        norm_entropy = self._normalized_entropy(norm_dist, num_classes)

        top_k = min(3, num_classes)
        top_idxs = np.argsort(-probs)[:top_k].tolist()
        top_predictions = []
        for idx in top_idxs:
            lbl = self.labels[idx]
            meta = self.class_lookup[lbl]
            top_predictions.append(
                asdict(
                    TopPrediction(
                        label=lbl,
                        crop=meta["crop"],
                        disease=meta["disease"],
                        is_healthy=bool(meta["is_healthy"]),
                        confidence_pct=round(float(probs[idx]) * 100.0, 2),
                    )
                )
            )

        co_infections = []
        base_secondary_threshold = (
            0.35 if self.loss_mode in {"multi_label", "focal_multi_label"} else 0.22
        )
        top_label = top_predictions[0]["label"] if top_predictions else ""
        for rank_idx, pred_item in enumerate(top_predictions):
            if rank_idx == 0 or pred_item["is_healthy"]:
                continue
            pair = frozenset({top_label, pred_item["label"]})
            req_thresh = (
                max(base_secondary_threshold, 0.55)
                if pair in DOCUMENTED_CONFUSION_PAIRS
                else base_secondary_threshold
            )
            if (pred_item["confidence_pct"] / 100.0) >= req_thresh:
                co_infections.append(pred_item)

        ood_diag: dict = {
            "stage": "feature_space_ood",
            "runtime": self.runtime_backend,
            "tta_views_used": tta_views_used,
            "leaf_filter": leaf_res.to_meta_dict(),
            "norm_entropy": round(norm_entropy, 4),
        }
        if self.ood_detector is not None:
            score_info = self.ood_detector.score(
                final_logits[None, :], final_feats[None, :]
            )
            ood_diag.update(score_info)
        else:
            ood_diag["is_ood"] = False

        rejection_reason = None
        if ood_diag.get("is_ood"):
            rejection_reason = (
                "Stage-2 OOD detector flagged this sample as out-of-distribution "
                "(unsupported crop species or non-target visual pattern)."
            )
        elif max_prob < self.confidence_threshold:
            rejection_reason = (
                f"Low calibrated confidence ({max_prob * 100:.1f}% < "
                f"{self.confidence_threshold * 100:.0f}% threshold). "
                "The image may depict an unsupported crop or unclear symptoms."
            )
        elif norm_entropy > self.entropy_threshold:
            rejection_reason = (
                "High prediction entropy across classes. "
                "Please capture a centered close-up leaf photo in natural lighting."
            )

        if rejection_reason is not None:
            return PredictionResult(
                is_supported=False,
                status="unknown_or_unsupported",
                rejection_reason=rejection_reason,
                label=None,
                crop=None,
                disease=None,
                is_healthy=None,
                confidence_pct=round(max_prob * 100.0, 2),
                top_predictions=top_predictions,
                co_infections=[],
                severity=None,
                quality=quality_dict,
                ood_diagnostics=ood_diag,
                model_version=self.model_version,
            )

        best_label = self.labels[max_idx]
        best_meta = self.class_lookup[best_label]
        severity = (
            estimate_leaf_severity(infer_img, unet_path=self.severity_unet_path).to_dict()
            if self.severity_unet_path is not None
            else estimate_leaf_severity(infer_img).to_dict()
        )
        if self.include_saliency:
            if primary_cam is None and primary_tensor is None and not self._onnx_has_cam:
                primary_tensor = self.transform(infer_img).unsqueeze(0)
            saliency_b64 = self._render_saliency_overlay(
                infer_img,
                primary_tensor,
                max_idx,
                float(primary_logits[0, max_idx]),
                spatial_cam=primary_cam,
            )
        else:
            saliency_b64 = None

        return PredictionResult(
            is_supported=True,
            status="predicted",
            rejection_reason=None,
            label=best_label,
            crop=best_meta["crop"],
            disease=best_meta["disease"],
            is_healthy=bool(best_meta["is_healthy"]),
            confidence_pct=round(max_prob * 100.0, 2),
            top_predictions=top_predictions,
            co_infections=co_infections,
            severity=severity,
            saliency_map_base64=saliency_b64,
            quality=quality_dict,
            ood_diagnostics=ood_diag,
            model_version=self.model_version,
        )
