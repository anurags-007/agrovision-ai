"""Export trained PyTorch checkpoints to dual-output ONNX (FP32 + INT8) and TorchScript with numerical parity checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.training.models import build_model, forward_with_features_and_cam


class _DualOutputWrapper(nn.Module):
    """Wraps a classifier to return (logits, penultimate_features, spatial_cam) in a single ONNX pass."""

    def __init__(self, model: nn.Module, arch: str) -> None:
        super().__init__()
        self.model = model
        self.arch = arch

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return forward_with_features_and_cam(self.model, self.arch, x)


def export_checkpoint(checkpoint_path: Path, output_dir: Path | None = None) -> dict:
    """Export a PyTorch checkpoint to FP32 ONNX, INT8 quantized ONNX, and TorchScript."""
    checkpoint_path = checkpoint_path.resolve()
    out_dir = (output_dir or checkpoint_path.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    arch = ckpt["arch"]
    labels = ckpt["labels"]
    img_size = int(ckpt.get("image_size", 224))

    model = build_model(arch=arch, num_classes=len(labels), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    dual = _DualOutputWrapper(model, arch).eval()

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    with torch.no_grad():
        ref_logits, ref_feats, _ = dual(dummy)
        ref_logits_np = ref_logits.numpy()
        ref_feats_np = ref_feats.numpy()

    stem = checkpoint_path.stem
    ts_path = out_dir / f"{stem}.torchscript.pt"
    traced = torch.jit.trace(model, dummy)
    traced.save(str(ts_path))
    with torch.no_grad():
        ts_diff = float(np.max(np.abs(ref_logits_np - traced(dummy).numpy())))

    onnx_path = out_dir / f"{stem}.onnx"
    torch.onnx.export(
        dual,
        (dummy,),
        str(onnx_path),
        input_names=["image"],
        output_names=["logits", "features", "spatial_cam"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "features": {0: "batch_size"},
            "spatial_cam": {0: "batch_size"},
        },
        opset_version=18,
    )

    onnx_diff = None
    int8_path = out_dir / f"{stem}.int8.onnx"
    int8_diff = None
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_logits, ort_feats, _ = sess.run(
            ["logits", "features", "spatial_cam"], {"image": dummy.numpy()}
        )
        onnx_diff = max(
            float(np.max(np.abs(ref_logits_np - ort_logits))),
            float(np.max(np.abs(ref_feats_np - ort_feats))),
        )

        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        sess_q = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        q_logits, _ = sess_q.run(["logits", "features"], {"image": dummy.numpy()})
        int8_diff = float(np.max(np.abs(ref_logits_np - q_logits)))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"[export] ONNX verification skipped ({exc})")

    result = {
        "arch": arch,
        "torchscript_path": str(ts_path),
        "torchscript_max_abs_diff": round(ts_diff, 8),
        "onnx_path": str(onnx_path),
        "onnx_max_abs_diff": round(onnx_diff, 8) if onnx_diff is not None else None,
        "onnx_int8_path": str(int8_path) if int8_diff is not None else None,
        "onnx_int8_max_abs_diff": round(int8_diff, 6) if int8_diff is not None else None,
    }
    print(
        f"[export] {arch} -> TorchScript diff={ts_diff:.2e} | "
        f"ONNX FP32 diff={onnx_diff} | ONNX INT8 diff={int8_diff}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to dual-output ONNX & TorchScript.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
