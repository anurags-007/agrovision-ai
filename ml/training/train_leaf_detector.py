"""Train a lightweight Stage-1 binary Leaf vs. Non-Leaf pre-filter (MobileNetV3-Small)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.preprocessing.image_utils import get_eval_transforms, get_train_transforms
from ml.training.models import build_model

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class BinaryLeafDataset(Dataset):
    """Loads positive leaf images (label=1) and negative non-leaf images (label=0)."""

    def __init__(self, samples: list[tuple[Path, int]], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), label


def train_leaf_detector(
    pos_dir: Path,
    neg_dir: Path,
    output_path: Path,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 3e-4,
    pretrained: bool = True,
) -> dict:
    pos_files = [p for p in pos_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    neg_files = [p for p in neg_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not pos_files or not neg_files:
        raise ValueError("Both positive leaf and negative non-leaf directories must contain images.")

    rng = random.Random(42)
    if len(pos_files) > max(len(neg_files) * 4, 1800):
        rng.shuffle(pos_files)
        pos_files = pos_files[: max(len(neg_files) * 4, 1800)]

    all_samples = [(p, 1) for p in pos_files] + [(p, 0) for p in neg_files]
    rng.shuffle(all_samples)
    split_idx = int(len(all_samples) * 0.85)
    train_ds = BinaryLeafDataset(all_samples[:split_idx], get_train_transforms(224))
    val_ds = BinaryLeafDataset(all_samples[split_idx:], get_eval_transforms(224))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("mobilenet_v3_small", num_classes=2, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_pos = max(len(pos_files), 1)
    n_neg = max(len(neg_files), 1)
    class_weights = torch.tensor(
        [(n_pos + n_neg) / (2.0 * n_neg), (n_pos + n_neg) / (2.0 * n_pos)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    num_workers = 4 if torch.cuda.is_available() else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += int((model(x).argmax(1) == y).sum().item())
                total += y.size(0)
        val_acc = correct / max(total, 1)
        if val_acc >= best_acc:
            best_acc = val_acc
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"arch": "mobilenet_v3_small", "model_state_dict": model.state_dict(), "val_acc": val_acc},
                output_path,
            )
        print(f"[leaf_detector] Epoch {epoch}/{epochs} | val_acc={val_acc:.4f}")

    # Export ONNX model alongside .pt checkpoint
    onnx_path = output_path.with_suffix(".onnx")
    if output_path.exists():
        best_ckpt = torch.load(output_path, map_location="cpu", weights_only=True)
        export_m = build_model("mobilenet_v3_small", num_classes=2, pretrained=False)
        export_m.load_state_dict(best_ckpt["model_state_dict"])
        export_m.eval()
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            export_m,
            (dummy,),
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=18,
        )

    return {
        "best_val_acc": round(best_acc, 4),
        "output_path": str(output_path),
        "onnx_path": str(onnx_path) if onnx_path.exists() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 binary Leaf vs Non-Leaf pre-filter.")
    parser.add_argument("--pos-dir", type=Path, required=True)
    parser.add_argument("--neg-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ml/saved_models/leaf_detector.pt"),
    )
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    train_leaf_detector(args.pos_dir, args.neg_dir, args.output, epochs=args.epochs)


if __name__ == "__main__":
    main()
