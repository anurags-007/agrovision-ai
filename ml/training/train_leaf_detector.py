"""Train a Stage-1 Leaf Pre-Filter + Spatial Bounding-Box Localizer (MobileNetV3-Small dual head)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from ml.preprocessing.image_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    CutPasteBackgroundDebias,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class LeafSpatialDetector(nn.Module):
    """Dual-head MobileNetV3-Small returning (leaf_logits, normalized_bbox[x1, y1, x2, y2])."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_dim = int(backbone.classifier[0].in_features)
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
        )
        self.cls_head = nn.Linear(256, 2)
        self.bbox_head = nn.Linear(256, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.avgpool(self.features(x))
        emb = self.shared_fc(feat)
        logits = self.cls_head(emb)
        # Predict center (cx, cy) & size (w, h) in (0, 1) -> ordered corners [x1, y1, x2, y2]
        raw_box = torch.sigmoid(self.bbox_head(emb))
        cx, cy = raw_box[:, 0], raw_box[:, 1]
        bw = torch.clamp(raw_box[:, 2], min=0.08, max=1.0)
        bh = torch.clamp(raw_box[:, 3], min=0.08, max=1.0)
        x1 = torch.clamp(cx - bw * 0.5, min=0.0, max=0.95)
        y1 = torch.clamp(cy - bh * 0.5, min=0.0, max=0.95)
        x2 = torch.clamp(cx + bw * 0.5, min=0.05, max=1.0)
        y2 = torch.clamp(cy + bh * 0.5, min=0.05, max=1.0)
        bbox = torch.stack([x1, y1, x2, y2], dim=1)
        return logits, bbox


class SpatialLeafDataset(Dataset):
    """Loads positive leaf crops (with synthetic cluttered-field localization) and negatives."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        is_train: bool = True,
        image_size: int = 224,
    ) -> None:
        self.samples = samples
        self.is_train = is_train
        self.image_size = image_size
        self.color_aug = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04)
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")

        bbox = torch.tensor([0.02, 0.02, 0.98, 0.98], dtype=torch.float32)
        if label == 1 and self.is_train and random.random() < 0.5:
            # Place leaf at random scale (18%-70% width/height) onto cluttered outdoor background
            bg_arr = CutPasteBackgroundDebias._synthetic_outdoor_bg(self.image_size, self.image_size)
            canvas = Image.fromarray(bg_arr)
            scale = random.uniform(0.28, 0.72)
            tw = max(48, int(self.image_size * scale))
            th = max(48, int(self.image_size * scale))
            leaf_resized = self.color_aug(rgb.resize((tw, th), Image.Resampling.BILINEAR))
            ox = random.randint(0, max(0, self.image_size - tw))
            oy = random.randint(0, max(0, self.image_size - th))
            canvas.paste(leaf_resized, (ox, oy))
            rgb = canvas
            bbox = torch.tensor(
                [
                    ox / self.image_size,
                    oy / self.image_size,
                    (ox + tw) / self.image_size,
                    (oy + th) / self.image_size,
                ],
                dtype=torch.float32,
            )
        else:
            rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            if self.is_train:
                rgb = self.color_aug(rgb)

        if label == 1 and self.is_train and random.random() < 0.5:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            bbox = torch.tensor(
                [1.0 - bbox[2].item(), bbox[1].item(), 1.0 - bbox[0].item(), bbox[3].item()],
                dtype=torch.float32,
            )

        return self.to_tensor(rgb), label, bbox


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
    train_ds = SpatialLeafDataset(all_samples[:split_idx], is_train=True)
    val_ds = SpatialLeafDataset(all_samples[split_idx:], is_train=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeafSpatialDetector(pretrained=pretrained).to(device)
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
        for x, y, box_gt in train_loader:
            x, y, box_gt = x.to(device), y.to(device), box_gt.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, box_pred = model(x)
            cls_loss = criterion(logits, y)
            pos_mask = y == 1
            box_loss = (
                F.smooth_l1_loss(box_pred[pos_mask], box_gt[pos_mask])
                if bool(pos_mask.any().item())
                else torch.tensor(0.0, device=device)
            )
            loss = cls_loss + 2.0 * box_loss
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                correct += int((logits.argmax(1) == y).sum().item())
                total += y.size(0)
        val_acc = correct / max(total, 1)
        if val_acc >= best_acc:
            best_acc = val_acc
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"arch": "leaf_spatial_v1", "model_state_dict": model.state_dict(), "val_acc": val_acc},
                output_path,
            )
        print(f"[leaf_detector] Epoch {epoch}/{epochs} | val_acc={val_acc:.4f}")

    onnx_path = output_path.with_suffix(".onnx")
    if output_path.exists():
        best_ckpt = torch.load(output_path, map_location="cpu", weights_only=True)
        export_m = LeafSpatialDetector(pretrained=False)
        export_m.load_state_dict(best_ckpt["model_state_dict"])
        export_m.eval()
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            export_m,
            (dummy,),
            str(onnx_path),
            input_names=["image"],
            output_names=["logits", "bbox"],
            dynamic_axes={
                "image": {0: "batch_size"},
                "logits": {0: "batch_size"},
                "bbox": {0: "batch_size"},
            },
            opset_version=18,
        )

    return {
        "best_val_acc": round(best_acc, 4),
        "output_path": str(output_path),
        "onnx_path": str(onnx_path) if onnx_path.exists() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 binary Leaf + Spatial Localizer.")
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
