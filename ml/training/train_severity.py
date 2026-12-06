"""Training pipeline for LeafLesionUNet (3-class leaf/lesion segmentation with mIoU & severity MAE)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.preprocessing.image_utils import IMAGENET_MEAN, IMAGENET_STD
from ml.training.unet_severity import LeafLesionUNet


class LeafMaskDataset(Dataset):
    """Loads paired RGB leaf images and 3-class PNG masks (0=bg, 1=healthy, 2=lesion)."""

    def __init__(self, image_dir: Path, mask_dir: Path, image_size: int = 256) -> None:
        self.pairs: list[tuple[Path, Path]] = []
        for img_path in sorted(image_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            mask_path = mask_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                self.pairs.append((img_path, mask_path))
        if not self.pairs:
            raise ValueError(f"No paired image/mask files found in {image_dir} & {mask_dir}")
        self.image_size = image_size
        self.img_tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_p, mask_p = self.pairs[idx]
        with Image.open(img_p) as im:
            x = self.img_tf(im.convert("RGB"))
        with Image.open(mask_p) as mk:
            mk_resized = mk.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            y = torch.from_numpy(np.asarray(mk_resized, dtype=np.int64))
        return x, y


class FocalDiceSegmentationLoss(nn.Module):
    """Combined multiclass Focal + Soft Dice loss for crisp lesion boundaries under pixel imbalance."""

    def __init__(self, num_classes: int = 3, gamma: float = 2.0, smooth: float = 1e-5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal_loss = (((1.0 - pt) ** self.gamma) * ce).mean()

        probs = torch.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        intersection = (probs * targets_oh).sum(dim=(0, 2, 3))
        union = (probs + targets_oh).sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return 0.5 * focal_loss + 0.5 * dice_loss


def train_severity_unet(
    image_dir: Path,
    mask_dir: Path,
    output_path: Path,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 3e-4,
    pretrained_encoder: bool = True,
) -> dict:
    ds = LeafMaskDataset(image_dir, mask_dir)
    n_val = max(1, int(len(ds) * 0.2))
    train_ds, val_ds = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val])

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeafLesionUNet(num_classes=3, pretrained_encoder=pretrained_encoder).to(device)
    criterion = FocalDiceSegmentationLoss(num_classes=3, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_mae = 100.0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        maes = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += criterion(logits, y).item() * x.size(0)
                preds = logits.argmax(dim=1)
                for p_mask, t_mask in zip(preds, y):
                    p_leaf = int((p_mask > 0).sum().item())
                    t_leaf = int((t_mask > 0).sum().item())
                    p_sev = (int((p_mask == 2).sum().item()) / max(p_leaf, 1)) * 100.0
                    t_sev = (int((t_mask == 2).sum().item()) / max(t_leaf, 1)) * 100.0
                    maes.append(abs(p_sev - t_sev))

        avg_val_loss = val_loss / max(len(val_ds), 1)
        avg_mae = float(np.mean(maes)) if maes else 0.0
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_mae = avg_mae
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state_dict": model.state_dict(), "image_size": 256, "val_mae": best_mae},
                output_path,
            )
        print(f"[train_severity] Epoch {epoch}/{epochs} | val_loss={avg_val_loss:.4f} | severity_MAE={avg_mae:.2f}%")

    # Export ONNX segmentation graph alongside .pt checkpoint
    onnx_path = output_path.with_suffix(".onnx")
    if output_path.exists():
        best_ckpt = torch.load(output_path, map_location="cpu", weights_only=True)
        export_m = LeafLesionUNet(num_classes=3, pretrained_encoder=False)
        export_m.load_state_dict(best_ckpt["model_state_dict"])
        export_m.eval()
        dummy = torch.randn(1, 3, 256, 256)
        torch.onnx.export(
            export_m,
            (dummy,),
            str(onnx_path),
            input_names=["image"],
            output_names=["mask_logits"],
            dynamic_axes={"image": {0: "batch_size"}, "mask_logits": {0: "batch_size"}},
            opset_version=18,
        )

    return {
        "best_val_loss": round(best_val_loss, 4),
        "best_severity_mae_pct": round(best_mae, 2),
        "onnx_path": str(onnx_path) if onnx_path.exists() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LeafLesionUNet segmentation model.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/saved_models/severity_unet.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train_severity_unet(args.images, args.masks, args.output, epochs=args.epochs)


if __name__ == "__main__":
    main()
