"""Training pipeline supporting single-label/multi-label losses, Mixup, Cosine LR, and progressive unfreezing."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ml.preprocessing.image_utils import (
    format_manifest_path,
    get_eval_transforms,
    get_train_transforms,
)
from ml.training.dataset import ManifestImageDataset
from ml.training.models import SUPPORTED_ARCHS, build_model

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT_DIR / "ml" / "dataset" / "processed" / "splits_manifest.csv"
DEFAULT_CONFIG = ROOT_DIR / "ml" / "dataset" / "class_config.json"
DEFAULT_SAVE_DIR = ROOT_DIR / "ml" / "saved_models"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AsymmetricFocalBCEWithLogitsLoss(nn.Module):
    """Asymmetric focal multi-label BCE loss emphasizing hard inter-class disease boundaries."""

    pos_weight: torch.Tensor | None

    def __init__(
        self,
        pos_weight: torch.Tensor | None = None,
        gamma_pos: float = 0.0,
        gamma_neg: float = 2.0,
        clip: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "pos_weight",
            pos_weight.clamp(min=1.0, max=5.0) if pos_weight is not None else None,
        )
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        targets_fp32 = targets.float()
        probs = torch.sigmoid(logits_fp32)
        probs_pos = probs.clamp(min=1e-6, max=1.0 - 1e-6)
        probs_neg = (1.0 - probs + self.clip).clamp(min=1e-6, max=1.0)
        # Standard asymmetric focusing weights
        loss_pos = targets_fp32 * torch.log(probs_pos) * ((1.0 - probs_pos) ** self.gamma_pos)
        if self.pos_weight is not None:
            loss_pos = loss_pos * self.pos_weight.unsqueeze(0)
        loss_neg = (1.0 - targets_fp32) * torch.log(probs_neg) * ((1.0 - probs_neg) ** self.gamma_neg)
        return -(loss_pos + loss_neg).mean()


class ModelEMA:
    """Maintains an Exponential Moving Average copy of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + src.detach() * (1.0 - self.decay))
            else:
                v.copy_(src)


def _apply_mixup(
    inputs: torch.Tensor,
    targets_onehot: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0.0:
        return inputs, targets_onehot
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(inputs.size(0), device=inputs.device)
    mixed_x = lam * inputs + (1.0 - lam) * inputs[perm]
    mixed_y = lam * targets_onehot + (1.0 - lam) * targets_onehot[perm]
    return mixed_x, mixed_y


def _apply_cutmix(
    inputs: torch.Tensor,
    targets_onehot: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0.0 or inputs.size(0) < 2:
        return inputs, targets_onehot
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(inputs.size(0), device=inputs.device)
    _, _, h, w = inputs.shape
    cut_rat = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = max(1, int(w * cut_rat))
    cut_h = max(1, int(h * cut_rat))
    cx = random.randint(0, w - 1)
    cy = random.randint(0, h - 1)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2)
    y2 = min(h, cy + cut_h // 2)
    mixed_x = inputs.clone()
    mixed_x[:, :, y1:y2, x1:x2] = inputs[perm, :, y1:y2, x1:x2]
    exact_lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(max(w * h, 1)))
    mixed_y = exact_lam * targets_onehot + (1.0 - exact_lam) * targets_onehot[perm]
    return mixed_x, mixed_y


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    loss_mode: str = "single_label",
    optimizer: torch.optim.Optimizer | None = None,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    scaler: torch.amp.GradScaler | None = None,
    ema: ModelEMA | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch, returning (avg_loss, top1_accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                if loss_mode in {"multi_label", "focal_multi_label"}:
                    targets_onehot = F.one_hot(targets, num_classes=num_classes).float()
                    if is_train and (mixup_alpha > 0.0 or cutmix_alpha > 0.0):
                        if cutmix_alpha > 0.0 and (mixup_alpha <= 0.0 or random.random() < 0.5):
                            inputs, targets_onehot = _apply_cutmix(inputs, targets_onehot, cutmix_alpha)
                        elif mixup_alpha > 0.0:
                            inputs, targets_onehot = _apply_mixup(inputs, targets_onehot, mixup_alpha)
                    logits = model(inputs)
                    loss = criterion(logits, targets_onehot)
                else:
                    if is_train and (mixup_alpha > 0.0 or cutmix_alpha > 0.0):
                        targets_onehot = F.one_hot(targets, num_classes=num_classes).float()
                        if cutmix_alpha > 0.0 and (mixup_alpha <= 0.0 or random.random() < 0.5):
                            inputs, mixed_y = _apply_cutmix(inputs, targets_onehot, cutmix_alpha)
                        else:
                            inputs, mixed_y = _apply_mixup(inputs, targets_onehot, mixup_alpha)
                        logits = model(inputs)
                        log_probs = F.log_softmax(logits, dim=1)
                        loss = -(mixed_y * log_probs).sum(dim=1).mean()
                    else:
                        logits = model(inputs)
                        loss = criterion(logits, targets)

            if is_train and optimizer is not None:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()
                if ema is not None:
                    ema.update(model)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1)


def train_model(
    arch: str,
    manifest_path: Path = DEFAULT_MANIFEST,
    config_path: Path = DEFAULT_CONFIG,
    save_dir: Path = DEFAULT_SAVE_DIR,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    patience: int = 4,
    unfreeze_epoch: int = 2,
    seed: int = 42,
    num_workers: int = 0,
    pretrained: bool = True,
    loss_mode: str = "single_label",
    scheduler_type: str = "cosine",
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    warmup_epochs: int = 1,
    use_ema: bool = True,
    label_smoothing: float = 0.05,
) -> dict:
    """Train a classifier with early stopping, Cosine/Plateau LR scheduling, and checkpoint saving."""
    set_seed(seed)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    labels = [c["label"] for c in config["classes"]]
    label_to_idx = {label: i for i, label in enumerate(labels)}
    img_size = int(config.get("image_size", 224))

    train_ds = ManifestImageDataset(
        manifest_path=manifest_path,
        split="train",
        label_to_idx=label_to_idx,
        transform=get_train_transforms(img_size, field_domain=True),
    )
    val_ds = ManifestImageDataset(
        manifest_path=manifest_path,
        split="val",
        label_to_idx=label_to_idx,
        transform=get_eval_transforms(img_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    freeze_initial = arch != "baseline_cnn" and pretrained and unfreeze_epoch > 0
    model = build_model(
        arch=arch,
        num_classes=len(labels),
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_initial,
    ).to(device)

    class_weights = train_ds.compute_class_weights(len(labels)).to(device)
    criterion: nn.Module
    if loss_mode == "focal_multi_label":
        criterion = AsymmetricFocalBCEWithLogitsLoss(pos_weight=class_weights)
    elif loss_mode == "multi_label":
        criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights.clamp(min=1.0, max=6.0))
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    def _make_scheduler(opt: torch.optim.Optimizer, remaining_epochs: int, do_warmup: bool = False):
        if scheduler_type == "cosine":
            total_e = max(remaining_epochs, 1)
            warm = min(warmup_epochs, max(total_e - 1, 0)) if do_warmup else 0

            def _lr_lambda(ep: int) -> float:
                if warm > 0 and ep < warm:
                    return 0.2 + 0.8 * ((ep + 1) / float(warm))
                progress = (ep - warm) / float(max(total_e - warm, 1))
                return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

            return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=2
        )

    scheduler = _make_scheduler(optimizer, epochs, do_warmup=True)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = ModelEMA(model, decay=0.995) if use_ema else None
    ckpt_name = "best_baseline_cnn.pt" if arch == "baseline_cnn" else f"best_{arch}.pt"
    ckpt_path = save_dir / ckpt_name

    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_no_improve = 0
    history: list[dict] = []
    start_time = time.time()

    print(
        f"[train] Starting {arch} ({loss_mode}) on {device} | train={len(train_ds)} | val={len(val_ds)} | epochs={epochs}"
    )

    for epoch in range(1, epochs + 1):
        if freeze_initial and epoch == unfreeze_epoch + 1:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr * 0.35, weight_decay=weight_decay
            )
            scheduler = _make_scheduler(optimizer, epochs - epoch + 1, do_warmup=True)
            if ema is not None:
                ema = ModelEMA(model, decay=0.995)
            print(f"[train] Epoch {epoch}: Unfroze backbone for fine-tuning (lr={lr * 0.35:.2e})")

        t0 = time.time()
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            num_classes=len(labels),
            loss_mode=loss_mode,
            optimizer=optimizer,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            scaler=scaler,
            ema=ema,
        )
        eval_model = ema.ema if (ema is not None and (not freeze_initial or epoch > unfreeze_epoch + 1)) else model
        val_loss, val_acc = run_epoch(
            eval_model,
            val_loader,
            criterion,
            device,
            num_classes=len(labels),
            loss_mode=loss_mode,
            optimizer=None,
        )

        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "lr": current_lr,
            "seconds": round(elapsed, 2),
        }
        history.append(record)
        print(
            f"[train] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.2e} ({elapsed:.1f}s)"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(
                {
                    "arch": arch,
                    "loss_mode": loss_mode,
                    "model_state_dict": eval_model.state_dict(),
                    "labels": labels,
                    "image_size": img_size,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "hyperparameters": {
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "dropout": dropout,
                        "batch_size": batch_size,
                        "mixup_alpha": mixup_alpha,
                        "cutmix_alpha": cutmix_alpha,
                        "use_ema": use_ema,
                        "scheduler": scheduler_type,
                    },
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[train] Early stopping triggered after epoch {epoch}.")
                break

    total_time = round(time.time() - start_time, 2)
    summary = {
        "arch": arch,
        "loss_mode": loss_mode,
        "checkpoint_path": format_manifest_path(ckpt_path, ROOT_DIR),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "epochs_completed": len(history),
        "training_seconds": total_time,
        "history": history,
    }
    history_path = save_dir / f"training_history_{arch}.json"
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[train] Finished {arch}: best_val_acc={best_val_acc:.4f}, "
        f"best_val_loss={best_val_loss:.4f}, saved to {ckpt_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgroVision AI crop disease classifier.")
    parser.add_argument("--arch", type=str, default="mobilenet_v3_large", choices=list(SUPPORTED_ARCHS))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--unfreeze-epoch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-mode", choices=["single_label", "multi_label"], default="single_label")
    parser.add_argument("--scheduler", choices=["cosine", "plateau"], default="cosine")
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train_model(
        arch=args.arch,
        manifest_path=args.manifest,
        config_path=args.config,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        patience=args.patience,
        unfreeze_epoch=args.unfreeze_epoch,
        seed=args.seed,
        loss_mode=args.loss_mode,
        scheduler_type=args.scheduler,
        mixup_alpha=args.mixup_alpha,
        label_smoothing=args.label_smoothing,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
