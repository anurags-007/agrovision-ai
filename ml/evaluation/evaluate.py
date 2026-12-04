"""Comprehensive model evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and temperature calibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from ml.evaluation.calibration import compute_ece, fit_temperature
from ml.preprocessing.image_utils import format_manifest_path, get_eval_transforms
from ml.training.dataset import ManifestImageDataset
from ml.training.models import build_model

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT_DIR / "ml" / "dataset" / "processed" / "splits_manifest.csv"
DEFAULT_CONFIG = ROOT_DIR / "ml" / "dataset" / "class_config.json"
DEFAULT_SAVE_DIR = ROOT_DIR / "ml" / "saved_models"


def collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run inference over a DataLoader and return raw (logits, targets) tensors on CPU."""
    model.eval()
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            all_logits.append(logits.cpu())
            all_targets.append(targets.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Render and save a normalized + count confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(11, 9))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Greens", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_labels = [lbl.replace("___", "\n") for lbl in labels]
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=short_labels,
        yticklabels=short_labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    config_path: Path = DEFAULT_CONFIG,
    save_dir: Path = DEFAULT_SAVE_DIR,
    batch_size: int = 32,
    write_metadata: bool = False,
) -> dict:
    """Fit temperature scaling on validation split and evaluate all metrics on test split."""
    checkpoint_path = checkpoint_path.resolve()
    save_dir = save_dir.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    labels = ckpt["labels"]
    img_size = int(ckpt.get("image_size", 224))
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    model = build_model(arch=arch, num_classes=len(labels), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    eval_tf = get_eval_transforms(img_size)
    val_ds = ManifestImageDataset(manifest_path, "val", label_to_idx, transform=eval_tf)
    test_ds = ManifestImageDataset(manifest_path, "test", label_to_idx, transform=eval_tf)

    num_workers = 4 if torch.cuda.is_available() else 0
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    val_logits, val_targets = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_targets)

    test_logits, test_targets = collect_logits(model, test_loader, device)
    uncal_probs = torch.softmax(test_logits, dim=1).numpy()
    cal_probs = torch.softmax(test_logits / temperature, dim=1).numpy()

    y_true = test_targets.numpy()
    y_pred = np.argmax(cal_probs, axis=1)

    ece_before = compute_ece(uncal_probs, y_true)
    ece_after = compute_ece(cal_probs, y_true)

    acc = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Field-split accuracy & macro F1 (non-PlantVillage test samples)
    field_flags: list[bool] = []
    with manifest_path.open("r", encoding="utf-8") as mf:
        for row in csv.DictReader(mf):
            if row["split"] == "test" and row["label"] in label_to_idx:
                field_flags.append(row.get("source", "plantvillage") != "plantvillage")
    field_mask = np.asarray(field_flags[: len(y_true)], dtype=bool)
    field_test_samples = int(np.count_nonzero(field_mask))
    if field_test_samples > 0:
        field_acc = float(accuracy_score(y_true[field_mask], y_pred[field_mask]))
        field_f1 = float(f1_score(y_true[field_mask], y_pred[field_mask], average="macro", zero_division=0))
    else:
        field_acc = acc
        field_f1 = f1_macro

    try:
        roc_auc_ovr = float(
            roc_auc_score(y_true, cal_probs, multi_class="ovr", average="macro")
        )
    except ValueError:
        roc_auc_ovr = None

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    confusion_pairs: list[dict] = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append(
                    {"true": labels[i], "predicted": labels[j], "count": int(cm[i, j])}
                )
    confusion_pairs.sort(key=lambda item: item["count"], reverse=True)

    per_class = {}
    for lbl in labels:
        stats = cls_report.get(lbl, {})
        per_class[lbl] = {
            "precision": round(float(stats.get("precision", 0.0)), 4),
            "recall": round(float(stats.get("recall", 0.0)), 4),
            "f1_score": round(float(stats.get("f1-score", 0.0)), 4),
            "support": int(stats.get("support", 0)),
        }

    save_dir.mkdir(parents=True, exist_ok=True)
    cm_img_path = save_dir / f"confusion_matrix_{arch}.png"
    save_confusion_matrix_plot(
        cm, labels, cm_img_path, title=f"AgroVision AI — {arch} Test Confusion Matrix"
    )

    report = {
        "arch": arch,
        "checkpoint": format_manifest_path(checkpoint_path, ROOT_DIR),
        "test_samples": len(y_true),
        "field_test_samples": field_test_samples,
        "temperature": temperature,
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_macro": round(precision_macro, 4),
            "recall_macro": round(recall_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
            "field_accuracy": round(field_acc, 4),
            "field_f1_macro": round(field_f1, 4),
            "roc_auc_ovr_macro": round(roc_auc_ovr, 4) if roc_auc_ovr is not None else None,
            "ece_before_calibration": round(ece_before, 4),
            "ece_after_calibration": round(ece_after, 4),
        },
        "per_class": per_class,
        "top_confusion_pairs": confusion_pairs[:15],
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "confusion_matrix_plot": format_manifest_path(cm_img_path, ROOT_DIR),
    }

    eval_out = save_dir / f"evaluation_{arch}.json"
    eval_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if write_metadata:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        metadata = {
            "model_version": f"{arch}-v1.0.0",
            "arch": arch,
            "loss_mode": ckpt.get("loss_mode", "single_label"),
            "checkpoint_path": report["checkpoint"],
            "image_size": img_size,
            "temperature": temperature,
            "labels": labels,
            "classes": config["classes"],
            "test_metrics": report["metrics"],
            "confidence_threshold": 0.55,
            "entropy_threshold": 0.65,
        }
        meta_path = save_dir / "model_metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"[evaluate] Updated production model metadata at {meta_path}")

    print(
        f"[evaluate] {arch} | Test Acc={acc:.4f} | Macro F1={f1_macro:.4f} | "
        f"ROC-AUC={roc_auc_ovr if roc_auc_ovr is not None else 'N/A'} | "
        f"T={temperature} | ECE: {ece_before:.4f} -> {ece_after:.4f}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint and calibrate confidence.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--write-metadata", action="store_true")
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        config_path=args.config,
        save_dir=args.save_dir,
        batch_size=args.batch_size,
        write_metadata=args.write_metadata,
    )


if __name__ == "__main__":
    main()
