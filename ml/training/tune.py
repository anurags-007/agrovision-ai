"""Lightweight hyperparameter tuning runner comparing learning rates and dropout configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.training.train import (
    DEFAULT_CONFIG,
    DEFAULT_MANIFEST,
    DEFAULT_SAVE_DIR,
    train_model,
)


def run_tuning(
    arch: str = "mobilenet_v3_large",
    epochs: int = 5,
    save_dir: Path = DEFAULT_SAVE_DIR,
) -> dict:
    """Evaluate candidate hyperparameter configurations on validation accuracy/loss."""
    candidates = [
        {"lr": 5e-4, "dropout": 0.25, "weight_decay": 1e-4, "batch_size": 32},
        {"lr": 3e-4, "dropout": 0.30, "weight_decay": 1e-4, "batch_size": 32},
        {"lr": 1e-4, "dropout": 0.35, "weight_decay": 3e-4, "batch_size": 32},
    ]

    results = []
    tuning_dir = save_dir / "tuning_trials"
    tuning_dir.mkdir(parents=True, exist_ok=True)

    for idx, params in enumerate(candidates, start=1):
        trial_dir = tuning_dir / f"trial_{idx}"
        summary = train_model(
            arch=arch,
            manifest_path=DEFAULT_MANIFEST,
            config_path=DEFAULT_CONFIG,
            save_dir=trial_dir,
            epochs=epochs,
            batch_size=int(params["batch_size"]),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            dropout=float(params["dropout"]),
            patience=3,
        )
        results.append(
            {
                "trial": idx,
                "hyperparameters": params,
                "best_val_loss": summary["best_val_loss"],
                "best_val_acc": summary["best_val_acc"],
            }
        )

    best_trial = min(results, key=lambda r: r["best_val_loss"])
    report = {"arch": arch, "trials": results, "best_trial": best_trial}
    out_path = save_dir / f"tuning_report_{arch}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[tune] Best trial: {best_trial}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hyperparameter tuning trials.")
    parser.add_argument("--arch", default="mobilenet_v3_large")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    run_tuning(arch=args.arch, epochs=args.epochs)


if __name__ == "__main__":
    main()
