"""PyTorch Dataset backed by the leakage-free splits_manifest.csv."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]


class ManifestImageDataset(Dataset):
    """Loads RGB images and class indices for a given split from splits_manifest.csv."""

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        label_to_idx: dict[str, int],
        transform: Callable | None = None,
        root_dir: Path = ROOT_DIR,
    ) -> None:
        self.root_dir = root_dir
        self.transform = transform
        self.label_to_idx = label_to_idx
        self.samples: list[tuple[Path, int]] = []

        with manifest_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] != split:
                    continue
                label = row["label"]
                if label not in label_to_idx:
                    continue
                img_path = root_dir / row["filepath"]
                self.samples.append((img_path, label_to_idx[label]))

        if not self.samples:
            raise ValueError(f"No samples found for split='{split}' in {manifest_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, target = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            raise RuntimeError("Transform must be provided to ManifestImageDataset.")
        return tensor, target

    def compute_class_weights(self, num_classes: int) -> torch.Tensor:
        """Compute inverse-frequency balanced class weights for CrossEntropyLoss."""
        counts = Counter(target for _, target in self.samples)
        total = sum(counts.values())
        weights = []
        for cls_idx in range(num_classes):
            c = max(counts.get(cls_idx, 1), 1)
            weights.append(total / (num_classes * c))
        return torch.tensor(weights, dtype=torch.float32)
