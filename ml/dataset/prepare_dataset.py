"""Dataset validation, perceptual-hash deduplication, and leakage-free 70/15/15 stratified splitting."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from ml.preprocessing.image_utils import (
    InvalidImageError,
    compute_dhash,
    format_manifest_path,
    hamming_distance,
    validate_and_load_image,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = ROOT_DIR / "ml" / "dataset" / "raw"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "ml" / "dataset" / "processed"
DEFAULT_CONFIG = ROOT_DIR / "ml" / "dataset" / "class_config.json"


class UnionFind:
    """Disjoint-set structure to group near-duplicate images before splitting."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_near_duplicates(
    hashes: list[int], max_hamming: int = 4, max_cluster_size: int = 16
) -> list[int]:
    """Assign each image index a cluster ID using bounded leader clustering (prevents transitive giant chains)."""
    n = len(hashes)
    exact_buckets: dict[int, list[int]] = defaultdict(list)
    for idx, h in enumerate(hashes):
        exact_buckets[h].append(idx)

    unique_hashes = list(exact_buckets.keys())
    cluster_ids = [-1] * n
    leaders: list[tuple[int, int, int]] = []  # (rep_hash, cluster_id, size)

    for h in unique_hashes:
        indices = exact_buckets[h]
        assigned_cid = None
        if max_hamming > 0:
            for idx_l, (rep_h, cid, sz) in enumerate(leaders):
                if sz + len(indices) <= max_cluster_size and hamming_distance(h, rep_h) <= max_hamming:
                    assigned_cid = cid
                    leaders[idx_l] = (rep_h, cid, sz + len(indices))
                    break
        if assigned_cid is None:
            assigned_cid = len(leaders)
            leaders.append((h, assigned_cid, len(indices)))
        for idx in indices:
            cluster_ids[idx] = assigned_cid

    return cluster_ids


def prepare_splits(
    raw_dir: Path,
    processed_dir: Path,
    config_path: Path,
    seed: int = 42,
    max_per_class: int = 0,
    max_hamming: int = 4,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict:
    """Validate images, group near-duplicates, and create leakage-free 70/15/15 splits."""
    rng = random.Random(seed)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    class_meta = {c["label"]: c for c in config["classes"]}

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []
    corrupted_files: list[dict] = []
    class_stats: dict[str, dict] = {}
    total_duplicate_clusters_merged = 0

    for label, meta in class_meta.items():
        cls_dir = raw_dir / label
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing raw class directory: {cls_dir}")

        valid_records: list[dict] = []
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file():
                continue
            try:
                pil_img = validate_and_load_image(img_path)
                dhash = compute_dhash(pil_img)
                if img_path.name.startswith("pd_"):
                    source = "plantdoc"
                elif img_path.name.startswith("hf_"):
                    source = "huggingface"
                else:
                    source = "plantvillage"
                valid_records.append(
                    {
                        "filepath": format_manifest_path(img_path, ROOT_DIR),
                        "label": label,
                        "crop": meta["crop"],
                        "disease": meta["disease"],
                        "is_healthy": meta["is_healthy"],
                        "source": source,
                        "dhash": dhash,
                        "width": pil_img.width,
                        "height": pil_img.height,
                    }
                )
            except InvalidImageError as exc:
                corrupted_files.append({"filepath": str(img_path), "reason": str(exc)})

        # Optionally cap per-class samples while always keeping all field (PlantDoc + HuggingFace) samples
        if max_per_class > 0 and len(valid_records) > max_per_class:
            field_records = [r for r in valid_records if r["source"] != "plantvillage"]
            pv_records = [r for r in valid_records if r["source"] == "plantvillage"]
            rng.shuffle(pv_records)
            pv_keep = max(0, max_per_class - len(field_records))
            valid_records = field_records + pv_records[:pv_keep]

        # Group near-duplicates so duplicates cannot leak across train/val/test
        cluster_ids = cluster_near_duplicates(
            [r["dhash"] for r in valid_records], max_hamming=max_hamming
        )
        clusters: dict[int, list[dict]] = defaultdict(list)
        for rec, cid in zip(valid_records, cluster_ids):
            rec["dup_group"] = f"{label}_{cid}"
            clusters[cid].append(rec)

        merged_count = sum(1 for grp in clusters.values() if len(grp) > 1)
        total_duplicate_clusters_merged += merged_count

        grouped_items = list(clusters.values())
        rng.shuffle(grouped_items)

        total_cls = len(valid_records)
        target_train = round(total_cls * train_ratio)
        target_val = round(total_cls * val_ratio)

        split_counts = {"train": 0, "val": 0, "test": 0}
        source_counts = {"plantvillage": 0, "plantdoc": 0, "huggingface": 0}

        for grp in grouped_items:
            if split_counts["train"] < target_train:
                split_name = "train"
            elif split_counts["val"] < target_val:
                split_name = "val"
            else:
                split_name = "test"

            for rec in grp:
                rec["split"] = split_name
                manifest_rows.append(rec)
                split_counts[split_name] += 1
                source_counts[rec["source"]] += 1

        class_stats[label] = {
            "crop": meta["crop"],
            "disease": meta["disease"],
            "is_healthy": meta["is_healthy"],
            "total": total_cls,
            "splits": split_counts,
            "sources": source_counts,
            "duplicate_groups": len(clusters),
            "multi_image_duplicate_groups": merged_count,
        }

    # Verify zero duplicate-group leakage across splits
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in manifest_rows:
        group_splits[row["dup_group"]].add(row["split"])
    leaked = [g for g, s in group_splits.items() if len(s) > 1]
    if leaked:
        raise RuntimeError(f"Data leakage detected in duplicate groups: {leaked[:5]}")

    manifest_path = processed_dir / "splits_manifest.csv"
    fieldnames = [
        "filepath",
        "label",
        "crop",
        "disease",
        "is_healthy",
        "source",
        "split",
        "dup_group",
        "dhash",
        "width",
        "height",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest_rows:
            out = dict(row)
            out["dhash"] = f"{row['dhash']:016x}"
            writer.writerow(out)

    split_totals = {"train": 0, "val": 0, "test": 0}
    for row in manifest_rows:
        split_totals[row["split"]] += 1

    report = {
        "dataset_version": config["dataset_version"],
        "seed": seed,
        "max_per_class": max_per_class,
        "max_hamming_dedup": max_hamming,
        "total_images": len(manifest_rows),
        "split_totals": split_totals,
        "corrupted_images_removed": len(corrupted_files),
        "corrupted_details": corrupted_files[:50],
        "duplicate_groups_with_multiple_images": total_duplicate_clusters_merged,
        "leakage_verified_zero_overlap": True,
        "classes": class_stats,
    }
    report_path = processed_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[prepare] Total={len(manifest_rows)} | Train={split_totals['train']} "
        f"| Val={split_totals['val']} | Test={split_totals['test']} "
        f"| Corrupted removed={len(corrupted_files)}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, deduplicate, and split dataset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="0 uses 100%% of available curated images per class.",
    )
    parser.add_argument("--max-hamming", type=int, default=4)
    args = parser.parse_args()

    prepare_splits(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        config_path=args.config,
        seed=args.seed,
        max_per_class=args.max_per_class,
        max_hamming=args.max_hamming,
    )


if __name__ == "__main__":
    main()
