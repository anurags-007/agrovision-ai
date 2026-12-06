"""Download curated agricultural leaf datasets (PlantVillage + PlantDoc) from verified GitHub repositories."""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT_DIR / "ml" / "dataset" / "class_config.json"
DEFAULT_RAW_DIR = ROOT_DIR / "ml" / "dataset" / "raw"

PLANTVILLAGE_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
PLANTDOC_REPO = "https://github.com/pratikkayal/PlantDoc-Dataset.git"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def download_plantvillage_subset(
    target_dirs: list[str], cache_dir: Path
) -> Path:
    """Sparse-checkout only the required raw/color directories from PlantVillage-Dataset."""
    pv_dir = cache_dir / "PlantVillage-Dataset"
    sparse_paths = [f"raw/color/{d}" for d in target_dirs]

    if not pv_dir.exists():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                PLANTVILLAGE_REPO,
                str(pv_dir),
            ]
        )
    _run(["git", "sparse-checkout", "set", "--no-cone", *sparse_paths], cwd=pv_dir)
    return pv_dir / "raw" / "color"


def download_plantdoc(cache_dir: Path) -> Path:
    """Shallow-clone PlantDoc-Dataset without checkout so Windows-invalid chars (e.g. '?') do not fail."""
    pd_dir = cache_dir / "PlantDoc-Dataset"
    if not pd_dir.exists():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                PLANTDOC_REPO,
                str(pd_dir),
            ]
        )
    return pd_dir


def _extract_plantdoc_blobs(
    pd_dir: Path,
    target_subdirs: list[str],
    dest_cls_dir: Path,
    start_idx: int = 0,
    max_blobs: int = 35,
) -> int:
    """Read matching PlantDoc images via tree listing + parallel HTTPS fetch (NTFS-safe)."""
    if not target_subdirs:
        return 0

    ls_proc = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--full-tree", "HEAD"],
        cwd=str(pd_dir),
        capture_output=True,
        check=True,
    )
    entries = ls_proc.stdout.split(b"\x00")
    wanted_prefixes = tuple(
        f"{split}/{sub}/" for sub in target_subdirs for split in ("train", "test")
    )

    to_fetch: list[tuple[str, str, str]] = []
    for raw_entry in entries:
        if not raw_entry:
            continue
        _, path_bytes = raw_entry.split(b"\t", 1)
        rel_path = path_bytes.decode("utf-8", errors="replace")
        if not rel_path.startswith(wanted_prefixes):
            continue
        ext = Path(rel_path.split("?", 1)[0]).suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        split_name = rel_path.split("/", 1)[0]
        to_fetch.append((rel_path, split_name, ext))

    to_fetch = to_fetch if max_blobs <= 0 else to_fetch[:max_blobs]
    if not to_fetch:
        return 0

    def _download_one(item: tuple[str, str, str]) -> tuple[str, str, bytes] | None:
        rel_path, split_name, ext = item
        encoded_path = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
        url = f"https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/{encoded_path}"
        try:
            with urllib.request.urlopen(url, timeout=12) as resp:
                data = resp.read(2_500_001)
                if len(data) > 2_500_000:
                    return None
                return split_name, ext, data
        except (OSError, TimeoutError, urllib.error.URLError, ValueError):
            return None

    count = start_idx
    extracted = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(_download_one, item) for item in to_fetch]
        for fut in as_completed(futures):
            res = fut.result()
            if res is None:
                continue
            split_name, ext, data = res
            dest_name = f"pd_{split_name}_{count:05d}{ext}"
            (dest_cls_dir / dest_name).write_bytes(data)
            count += 1
            extracted += 1

    return extracted


def _ingest_hf_zip_fallback(
    repo_id: str,
    repo_classes: list[dict],
    raw_dir: Path,
    cache_dir: Path | None,
    counts: dict[str, int],
    max_per_hf_class: int,
) -> bool:
    """Download and extract zip-backed HuggingFace image repos (e.g. musfiqurtuhin/BCDD) without streaming."""
    try:
        api_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main"
        with urllib.request.urlopen(api_url, timeout=20) as resp:
            tree = json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError, TimeoutError):
        return False

    zip_entries = [item["path"] for item in tree if str(item.get("path", "")).lower().endswith(".zip")]
    if not zip_entries:
        return False

    zip_rel = zip_entries[0]
    zip_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(zip_rel)}"
    zip_dest_dir = cache_dir if cache_dir is not None else raw_dir
    zip_dest_dir.mkdir(parents=True, exist_ok=True)
    zip_local = zip_dest_dir / f"hf_{repo_id.replace('/', '_')}_{Path(zip_rel).name}"

    if not zip_local.exists():
        print(f"[dataset] Downloading HuggingFace zip archive: {zip_url}")
        downloaded = False
        for attempt in range(1, 6):
            try:
                urllib.request.urlretrieve(zip_url, zip_local)
                downloaded = True
                break
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                print(f"[dataset] Download attempt {attempt}/5 failed ({exc}); retrying...")
                time.sleep(min(2 * attempt, 10))
        if not downloaded:
            try:
                from huggingface_hub import hf_hub_download

                cached_hub = Path(
                    hf_hub_download(repo_id=repo_id, filename=zip_rel, repo_type="dataset")
                )
                shutil.copy2(cached_hub, zip_local)
                downloaded = True
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                print(f"[dataset] hf_hub_download fallback failed for {zip_rel}: {exc}")
                return False

    extracted_any = False
    with zipfile.ZipFile(zip_local, "r") as zf:
        for idx, member in enumerate(zf.infolist()):
            if member.is_dir():
                continue
            member_path = Path(member.filename)
            if member_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            lbl_str = member_path.parent.name.lower()
            for cls in repo_classes:
                target_lbl = cls["label"]
                if counts.get(target_lbl, 0) >= max_per_hf_class:
                    continue
                patterns = [p.lower() for p in cls.get("hf_label_match", [])]
                if any(p in lbl_str for p in patterns):
                    dest_dir = raw_dir / target_lbl
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        with Image.open(io.BytesIO(zf.read(member))) as im:
                            im.convert("RGB").save(
                                dest_dir / f"hf_zip_{idx:05d}.jpg", format="JPEG", quality=92
                            )
                        counts[target_lbl] = counts.get(target_lbl, 0) + 1
                        extracted_any = True
                    except (OSError, ValueError):
                        pass
                    break
            if all(counts.get(c["label"], 0) >= max_per_hf_class for c in repo_classes):
                break
    return extracted_any


def _ingest_huggingface_classes(
    classes: list[dict],
    raw_dir: Path,
    max_per_hf_class: int = 800,
    cache_dir: Path | None = None,
) -> dict[str, int]:
    """Stream Rice, Wheat, Cotton, Potato, Corn, and Mango images from HuggingFace Hub datasets."""
    hf_classes = [c for c in classes if c.get("hf_dataset") or c.get("hf_datasets")]
    counts: dict[str, int] = {}
    if not hf_classes:
        return counts

    by_repo_cfg: dict[tuple[str, str | None], list[dict]] = {}
    for cls in hf_classes:
        sources = cls.get("hf_datasets") or [
            {"repo": cls["hf_dataset"], "config": cls.get("hf_config")}
        ]
        for src in sources:
            if isinstance(src, str):
                key = (src, cls.get("hf_config"))
            else:
                key = (str(src["repo"]), src.get("config"))
            by_repo_cfg.setdefault(key, []).append(cls)

    try:
        from datasets import load_dataset
    except ImportError:
        load_dataset = None  # type: ignore[assignment]

    for repo_idx, ((repo_id, cfg_name), repo_classes) in enumerate(by_repo_cfg.items()):
        print(f"[dataset] Streaming HuggingFace dataset: {repo_id} (config={cfg_name or 'default'})")
        stream_ok = False
        if load_dataset is not None:
            try:
                ds_kwargs: dict = {"split": "train", "streaming": True}
                if cfg_name:
                    ds = load_dataset(repo_id, cfg_name, **ds_kwargs)
                else:
                    ds = load_dataset(repo_id, **ds_kwargs)
                label_feature = ds.features.get("label") if hasattr(ds, "features") else None
                for idx, row in enumerate(ds):
                    img = row.get("image")
                    raw_lbl = row.get("label")
                    if img is None or raw_lbl is None:
                        continue
                    lbl_str = (
                        label_feature.int2str(raw_lbl)
                        if label_feature is not None
                        and hasattr(label_feature, "int2str")
                        and isinstance(raw_lbl, int)
                        else str(raw_lbl)
                    ).lower()
                    for cls in repo_classes:
                        target_lbl = cls["label"]
                        if counts.get(target_lbl, 0) >= max_per_hf_class:
                            continue
                        patterns = [p.lower() for p in cls.get("hf_label_match", [])]
                        if any(p in lbl_str for p in patterns):
                            dest_dir = raw_dir / target_lbl
                            dest_dir.mkdir(parents=True, exist_ok=True)
                            img.convert("RGB").save(
                                dest_dir / f"hf_{repo_idx}_{idx:05d}.jpg",
                                format="JPEG",
                                quality=92,
                            )
                            counts[target_lbl] = counts.get(target_lbl, 0) + 1
                            break
                    if all(counts.get(c["label"], 0) >= max_per_hf_class for c in repo_classes):
                        break
                stream_ok = any(counts.get(c["label"], 0) > 0 for c in repo_classes)
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"[dataset] Streaming fallback for {repo_id} ({exc})")

        if not stream_ok and not _ingest_hf_zip_fallback(
            repo_id=repo_id,
            repo_classes=repo_classes,
            raw_dir=raw_dir,
            cache_dir=cache_dir,
            counts=counts,
            max_per_hf_class=max_per_hf_class,
        ):
            print(f"[dataset] Warning: HuggingFace dataset {repo_id} yielded no matching samples.")
    return counts


def assemble_raw_dataset(
    config_path: Path,
    raw_dir: Path,
    cache_dir: Path,
    include_plantdoc: bool = True,
    max_plantdoc_per_class: int = 0,
    include_ood_crops: bool = False,
    ood_dir: Path | None = None,
    include_huggingface: bool = False,
) -> dict[str, dict[str, int]]:
    """Copy downloaded source images into canonical class folders under raw_dir."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    classes = config["classes"]

    pv_targets = [c["plantvillage_dir"] for c in classes if c.get("plantvillage_dir")]
    # Strictly held-out unseen plant species for Stage-2 OOD calibration/benchmarking (zero overlap with training classes)
    ood_pv_classes = [
        "Peach___Bacterial_spot",
        "Peach___healthy",
        "Strawberry___Leaf_scorch",
        "Strawberry___healthy",
        "Cherry_(including_sour)___Powdery_mildew",
        "Cherry_(including_sour)___healthy",
        "Soybean___healthy",
        "Squash___Powdery_mildew",
        "Orange___Haunglongbing_(Citrus_greening)",
    ]
    ood_pd_classes = [
        "Peach leaf",
        "Strawberry leaf",
        "Cherry leaf",
        "Soyabean leaf",
        "Squash Powdery mildew leaf",
    ]
    all_pv_targets = pv_targets + (ood_pv_classes if include_ood_crops else [])
    pv_color_dir = download_plantvillage_subset(all_pv_targets, cache_dir)

    pd_targets = [d for c in classes for d in c.get("plantdoc_dirs", [])]
    pd_dir = (
        download_plantdoc(cache_dir)
        if (include_plantdoc and (pd_targets or include_ood_crops))
        else None
    )

    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, int]] = {}
    for cls in classes:
        label = cls["label"]
        dest_cls_dir = raw_dir / label
        dest_cls_dir.mkdir(parents=True, exist_ok=True)

        pv_count = 0
        pd_count = 0

        # Copy PlantVillage images
        pv_sub = cls.get("plantvillage_dir")
        if pv_sub:
            src_dir = pv_color_dir / pv_sub
            if src_dir.exists():
                for idx, img_path in enumerate(sorted(src_dir.iterdir())):
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                        dest_name = f"pv_{idx:05d}{img_path.suffix.lower()}"
                        shutil.copy2(img_path, dest_cls_dir / dest_name)
                        pv_count += 1

        # Extract matching PlantDoc images directly from HTTPS/tree
        if pd_dir is not None:
            pd_count = _extract_plantdoc_blobs(
                pd_dir=pd_dir,
                target_subdirs=cls.get("plantdoc_dirs", []),
                dest_cls_dir=dest_cls_dir,
                start_idx=0,
                max_blobs=max_plantdoc_per_class,
            )

        summary[label] = {
            "plantvillage": pv_count,
            "plantdoc": pd_count,
            "huggingface": 0,
            "total": pv_count + pd_count,
        }
        print(
            f"[dataset] {label}: PlantVillage={pv_count}, PlantDoc={pd_count}, Total={pv_count + pd_count}"
        )

    if include_huggingface:
        hf_counts = _ingest_huggingface_classes(classes, raw_dir, cache_dir=cache_dir)
        for lbl, hf_cnt in hf_counts.items():
            if lbl in summary:
                summary[lbl]["huggingface"] = hf_cnt
                summary[lbl]["total"] += hf_cnt
                print(
                    f"[dataset] +HF {lbl}: HuggingFace={hf_cnt}, Total={summary[lbl]['total']}"
                )

    if include_ood_crops and ood_dir is not None:
        if ood_dir.exists():
            shutil.rmtree(ood_dir)
        ood_dir.mkdir(parents=True, exist_ok=True)
        for ood_cls in ood_pv_classes:
            src_dir = pv_color_dir / ood_cls
            if src_dir.exists():
                dest = ood_dir / ood_cls
                dest.mkdir(parents=True, exist_ok=True)
                for idx, img_path in enumerate(sorted(src_dir.iterdir())[:45]):
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                        shutil.copy2(img_path, dest / f"ood_{idx:04d}{img_path.suffix.lower()}")
        if pd_dir is not None:
            for pd_ood_cls in ood_pd_classes:
                dest = ood_dir / f"PlantDoc_{pd_ood_cls.replace(' ', '_')}"
                dest.mkdir(parents=True, exist_ok=True)
                _extract_plantdoc_blobs(
                    pd_dir=pd_dir,
                    target_subdirs=[pd_ood_cls],
                    dest_cls_dir=dest,
                    start_idx=0,
                    max_blobs=30,
                )
        if include_huggingface:
            try:
                from datasets import load_dataset

                bg_ds = load_dataset(
                    "Project-AgML/Plant_leaf_diseases_dataset_classification",
                    split="train",
                    streaming=True,
                )
                bg_feat = bg_ds.features.get("label") if hasattr(bg_ds, "features") else None
                bg_dir = ood_dir / "Background_without_leaves"
                bg_dir.mkdir(parents=True, exist_ok=True)
                bg_saved = 0
                for row in bg_ds:
                    lbl = row.get("label")
                    lbl_s = (
                        bg_feat.int2str(lbl)
                        if bg_feat is not None and hasattr(bg_feat, "int2str") and isinstance(lbl, int)
                        else str(lbl)
                    )
                    if "background_without_leaves" in lbl_s.lower() and row.get("image") is not None:
                        row["image"].convert("RGB").save(
                            bg_dir / f"ood_bg_{bg_saved:04d}.jpg", format="JPEG", quality=90
                        )
                        bg_saved += 1
                        if bg_saved >= 120:
                            break
            except (ImportError, OSError, RuntimeError, ValueError):
                pass
        print(f"[dataset] Assembled unseen OOD crops under {ood_dir}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PlantVillage & PlantDoc datasets.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT_DIR / "ml" / "dataset" / "_cache",
    )
    parser.add_argument("--no-plantdoc", action="store_true")
    parser.add_argument(
        "--max-plantdoc-per-class",
        type=int,
        default=0,
        help="0 downloads all matching PlantDoc images per class.",
    )
    parser.add_argument("--include-ood-crops", action="store_true")
    parser.add_argument("--include-huggingface", action="store_true")
    parser.add_argument(
        "--ood-dir",
        type=Path,
        default=ROOT_DIR / "ml" / "dataset" / "ood",
    )
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    summary = assemble_raw_dataset(
        config_path=args.config,
        raw_dir=args.raw_dir,
        cache_dir=args.cache_dir,
        include_plantdoc=not args.no_plantdoc,
        max_plantdoc_per_class=args.max_plantdoc_per_class,
        include_ood_crops=args.include_ood_crops,
        ood_dir=args.ood_dir,
        include_huggingface=args.include_huggingface,
    )
    report_path = args.raw_dir / "download_summary.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[dataset] Wrote download summary to {report_path}")


if __name__ == "__main__":
    main()
