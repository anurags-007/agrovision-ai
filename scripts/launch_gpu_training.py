"""One-click autonomous launcher for GPU training, Kaggle dispatch, or artifact archive installation."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def find_existing_archive() -> Path | None:
    """Search workspace root and Downloads folder for an exported GPU artifacts archive."""
    candidates = [
        ROOT_DIR / "agrovision_gpu_artifacts.zip",
        ROOT_DIR / "colab_outputs.zip",
        Path.home() / "Downloads" / "agrovision_gpu_artifacts.zip",
        Path.home() / "Downloads" / "colab_outputs.zip",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def main() -> None:
    import torch

    if torch.cuda.is_available():
        print("[launcher] CUDA GPU detected -> executing scripts/train_all_gpu.py locally")
        subprocess.run(
            [
                sys.executable,
                str(ROOT_DIR / "scripts" / "train_all_gpu.py"),
                "--include-huggingface",
                "--epochs",
                "15",
            ],
            check=True,
        )
        return

    archive = find_existing_archive()
    if archive is not None:
        print(f"[launcher] Found exported archive {archive} -> installing via install_trained_weights.py")
        subprocess.run(
            [
                sys.executable,
                str(ROOT_DIR / "scripts" / "install_trained_weights.py"),
                "--zip-path",
                str(archive),
            ],
            check=True,
        )
        return

    kaggle_bin = shutil.which("kaggle")
    kaggle_creds = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_bin and kaggle_creds.exists():
        creds = json.loads(kaggle_creds.read_text(encoding="utf-8"))
        username = creds.get("username")
        meta_file = ROOT_DIR / "notebooks" / "kernel-metadata.json"
        if username and meta_file.exists():
            kmeta = json.loads(meta_file.read_text(encoding="utf-8"))
            if "YOUR_KAGGLE_USERNAME/" in str(kmeta.get("id", "")):
                kmeta["id"] = f"{username}/agrovision-ai-gpu-training"
                meta_file.write_text(json.dumps(kmeta, indent=2) + "\n", encoding="utf-8")
        print("[launcher] Kaggle CLI credentials detected -> pushing notebooks/kernel-metadata.json")
        subprocess.run([kaggle_bin, "kernels", "push", "-p", str(ROOT_DIR / "notebooks")], check=True)
        return

    meta_path = ROOT_DIR / "ml" / "saved_models" / "model_metadata.json"
    active_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    print(
        json.dumps(
            {
                "cuda_available": False,
                "kaggle_configured": False,
                "archive_found": False,
                "active_arch": active_meta.get("arch"),
                "active_classes": len(active_meta.get("labels", [])),
                "colab_notebook": "notebooks/AgroVision_GPU_Train_Colab.ipynb",
                "install_command": "python scripts/install_trained_weights.py --zip-path <agrovision_gpu_artifacts.zip>",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
