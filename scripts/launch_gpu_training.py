"""One-click autonomous launcher for GPU training, Kaggle dispatch, kernel polling/fetch, and artifact install."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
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


def ensure_kaggle_credentials() -> tuple[Path, str] | None:
    """Locate kaggle.json in ~/.kaggle, workspace root, or Downloads and normalize to ~/.kaggle/kaggle.json."""
    dot_dir = Path.home() / ".kaggle"
    dest = dot_dir / "kaggle.json"
    if not dest.exists():
        search_candidates = [
            *sorted(ROOT_DIR.glob("kaggle*.json")),
            *sorted((Path.home() / "Downloads").glob("kaggle*.json")),
        ]
        for candidate in search_candidates:
            try:
                parsed = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if parsed.get("username") and parsed.get("key"):
                dot_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(candidate), str(dest))
                break

    if not dest.exists():
        return None
    try:
        creds = json.loads(dest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    username = creds.get("username")
    if not username or not creds.get("key"):
        return None
    return dest, str(username)


def _sync_kernel_metadata(username: str) -> str:
    meta_file = ROOT_DIR / "notebooks" / "kernel-metadata.json"
    kernel_id = f"{username}/agrovision-ai-gpu-training"
    if meta_file.exists():
        kmeta = json.loads(meta_file.read_text(encoding="utf-8"))
        if str(kmeta.get("id", "")) != kernel_id:
            kmeta["id"] = kernel_id
            meta_file.write_text(json.dumps(kmeta, indent=2) + "\n", encoding="utf-8")
    return kernel_id


def _poll_and_install_kaggle_output(
    kaggle_bin: str,
    kernel_id: str,
    timeout_minutes: int = 180,
    poll_seconds: int = 30,
) -> None:
    deadline = time.time() + timeout_minutes * 60
    print(f"[launcher] Polling Kaggle kernel status for {kernel_id}...")
    while time.time() < deadline:
        proc = subprocess.run(
            [kaggle_bin, "kernels", "status", kernel_id],
            capture_output=True,
            text=True,
            check=False,
        )
        out = (proc.stdout + proc.stderr).strip()
        print(f"[kaggle status] {out}")
        lowered = out.lower()
        if "kernelworkerstatus.complete" in lowered or (proc.returncode == 0 and "complete" in lowered):
            downloads_dir = Path.home() / "Downloads"
            downloads_dir.mkdir(parents=True, exist_ok=True)
            from kaggle.api.kaggle_api_extended import KaggleApi

            k_api = KaggleApi()
            k_api.authenticate()
            k_api.kernels_output(
                kernel_id,
                path=str(downloads_dir),
                file_pattern=r"^agrovision_gpu_artifacts\.zip$",
                force=True,
                quiet=False,
                page_size=200,
            )
            archive = downloads_dir / "agrovision_gpu_artifacts.zip"
            if not archive.exists():
                archive = find_existing_archive() or archive
            if not archive.exists():
                raise FileNotFoundError(
                    f"Kernel completed, but agrovision_gpu_artifacts.zip was not found in {downloads_dir}"
                )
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
        if "kernelworkerstatus.error" in lowered or "kernelworkerstatus.cancel" in lowered:
            raise RuntimeError(f"Kaggle kernel failed or was cancelled: {out}")
        time.sleep(poll_seconds)
    raise TimeoutError(f"Timed out waiting for Kaggle kernel {kernel_id} after {timeout_minutes}m.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous GPU training / Kaggle kernel launcher.")
    parser.add_argument(
        "--fetch",
        "--wait",
        dest="fetch",
        action="store_true",
        help="Poll pushed Kaggle kernel until completion, download artifacts, and install weights.",
    )
    parser.add_argument("--timeout-minutes", type=int, default=180)
    args = parser.parse_args()

    import torch

    if torch.cuda.is_available() and not args.fetch:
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

    if not args.fetch:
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

    venv_kaggle = Path(sys.executable).resolve().parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    kaggle_bin = shutil.which("kaggle") or (str(venv_kaggle) if venv_kaggle.exists() else None)
    creds_info = ensure_kaggle_credentials()
    if kaggle_bin and creds_info is not None:
        _, username = creds_info
        kernel_id = _sync_kernel_metadata(username)
        if args.fetch:
            _poll_and_install_kaggle_output(
                kaggle_bin, kernel_id, timeout_minutes=args.timeout_minutes
            )
            return
        print(f"[launcher] Kaggle credentials verified for {username} -> pushing {kernel_id}")
        subprocess.run([kaggle_bin, "kernels", "push", "-p", str(ROOT_DIR / "notebooks")], check=True)
        print(
            "[launcher] Pushed! Monitor or fetch outputs with: "
            "python scripts/launch_gpu_training.py --fetch"
        )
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
