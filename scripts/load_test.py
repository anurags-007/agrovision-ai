"""Concurrent load & latency benchmark comparing ONNX Runtime + Adaptive TTA vs PyTorch."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
import numpy as np

from ml.inference.predictor import DiseasePredictor

DEFAULT_IMAGE = ROOT_DIR / "ml" / "dataset" / "raw" / "Tomato___Early_blight" / "pv_00594.jpg"


def benchmark_inprocess_runtimes(image_path: Path, iterations: int = 12) -> dict:
    """Compare ONNX Runtime + Adaptive TTA vs PyTorch + Full 4-view TTA in-process."""
    img_bytes = image_path.read_bytes()

    onnx_pred = DiseasePredictor(prefer_onnx=True, use_tta=True, adaptive_tta=True)
    pt_pred = DiseasePredictor(prefer_onnx=False, use_tta=True, adaptive_tta=False)

    # Warmup
    onnx_pred.predict(img_bytes)
    pt_pred.predict(img_bytes)

    onnx_lat = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        onnx_pred.predict(img_bytes)
        onnx_lat.append((time.perf_counter() - t0) * 1000.0)

    pt_lat = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        pt_pred.predict(img_bytes)
        pt_lat.append((time.perf_counter() - t0) * 1000.0)

    return {
        "onnx_adaptive_tta": {
            "runtime": onnx_pred.runtime_backend,
            "iterations": iterations,
            "p50_ms": round(float(np.percentile(onnx_lat, 50)), 2),
            "p95_ms": round(float(np.percentile(onnx_lat, 95)), 2),
            "mean_ms": round(float(np.mean(onnx_lat)), 2),
        },
        "pytorch_full_tta": {
            "runtime": pt_pred.runtime_backend,
            "iterations": iterations,
            "p50_ms": round(float(np.percentile(pt_lat, 50)), 2),
            "p95_ms": round(float(np.percentile(pt_lat, 95)), 2),
            "mean_ms": round(float(np.mean(pt_lat)), 2),
        },
    }


async def benchmark_http_concurrency(
    base_url: str,
    email: str,
    password: str,
    image_path: Path,
    levels: list[int],
) -> list[dict]:
    """Run concurrent POST /api/predict bursts across specified concurrency levels."""
    img_bytes = image_path.read_bytes()
    results = []

    async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
        login = await client.post("/auth/login", json={"email": email, "password": password})
        login.raise_for_status()
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        for conc in levels:
            sem = asyncio.Semaphore(conc)
            latencies_ms: list[float] = []
            errors = 0

            async def _one_call(
                level_sem: asyncio.Semaphore = sem,
                level_latencies: list[float] = latencies_ms,
            ) -> None:
                nonlocal errors
                async with level_sem:
                    t0 = time.perf_counter()
                    resp = await client.post(
                        "/predict",
                        headers=headers,
                        files={"file": (image_path.name, img_bytes, "image/jpeg")},
                    )
                    level_latencies.append((time.perf_counter() - t0) * 1000.0)
                    if resp.status_code != 200:
                        errors += 1

            t_start = time.perf_counter()
            await asyncio.gather(*[_one_call() for _ in range(conc)])
            wall_s = max(time.perf_counter() - t_start, 1e-6)

            results.append(
                {
                    "concurrency": conc,
                    "requests": conc,
                    "errors": errors,
                    "wall_seconds": round(wall_s, 3),
                    "rps": round(conc / wall_s, 2),
                    "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
                    "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
                    "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AgroVision AI inference & API load.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/api")
    parser.add_argument("--email", default="admin@agrovision.ai")
    parser.add_argument("--password", default="AgroAdmin123!")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--levels", nargs="+", type=int, default=[10, 25, 50])
    parser.add_argument("--skip-http", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "docs" / "load_benchmark.json",
    )
    args = parser.parse_args()

    inproc = benchmark_inprocess_runtimes(args.image)
    http_res = []
    if not args.skip_http:
        http_res = asyncio.run(
            benchmark_http_concurrency(
                args.base_url, args.email, args.password, args.image, args.levels
            )
        )

    report = {
        "image": str(args.image.relative_to(ROOT_DIR)).replace("\\", "/"),
        "inprocess_comparison": inproc,
        "http_concurrency": http_res,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
