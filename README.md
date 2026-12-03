# AgroVision AI — Crop Disease Detection & Recommendation Platform

**AgroVision AI** is a production-oriented, full-stack deep learning web application that enables farmers and agronomists to upload or capture leaf photographs, receive calibrated crop disease predictions with unknown-image rejection, view experimental leaf-damage severity estimates, and follow verified Integrated Pest Management (IPM) guidance.

---

## Key Capabilities

- **Multi-Crop Disease Classification & Extensible KB**: Active `MobileNetV3-Large` ONNX model (`92.95%` held-out test accuracy, `0.9321` Macro F1, `0.9964` Macro ROC-AUC, `0.0264` calibrated ECE — compared against a `62.21%` test accuracy custom **BaselineCNN**) across 11 Tomato/Potato/Bell Pepper classes, plus expanded 25-class config & ICAR/Extension recommendation KB adding **Maize (Corn), Apple, Grape, Rice, Wheat, and Cotton** ([expanded_class_config.json](ml/dataset/expanded_class_config.json)) and one-command GPU trainer ([train_all_gpu.py](scripts/train_all_gpu.py)).
- **ONNX Runtime + Adaptive TTA**: Runs inference via dual-output `onnxruntime` (`logits` + `features`, FP32 parity `5.28e-06`, INT8 quantized available) with 1-view fast path (`>92%` confidence & low entropy) and 4-view TTA on borderline scans.
- **Two-Stage Learned Guardrails & OOD Rejection**: Stage-1 `LeafPreFilter` contour/detector + Stage-2 **Energy + Mahalanobis + Cosine** OOD scoring (`0.9523` combined AUROC, `70.42%` OOD TPR at `p92.5` against unseen Apple/Corn/Grape/Peach leaves & non-leaf frames).
- **Leaf Severity & Lesion Segmentation**: `LeafLesionUNet` architecture & trainer ([unet_severity.py](ml/training/unet_severity.py)) with OpenCV HSV fallback returning visual PNG segmentation overlay masks (`overlay_mask_base64`).
- **Full-Stack Production Features**:
  - Persistent leaf & overlay object storage (**MinIO S3** in Docker / local hashed storage fallback) with PDF diagnostic report & CSV batch export and `DELETE` cleanup.
  - Complete auth lifecycle: short-lived JWT + HTTP-only refresh token rotation/revocation, email verification, and password reset.
  - **Redis-backed** `slowapi` rate limiting, **HTTPS/TLS** Nginx (`443` + `80->443` redirect), and **Alembic** schema migrations (`0001 -> 0003`).
  - Farmer-first React PWA: **English (`en`), Hindi (`hi`), and Marathi (`mr`)** i18n, live camera capture, and IndexedDB offline scan queue with auto-sync.
- **Verified Agricultural Recommendation Engine**: Rule-based knowledge base grounded in ICAR, TNAU Agritech Portal, and Cornell/USDA extension guides covering symptoms, causes, cultural controls, IPM practices, and non-prescriptive treatment options with mandatory agronomist consultation disclaimers (English, Hindi, and Marathi with Unicode Devanagari PDF support).
- **Full-Stack Platform**: FastAPI REST API (offloaded inference via threadpool + SQL-level pagination/aggregations), SQLAlchemy ORM (PostgreSQL in Docker / SQLite option for local dev), JWT authentication, role-based access control (`farmer`, `agronomist`, & `admin`), rate limiting, and a responsive React + TypeScript + Tailwind CSS + Recharts UI with live camera capture.

---

## Architecture Overview

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full Mermaid architecture diagram, technology decisions, and dataset/calibration strategy.

```
agrovision-ai/
├── frontend/               # React 18 + TypeScript + Tailwind CSS + Recharts SPA
├── backend/
│   ├── app/
│   │   ├── api/            # auth, predict, catalog, history, admin, health routers
│   │   ├── database/       # SQLAlchemy 2.0 engine & session management
│   │   ├── models/         # User & PredictionRecord ORM entities
│   │   ├── schemas/        # Pydantic v2 request/response schemas
│   │   ├── services/       # bcrypt/JWT security, rate limiter, recommendation engine
│   │   └── main.py         # FastAPI entry point & security middleware
│   ├── Dockerfile
│   └── requirements.txt
├── ml/
│   ├── dataset/            # PlantVillage + PlantDoc download & dHash 70/15/15 splitter
│   ├── preprocessing/      # Image integrity, quality checks, dHash, PyTorch transforms
│   ├── training/           # BaselineCNN, MobileNetV3-Large, tuning & training pipeline
│   ├── evaluation/         # Metrics, ROC-AUC, confusion matrix, temperature calibration
│   ├── inference/          # Calibrated DiseasePredictor + OpenCV Severity module
│   └── saved_models/       # Best checkpoints, metadata, and evaluation JSON/plots
├── tests/                  # Pytest unit, ML inference, auth, DB, and API tests
├── docs/                   # Architecture, Dataset, Training, Evaluation, API, Security docs
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Quick Start (Local Development)

### 1. Backend & ML Setup
```bash
cd agrovision-ai
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r backend/requirements.txt
cp .env.example .env
```

*(If running locally without PostgreSQL, keep `DATABASE_URL` unset or set `DATABASE_URL=sqlite:///./agrovision_dev.db` in `.env`.)*

### 2. Dataset & Model Training (Optional if `ml/saved_models/` artifacts already exist)
```bash
python -m ml.dataset.download_dataset
python -m ml.dataset.prepare_dataset --max-per-class 350 --max-hamming 4
python -m ml.training.train --arch baseline_cnn --epochs 6
python -m ml.training.train --arch mobilenet_v3_large --epochs 7 --unfreeze-epoch 2
python -m ml.evaluation.evaluate --checkpoint ml/saved_models/best_mobilenet_v3_large.pt --write-metadata

# Full 25-Class GPU Training Pipeline (CUDA GPU / Colab / Kaggle):
python scripts/train_all_gpu.py --include-huggingface --epochs 15

# Fast CPU End-to-End Pipeline Verification:
python scripts/train_all_gpu.py --smoke-test
```

### 3. Seed an Admin Account & Run FastAPI Backend
```bash
python -m backend.app.services.seed_admin --email admin@agrovision.ai --password ChangeMe123!
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
API docs available at `http://127.0.0.1:8000/docs`.

### 4. Run Frontend Dashboard
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## Docker Compose Deployment (PostgreSQL + Backend + Nginx Frontend)
```bash
cp .env.example .env
# Edit .env and set a strong JWT_SECRET_KEY and POSTGRES_PASSWORD
docker compose up --build -d
```
- Frontend & API Proxy: `http://localhost`
- Backend OpenAPI Docs: `http://localhost:8000/docs`

---

## Running Automated Tests & Verification
```bash
# Unified verification (Alembic migration + Pytest + Vitest + Vite build + Playwright E2E)
powershell -ExecutionPolicy Bypass -File scripts/verify_all.ps1

# Full Docker + PostgreSQL 16 verification (when Docker Desktop/Engine is installed)
powershell -ExecutionPolicy Bypass -File scripts/verify_all.ps1 -Docker
```

---

## Documentation Index
- [System Architecture](docs/ARCHITECTURE.md)
- [Dataset Provenance & Split Report](docs/DATASET.md)
- [Model Training Guide](docs/TRAINING.md)
- [Model Evaluation & Calibration Report](docs/MODEL_EVALUATION.md)
- [Concurrent Load Benchmark](docs/load_benchmark.json)
- [REST API Reference](docs/API.md)
- [Security Review & Hardening](docs/SECURITY.md)
- [GitHub Actions CI Workflow](.github/workflows/ci.yml)
