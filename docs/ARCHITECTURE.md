# AgroVision AI — System Architecture & Technical Design

## 1. Requirement Analysis & Assumptions

### Core Capabilities
AgroVision AI is a production-oriented crop leaf disease detection, severity estimation, and agricultural recommendation platform. Given a user-uploaded or camera-captured crop leaf image, the system:
1. Validates image format, size, dimensions, and visual quality (blur/brightness/aspect checks).
2. Screens out unrelated or low-confidence images using **temperature-scaled confidence calibration** and an **unknown/unsupported-image rejection gate** (entropy + maximum calibrated probability threshold + out-of-distribution green/leaf coverage heuristic).
3. Classifies the crop and disease (`Crop`, `Disease`, `Healthy/Infected` status, calibrated confidence percentage, and top-3 predictions).
4. Runs an **experimental OpenCV-based leaf severity assessment module** (HSV color-space leaf segmentation vs. necrotic/chlorotic lesion segmentation) to estimate healthy area %, affected area %, visible damage %, and severity tier (`Healthy`, `Mild`, `Moderate`, `Severe`).
5. Queries a **verified rule-based agricultural recommendation engine** (grounded in ICAR, TNAU Agritech Portal, Cornell Vegetable MD, and USDA/extension guidelines) for symptoms, causes, cultural controls, IPM practices, prevention, and non-prescriptive treatment guidance with mandatory expert-consultation disclaimers.
6. Persists scan history in PostgreSQL (via SQLAlchemy ORM) scoped per authenticated user (JWT + RBAC for standard `farmer` vs `admin` roles) and powers analytics dashboards.

### Explicit Assumptions & Scope Decisions
- **Initial Supported Crops & Classes**: We design an extensible multi-crop taxonomy starting with a manageable, high-impact subset of **PlantVillage** (Tomato, Potato, Pepper Bell — spanning fungal, bacterial, oomycete, viral, and healthy classes, e.g., 10–15 classes depending on verified dataset availability) so that CPU training completes reliably and evaluation metrics are rigorous. Adding new crops/diseases only requires adding class folders, retraining, and adding a structured JSON entry to the recommendation knowledge base.
- **Database Compatibility**: Production & Docker Compose run **PostgreSQL 16** via `DATABASE_URL=postgresql+psycopg2://...`. For local development/testing on environments without a local PostgreSQL daemon, SQLAlchemy cleanly supports `sqlite:///...` when configured via `.env`, while keeping PostgreSQL-compatible types and migrations.
- **Severity Disclaimer**: Image-based severity estimation is explicitly separated from classification confidence and labeled as an *experimental visual estimate, not a laboratory diagnosis*.
- **Chemical Safety**: The recommendation engine never invents pesticide dosages or brand-specific chemical prescriptions; all treatment guidance emphasizes cultural control, IPM, and consulting a certified agronomist or local agricultural extension officer.

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend (React 18 + TypeScript + Tailwind + Recharts)"]
        UI_Landing["Landing & Auth Pages"]
        UI_Detect["Disease Detection (Upload / Camera)"]
        UI_Results["Results & Severity Breakdown"]
        UI_Dash["Farmer Dashboard & History"]
        UI_Admin["Admin Analytics & Model Info"]
    end

    subgraph API["Backend (FastAPI + Pydantic + JWT + SlowAPI)"]
        Auth["Auth Router (/api/auth/*)\nArgon2/Bcrypt + JWT"]
        Predict["Prediction Router (/api/predict)\nImage Validation & Rate Limiting"]
        Catalog["Catalog Router (/api/crops, /api/diseases)"]
        History["History & Analytics (/api/history, /api/analytics)"]
        Health["Health & Model Meta (/api/health)"]
    end

    subgraph ML["AI / ML Pipeline (PyTorch + OpenCV)"]
        Preproc["Image Preprocessor\n224x224, RGB, Quality Gate"]
        Classifier["MobileNetV3-Large / Baseline CNN\n+ Temperature Scaling & OOD Gate"]
        Severity["Experimental Severity Module\nOpenCV HSV Leaf vs Lesion Mask"]
        RecEngine["Rule-Based Recommendation Engine\nVerified ICAR / Extension KB"]
    end

    subgraph Data["Persistence & Artifacts"]
        PG[("PostgreSQL / SQLAlchemy ORM\nusers, predictions, audit")]
        FS["Saved Models & Reports\nmodel.pt, calibration.json, metrics.json"]
    end

    Client -->|"HTTPS / REST JSON + Bearer JWT"| API
    Auth --> PG
    History --> PG
    Predict --> Preproc
    Preproc --> Classifier
    Preproc --> Severity
    Classifier --> RecEngine
    Predict --> PG
    Classifier --> FS
    Catalog --> RecEngine
    Health --> FS
    Health --> PG
```

---

## 3. Technology Stack & Justification

| Layer | Technology | Rationale |
|---|---|---|
| **Frontend** | React + Vite + TypeScript + Tailwind CSS + Recharts | Fast type-safe SPA, responsive mobile-first farmer UI, camera (`getUserMedia` / capture input) support, clean analytics charts. |
| **Backend** | Python 3.12 + FastAPI + Pydantic v2 + Uvicorn | High-performance async REST API, automatic OpenAPI docs (`/docs`), strict request/response schema validation. |
| **Security** | JWT (`PyJWT`), `passlib[bcrypt]` / `bcrypt`, `slowapi` rate limiting, Pillow image verification | Prevents unauthenticated data access, enforces file size/MIME/magic-byte validation, never executes uploads. |
| **AI / ML** | PyTorch + `torchvision` (`MobileNetV3-Large` + custom `BaselineCNN`) + OpenCV + Scikit-learn | MobileNetV3 provides strong accuracy-to-latency ratio for CPU & edge deployment; OpenCV enables deterministic HSV leaf lesion segmentation. |
| **Database** | PostgreSQL 16 + SQLAlchemy 2.0 ORM | ACID-compliant relational persistence for users and scan history, parameterized queries preventing SQL injection. |
| **Testing** | Pytest + FastAPI `TestClient` + Vitest / React Testing Library | End-to-end automated coverage across preprocessing, inference, auth, API validation, DB persistence, and UI components. |
| **Deployment** | Docker + Multi-stage Dockerfiles + Docker Compose | Reproducible local and cloud deployment with separate `db`, `backend`, and `frontend` services. |

---

## 4. Dataset Strategy & Leakage Prevention

1. **Sources & Licensing**:
   - Primary source: **PlantVillage** (CC0 / Public Domain leaf imagery across Tomato, Potato, and Bell Pepper healthy & diseased classes).
   - Real-world robustness validation/augmentation: **PlantDoc** / field-style lighting & background variations simulated via controlled augmentations and documented limitations (lab-background domain gap).
2. **Quality & Leakage Controls**:
   - Corrupted or unreadable image detection via `PIL.Image.verify()` + RGB conversion check.
   - Near-duplicate detection using **perceptual hashing (dHash / pHash)** grouped into connected components before splitting, ensuring near-duplicate variants never span across train/validation/test splits.
   - Stratified **70% Train / 15% Validation / 15% Test** split at the duplicate-group level.
3. **Preprocessing & Augmentation**:
   - Resize to `224x224`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   - Training-only augmentations: random horizontal/vertical flip, random rotation (±25°), random resized crop / zoom, color jitter (brightness/contrast/saturation) to improve robustness to field lighting.

---

## 5. Model Development, Calibration & OOD Rejection Strategy

1. **Models Implemented**:
   - `BaselineCNN`: 4-block custom Conv-BatchNorm-ReLU-MaxPool + GlobalAvgPool classifier trained from scratch as an empirical baseline.
   - `MobileNetV3Transfer`: Pretrained `mobilenet_v3_large` backbone with progressive unfreezing, dropout regularization, AdamW optimizer, CosineAnnealing / ReduceLROnPlateau scheduler, early stopping, and best-checkpoint saving.
2. **Confidence Calibration & Unknown Rejection**:
   - Post-training **Temperature Scaling** fitted on the validation set to minimize Negative Log-Likelihood (NLL) and Expected Calibration Error (ECE).
   - Multi-signal **Unsupported/Invalid Image Gate**:
     1. *Visual quality check*: minimum resolution, blur variance (Laplacian variance), extreme dark/overexposed check.
     2. *Confidence & Entropy check*: if max calibrated softmax probability `< threshold` OR normalized Shannon entropy `> entropy_threshold`, classify as `unknown_or_unsupported` rather than forcing a crop disease label.
3. **Experimental Severity Assessment**:
   - Isolated OpenCV HSV segmentation pipeline extracting leaf foreground mask (`green + yellow/brown/necrotic leaf tones` excluding background) and lesion mask (`chlorotic/necrotic/spot HSV ranges`), computing `affected_pct = lesion_pixels / leaf_pixels * 100`.
   - Categorized into `Healthy` (<2%), `Mild` (2–15%), `Moderate` (15–40%), `Severe` (>40%), strictly independent from classification confidence.

---

## 6. Development Roadmap

1. **Phase 1**: System architecture, project structure, environment template.
2. **Phase 2**: Dataset download/preparation scripts, perceptual-hash deduplication, stratified 70/15/15 splitting, preprocessing & augmentation verification, dataset documentation.
3. **Phase 3**: Baseline CNN + MobileNetV3 transfer learning training pipeline, hyperparameter config, early stopping, LR scheduling, checkpointing.
4. **Phase 4**: Comprehensive model evaluation (accuracy, precision, recall, F1, confusion matrix, ROC-AUC, ECE calibration), temperature scaling, OOD rejection tests, OpenCV severity module.
5. **Phase 5**: PostgreSQL/SQLAlchemy models, JWT auth, rate-limited FastAPI endpoints, rule-based agricultural recommendation engine.
6. **Phase 6**: Responsive React + TypeScript + Tailwind + Recharts frontend (Landing, Auth, Dashboard, Detection/Camera, Results, History, Admin).
7. **Phase 7**: Full-stack integration + unit/API/ML/DB/frontend automated tests (healthy, diseased, unrelated, low-quality images).
8. **Phase 8**: Security audit (OWASP checks, upload hardening, CORS, error sanitization) & inference/query optimization.
9. **Phase 9**: Dockerfiles, `docker-compose.yml`, API docs, training docs, README, and live application screenshots.
