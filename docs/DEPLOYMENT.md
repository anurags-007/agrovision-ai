# AgroVision AI — Production Deployment Guide (Docker Compose + GHCR + Caddy TLS)

This runbook deploys **AgroVision AI** on any Ubuntu/Debian VPS using prebuilt **GHCR** container images, **GitHub Release** ONNX model weights, **PostgreSQL 16**, **Redis**, **MinIO**, and **Caddy** (automatic Let's Encrypt HTTPS).

---

## 1. Prerequisites
- Linux VM (`>= 2 vCPU`, `>= 4 GB RAM` recommended for ONNX Runtime + PostgreSQL + MinIO + Redis).
- DNS `A` (and optional `AAAA`) record pointing your domain (e.g., `agrovision.yourdomain.com`) to the VPS IP.
- Open firewall ports `22/tcp` (SSH), `80/tcp` (HTTP ACME challenge + redirect), and `443/tcp,udp` (HTTPS/HTTP3).
- Docker Engine + Docker Compose v2 plugin and Python 3 installed on the VPS:
  ```bash
  curl -fsSL https://get.docker.com | sh
  sudo usermod -aG docker "$USER"
  ```

---

## 2. Publish Production Model Weights (One-Time / On New Training Runs)
Because `*.onnx`, `*.onnx.data`, `*.pt`, and `*.npz` files are gitignored, package and upload the runtime weights as a GitHub Release asset from your local workstation:

```bash
python scripts/package_models.py --version v1.0.0
gh release create models-v1.0.0 \
  dist/agrovision-models-v1.0.0.tar.gz \
  dist/agrovision-models-v1.0.0.tar.gz.sha256 \
  --title "AgroVision AI ONNX Models v1.0.0" \
  --notes "38-class / 10-crop ConvNeXt-Tiny + Leaf Detector + U-Net Severity + OOD stats"
```

Verify the SHA-256 hash printed by `package_models.py` (or inside `.sha256`) and put both the release tarball URL and SHA-256 into `.env.prod`.

---

## 3. First-Time VPS Setup

```bash
mkdir -p ~/agrovision-ai/deploy ~/agrovision-ai/scripts ~/agrovision-ai/ml/saved_models
cd ~/agrovision-ai
```

Copy `docker-compose.prod.yml`, `deploy/Caddyfile`, `scripts/download_models.py`, and `.env.prod.example` -> `.env.prod` (and restrict permissions `chmod 600 .env.prod`), then fill in strong values:
- `DOMAIN` & `ACME_EMAIL`
- `MODEL_BUNDLE_URL` & `MODEL_BUNDLE_SHA256`
- `JWT_SECRET_KEY` (generate via `openssl rand -hex 32` — must **not** contain `"secret"`)
- `POSTGRES_PASSWORD`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`
- `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`
- `ADMIN_BOOTSTRAP_EMAIL` & `ADMIN_BOOTSTRAP_PASSWORD`

Download the ONNX bundle and boot the production stack:

```bash
set -a && source .env.prod && set +a
python3 scripts/download_models.py --url "$MODEL_BUNDLE_URL" --sha256 "$MODEL_BUNDLE_SHA256"
docker compose --env-file .env.prod -f docker-compose.prod.yml pull
docker compose --env-file .env.prod -f docker-compose.prod.yml up -d
```

Verify health:

```bash
curl -sS "https://${DOMAIN}/api/health"
```

Confirm `"database": "ok"`, `"redis": "ok"`, `"storage": "ok"`, `"storage_backend": "minio"`, and `"model_loaded": true`.

---

## 4. Automated CI/CD (`.github/workflows/cd.yml`)
Whenever `AgroVision AI CI` finishes `success` on `main`:
1. `cd.yml` validates `docker-compose.prod.yml` and builds/pushes `ghcr.io/<owner>/agrovision-ai-backend` and `ghcr.io/<owner>/agrovision-ai-frontend` (`:latest` and `:sha-<short>`).
2. If repository variables & secrets are configured in GitHub Settings -> Secrets and variables -> Actions, `deploy-vps` automatically deploys to your server:
   - **Variables:** `DEPLOY_HOST` (required to enable VPS deploy), `DEPLOY_USER` (default `ubuntu`), `DEPLOY_PORT` (default `22`), `DEPLOY_PATH` (default `~/agrovision-ai`)
   - **Secrets:** `DEPLOY_SSH_KEY` (required), `DEPLOY_SSH_KNOWN_HOSTS` (recommended pinned host key), `GHCR_PULL_TOKEN` (required only if repository/GHCR packages are private)

---

## 5. Database Backups & Model Updates
- **PostgreSQL backup:**
  ```bash
  docker compose -f docker-compose.prod.yml exec -T db \
    pg_dump -U "${POSTGRES_USER:-agrovision}" "${POSTGRES_DB:-agrovision_db}" | gzip > backup-$(date +%F).sql.gz
  ```
- **Zero-rebuild model update:** Update `MODEL_BUNDLE_URL` / `MODEL_BUNDLE_SHA256` in `.env.prod`, run `python3 scripts/download_models.py --force`, and restart `backend`:
  ```bash
  docker compose --env-file .env.prod -f docker-compose.prod.yml restart backend
  ```
