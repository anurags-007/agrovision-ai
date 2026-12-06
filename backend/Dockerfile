FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-runtime.txt /app/backend/requirements-runtime.txt
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /app/backend/requirements-runtime.txt

COPY backend /app/backend
COPY ml /app/ml
COPY scripts/seed_admin.py /app/scripts/seed_admin.py

RUN useradd -m -u 10001 agrouser && chown -R agrouser:agrouser /app
USER agrouser

EXPOSE 8000

CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && if [ -n \"$ADMIN_BOOTSTRAP_PASSWORD\" ]; then python scripts/seed_admin.py --email \"${ADMIN_BOOTSTRAP_EMAIL:-admin@agrovision.ai}\" --password \"$ADMIN_BOOTSTRAP_PASSWORD\"; fi && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips=\"*\""]
