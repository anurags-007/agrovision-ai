"""FastAPI application entry point for AgroVision AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from backend.app.api import admin, auth, catalog, health, history, predict, reviews
from backend.app.config import settings
from backend.app.database.session import init_db
from backend.app.services.security import limiter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agrovision.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    secret_lower = settings.jwt_secret_key.lower()
    weak_markers = ("insecure", "change-this", "secret", "placeholder")
    if settings.environment.lower() == "production" and (
        len(settings.jwt_secret_key) < 32 or any(m in secret_lower for m in weak_markers)
    ):
        raise RuntimeError(
            "Refusing to start in production with a weak or default JWT_SECRET_KEY. "
            "Set a strong random 32+ char JWT_SECRET_KEY in environment variables."
        )
    if settings.environment.lower() != "production":
        init_db()
    try:
        predict.get_predictor()
        logger.info("ML predictor loaded successfully.")
    except FileNotFoundError:
        logger.warning("ML model artifacts not found at startup; /api/predict will return 503 until trained.")
    yield


app = FastAPI(
    title="AgroVision AI API",
    version="1.0.0",
    description=(
        "Production-oriented Crop Disease Detection, Experimental Severity Assessment, "
        "and Agricultural IPM Recommendation REST API."
    ),
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "Accept-Language"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(_: Request, __: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Please wait briefly before retrying."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception):
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred."},
    )


api_prefix = settings.api_prefix.rstrip("/")
app.include_router(health.router, prefix=api_prefix)
app.include_router(auth.router, prefix=api_prefix)
app.include_router(predict.router, prefix=api_prefix)
app.include_router(catalog.router, prefix=api_prefix)
app.include_router(history.router, prefix=api_prefix)
app.include_router(reviews.router, prefix=api_prefix)
app.include_router(admin.router, prefix=api_prefix)

from backend.app.services.security import CurrentUser, DbSession


@app.delete("/api/v1/predictions/{scan_id}", tags=["History & Analytics"])
def delete_prediction_v1(
    scan_id: int,
    current_user: CurrentUser,
    db: DbSession,
):
    return history.delete_history_scan(scan_id=scan_id, current_user=current_user, db=db)
