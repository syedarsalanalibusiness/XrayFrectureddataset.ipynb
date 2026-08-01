"""FastAPI application for detecting weapons in X-ray images."""

from __future__ import annotations

import base64
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

try:  # Supports both `uvicorn backend.app:app` and Render's `uvicorn app:app`.
    from backend.inference import ModelNotReadyError, get_model_path, predict
except ModuleNotFoundError:  # pragma: no cover - used when the backend is cwd
    from inference import ModelNotReadyError, get_model_path, predict


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Loading happens at first prediction so health checks still work while a
    # model file is being attached in the deployment service.
    yield


app = FastAPI(
    title="Weapon X-Ray Detection API",
    version="1.0.0",
    description="YOLOv11 inference service for X-ray weapon detection.",
    lifespan=lifespan,
)

origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Weapon X-Ray Detection API is running.", "docs": "/docs"}


@app.get("/health")
def health() -> dict[str, str | bool]:
    model_path = get_model_path()
    return {"status": "ok" if model_path.is_file() else "model_missing", "model_loaded": model_path.is_file()}


@app.post("/predict")
async def predict_weapon(
    file: UploadFile = File(..., description="An X-ray image in JPG, PNG, or WEBP format."),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
) -> dict:
    """Detect weapons and return both structured results and an annotated image."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WEBP image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    try:
        detections, annotated_image = predict(image_bytes, confidence)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return {
        "detections": detections,
        "count": len(detections),
        "annotated_image_base64": base64.b64encode(annotated_image).decode("utf-8"),
        "image_mime_type": "image/jpeg",
    }
