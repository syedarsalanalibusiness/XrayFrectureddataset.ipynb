"""Model loading and YOLOv11 inference helpers."""

from __future__ import annotations

import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
from ultralytics import YOLO


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "best.pt"


class ModelNotReadyError(RuntimeError):
    """Raised when deployment has no trained model file."""


def get_model_path() -> Path:
    """Read the model path from deployment settings or use the local default."""
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))).expanduser().resolve()


@lru_cache(maxsize=1)
def get_model() -> YOLO:
    """Load the trained detector once per API process."""
    model_path = get_model_path()
    if not model_path.is_file():
        raise ModelNotReadyError(
            f"Trained model was not found at '{model_path}'. "
            "Copy best.pt to backend/models/best.pt or set MODEL_PATH."
        )
    return YOLO(str(model_path))


def predict(image_bytes: bytes, confidence: float) -> tuple[list[dict[str, Any]], bytes]:
    """Run one image through YOLO and return detections plus an annotated JPEG."""
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc

    result = get_model().predict(source=image, conf=confidence, verbose=False)[0]
    names = result.names
    detections: list[dict[str, Any]] = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            xyxy = [round(float(value), 2) for value in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(names[class_id]),
                    "confidence": round(float(box.conf[0].item()), 4),
                    "box": xyxy,
                }
            )

    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    buffer = BytesIO()
    annotated.save(buffer, format="JPEG", quality=92)
    return detections, buffer.getvalue()
