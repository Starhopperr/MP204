"""FastAPI Cold Storage Spoilage Prediction Service for MP204.
Author: Ahmed Bin Asad (Service & Ops Lead) - S24CSEU0975

Client: Kochi Cold Chain Cooperative
Endpoints:
- POST /predict: predicts spoilage_pct with validation rules.
- GET /health: returns {"status": "ok"}.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
from typing import Literal

from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured JSON Logging Setup
# ---------------------------------------------------------------------------
class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects to stdout."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        if hasattr(record, "extra_info") and isinstance(record.extra_info, dict):
            log_data.update(record.extra_info)
        return json.dumps(log_data)


logger = logging.getLogger("mp204_api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(JSONFormatter())
    logger.addHandler(stream_handler)


# ---------------------------------------------------------------------------
# Pydantic Schemas with Client Validation Rules
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """Input payload for cold storage spoilage prediction.

    Client Rules:
    1. storage_days above 300 is rejected (le=300).
    2. door_openings_per_day below 0 is rejected (ge=0).
    """
    storage_days: float = Field(
        ...,
        le=300,
        description="Days in storage (must not exceed 300)"
    )
    temp_set_c: float = Field(
        ...,
        description="Chamber temperature setting in degrees Celsius"
    )
    humidity_pct: float = Field(
        ...,
        description="Chamber humidity in percent"
    )
    power_cuts_hours: float = Field(
        ...,
        description="Power cut hours during storage"
    )
    bag_weight_kg: float = Field(
        ...,
        description="Average weight per bag in kg"
    )
    door_openings_per_day: float = Field(
        ...,
        ge=0,
        description="Average door openings per day (must be >= 0)"
    )
    crop: str = Field(
        ...,
        description="Crop stored (e.g. potato, onion, apple)"
    )
    chamber: str = Field(
        ...,
        description="Storage chamber (e.g. Chamber 1, Chamber 2, Chamber 3)"
    )


class PredictResponse(BaseModel):
    """Prediction output containing predicted spoilage percentage."""
    prediction: float = Field(..., description="Predicted spoilage percentage")
    status: str = "ok"


class HealthResponse(BaseModel):
    """Healthcheck response schema."""
    status: str = "ok"


# ---------------------------------------------------------------------------
# Application Lifecycle & Model Loading
# ---------------------------------------------------------------------------
MODEL_PATH = Path("models/model.joblib")
model = None


def load_model():
    """Load serialized scikit-learn champion pipeline."""
    global model
    if model is None:
        target_path = MODEL_PATH
        if not target_path.exists():
            alt_path = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
            if alt_path.exists():
                target_path = alt_path
        if target_path.exists():
            model = joblib.load(target_path)
            logger.info(f"Loaded champion model from {target_path}")
        else:
            logger.warning(f"Model file not found at {target_path}. Using fallback if uninitialized.")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="MP204 Cold Storage Spoilage Prediction Service",
    description="API for Kochi Cold Chain Cooperative to forecast lot spoilage percentages.",
    version="1.0.0",
    lifespan=lifespan
)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    """Health check endpoint required by deployment probes."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Predict spoilage percentage for an agricultural lot."""
    active_model = load_model()
    if active_model is None:
        logger.error("Prediction attempt failed: Champion model not loaded.")
        raise HTTPException(status_code=503, detail="Model is not available.")

    input_data = pd.DataFrame([request.model_dump()])
    try:
        raw_pred = active_model.predict(input_data)[0]
        prediction_val = round(float(raw_pred), 4)

        # Structured JSON log per prediction without sensitive personal details
        log_record = logging.LogRecord(
            name="mp204_api",
            level=logging.INFO,
            pathname=__file__,
            lineno=135,
            msg="Prediction computed successfully",
            args=(),
            exc_info=None
        )
        log_record.extra_info = {
            "event": "prediction",
            "prediction": prediction_val,
            "crop": request.crop,
            "chamber": request.chamber,
            "storage_days": request.storage_days
        }
        logger.handle(log_record)

        return {"prediction": prediction_val, "status": "ok"}
    except Exception as exc:
        logger.error(f"Inference error: {str(exc)}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(exc)}")
