"""REST API that classifies the modulation of an I/Q signal (ONNX Runtime)."""

import os
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.constants import (
    CLASS_NAMES,
    SIGNAL_LENGTH,
    SNR_MAX_DB,
    SNR_MEAN,
    SNR_MIN_DB,
    SNR_STD,
)

MODEL_PATH = os.environ.get("MODEL_PATH", "checkpoints/amc_model.onnx")
_state = {}


@asynccontextmanager
async def lifespan(app):
    # Load the model once at startup, not on every request.
    _state["session"] = ort.InferenceSession(
        MODEL_PATH, providers=["CPUExecutionProvider"]
    )
    yield
    _state.clear()


app = FastAPI(
    title="Automatic Modulation Classification API",
    description=(
        "Classifies a 1024-sample I/Q frame into one of 24 modulation types "
        "(RadioML 2018.01A). The model needs the signal's SNR as an input. "
        "Accuracy depends strongly on SNR: ~58% at 0 dB, ~98% above 10 dB, "
        "and very low below -10 dB."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    iq: list[list[float]] = Field(
        ..., description="2 x 1024 array: first row is I, second row is Q"
    )
    snr_db: float = Field(
        ..., ge=SNR_MIN_DB, le=SNR_MAX_DB, description="Signal SNR in dB (-20 to 30)"
    )

    @field_validator("iq")
    @classmethod
    def check_shape(cls, value):
        if len(value) != 2 or any(len(row) != SIGNAL_LENGTH for row in value):
            raise ValueError(f"iq must have shape (2, {SIGNAL_LENGTH})")
        return value


class ClassScore(BaseModel):
    modulation: str
    probability: float


class PredictionResponse(BaseModel):
    modulation: str
    class_index: int
    confidence: float
    top3: list[ClassScore]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "session" in _state}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    iq = np.asarray(request.iq, dtype=np.float32)[np.newaxis]  # (1, 2, 1024)
    if not np.isfinite(iq).all():
        raise HTTPException(status_code=422, detail="iq contains NaN or infinite values")
    snr = np.array([[(request.snr_db - SNR_MEAN) / SNR_STD]], dtype=np.float32)

    logits = _state["session"].run(None, {"iq": iq, "snr": snr})[0][0]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()

    top = np.argsort(probs)[::-1][:3]
    return PredictionResponse(
        modulation=CLASS_NAMES[top[0]],
        class_index=int(top[0]),
        confidence=float(probs[top[0]]),
        top3=[
            ClassScore(modulation=CLASS_NAMES[i], probability=float(probs[i]))
            for i in top
        ],
    )