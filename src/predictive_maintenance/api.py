"""HTTP prediction service for the selected model."""

import logging
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .bundle import BundleError, ModelBundle

app = FastAPI(title="Predictive Maintenance API", version="0.2.0")
log = logging.getLogger("predictive_maintenance.api")
MAX_BATCH = 1000


class MachineReading(BaseModel):
    type: Literal["L", "M", "H"]
    air_temperature: float = Field(gt=0)
    process_temperature: float = Field(gt=0)
    rotational_speed: int = Field(gt=0)
    torque: float = Field(ge=0)
    tool_wear: int = Field(ge=0)


class BatchRequest(BaseModel):
    readings: list[MachineReading] = Field(min_length=1, max_length=MAX_BATCH)


@lru_cache(maxsize=1)
def load_model():
    return ModelBundle.load(Path(os.getenv("MODEL_PATH", "artifacts/model.joblib")))


def _bundle():
    try:
        return load_model()
    except BundleError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _row(reading):
    return {
        "Type": reading.type,
        "Air temperature [K]": reading.air_temperature,
        "Process temperature [K]": reading.process_temperature,
        "Rotational speed [rpm]": reading.rotational_speed,
        "Torque [Nm]": reading.torque,
        "Tool wear [min]": reading.tool_wear,
    }


def _score(bundle, readings):
    rows = [_row(reading) for reading in readings]
    started = time.perf_counter()
    probabilities = bundle.model.predict_proba(pd.DataFrame(rows))[:, 1]
    log.info(
        "scored rows=%d latency_ms=%.1f version=%s", len(rows), (time.perf_counter() - started) * 1000, bundle.version
    )
    return [
        {
            "failure_probability": float(probability),
            "predicted_failure": bool(probability >= bundle.threshold),
            "threshold": float(bundle.threshold),
            "model_version": bundle.version,
            "out_of_range": bundle.out_of_range(row),
        }
        for probability, row in zip(probabilities, rows, strict=True)
    ]


@app.get("/health")
def health():
    """Liveness: the process is up. Does not require the model."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness: the model artifact loads and matches the serving contract."""
    bundle = _bundle()
    return {"status": "ok", "model_version": bundle.version}


@app.post("/predict")
def predict(reading: MachineReading):
    return _score(_bundle(), [reading])[0]


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    return {"predictions": _score(_bundle(), request.readings)}
