"""HTTP prediction service for the selected failure-state model."""

import json
import logging
import os
import threading
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .decision import decide, failure_probability
from .features import FEATURES, STATE_DESCRIPTIONS, STATES

app = FastAPI(title="Predictive Maintenance API", version="0.2.0",
              description="Classifies the machine failure state of one sensor reading.")
MAX_BATCH = 1000
logger = logging.getLogger(__name__)
_log_lock = threading.Lock()


class MachineReading(BaseModel):
    type: Literal["L", "M", "H"]
    air_temperature: float = Field(gt=0, description="Kelvin")
    process_temperature: float = Field(gt=0, description="Kelvin")
    rotational_speed: int = Field(gt=0, description="rpm")
    torque: float = Field(ge=0, description="Nm")
    tool_wear: int = Field(ge=0, description="minutes")


class BatchRequest(BaseModel):
    readings: list[MachineReading] = Field(min_length=1, max_length=MAX_BATCH)


@lru_cache(maxsize=1)
def load_model():
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {path}. Run training first.")
    bundle = joblib.load(path)
    if list(bundle.get("states", [])) != STATES:
        raise ValueError(f"Model states {bundle.get('states')} do not match the API contract {STATES}")
    return bundle


def _bundle():
    try:
        return load_model()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _frame(readings):
    return pd.DataFrame([{
        "Type": reading.type,
        "Air temperature [K]": reading.air_temperature,
        "Process temperature [K]": reading.process_temperature,
        "Rotational speed [rpm]": reading.rotational_speed,
        "Torque [Nm]": reading.torque,
        "Tool wear [min]": reading.tool_wear,
    } for reading in readings], columns=FEATURES)


def _log_predictions(frame, results, model_version):
    """Append inputs and outputs as JSON lines so the monitor can read live traffic."""
    path = os.getenv("PREDICTION_LOG", "logs/predictions.jsonl")
    if not path:
        return
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        json.dumps({"timestamp": timestamp, "model_version": model_version, **row,
                    "predicted_state": result["predicted_state"],
                    "failure_probability": result["failure_probability"], "alert": result["alert"]})
        for row, result in zip(frame.to_dict(orient="records"), results, strict=True)
    ]
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _log_lock, path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except OSError as exc:
        # Monitoring must never block a prediction.
        logger.warning("Could not write prediction log %s: %s", path, exc)


def _predict(readings):
    bundle = _bundle()
    frame = _frame(readings)
    probabilities = np.asarray(bundle["model"].predict_proba(frame))
    threshold = float(bundle["threshold"])
    model_version = bundle.get("model_version", "unknown")
    states = decide(probabilities, threshold)
    p_failure = failure_probability(probabilities)
    results = []
    for row, code, failure in zip(probabilities, states, p_failure, strict=True):
        state = STATES[int(code)]
        results.append({
            "predicted_state": state,
            "state_description": STATE_DESCRIPTIONS[state],
            "state_probabilities": {name: float(p) for name, p in zip(STATES, row, strict=True)},
            "failure_probability": float(failure),
            "alert": bool(code != 0),
            "threshold": threshold,
            "model_version": model_version,
        })
    _log_predictions(frame, results, model_version)
    return results


@app.get("/health")
def health():
    _bundle()
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    bundle = _bundle()
    return {
        "model_name": bundle.get("model_name"),
        "model_version": bundle.get("model_version"),
        "mlflow_run_id": bundle.get("mlflow_run_id"),
        "trained_at": bundle.get("trained_at"),
        "threshold": float(bundle["threshold"]),
        "states": STATE_DESCRIPTIONS,
        "features": FEATURES,
        "decision_rule": "alert if 1 - P(No Failure) >= threshold; the alert names the most likely failure mode",
    }


@app.post("/predict")
def predict(reading: MachineReading):
    return _predict([reading])[0]


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    return {"predictions": _predict(request.readings)}
