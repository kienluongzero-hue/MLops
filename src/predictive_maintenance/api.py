"""HTTP prediction service for the selected model."""

import json
import logging
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .bundle import BundleError, ModelBundle

app = FastAPI(title="Predictive Maintenance API", version="0.3.0")
log = logging.getLogger("predictive_maintenance.api")

REQUESTS = Counter("pm_http_requests_total", "HTTP requests", ["endpoint", "status"])
LATENCY = Histogram(
    "pm_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter("pm_predictions_total", "Scored readings", ["decision"])
OUT_OF_RANGE = Counter("pm_out_of_range_inputs_total", "Inputs outside the training range", ["feature"])
MODEL_INFO = Gauge("pm_model_info", "Loaded model version (value is always 1)", ["version"])


class JsonFormatter(logging.Formatter):
    """One JSON object per log line, so logs can be parsed by any collector."""

    def format(self, record):
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload)


def configure_logging():
    if not any(isinstance(h.formatter, JsonFormatter) for h in log.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


configure_logging()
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
    results = [
        {
            "failure_probability": float(probability),
            "predicted_failure": bool(probability >= bundle.threshold),
            "threshold": float(bundle.threshold),
            "model_version": bundle.version,
            "out_of_range": bundle.out_of_range(row),
        }
        for probability, row in zip(probabilities, rows, strict=True)
    ]
    MODEL_INFO.labels(bundle.version).set(1)
    for result in results:
        PREDICTIONS.labels("alert" if result["predicted_failure"] else "ok").inc()
        for feature in result["out_of_range"]:
            OUT_OF_RANGE.labels(feature).inc()
    log.info(
        "scored",
        extra={
            "fields": {
                "rows": len(rows),
                "alerts": sum(r["predicted_failure"] for r in results),
                "scoring_ms": round((time.perf_counter() - started) * 1000, 2),
                "model_version": bundle.version,
            }
        },
    )
    return results


@app.middleware("http")
async def observe(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    endpoint = request.url.path
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        elapsed = time.perf_counter() - started
        if endpoint != "/metrics":
            REQUESTS.labels(endpoint, str(status)).inc()
            LATENCY.labels(endpoint).observe(elapsed)
            log.info(
                "request",
                extra={
                    "fields": {
                        "request_id": request_id,
                        "path": endpoint,
                        "method": request.method,
                        "status": status,
                        "latency_ms": round(elapsed * 1000, 2),
                    }
                },
            )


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


@app.get("/metrics")
def metrics():
    """Prometheus exposition: request counts and latency, prediction decisions, out-of-range inputs."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
