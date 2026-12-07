import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from predictive_maintenance.api import MAX_BATCH, app, load_model
from predictive_maintenance.bundle import ModelBundle
from predictive_maintenance.features import FEATURES, select_features

PAYLOAD = {
    "type": "L",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0,
}


class FakeModel:
    def predict_proba(self, frame):
        assert list(frame.columns) == FEATURES
        return np.tile([0.2, 0.8], (len(frame), 1))


def _bundle(card=None):
    return ModelBundle(FakeModel(), 0.6, list(FEATURES), card or {"model_version": "abc-123"})


def test_failure_mode_labels_never_become_features():
    frame = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100,
                "Machine failure": 1,
                "TWF": 1,
                "HDF": 1,
                "PWF": 1,
                "OSF": 1,
                "RNF": 1,
            }
        ]
    )
    x, y = select_features(frame)
    assert list(x.columns) == FEATURES
    assert y.tolist() == [1]


def test_missing_feature_fails_before_training():
    with pytest.raises(ValueError, match="Missing required columns"):
        select_features(pd.DataFrame({"Machine failure": [0]}))


def test_api_returns_probability_decision_and_version(monkeypatch):
    monkeypatch.setattr("predictive_maintenance.api.load_model", lambda: _bundle())
    response = TestClient(app).post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json() == {
        "failure_probability": 0.8,
        "predicted_failure": True,
        "threshold": 0.6,
        "model_version": "abc-123",
        "out_of_range": [],
    }


def test_api_flags_inputs_outside_training_range(monkeypatch):
    card = {"model_version": "v", "input_ranges": {"Torque [Nm]": [10.0, 60.0]}}
    monkeypatch.setattr("predictive_maintenance.api.load_model", lambda: _bundle(card))
    body = TestClient(app).post("/predict", json={**PAYLOAD, "torque": 99.0}).json()
    assert body["out_of_range"] == ["Torque [Nm]"]


def test_batch_endpoint_scores_every_row_and_limits_size(monkeypatch):
    monkeypatch.setattr("predictive_maintenance.api.load_model", lambda: _bundle())
    client = TestClient(app)
    ok = client.post("/predict/batch", json={"readings": [PAYLOAD, PAYLOAD, PAYLOAD]})
    assert ok.status_code == 200 and len(ok.json()["predictions"]) == 3
    assert client.post("/predict/batch", json={"readings": []}).status_code == 422
    assert client.post("/predict/batch", json={"readings": [PAYLOAD] * (MAX_BATCH + 1)}).status_code == 422


@pytest.mark.parametrize(
    "field,value",
    [
        ("type", "X"),
        ("air_temperature", 0),
        ("rotational_speed", -5),
        ("torque", -1),
        ("tool_wear", -1),
    ],
)
def test_invalid_input_is_rejected(monkeypatch, field, value):
    monkeypatch.setattr("predictive_maintenance.api.load_model", lambda: _bundle())
    assert TestClient(app).post("/predict", json={**PAYLOAD, field: value}).status_code == 422


def test_health_is_liveness_and_ready_reports_missing_artifact(monkeypatch):
    load_model.cache_clear()
    monkeypatch.setenv("MODEL_PATH", "missing-model.joblib")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json=PAYLOAD).status_code == 503
    load_model.cache_clear()


def test_metrics_endpoint_counts_predictions_and_requests(monkeypatch):
    card = {"model_version": "m1", "input_ranges": {"Torque [Nm]": [10.0, 60.0]}}
    monkeypatch.setattr("predictive_maintenance.api.load_model", lambda: _bundle(card))
    client = TestClient(app)
    client.post("/predict", json=PAYLOAD)
    client.post("/predict", json={**PAYLOAD, "torque": 99.0})
    text = client.get("/metrics").text
    assert 'pm_predictions_total{decision="alert"}' in text
    assert 'pm_out_of_range_inputs_total{feature="Torque [Nm]"}' in text
    assert 'pm_http_requests_total{endpoint="/predict",status="200"}' in text
    assert 'pm_model_info{version="m1"} 1.0' in text
    assert "pm_request_latency_seconds_bucket" in text


def test_every_response_has_request_id_and_logs_are_json(monkeypatch, capsys):
    import json
    import logging

    monkeypatch.setattr("predictive_maintenance.api.load_model", lambda: _bundle())
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    from predictive_maintenance.api import JsonFormatter, log

    handler = Capture()
    handler.setFormatter(JsonFormatter())
    log.addHandler(handler)
    try:
        response = TestClient(app).post("/predict", json=PAYLOAD, headers={"x-request-id": "abc123"})
    finally:
        log.removeHandler(handler)
    assert response.headers["x-request-id"] == "abc123"
    parsed = [json.loads(line) for line in records]
    assert any(p["msg"] == "request" and p["request_id"] == "abc123" and p["status"] == 200 for p in parsed)
    assert any(p["msg"] == "scored" and p["rows"] == 1 for p in parsed)
