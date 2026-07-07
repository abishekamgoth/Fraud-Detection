import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).resolve().parents[1]))

from api.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_503_without_trained_model_or_valid_response():
    payload = {f"V{i}": 0.0 for i in range(1, 29)}
    payload.update({"Time": 100.0, "Amount": 50.0})
    response = client.post("/predict", json=payload)
    # Either the model isn't trained yet (503) or it returns a valid score.
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        body = response.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
