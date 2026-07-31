import numpy as np
import pytest
from fastapi.testclient import TestClient

from driftradar.radar import DriftRadar
from driftradar.service import create_app
from tests.conftest import make_reference


@pytest.fixture
def client(settings, rng):
    app = create_app(settings, DriftRadar(settings))
    with TestClient(app) as c:
        yield c, rng


def register(client, rng):
    ref = make_reference(rng)
    resp = client.post("/reference", json=ref)
    assert resp.status_code == 201
    return resp.json()


def rows_payload(rng, n, income_mu=10.5):
    rows = []
    for _ in range(n):
        rows.append({
            "features": {
                "income": float(rng.lognormal(income_mu, 0.6)),
                "utilization": float(rng.beta(2, 5)),
                "employment": str(np.random.default_rng().choice(
                    ["salaried", "self_employed", "contract", "unemployed"],
                    p=[0.55, 0.25, 0.15, 0.05],
                )),
            },
            "prediction": float(rng.beta(2, 8)),
        })
    return {"rows": rows}


def test_health(client):
    c, _ = client
    resp = c.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "has_reference": False}


def test_log_without_reference_409(client):
    c, _ = client
    resp = c.post("/log", json={"rows": [{"features": {"income": 1.0}}]})
    assert resp.status_code == 409
    assert "reference" in resp.json()["detail"]


def test_register_and_status_flow(client):
    c, rng = client
    summary = register(c, rng)
    assert summary["monitors_predictions"] is True
    resp = c.post("/log", json=rows_payload(rng, 50))
    assert resp.status_code == 200
    assert resp.json()["ingested"] == 50
    status = c.get("/drift/status").json()
    assert status["overall"] in ("OK", "WARN")
    assert status["rows_seen"] == 50


def test_drift_alarm_end_to_end(client):
    c, rng = client
    register(c, rng)
    c.post("/log", json=rows_payload(rng, 400))
    for _ in range(6):
        c.post("/log", json=rows_payload(rng, 200, income_mu=11.3))
    status = c.get("/drift/status").json()
    assert status["features"]["income"]["state"] == "ALARM"
    assert status["overall"] == "ALARM"


def test_metrics_exposition(client):
    c, rng = client
    register(c, rng)
    c.post("/log", json=rows_payload(rng, 250))
    body = c.get("/metrics").text
    assert "driftradar_rows_ingested_total" in body
    assert "driftradar_feature_state" in body


def test_empty_batch_422(client):
    c, rng = client
    register(c, rng)
    resp = c.post("/log", json={"rows": []})
    assert resp.status_code == 422


def test_unknown_feature_422(client):
    c, rng = client
    register(c, rng)
    resp = c.post("/log", json={"rows": [{"features": {"mystery": 1.0}}]})
    assert resp.status_code == 422
    assert "mystery" in resp.json()["detail"]


def test_request_id_propagated(client):
    c, _ = client
    resp = c.get("/health", headers={"x-request-id": "abc123"})
    assert resp.headers["x-request-id"] == "abc123"
    resp2 = c.get("/health")
    assert len(resp2.headers["x-request-id"]) >= 8


def test_force_evaluate_endpoint(client):
    c, rng = client
    register(c, rng)
    c.post("/log", json=rows_payload(rng, 250))
    resp = c.post("/drift/evaluate")
    assert resp.status_code == 200
    assert "transitions" in resp.json()


def test_bad_reference_422(client):
    c, _ = client
    resp = c.post("/reference", json={"numeric": {"x": [1.0, 2.0]}})
    assert resp.status_code == 422


def test_snapshot_without_path_422(client):
    c, rng = client
    register(c, rng)
    resp = c.post("/snapshot")
    assert resp.status_code == 422
