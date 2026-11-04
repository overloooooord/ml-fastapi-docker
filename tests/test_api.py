"""API tests for Practical Task 6 (FastAPI + scikit-learn)."""
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_root_endpoint():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json() == {"message": "ML API is running"}


def test_docs_swagger_accessible():
    resp = client.get("/docs")
    assert resp.status_code == 200
    assert "Swagger UI" in resp.text


def test_predict_high_risk_transaction():
    payload = {
        "amount_kzt": 320000.0,
        "velocity_1h": 7,
        "failed_auth_24h": 4,
        "device_trust_score": 0.12,
        "account_age_days": 5,
        "is_foreign_ip": 1,
        "is_night_tx": 1,
        "merchant_risk_index": 0.88,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] == 1
    assert body["label"] == "Fraud Risk"
    assert body["fraud_probability"] >= 0.5
    assert body["risk_tier"] in {"MEDIUM", "HIGH"}


def test_predict_legitimate_transaction():
    payload = {
        "amount_kzt": 4500.0,
        "velocity_1h": 1,
        "failed_auth_24h": 0,
        "device_trust_score": 0.94,
        "account_age_days": 950,
        "is_foreign_ip": 0,
        "is_night_tx": 0,
        "merchant_risk_index": 0.09,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] == 0
    assert body["label"] == "Legitimate"
    assert body["fraud_probability"] < 0.5
