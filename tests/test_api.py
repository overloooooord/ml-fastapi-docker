"""API tests for Practical Task 6 (FastAPI + scikit-learn trained on real PaySim rows)."""
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from main import app

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)


def test_root_and_docs():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json() == {"message": "ML API is running"}

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "Swagger UI" in docs.text


def test_predict_real_fraud_and_legit_paysim_rows():
    df = pd.read_csv(ROOT / "data" / "paysim_transactions.csv")
    cols = ["step", "is_transfer", "is_cash_out", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]

    fraud_row = df[df["isFraud"] == 1].iloc[0][cols].to_dict()
    resp_f = client.post("/predict", json={k: float(v) if "balance" in k or k == "amount" else int(v) for k, v in fraud_row.items()})
    assert resp_f.status_code == 200
    assert resp_f.json()["prediction"] == 1
    assert resp_f.json()["fraud_probability"] >= 0.5

    legit_row = df[df["isFraud"] == 0].iloc[0][cols].to_dict()
    resp_l = client.post("/predict", json={k: float(v) if "balance" in k or k == "amount" else int(v) for k, v in legit_row.items()})
    assert resp_l.status_code == 200
    assert resp_l.json()["prediction"] == 0
    assert resp_l.json()["fraud_probability"] < 0.5
