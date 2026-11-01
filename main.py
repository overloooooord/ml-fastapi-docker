"""FastAPI inference service for QALQAN Guard Fraud Detection (Practical Task 6)."""
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

app = FastAPI(
    title="QALQAN Guard Fraud Risk API",
    description="ML inference service predicting financial transaction fraud risk (Practical Task 6).",
    version="1.0.0",
)

_ARTIFACT = None


def get_artifact() -> dict:
    """Lazy-load trained model.joblib artifact once."""
    global _ARTIFACT
    if _ARTIFACT is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=500, detail="Model artifact model.joblib not found. Run train.py first.")
        _ARTIFACT = joblib.load(MODEL_PATH)
    return _ARTIFACT


class TransactionFeatures(BaseModel):
    amount_kzt: float = Field(..., gt=0, example=245000.0, description="Transaction amount in KZT")
    velocity_1h: int = Field(..., ge=0, example=5, description="Outgoing transactions in past 1h")
    failed_auth_24h: int = Field(..., ge=0, example=3, description="Failed login/OTP checks in past 24h")
    device_trust_score: float = Field(..., ge=0.0, le=1.0, example=0.22, description="Device trust [0..1]")
    account_age_days: int = Field(..., ge=0, example=14, description="Account age in days")
    is_foreign_ip: int = Field(..., ge=0, le=1, example=1, description="1 if foreign IP")
    is_night_tx: int = Field(..., ge=0, le=1, example=1, description="1 if 00:00..06:00 local time")
    merchant_risk_index: float = Field(..., ge=0.0, le=1.0, example=0.81, description="Merchant risk [0..1]")


@app.get("/")
def root():
    return {"message": "ML API is running"}


@app.get("/health")
def health():
    artifact = get_artifact()
    return {
        "status": "ok",
        "model_name": artifact["model_name"],
        "metrics": artifact["metrics"],
    }


@app.post("/predict")
def predict(payload: TransactionFeatures):
    artifact = get_artifact()
    model = artifact["model"]
    features = artifact["feature_names"]

    row = pd.DataFrame([payload.model_dump()], columns=features)
    pred_class = int(model.predict(row)[0])
    fraud_prob = round(float(model.predict_proba(row)[0][1]), 4)

    risk_tier = "HIGH" if fraud_prob >= 0.7 else ("MEDIUM" if fraud_prob >= 0.35 else "LOW")
    return {
        "prediction": pred_class,
        "label": "Fraud Risk" if pred_class == 1 else "Legitimate",
        "fraud_probability": fraud_prob,
        "risk_tier": risk_tier,
    }
