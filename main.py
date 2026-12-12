"""FastAPI inference service for QALQAN Guard Fraud Detection (Practical Task 6)."""
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

app = FastAPI(
    title="QALQAN Guard Fraud Risk API",
    description="ML inference service predicting financial transaction fraud on real PaySim telemetry (Practical Task 6).",
    version="1.1.0",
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
    step: int = Field(..., ge=1, json_schema_extra={"example": 185}, description="Simulation step hour")
    is_transfer: int = Field(..., ge=0, le=1, json_schema_extra={"example": 1}, description="1 if TRANSFER")
    is_cash_out: int = Field(..., ge=0, le=1, json_schema_extra={"example": 0}, description="1 if CASH_OUT")
    amount: float = Field(..., ge=0.0, json_schema_extra={"example": 245000.0}, description="Transaction amount")
    oldbalanceOrg: float = Field(..., ge=0.0, json_schema_extra={"example": 245000.0}, description="Origin initial balance")
    newbalanceOrig: float = Field(..., ge=0.0, json_schema_extra={"example": 0.0}, description="Origin final balance")
    oldbalanceDest: float = Field(..., ge=0.0, json_schema_extra={"example": 0.0}, description="Destination initial balance")
    newbalanceDest: float = Field(..., ge=0.0, json_schema_extra={"example": 0.0}, description="Destination final balance")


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
