"""Shared synthetic QALQAN Guard fraud telemetry trainer (Practical Task 6)."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    "amount_kzt",
    "velocity_1h",
    "failed_auth_24h",
    "device_trust_score",
    "account_age_days",
    "is_foreign_ip",
    "is_night_tx",
    "merchant_risk_index",
]


def generate_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic, privacy-safe 8-feature transaction dataset."""
    rng = np.random.default_rng(seed)

    amount_kzt = np.round(rng.lognormal(mean=9.4, sigma=1.15, size=n_samples), 2)
    velocity_1h = rng.poisson(lam=1.6, size=n_samples)
    failed_auth_24h = rng.poisson(lam=0.45, size=n_samples)
    device_trust_score = np.round(rng.beta(a=5.0, b=1.8, size=n_samples), 4)
    account_age_days = rng.integers(1, 1800, size=n_samples)
    is_foreign_ip = rng.binomial(1, 0.14, size=n_samples)
    is_night_tx = rng.binomial(1, 0.18, size=n_samples)
    merchant_risk_index = np.round(rng.beta(a=2.0, b=5.0, size=n_samples), 4)

    logit = (
        -2.20
        + 0.85 * np.log1p(amount_kzt / 25000.0)
        + 0.55 * np.maximum(velocity_1h - 1, 0)
        + 0.95 * failed_auth_24h
        - 2.20 * device_trust_score
        - 0.50 * np.log1p(account_age_days / 180.0)
        + 1.65 * is_foreign_ip
        + 1.05 * is_night_tx
        + 2.80 * merchant_risk_index
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (prob >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "amount_kzt": amount_kzt,
            "velocity_1h": velocity_1h,
            "failed_auth_24h": failed_auth_24h,
            "device_trust_score": device_trust_score,
            "account_age_days": account_age_days,
            "is_foreign_ip": is_foreign_ip,
            "is_night_tx": is_night_tx,
            "merchant_risk_index": merchant_risk_index,
            "is_fraud": is_fraud,
        }
    )


def train_and_save(base_dir: Path | None = None) -> dict:
    """Train RandomForestClassifier and save model.joblib + dataset CSV."""
    root = base_dir or Path(__file__).resolve().parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_samples=2500, seed=42)
    csv_path = data_dir / "transactions.csv"
    df.to_csv(csv_path, index=False)

    X = df[FEATURE_NAMES]
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_rate_pct": round(float(y.mean() * 100), 2),
    }

    artifact = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "metrics": metrics,
        "model_name": "QALQAN Guard RandomForestClassifier",
    }
    model_path = root / "model.joblib"
    joblib.dump(artifact, model_path)
    print(f"Saved model to {model_path}")
    print(f"Evaluation metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    train_and_save()
