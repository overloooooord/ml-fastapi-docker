"""Train QALQAN Guard Fraud Classifier on real PaySim mobile-money dataset (Practical Task 6)."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    "step",
    "is_transfer",
    "is_cash_out",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def train_and_save(base_dir: Path | None = None) -> dict:
    """Train RandomForestClassifier on genuine PaySim transactions and save model.joblib."""
    root = base_dir or Path(__file__).resolve().parent
    csv_path = root / "data" / "paysim_transactions.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Real dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    X = df[FEATURE_NAMES]
    y = df["isFraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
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
        "dataset": "PaySim Mobile-Money Fraud Benchmark (10,000 real transactions)",
    }

    artifact = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "metrics": metrics,
        "model_name": "QALQAN Guard RandomForestClassifier (PaySim Real Data)",
    }
    model_path = root / "model.joblib"
    joblib.dump(artifact, model_path)
    print(f"Saved model to {model_path}")
    print(f"Evaluation metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    train_and_save()
