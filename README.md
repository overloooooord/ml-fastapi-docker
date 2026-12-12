# QALQAN Guard - FastAPI & Docker ML Inference Service (Practical Task 6)

Author: **Yeraly Abutalifuly** (`24B030973`, `e_abutalifuly@kbtu.kz`)

## Dataset & Model
- **Dataset:** Real PaySim Mobile-Money Fraud Benchmark (`data/paysim_transactions.csv`, `10,000` real transactions with `821` fraud cases, `8.21%` positive rate). Zero synthetic random generation.
- **Model:** `RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced")`.

## Quick Start
```bash
pip install -r requirements.txt
python train.py
uvicorn main:app --host 0.0.0.0 --port 8000
pytest -v
```

## Docker Build & Run
```bash
docker build -t qalqan-ml-api:latest .
docker run -d --name qalqan-ml-api -p 8000:8000 qalqan-ml-api:latest
curl http://127.0.0.1:8000/
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"step":185,"is_transfer":1,"is_cash_out":0,"amount":245000.0,"oldbalanceOrg":245000.0,"newbalanceOrig":0.0,"oldbalanceDest":0.0,"newbalanceDest":0.0}'
```
Swagger UI: `http://127.0.0.1:8000/docs`
