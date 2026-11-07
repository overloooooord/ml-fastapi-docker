# QALQAN Guard - FastAPI & Docker ML Inference Service (Practical Task 6)

Author: **Yeraly Abutalifuly** (`24B030973`, `e_abutalifuly@kbtu.kz`)

## Project Structure
```text
ml-fastapi-docker/
├── main.py            # FastAPI inference API (GET /, GET /health, POST /predict, /docs)
├── train.py           # Trains RandomForestClassifier & exports model.joblib
├── model.joblib       # Trained classification artifact
├── requirements.txt   # Python runtime dependencies
├── Dockerfile         # Reproducible container definition (python:3.12-slim + uvicorn)
├── tests/test_api.py  # Automated FastAPI endpoint tests (pytest)
└── README.md
```

## Quick Start (Local Python)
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
  -d '{"amount_kzt":320000,"velocity_1h":7,"failed_auth_24h":4,"device_trust_score":0.12,"account_age_days":5,"is_foreign_ip":1,"is_night_tx":1,"merchant_risk_index":0.88}'
```
Swagger interactive UI: `http://127.0.0.1:8000/docs`
