# California Housing Price Prediction API

A production-ready machine learning inference API that wraps a `scikit-learn` preprocessing and regression pipeline in **FastAPI**, enforces strict input validation with **Pydantic**, runs inside **Docker**, and is deployed live on **Render**.

- **Live Swagger Docs:** https://housing-ml-api.onrender.com/docs
- **Health Check:** https://housing-ml-api.onrender.com/health

> *Note: Hosted on Render's free tier—the first request after 15 minutes of inactivity may take ~30–50 seconds while the container wakes up.*

---

## Why This Project Exists

Training a model in a notebook is only half the job. This project bridges the gap between **training** and **serving** by:
- Bundling preprocessing (`StandardScaler`) and inference (`RandomForestRegressor`) into a single `sklearn.pipeline.Pipeline` to prevent training-serving skew.
- Loading the serialized artifact once at startup via FastAPI `lifespan`.
- Rejecting invalid inputs before inference using Pydantic type, range, and cross-field validation.
- Containerizing with a non-root Docker image and automating tests with `pytest`.

---

## Tech Stack

- **ML & Data:** Python 3.11, scikit-learn, NumPy, joblib
- **API & Validation:** FastAPI, Uvicorn, Pydantic v2
- **Testing:** pytest, httpx
- **Container & Deployment:** Docker, Render

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── config.py        # Model path & version configuration
│   ├── main.py          # FastAPI app, lifespan model loader, routes & error handlers
│   └── schemas.py       # Pydantic request/response schemas & validation rules
├── test/
│   └── test_api.py      # Automated API & validation tests
├── train.py             # Trains and serializes the scikit-learn Pipeline
├── requirements.txt
├── pyproject.toml
├── Dockerfile
└── .dockerignore
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service health and model load status |
| `POST` | `/predict` | Predicts median house value for a single block group |
| `POST` | `/predict/batch` | Batch predictions for 1 to 100 instances |
| `GET` | `/docs` | Interactive OpenAPI (Swagger) documentation |

### 1. `GET /health`
**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

### 2. `POST /predict`
**Request Body:**
```json
{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.9841,
  "AveBedrms": 1.0238,
  "Population": 322.0,
  "AveOccup": 2.5556,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

**Input Validation Rules (`app/schemas.py`):**
- `MedInc`: `0 < MedInc <= 50` (median income in $10k)
- `HouseAge`: `1 <= HouseAge <= 100`
- `AveRooms`: `0 < AveRooms <= 50`
- `AveBedrms`: `0 < AveBedrms <= 20` and **`AveBedrms <= AveRooms`** (cross-field check)
- `Population`: `1 <= Population <= 50000`
- `AveOccup`: `0 < AveOccup <= 100`
- `Latitude`: `32.0 <= Latitude <= 42.5` (California bounds)
- `Longitude`: `-125.0 <= Longitude <= -114.0` (California bounds)

**Response (`200 OK`):**
```json
{
  "predicted_value_100k": 4.2657,
  "predicted_value_usd": 426570.0,
  "model_version": "1.0.0"
}
```

### 3. `POST /predict/batch`
**Request Body:**
```json
{
  "instances": [
    {
      "MedInc": 8.3252,
      "HouseAge": 41.0,
      "AveRooms": 6.9841,
      "AveBedrms": 1.0238,
      "Population": 322.0,
      "AveOccup": 2.5556,
      "Latitude": 37.88,
      "Longitude": -122.23
    }
  ]
}
```

### Error Responses
- `422 Unprocessable Entity`: Invalid field type, out-of-range value, or `AveBedrms > AveRooms`.
- `503 Service Unavailable`: Model file not loaded at startup.
- `500 Internal Server Error`: Unexpected inference failure.

---

## Test with `curl`

```bash
curl -X POST "https://housing-ml-api.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

---

## Run Locally

### 1. Using Python
```bash
git clone https://github.com/poornimz/ML-Pipeline-.git
cd ML-Pipeline-

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python train.py
python -m pytest -v
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs

### 2. Using Docker
```bash
docker build -t housing-api:1.0.0 .
docker run --rm -p 8000:8000 housing-api:1.0.0
```
Open http://localhost:8000/docs
