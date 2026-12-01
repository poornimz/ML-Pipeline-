from contextlib import asynccontextmanager
import logging
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app.config import MODEL_PATH, MODEL_VERSION
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    HousingFeatures,
    PredictionResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FEATURE_ORDER = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        logger.error("Model file not found at %s", MODEL_PATH)
        app.state.model = None
    else:
        app.state.model = joblib.load(MODEL_PATH)
        logger.info("Loaded model from %s", MODEL_PATH)
    yield
    app.state.model = None


app = FastAPI(
    title="California Housing Price API",
    description="Production inference API wrapping a scikit-learn Pipeline.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error during inference."},
    )


def _get_model():
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded.",
        )
    return model


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check():
    model_loaded = getattr(app.state, "model", None) is not None
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_version=MODEL_VERSION,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(features: HousingFeatures):
    model = _get_model()
    row = np.array([[getattr(features, col) for col in FEATURE_ORDER]])
    pred = float(model.predict(row)[0])
    return PredictionResponse(
        predicted_value_100k=round(pred, 4),
        predicted_value_usd=round(pred * 100_000, 2),
        model_version=MODEL_VERSION,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictionRequest):
    model = _get_model()
    matrix = np.array(
        [[getattr(item, col) for col in FEATURE_ORDER] for item in payload.instances]
    )
    preds = model.predict(matrix)
    results = [
        PredictionResponse(
            predicted_value_100k=round(float(p), 4),
            predicted_value_usd=round(float(p) * 100_000, 2),
            model_version=MODEL_VERSION,
        )
        for p in preds
    ]
    return BatchPredictionResponse(predictions=results, count=len(results))