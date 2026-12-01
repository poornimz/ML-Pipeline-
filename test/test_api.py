from fastapi.testclient import TestClient
from app.main import app


def test_health():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["model_loaded"] is True


def test_predict_valid():
    payload = {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    }
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["predicted_value_usd"] > 0


def test_predict_invalid_bedrooms():
    payload = {
        "MedInc": 5.0,
        "HouseAge": 20.0,
        "AveRooms": 3.0,
        "AveBedrms": 5.0,  # invalid: bedrooms > rooms
        "Population": 500.0,
        "AveOccup": 2.5,
        "Latitude": 34.0,
        "Longitude": -118.0,
    }
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
        assert res.status_code == 422