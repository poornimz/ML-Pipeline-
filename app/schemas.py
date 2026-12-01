from typing import List
from pydantic import BaseModel, Field, model_validator


class HousingFeatures(BaseModel):
    MedInc: float = Field(..., gt=0, le=50, description="Median income in block group ($10k)")
    HouseAge: float = Field(..., ge=1, le=100, description="Median house age in block group (years)")
    AveRooms: float = Field(..., gt=0, le=50, description="Average number of rooms per household")
    AveBedrms: float = Field(..., gt=0, le=20, description="Average number of bedrooms per household")
    Population: float = Field(..., ge=1, le=50000, description="Block group population")
    AveOccup: float = Field(..., gt=0, le=100, description="Average household members")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="California latitude")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="California longitude")

    @model_validator(mode="after")
    def check_bedrooms_vs_rooms(self) -> "HousingFeatures":
        if self.AveBedrms > self.AveRooms:
            raise ValueError("AveBedrms cannot exceed AveRooms")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_value_100k: float = Field(..., description="Predicted median house value in $100,000s")
    predicted_value_usd: float = Field(..., description="Predicted median house value in USD")
    model_version: str


class BatchPredictionRequest(BaseModel):
    instances: List[HousingFeatures] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str