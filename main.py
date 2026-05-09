import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="California Housing API")

# Wczytanie modelu RAZ, przy starcie aplikacji
artifact = joblib.load("model.joblib")
model = artifact["model"]
FEATURES = artifact["features"]


class HouseFeatures(BaseModel):
    MedInc: float = Field(..., gt=0, description="Mediana dochodu (10k USD)")
    HouseAge: float = Field(..., ge=0)
    AveRooms: float = Field(..., gt=0)
    AveBedrms: float = Field(..., gt=0)
    Population: float = Field(..., ge=0)
    AveOccup: float = Field(..., gt=0)
    Latitude: float = Field(..., ge=-90, le=90)
    Longitude: float = Field(..., ge=-180, le=180)


class PredictionResponse(BaseModel):
    predicted_target: float       # raw (w 100k USD)
    predicted_value_usd: float    # przeskalowane do USD


@app.get("/")
def root():
    return {"status": "ok", "model": "LinearRegression / California Housing"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    # Kolejność cech musi się zgadzać z treningiem
    x = np.array([[getattr(features, f) for f in FEATURES]])
    pred = float(model.predict(x)[0])
    return PredictionResponse(
        predicted_target=pred,
        predicted_value_usd=pred * 100_000,
    )