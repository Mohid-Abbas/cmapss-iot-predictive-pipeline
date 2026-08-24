from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference import load_artifacts, predict_rul, get_status
from api.schemas import SensorReading

MODEL_DIR = os.environ.get("MODEL_DIR", "models")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts(MODEL_DIR)
    yield


app = FastAPI(title="IoT Predictive Maintenance API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "API is operational"}


@app.post("/predict")
def predict(reading: SensorReading):
    predicted_rul = predict_rul(reading.sensor_data)
    status = get_status(predicted_rul)
    return {
        "engine_id": reading.engine_id,
        "current_cycle": reading.cycle,
        "predicted_rul": round(predicted_rul, 2),
        "status": status,
    }
