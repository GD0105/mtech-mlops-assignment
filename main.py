from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from prometheus_client import Counter, generate_latest
import subprocess
import os

# --- Prometheus Metrics ---
PREDICTION_COUNTER = Counter("prediction_requests_total", "Total prediction requests")
RETRAIN_COUNTER = Counter("model_retrain_requests_total", "Total model retrain requests")

# --- Pydantic Models with Validation ---
class DataItem(BaseModel):
    sepal_length_cm: float = Field(..., gt=0, lt=10, description="Sepal length in cm (0-10)")
    sepal_width_cm: float = Field(..., gt=0, lt=10, description="Sepal width in cm (0-10)")
    petal_length_cm: float = Field(..., gt=0, lt=10, description="Petal length in cm (0-10)")
    petal_width_cm: float = Field(..., gt=0, lt=10, description="Petal width in cm (0-10)")

class PredictRequest(BaseModel):
    data: List[DataItem]

# --- FastAPI App ---
app = FastAPI(title="Iris Prediction API", description="API with validation, metrics, and retraining")

@app.get("/")
def read_root():
    return {"message": "Hello World"}

@app.post("/predict")
async def predict(request: PredictRequest):
    PREDICTION_COUNTER.inc()  # Increment Prometheus metric
    predictions = []
    for item in request.data:
        # Placeholder prediction logic
        if item.petal_length_cm < 2:
            predictions.append("setosa")
        else:
            predictions.append("versicolor")
    return {"predictions": predictions}

@app.post("/retrain")
async def retrain_model():
    RETRAIN_COUNTER.inc()  # Increment retrain counter
    # Mock retraining process - replace with actual MLflow training script
    try:
        subprocess.run(["python", "train_model.py"], check=True)
        return {"status": "success", "message": "Model retrained successfully"}
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"Retraining failed: {e}")

@app.get("/metrics")
async def metrics():
    return generate_latest()
