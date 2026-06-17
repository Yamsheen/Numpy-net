"""
app/api.py — FastAPI inference service for NumpyNet.

Endpoints
---------
GET  /health            — liveness check
POST /predict           — classify a single 2-D point
POST /predict_batch     — classify a batch of 2-D points

Start with:
    uvicorn app.api:app --reload --port 8000
"""

import os
import sys
from typing import List

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralnet.model import MLP

# --------------------------------------------------------------------------- #
# App setup
# --------------------------------------------------------------------------- #

app = FastAPI(
    title="NumpyNet Inference API",
    description="Binary classification via a pure-NumPy MLP. No PyTorch, no TensorFlow.",
    version="1.0.0",
)

# Global model registry: problem_id → MLP
_models: dict[int, MLP] = {}


def _load_model(problem_id: int) -> MLP:
    """Lazy-load a saved model for the requested problem."""
    if problem_id not in _models:
        path = f"models/problem_{problem_id}.npz"
        if not os.path.exists(path):
            raise HTTPException(
                status_code=404,
                detail=f"No saved model for problem {problem_id}. "
                       f"Run: python training/train.py --problem {problem_id} --save",
            )
        # Activation is embedded in filename convention; default to relu
        _models[problem_id] = MLP.load(path, activation="relu")
    return _models[problem_id]


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class Point(BaseModel):
    x1: float = Field(..., description="First feature value")
    x2: float = Field(..., description="Second feature value")
    problem_id: int = Field(3, ge=1, le=8, description="Dataset problem (1–8)")


class BatchPoints(BaseModel):
    points: List[List[float]] = Field(
        ..., description="List of [x1, x2] pairs", min_items=1
    )
    problem_id: int = Field(3, ge=1, le=8)


class PredictionResult(BaseModel):
    label: int
    probability: float
    class_name: str


class BatchResult(BaseModel):
    predictions: List[PredictionResult]
    count: int


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.get("/health")
def health():
    return {"status": "ok", "loaded_models": list(_models.keys())}


@app.post("/predict", response_model=PredictionResult)
def predict(point: Point):
    model = _load_model(point.problem_id)
    X = np.array([[point.x1], [point.x2]])
    prob = float(model.predict_proba(X).ravel()[0])
    label = int(prob >= 0.5)
    return PredictionResult(
        label=label,
        probability=round(prob, 6),
        class_name="X" if label == 1 else "O",
    )


@app.post("/predict_batch", response_model=BatchResult)
def predict_batch(batch: BatchPoints):
    model = _load_model(batch.problem_id)
    arr = np.array(batch.points)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise HTTPException(status_code=422, detail="Each point must have exactly 2 features.")

    probs = model.predict_proba(arr.T).ravel()
    results = [
        PredictionResult(
            label=int(p >= 0.5),
            probability=round(float(p), 6),
            class_name="X" if p >= 0.5 else "O",
        )
        for p in probs
    ]
    return BatchResult(predictions=results, count=len(results))
